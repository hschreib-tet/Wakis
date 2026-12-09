# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Conformal geometry of a grid, kept as ``GridFIT3D.conformal``: the settings,
the node classification and the cut data of the selected engine.
"""

import numpy as np
from scipy.constants import epsilon_0 as eps_0
from scipy.constants import mu_0

from ..materials import material_values
from .intersections import (
    node_coordinates,
    region_type_flags,
    solid_ids,
    split_faces,
    warn_diagnostics,
)
from .materials import conformal_materials, region_material_table
from .metrics import conductor_cuts, cut_metrics, thin_sheet_fill
from .raytracing import trace_intersections
from .stabilization import (
    area_floor,
    eliminate_small_edges,
    select_small_edges,
    stabilization_settings,
    timestep_factor,
)

# Engines computing the STL intersections: each takes the grid (with its
# node classification, ``grid.conformal.region_ids``) and returns its edge
# fractions, its represented crossings and its geometry diagnostics.
CONFORMAL_BACKENDS = {"raytracing": trace_intersections}

OPTIONS = ("method", "tol", "stabilization", "area_floor", "min_edge_fraction")


class ConformalGeometry:
    """
    Settings and cut data of a conformal ``GridFIT3D``.

    Parameters
    ----------
    options : dict, optional
        ``GridFIT3D(conformal_options=...)``, all keys optional:

        - ``"method"``: engine computing the STL intersections.
          ``"raytracing"`` (default) intersects the grid lines exactly with
          the STL triangles.
        - ``"tol"``: relative tolerance (fraction of an edge) of the
          intersections, 0 < value < 0.5, default 1e-3. STL crossings this
          close to a grid node are snapped to it, and crossings this close
          to each other count as one point (e.g. a grid line through a
          shared triangle edge), so layers thinner than it drop out.
        - ``"stabilization"``: treatment of small cut cells at PEC walls,
          which otherwise limit the stable time step. ``"area_floor"``
          (default) keeps the geometry; in the time-stepping metric, primal
          faces cut by a conductor use at least ``"area_floor"`` as area
          fraction (a simplified form of the area limitation of Benkler et
          al. 2006, see the physics guide), and edges with an active
          fraction below ``"min_edge_fraction"`` are treated as inside the
          conductor. Without the edge elimination, raised areas next to
          nearly covered edges create spurious low-frequency modes. None
          keeps the exact cut areas, at the cost of a time step that can
          become very small (the solver multiplies it by sqrt(a_min), see
          ``SolverFIT3D``).
        - ``"area_floor"``: minimum area fraction of conductor-cut faces,
          0 < value <= 1, default 0.1.
        - ``"min_edge_fraction"``: conductor-cut edges with a smaller
          active fraction are eliminated (E set to zero), 0 <= value < 0.5;
          default the area floor (at most 0.49).
    bg_material : list or None
        Background material [eps_r, mu_r, sigma] of the grid; None is a
        normal material.

    Attributes
    ----------
    method, tol, stabilization, area_floor, min_edge_fraction
        The validated options (``stabilization`` "none" or "area_floor";
        both fractions are 0 without the floor).
    region_id_to_key, region_key_to_id, region_material_types : dict
        Solid ID 0 is the background, the STL solids get 1, 2, ... in their
        order (``intersections.solid_ids``).
    primal_node_masks, dual_node_masks : dict of ndarray of bool
        Per STL key, which primal and dual nodes lie inside the solid. The
        engines need them where solids overlap.
    region_ids : dict of ndarray
        Per grid type, the solid ID of every node; later solids overwrite
        earlier ones.
    edge_fractions, edge_intersections, face_fractions, diagnostics : dict
        The cut data per grid type (see ``intersections.py``).
    filled_edges, filled_regions : ndarray or None
        Flat primal edges of the cells filled at conducting sheets thinner
        than a cell, and the solid filling each (``metrics.thin_sheet_fill``).
    area_floored_faces, small_cut_edges, eliminated_edges : ndarray or None
        Flat primal faces raised to the area floor, conductor-cut edges
        below ``min_edge_fraction`` and those of them eliminated from the
        field update.

    The last five are set when a solver applies the STL materials
    (``cut_primal_metrics``, ``assign_materials``), otherwise None.
    """

    def __init__(self, options=None, bg_material=None):
        options = {} if options is None else dict(options)
        unknown = set(options) - set(OPTIONS)
        if unknown:
            raise ValueError(
                f"Unknown conformal_options {sorted(unknown)}; valid: {OPTIONS}."
            )
        self.method = str(options.get("method", "raytracing")).lower()
        if self.method not in CONFORMAL_BACKENDS:
            raise ValueError(
                f"conformal_options['method'] must be one of "
                f"{tuple(CONFORMAL_BACKENDS)}, got {self.method!r}."
            )
        self.tol = float(options.get("tol", 1e-3))
        if not 0.0 < self.tol < 0.5:
            raise ValueError(
                f"conformal_options['tol'] must be in (0, 0.5), got {self.tol}."
            )
        self.stabilization, self.area_floor, self.min_edge_fraction = (
            stabilization_settings(
                options.get("stabilization", "area_floor"),
                options.get("area_floor"),
                options.get("min_edge_fraction"),
            )
        )
        self.set_regions({}, {}, bg_material)
        self.primal_node_masks = {}
        self.dual_node_masks = {}
        self.region_ids = {}
        self.edge_fractions = {}
        self.edge_intersections = {}
        self.face_fractions = {}
        self.diagnostics = {}
        self.filled_edges = self.filled_regions = None
        self.area_floored_faces = self.small_cut_edges = self.eliminated_edges = None

    @property
    def options(self):
        """The validated options, as accepted by ``conformal_options``."""
        return {name: getattr(self, name) for name in OPTIONS}

    def set_regions(self, stl_keys, stl_materials, bg_material):
        """Number the background and the STL solids (``solid_ids``)."""
        (
            self.region_id_to_key,
            self.region_key_to_id,
            self.region_material_types,
        ) = solid_ids(stl_keys, stl_materials, bg_material)

    def check_background(self, bg):
        """
        Raise if the solver background ``bg`` (as given to ``SolverFIT3D``) is
        not of the type (PEC or normal) the cuts were traced with.
        """
        traced = self.region_material_types[0]
        if (traced == "pec") != bool(np.isinf(material_values(bg)[0])):
            raise ValueError(
                f"The conformal grid traced its cuts with a {traced!r} "
                f"background, but SolverFIT3D got bg={bg!r}. Set the "
                "background on the grid: GridFIT3D(bg_material=...)."
            )

    def add_node_masks(self, key, mask):
        """
        Store the node masks of STL solid ``key`` from its mask on the
        interleaved node/midpoint lattice of ``GridFIT3D._mark_cells_in_stl``:
        primal nodes at even indices; dual nodes are the cell centres (odd
        indices) and their projections onto the domain faces.
        """
        self.primal_node_masks[key] = mask[::2, ::2, ::2].astype(bool)
        dual_index = [np.r_[0, 1 : n - 1 : 2, n - 1] for n in mask.shape]
        self.dual_node_masks[key] = mask[np.ix_(*dual_index)].astype(bool)

    def build(self, grid):
        """
        Number the STL solids of ``grid``, classify the nodes from the node
        masks, run the engine, split the cut faces along its crossings and
        warn about the geometry diagnostics. ``grid.conformal`` must be this
        object: the engines read the classification from there.
        """
        self.set_regions(grid.stl_solids, grid.stl_materials, grid.bg_material)
        dtype = np.min_scalar_type(len(self.region_key_to_id))
        for grid_type, node_masks in (
            ("primal", self.primal_node_masks),
            ("dual", self.dual_node_masks),
        ):
            shape = tuple(len(c) for c in node_coordinates(grid, grid_type))
            ids = np.zeros(shape, dtype=dtype)
            for key, region_id in self.region_key_to_id.items():
                ids[node_masks[key]] = region_id
            self.region_ids[grid_type] = ids

        engine = CONFORMAL_BACKENDS[self.method]
        self.edge_fractions, self.edge_intersections, self.diagnostics = engine(grid)
        self.face_fractions = {
            grid_type: split_faces(grid, grid_type, edges)
            for grid_type, edges in self.edge_intersections.items()
        }
        warn_diagnostics(self.diagnostics)

    def cut_primal_metrics(self, grid, L, iA):
        """
        Cut the primal edge lengths and face areas at the conductor walls.

        Only the primal metrics change, as in Dey-Mittra-type schemes: cutting
        the dual metrics as well removes the conductor volume twice, which
        lowers the stable time step and the accuracy. Cells
        around conducting sheets thinner than a cell are filled instead of
        cut (``metrics.thin_sheet_fill``; their materials are set in
        ``assign_materials``): the cut faces of PEC-filled cells would
        otherwise still lower the stable time step. The remaining cut faces
        are raised to the area floor; their edges below
        ``min_edge_fraction`` are kept for elimination.

        Parameters
        ----------
        grid : GridFIT3D
            The grid of this conformal geometry.
        L, iA : Field
            Uncut primal edge lengths and inverse face areas.

        Returns
        -------
        L, iA : Field
            The cut metrics.
        dt_factor : float
            Stable time-step reduction ``sqrt(a_min)`` of the cut faces
            (``stabilization.timestep_factor``), minimum over MPI ranks.
        """
        edge, edge_fraction, face, face_fraction, _ = conductor_cuts(grid)
        self.filled_edges, self.filled_regions, filled_faces = thin_sheet_fill(grid)
        pec = region_type_flags(grid)[1][self.filled_regions]
        keep = ~np.isin(edge, self.filled_edges[pec])
        edge, edge_fraction = edge[keep], edge_fraction[keep]
        keep = ~np.isin(face, filled_faces)
        face, face_fraction = face[keep], face_fraction[keep]
        face_fraction, floored = area_floor(face_fraction, self.area_floor)
        self.area_floored_faces = face[floored]
        self.small_cut_edges = select_small_edges(
            edge, edge_fraction, self.min_edge_fraction
        )
        L, iA = cut_metrics(grid, L, iA, edge, edge_fraction, face, face_fraction)
        dt_factor = timestep_factor(face_fraction, grid.comm if grid.use_mpi else None)
        return L, iA, dt_factor

    def assign_materials(self, grid, ieps, imu, sigma, bg_material):
        """
        Set the material fields from the cut volumes
        (``materials.conformal_materials``), fill the thin-sheet cells with
        their sheet material and eliminate the small cut edges. Call after
        ``cut_primal_metrics``.

        Parameters
        ----------
        grid : GridFIT3D
            The grid of this conformal geometry.
        ieps, imu, sigma : Field
            Inverse permittivity, inverse permeability and conductivity,
            overwritten in place.
        bg_material : sequence of float
            Background [eps_r, mu_r, sigma] of the solver.
        """
        region_values = region_material_table(grid, *bg_material)
        materials = conformal_materials(grid, region_values)
        for d in ("x", "y", "z"):
            setattr(ieps, f"field_{d}", 1.0 / (materials["eps_r"][d] * eps_0))
            setattr(imu, f"field_{d}", 1.0 / (materials["mu_r"][d] * mu_0))
            setattr(sigma, f"field_{d}", materials["sigma"][d])

        # PEC (eps_r = inf) eliminates the filled edges.
        eps_r = region_values["eps_r"][self.filled_regions]
        ieps.array[self.filled_edges] = 1.0 / (eps_r * eps_0)
        normal = np.isfinite(eps_r)
        sigma.array[self.filled_edges[normal]] = region_values["sigma"][
            self.filled_regions[normal]
        ]
        self.eliminated_edges = eliminate_small_edges(ieps, self.small_cut_edges)

    def save_to_h5(self, group):
        """Write the options and the node masks to an HDF5 group."""
        for name, value in self.options.items():
            group.attrs[name] = value
        for name in ("primal_node_masks", "dual_node_masks"):
            masks = group.create_group(name)
            for key, mask in getattr(self, name).items():
                masks.create_dataset(key, data=mask)

    @classmethod
    def load_from_h5(cls, group, grid):
        """
        Restore the options and node masks of ``save_to_h5`` for ``grid``
        (whose STL dictionaries and coordinates are already loaded). The cut
        data is recomputed with ``build``.
        """
        conformal = cls({name: group.attrs[name] for name in OPTIONS}, grid.bg_material)
        for name, grid_type in (
            ("primal_node_masks", "primal"),
            ("dual_node_masks", "dual"),
        ):
            shape = tuple(len(c) for c in node_coordinates(grid, grid_type))
            for key, dataset in group[name].items():
                mask = np.asarray(dataset[()], dtype=bool)
                if mask.shape != shape:
                    raise ValueError(
                        f"Conformal {name} '{key}' has shape {mask.shape}; the "
                        f"grid requires {shape}. Recreate and save the grid."
                    )
                getattr(conformal, name)[key] = mask
        return conformal
