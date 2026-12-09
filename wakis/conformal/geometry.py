# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Conformal geometry of a grid, kept as ``GridFIT3D.conformal``: the settings,
the node classification and the cut data of the selected engine.
"""

import numpy as np

from .intersections import solid_ids, split_faces, warn_diagnostics
from .raytracing import trace_intersections
from .stabilization import stabilization_settings

# Engines computing the STL intersections: each takes the grid (with its
# node classification, ``grid.conformal.region_ids``) and returns its edge
# fractions, its represented crossings and its geometry diagnostics.
CONFORMAL_BACKENDS = {"raytracing": trace_intersections}

OPTIONS = ("method", "stabilization", "area_floor", "min_edge_fraction")


class ConformalGeometry:
    """
    Settings and cut data of a conformal ``GridFIT3D``.

    Parameters
    ----------
    options : dict, optional
        ``GridFIT3D(conformal_options=...)``:

        - ``"method"``: engine computing the STL intersections, default
          ``"raytracing"`` (exact grid-line/triangle intersections).
        - ``"stabilization"``: ``"area_floor"`` (default) or None, the
          treatment of small cut cells at PEC walls (see the physics guide).
        - ``"area_floor"``: minimum area fraction of conductor-cut faces,
          0 < value <= 1, default 0.1.
        - ``"min_edge_fraction"``: conductor-cut edges with a smaller
          active fraction are eliminated, 0 <= value < 0.5; default the
          area floor (at most 0.49).
    bg_material : list or None
        Background material [eps_r, mu_r, sigma] of the grid; None is a
        normal material.

    Attributes
    ----------
    method, stabilization, area_floor, min_edge_fraction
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

    def build(self, grid):
        """
        Classify the nodes from the node masks, run the engine, split the
        cut faces along its crossings and warn about the geometry
        diagnostics. ``grid.conformal`` must be this object: the engines
        read the classification from there.
        """
        dtype = np.min_scalar_type(len(self.region_key_to_id))
        for grid_type, node_masks in (
            ("primal", self.primal_node_masks),
            ("dual", self.dual_node_masks),
        ):
            shape = tuple(len(c) for c in grid._get_grid_coordinates(grid_type))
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
        conformal.set_regions(grid.stl_solids, grid.stl_materials, grid.bg_material)
        for name, grid_type in (
            ("primal_node_masks", "primal"),
            ("dual_node_masks", "dual"),
        ):
            shape = tuple(len(c) for c in grid._get_grid_coordinates(grid_type))
            for key, dataset in group[name].items():
                mask = np.asarray(dataset[()], dtype=bool)
                if mask.shape != shape:
                    raise ValueError(
                        f"Conformal {name} '{key}' has shape {mask.shape}; the "
                        f"grid requires {shape}. Recreate and save the grid."
                    )
                getattr(conformal, name)[key] = mask
        return conformal
