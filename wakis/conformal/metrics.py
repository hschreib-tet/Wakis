# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Cut primal metrics of the conformal geometry.

At PEC walls the primal edge lengths ``L`` and face areas ``A`` keep
only their part in the normal material (Dey and Mittra); the dual metrics
are never cut. Normal-normal interfaces keep their grid metric and are
handled through the effective materials (``materials.py``).
"""

import itertools

import numpy as np

from ..field import Field
from .intersections import (
    edge_region_ids,
    flat_field_index,
    group_rows,
    region_type_flags,
)


def _normal_share(grid, keys, regions, fractions):
    """
    Per item (edge or face): its share in normal material, summed over its
    rows, and whether it has parts both in a normal material and in a
    conductor. A part counts by its region, also with a zero share (a
    crossing on a node).
    """
    is_normal, is_conductor = region_type_flags(grid)
    items, row_item = group_rows(keys)
    n = len(items)
    share = np.bincount(row_item, weights=fractions * is_normal[regions], minlength=n)
    has_normal = np.bincount(row_item, weights=is_normal[regions], minlength=n) > 0
    has_conductor = (
        np.bincount(row_item, weights=is_conductor[regions], minlength=n) > 0
    )
    return items, row_item, share, has_normal & has_conductor


def conductor_cuts(grid):
    """
    Primal edges and faces cut by a PEC wall: the edges and faces with
    parts both in a normal material and in a conductor.

    Returns
    -------
    edge, edge_fraction : ndarray
        Flat indices of the cut edges and their fraction in the normal
        material.
    face, face_fraction, face_normal_region : ndarray
        Flat indices of the cut faces, the area fraction of their normal
        part and the solid ID of its largest normal part.
    """
    is_normal, _ = region_type_flags(grid)

    edges, edge_fractions = [], []
    for direction, parts in grid.edge_fractions["primal"].items():
        flat = flat_field_index(grid, "primal", "edge", direction, parts.index)
        edge, _, share, cut = _normal_share(grid, flat, parts.region, parts.fraction)
        edges.append(edge[cut])
        edge_fractions.append(share[cut])

    parts = grid.face_fractions["primal"]
    face, row_face, share, cut = _normal_share(
        grid, parts.face, parts.region, parts.fraction
    )
    # Largest normal part of each face: after sorting the rows by face and
    # normal share, the last row of each face.
    normal_share = np.where(is_normal[parts.region], parts.fraction, -1.0)
    order = np.lexsort((normal_share, row_face))
    last = np.ones(len(order), dtype=bool)
    last[:-1] = row_face[order][1:] != row_face[order][:-1]
    normal_region = parts.region[order][last]
    return (
        np.concatenate(edges),
        np.concatenate(edge_fractions),
        face[cut],
        share[cut],
        normal_region[cut],
    )


def _touching_cells(mask, n_cells):
    """Cells touching the marked edges or nodes of ``mask``: along each axis
    where ``mask`` has one entry more than the cells, cell i touches entries
    i and i + 1."""
    cells = np.zeros(n_cells, dtype=bool)
    shifts = [(0, 1) if m > n else (0,) for m, n in zip(mask.shape, n_cells)]
    for shift in itertools.product(*shifts):
        cells |= mask[tuple(slice(s, s + n) for s, n in zip(shift, n_cells))]
    return cells


def thin_conductor_fill(grid):
    """
    Cells filled with conductor at PEC features thinner than a cell.

    One E DOF per edge cannot resolve both sides of a sheet thinner than
    the cell, and the cut metric keeps the normal share of an edge on both
    sides of it, so the sheet would be electrically transparent. The cells
    touching such a sheet are filled instead: all their edges become
    conductor and their faces are no longer cut. Like a staircase fill,
    this closes the sheet but may extend it by up to one cell. Filled are
    the cells

    - around a primal edge with a conductor part whose end nodes both lie
      outside the conductors (the edge pierces the sheet);
    - around a conductor node whose neighbours on both sides along an axis
      lie outside (the node lies inside the sheet) and which has an outside
      neighbour along another axis. In a sheet along a node plane the
      in-plane edges are conductor and close it; in a tilted, curved or
      narrow sheet the edges at the node would leak.

    Slots narrower than a cell (e.g. between RF fingers) are not resolved:
    depending on the grid lines they stay open as a cell-sized hole or are
    closed by the fill.

    Returns
    -------
    edge, face : ndarray of int64
        Sorted flat field indices of the edges and faces of the filled
        cells.
    """
    _, is_conductor = region_type_flags(grid)
    n_cells = (grid.Nx - 1, grid.Ny - 1, grid.Nz - 1)
    filled = np.zeros(n_cells, dtype=bool)

    for direction in "xyz":
        parts = grid.edge_fractions["primal"][direction]
        start, end = edge_region_ids(grid, "primal", direction)
        pierced = np.zeros(start.shape, dtype=bool)
        has_conductor = is_conductor[parts.region] & (parts.fraction > 0.0)
        pierced[tuple(parts.index[has_conductor].T)] = True
        pierced &= ~is_conductor[start] & ~is_conductor[end]
        filled |= _touching_cells(pierced, n_cells)

    # Outside the domain counts as conductor: no outside neighbours there.
    conductor = np.pad(is_conductor[grid.region_ids["primal"]], 1, constant_values=True)
    outside = [
        [~np.roll(conductor, s, a)[1:-1, 1:-1, 1:-1] for s in (1, -1)] for a in range(3)
    ]
    sheet_node = conductor[1:-1, 1:-1, 1:-1] & np.any(
        [
            outside[a][0]
            & outside[a][1]
            & np.any([outside[b] for b in range(3) if b != a], axis=(0, 1))
            for a in range(3)
        ],
        axis=0,
    )
    filled |= _touching_cells(sheet_node, n_cells)

    cells = np.argwhere(filled)
    edges, faces = [], []
    for axis, direction in enumerate("xyz"):
        across = [b for b in range(3) if b != axis]
        for shift in itertools.product((0, 1), repeat=2):
            offset = np.zeros(3, dtype=np.int64)
            offset[across] = shift
            edges.append(
                flat_field_index(grid, "primal", "edge", direction, cells + offset)
            )
        for shift in (0, 1):
            offset = np.zeros(3, dtype=np.int64)
            offset[axis] = shift
            faces.append(
                flat_field_index(grid, "primal", "face", direction, cells + offset)
            )
    return np.unique(np.concatenate(edges)), np.unique(np.concatenate(faces))


def cut_metrics(grid, L, iA, edge, edge_fraction, face, face_fraction):
    """
    Cut the primal metrics L and iA at PEC walls.

    Edges and faces cut by a wall keep only their fraction in the normal
    material (``conductor_cuts``; the face fractions possibly raised by
    ``stabilization.area_floor``). All other edges and faces keep their
    grid metric.

    Parameters
    ----------
    grid : GridFIT3D
    L, iA : Field
        Uncut primal edge lengths and inverse face areas; not modified.
    edge, edge_fraction : ndarray
        Flat indices of the cut edges and their fraction in the normal
        material.
    face, face_fraction : ndarray
        Flat indices of the cut faces and their area fraction in the normal
        material.

    Returns
    -------
    L_cut, iA_cut : Field
        The cut metrics.
    """
    L_cut = Field(grid.Nx, grid.Ny, grid.Nz)
    L_cut.fromarray(L.toarray().copy())
    L_cut.array[edge] = L_cut.array[edge] * edge_fraction

    # The grid stores inverse face areas.
    iA_cut = Field(grid.Nx, grid.Ny, grid.Nz)
    iA_cut.fromarray(iA.toarray().copy())
    iA_cut.array[face] = 1.0 / ((1.0 / iA_cut.array[face]) * face_fraction)

    return L_cut, iA_cut
