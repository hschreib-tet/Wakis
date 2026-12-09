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
from ..materials import material_values
from .intersections import (
    edge_region_ids,
    flat_field_index,
    group_rows,
    region_type_flags,
)


def _normal_fraction(grid, keys, regions, fractions):
    """
    Per item (edge or face): its fraction in normal material, summed over
    its rows, and whether it has parts both in a normal material and in a
    conductor. A part counts by its region, also with a zero fraction (a
    crossing on a node).
    """
    is_normal, is_conductor = region_type_flags(grid)
    items, row_item = group_rows(keys)
    n = len(items)
    normal_fraction = np.bincount(
        row_item, weights=fractions * is_normal[regions], minlength=n
    )
    has_normal = np.bincount(row_item, weights=is_normal[regions], minlength=n) > 0
    has_conductor = (
        np.bincount(row_item, weights=is_conductor[regions], minlength=n) > 0
    )
    return items, row_item, normal_fraction, has_normal & has_conductor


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
    for direction, parts in grid.conformal.edge_fractions["primal"].items():
        flat = flat_field_index(grid, "primal", "edge", direction, parts.index)
        edge, _, edge_fraction, cut = _normal_fraction(
            grid, flat, parts.region, parts.fraction
        )
        edges.append(edge[cut])
        edge_fractions.append(edge_fraction[cut])

    parts = grid.conformal.face_fractions["primal"]
    face, row_face, face_fraction, cut = _normal_fraction(
        grid, parts.face, parts.region, parts.fraction
    )
    # Largest normal part of each face: after sorting the rows by face and
    # normal part fraction, the last row of each face.
    part_fraction = np.where(is_normal[parts.region], parts.fraction, -1.0)
    order = np.lexsort((part_fraction, row_face))
    last = np.ones(len(order), dtype=bool)
    last[:-1] = row_face[order][1:] != row_face[order][:-1]
    normal_region = parts.region[order][last]
    return (
        np.concatenate(edges),
        np.concatenate(edge_fractions),
        face[cut],
        face_fraction[cut],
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


def thin_sheet_fill(grid):
    """
    Cells filled at conducting sheets thinner than a cell.

    One E DOF per edge cannot resolve both sides of a sheet thinner than
    the cell: the cut metric (PEC) or the material average (normal
    material) keeps the outside share of an edge on both sides of it, so
    the sheet would be electrically transparent. The cells touching such a
    sheet are filled with its material instead. Like a staircase fill, this
    closes the sheet but may extend it by up to one cell. Sheets of PEC
    (together) and of each normal material with a conductivity (separately)
    are filled; dielectric sheets keep their averaged material. Filled are
    the cells

    - around a primal edge with a part in the sheet whose end nodes both lie
      outside it (the edge pierces the sheet);
    - around a sheet node whose neighbours on both sides along an axis lie
      outside (the node lies inside the sheet) and which has an outside
      neighbour along another axis. In a sheet along a node plane the
      in-plane edges lie in the sheet and close it; in a tilted, curved or
      narrow sheet the edges at the node would leak.

    Slots narrower than a cell (e.g. between RF fingers) are not resolved:
    depending on the grid lines they stay open as a cell-sized hole or are
    closed by the fill.

    Returns
    -------
    edge, region : ndarray of int64
        Sorted flat field indices of the edges of the filled cells and the
        solid ID whose material they take (PEC wins where fills meet).
    face : ndarray of int64
        Sorted flat field indices of the faces of the PEC-filled cells.
    """
    _, is_conductor = region_type_flags(grid)
    sigma = [0.0] + [
        material_values(grid.stl_materials[key])[2]
        for key in list(grid.conformal.region_id_to_key.values())[1:]
    ]
    # Per sheet: its solid ID and which solid IDs belong to it.
    ids = np.arange(len(sigma))
    sheets = [(r, ids == r) for r in ids[1:] if not is_conductor[r] and sigma[r] > 0.0]
    if is_conductor.any():  # last: PEC wins
        sheets.append((np.flatnonzero(is_conductor)[0], is_conductor))

    n_cells = (grid.Nx - 1, grid.Ny - 1, grid.Nz - 1)
    filled = np.full(n_cells, -1, dtype=np.int64)
    for region, in_sheet in sheets:
        inside = in_sheet[grid.conformal.region_ids["primal"]]
        cells = np.zeros(n_cells, dtype=bool)
        for direction in "xyz":
            parts = grid.conformal.edge_fractions["primal"][direction]
            start, end = edge_region_ids(grid, "primal", direction)
            pierced = np.zeros(start.shape, dtype=bool)
            has_part = in_sheet[parts.region] & (parts.fraction > 0.0)
            pierced[tuple(parts.index[has_part].T)] = True
            pierced &= ~in_sheet[start] & ~in_sheet[end]
            cells |= _touching_cells(pierced, n_cells)

        # Outside the domain counts as sheet: no outside neighbours there.
        padded = np.pad(inside, 1, constant_values=True)
        outside = [
            [~np.roll(padded, s, a)[1:-1, 1:-1, 1:-1] for s in (1, -1)]
            for a in range(3)
        ]
        sheet_node = inside & np.any(
            [
                outside[a][0]
                & outside[a][1]
                & np.any([outside[b] for b in range(3) if b != a], axis=(0, 1))
                for a in range(3)
            ],
            axis=0,
        )
        cells |= _touching_cells(sheet_node, n_cells)
        filled[cells] = region

    cells = np.argwhere(filled >= 0)
    cell_region = filled[tuple(cells.T)]
    edges, regions, faces = [], [], []
    pec_cells = cells[is_conductor[cell_region]]
    for axis, direction in enumerate("xyz"):
        across = [b for b in range(3) if b != axis]
        for shift in itertools.product((0, 1), repeat=2):
            offset = np.zeros(3, dtype=np.int64)
            offset[across] = shift
            edges.append(
                flat_field_index(grid, "primal", "edge", direction, cells + offset)
            )
            regions.append(cell_region)
        for shift in (0, 1):
            offset = np.zeros(3, dtype=np.int64)
            offset[axis] = shift
            faces.append(
                flat_field_index(grid, "primal", "face", direction, pec_cells + offset)
            )
    edge, region = np.concatenate(edges), np.concatenate(regions)
    # Per edge the last row after sorting by edge and PEC flag: PEC wins.
    order = np.lexsort((is_conductor[region], edge))
    edge, region = edge[order], region[order]
    last = np.ones(len(edge), dtype=bool)
    last[:-1] = edge[1:] != edge[:-1]
    return edge[last], region[last], np.unique(np.concatenate(faces))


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
