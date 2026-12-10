# 📐 Conformal geometry: user's guide

This page extends the [User's guide](usersguide.md) with the conformal
(cut-cell) geometry. The physics behind it is described in the
[conformal physics guide](physicsguide_conformal.md).

## Setting up a conformal grid

By default, every cell is assigned to one material (`geometry_mode="staircase"`), so curved and slanted walls become steps. With `geometry_mode="conformal"`, the STL surfaces are intersected exactly with the grid, and the solver uses the cut edge lengths, face areas and effective materials (see the [conformal physics guide](physicsguide_conformal.md) for the method):

```python
grid = GridFIT3D(xmin, xmax, ymin, ymax, zmin, zmax,
                Nx, Ny, Nz,
                stl_solids=stl_solids,
                stl_materials=stl_materials,
                geometry_mode='conformal',
                bg_material='pec',  # background; the solver takes it from the grid
                )
```

- Solids and background with a PEC material (`'pec'`, i.e. `eps_r = inf`) are PEC walls that cut the mesh; all other materials are normal materials with effective values at their interfaces. `bg_material` sets the background material on the grid (a material key or `[eps_r, mu_r, sigma]`, default vacuum); `SolverFIT3D` takes it from there and needs no `bg`. A different `bg` given to the solver raises an error, since the cuts depend on the background.
- Very small cut cells at PEC walls lower the stable timestep. The default stabilization, `conformal_options={'stabilization': 'area_floor'}`, limits this (see *Simulation timestep*); `{'stabilization': None}` keeps the exact cut areas. `'area_floor'` (default 0.1) and `'min_edge_fraction'` (default: the floor) tune it.
- Layers thinner than a cell enter the cut edge lengths and the averaged materials along the edges, but the face areas use at most one interface per edge. Such structures and inconsistent STL crossings (e.g. open surfaces) are reported when the grid is built (with `verbose`, the default); `solver.plot_mesh_materials()` shows where they are.
- Conducting sheets thinner than a cell (e.g. bellows convolutions or RF fingers, as PEC or as a normal material with `sigma > 0`) are closed by filling the cells around them with their material, like a staircase wall one cell thick. Thin dielectric sheets (`sigma = 0`) are not filled; only their component normal to the sheet is averaged. Slots narrower than a cell (e.g. between RF fingers) are not resolved: depending on the grid they stay open as a cell-sized hole or are closed; refine the mesh if their coupling matters. The solver reports the number of filled edges with `verbose`. A thin wall of the background between two parts of one solid (e.g. a PEC background between the folds of a vacuum bellows) is filled the same way; a gap of background material thinner than a cell between two *different* solids, e.g. a wall shared by two separately exported STL solids, is closed and reported. Define a thin gap or conductor that matters as an STL solid of its own. Objects thinner than a cell in at least two directions that lie between the grid lines (thin wires, small particles) are not detected: refine the mesh around them, e.g. with `use_mesh_refinement=True` or `snap_points`.
- `conformal_options={'method': ...}` selects how the intersections are computed; the default `'raytracing'` intersects the grid lines exactly with the STL triangles. `'tol'` (default `1e-3`, a fraction of an edge) merges crossings closer than it, e.g. on shared triangle edges.
- The validated options and the cut data are kept in `grid.conformal` (`None` for staircase grids) and are saved and loaded with the grid (`save_to_h5`, `load_from_h5`).
- Surface impedance walls (SIBC) are not supported yet: lossy metals are normal materials.

The notebook `004_Conformal-geometry.ipynb` walks through a complete example and compares it with the staircase geometry.

## Simulation timestep

The solver estimates `solver.dt` from the smallest cell width and the CFL number (see the [User's guide](usersguide.md)). With PEC cut cells it multiplies this estimate by `solver.dt_factor` $=\sqrt{a_\text{min}}$, with $a_\text{min}$ the smallest area fraction of the cut faces, which keeps it stable (see the [Physics guide](physicsguide_conformal.md)). With the default area floor, $a_\text{min}$ is at least the floor (default 0.1, so `dt_factor` $\ge 0.32$); with `conformal_options={'stabilization': None}`, tiny cut faces can make the time step very small. The factor is conservative: `stable_timestep(solver)` from `wakis.conformal.stabilization` computes the exact limit, and a larger stable time step can be passed with `SolverFIT3D(dt=...)`.

## Checking the geometry on the mesh

`solver.plot_mesh_materials()` shows one grid plane with the mesh, the effective material of every face and the exact STL cross-section (black lines), so you can check how the mesh represents the geometry. It works for `geometry_mode="staircase"` and `"conformal"` grids.

The material of a FIT DOF belongs to the face its edge pierces, so the view depends on the grid:

- `grid_type="primal"`: primal faces coloured by $\mu_r$. In conformal mode, faces cut by a PEC wall are coloured only in their part inside the normal material (the PEC part is grey), and cut edges are drawn only up to the wall.
- `grid_type="dual"`: dual faces coloured by $\varepsilon_r$ or $\sigma$ (`quantity="eps"` or `"sigma"`). Faces whose electric edge lies in PEC are grey.

The plane normal selects the tensor component (an $x$-normal plane shows the $x$-components). Red marks show the conformal stabilization: faces raised by the area floor and eliminated edges. In conformal mode, markers locate the edges counted in the geometry diagnostics: orange circles for structure thinner than the mesh (`thin feature`), magenta crosses where the STL crossings disagree with the point classification (`inconsistent`, e.g. an open STL surface), blue squares where a background gap between two solids was closed (`closed gap`). The legend gives their number in the plane; `show_diagnostics=False` hides them.

```python
# static view of the dual z-plane with index 10
fig, ax = solver.plot_mesh_materials(grid_type="dual", normal="z", index=10, quantity="eps")

# interactive: buttons for the material (mu: primal grid, eps/sigma: dual
# grid) and the normal, slider for the plane (redraws when released)
# (in Jupyter, enable an interactive backend first: %matplotlib widget)
fig, ax = solver.plot_mesh_materials(grid_type="primal", interactive=True)
```
