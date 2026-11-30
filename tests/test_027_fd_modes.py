"""
Waveguide modes of the frequency-domain solver on a port plane
(``SolverFIT3D_FD.solve_modes``).
"""

import numpy as np
import pytest
import pyvista as pv
from scipy.constants import c

from wakis import GridFIT3D
from wakis.solverFIT3D_FD import SolverFIT3D_FD


def _discrete_te_beta(frequency, m, n, a, b, dx, dy, dz):
    """
    Exact propagation constant of TE_mn in a rectangular PEC guide on the
    FIT grid with walls on the nodes:
    (2/dz sin(beta dz/2))^2 = k0^2 - kx^2 - ky^2, k_d = (2/d) sin(pi d/(2 L)).
    Evanescent modes have beta = -j alpha with sinh instead of sin.
    """
    kx = 2 / dx * np.sin(m * np.pi * dx / (2 * a))
    ky = 2 / dy * np.sin(n * np.pi * dy / (2 * b))
    rhs = (2 * np.pi * frequency / c) ** 2 - kx**2 - ky**2
    if rhs > 0:
        return 2 / dz * np.arcsin(dz / 2 * np.sqrt(rhs))
    return -2j / dz * np.arcsinh(dz / 2 * np.sqrt(-rhs))


@pytest.mark.parametrize(
    "frequency, expected",
    [
        (10e9, [(1, 0), (2, 0), (0, 1), (1, 1)]),  # TE10 only propagates
        (17e9, [(1, 0), (2, 0), (0, 1), (1, 1)]),  # TE10 and TE20 propagate
    ],
)
def test_modes_rectangular_guide(frequency, expected):
    """
    The modes of the port plane are the exact discrete modes of the 3D FIT
    operator: in a 2 x 0.8 cm PEC guide (20 x 8 cells) the propagating and
    evanescent TE_mn match the discrete dispersion relation to rounding.
    """
    a, b, length = 0.02, 0.008, 0.05
    grid = GridFIT3D(0, a, 0, b, 0, length, 21, 9, 11, verbose=0)
    solver = SolverFIT3D_FD(grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, verbose=0)
    modes = solver.solve_modes(frequency, z=length / 2, n_modes=4)

    beta = [
        _discrete_te_beta(frequency, m, n, a, b, a / 20, b / 8, length / 10)
        for m, n in expected
    ]
    np.testing.assert_allclose(
        [mode["beta"] for mode in modes], beta, atol=1e-8 * abs(beta[0])
    )


def test_modes_conformal_round_pipe(tmp_path):
    """
    Conformal round PEC pipe (r = 11 mm, h = 2 mm) at 12 GHz: the degenerate
    TE11 pair is returned twice with the same beta, then TM01. The cutoff
    wavenumbers from the discrete z dispersion, k0^2 - (2/dz sin(beta dz/2))^2,
    agree with 1.8412/r and 2.4048/r within the second-order conformal error
    (4e-4 and 5e-3 on this mesh).
    """
    radius, frequency = 0.011, 12e9
    stl = tmp_path / "pipe.stl"
    pv.Cylinder(
        radius=radius, height=0.1, direction=(0, 0, 1), resolution=180
    ).triangulate().save(stl)
    grid = GridFIT3D(
        -0.013,
        0.013,
        -0.013,
        0.013,
        -0.02,
        0.02,
        14,
        14,
        11,
        stl_solids={"pipe": str(stl)},
        stl_materials={"pipe": "vacuum"},
        stl_material_types={"pipe": "normal"},
        bg_material_type="pec",
        geometry_mode="conformal",
        verbose=0,
    )
    solver = SolverFIT3D_FD(
        grid, bg="pec", use_stl=True, bc_low=["pec"] * 3, bc_high=["pec"] * 3, verbose=0
    )
    modes = solver.solve_modes(frequency, z=0.0, n_modes=3)

    dz = 0.004
    k0 = 2 * np.pi * frequency / c
    beta = np.array([mode["beta"] for mode in modes])
    cutoff = np.sqrt(k0**2 - (2 / dz * np.sin(beta.real * dz / 2)) ** 2)

    np.testing.assert_allclose(beta.imag, 0, atol=1e-8)
    np.testing.assert_allclose(beta[0], beta[1], rtol=1e-8)
    np.testing.assert_allclose(cutoff[0], 1.8412 / radius, rtol=1e-3)
    np.testing.assert_allclose(cutoff[2], 2.4048 / radius, rtol=1e-2)
