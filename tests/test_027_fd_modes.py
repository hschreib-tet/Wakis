"""
Waveguide modes of the frequency-domain solver on a port plane
(``SolverFIT3D_FD.solve_modes``).
"""

import numpy as np
import pytest
import pyvista as pv
from scipy.constants import c, mu_0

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


@pytest.mark.parametrize("direction", ["+", "-"])
def test_excite_mode_unidirectional(direction):
    """
    TE10 injected through a TF/SF port plane into a 2 x 1 cm PEC guide with
    CPML ends (10 GHz). On the side it travels into, the field is exactly the
    forward TE10 with amplitude 1 plus the small backward wave reflected by
    the far CPML (2e-5); on the other side only that reflection passes, so
    the port itself sends nothing backwards.
    """
    a, b, length, frequency = 0.02, 0.01, 0.3, 10e9
    grid = GridFIT3D(0, a, 0, b, -length / 2, length / 2, 11, 6, 81, verbose=0)
    solver = SolverFIT3D_FD(
        grid,
        bc_low=["pec", "pec", "cpml"],
        bc_high=["pec", "pec", "cpml"],
        n_pml=10,
        verbose=0,
    )
    sign = 1 if direction == "+" else -1
    z_port = -sign * 0.05
    other = "-" if direction == "+" else "+"
    forward = solver.solve_modes(frequency, z_port, n_modes=1, direction=direction)[0]
    backward = solver.solve_modes(frequency, z_port, n_modes=1, direction=other)[0]
    e = solver.excite_mode(forward)

    port = forward["layer"]

    def layer(vector, k):
        return vector[solver._layer_dofs(k)]

    # Forward and backward TE10 on two layers 10 cells into the guide.
    rows = [port + sign * 10, port + sign * 11]
    field = np.concatenate([layer(e, k) for k in rows])
    basis = np.column_stack(
        [
            np.concatenate(
                [mode["phi"] ** (k - port) * layer(mode["e"], port) for k in rows]
            )
            for mode in (forward, backward)
        ]
    )
    (a_forward, a_backward), *_ = np.linalg.lstsq(basis, field, rcond=None)
    scattered_side = [k for k in range(12, solver.Nz - 12) if sign * (k - port) < -1]
    leak = max(np.abs(layer(e, k)).max() for k in scattered_side)

    np.testing.assert_allclose(
        basis @ [a_forward, a_backward], field, rtol=0, atol=1e-10 * abs(field).max()
    )
    assert abs(a_forward - 1) < 1e-6
    assert abs(a_backward) < 1e-3
    assert leak < 1e-3 * np.abs(layer(forward["e"], port)).max()


@pytest.mark.parametrize("end", ["cpml", "pec"])
def test_mode_s_parameters(end):
    """
    S-parameters of TE10 in a straight 2 x 1 cm PEC guide at 9 GHz, with
    the reference planes at the ports. Matched (CPML end): S11 is the CPML
    reflection and S21 = exp(-j beta (z2 - z1)) with the discrete beta.
    Shorted (PEC end, tangential E = 0 on the last node): |S11| = 1 and
    S11 = -exp(-2 j beta (z_wall - z1)), both to rounding.
    """
    a, b, length, frequency = 0.02, 0.01, 0.3, 9e9
    grid = GridFIT3D(0, a, 0, b, -length / 2, length / 2, 11, 6, 81, verbose=0)
    solver = SolverFIT3D_FD(
        grid,
        bc_low=["pec", "pec", "cpml"],
        bc_high=["pec", "pec", end],
        n_pml=10,
        verbose=0,
    )
    incident = solver.solve_modes(frequency, -0.06, n_modes=1, direction="+")[0]
    reflected = solver.solve_modes(frequency, -0.06, n_modes=1, direction="-")[0]
    port = incident["layer"]
    e = solver.excite_mode(incident)
    a_in, a_back = solver.mode_amplitudes(e, [incident, reflected], port)

    # With a short, the reflected wave returns from the low CPML (~2e-5).
    assert abs(a_in - 1) < 1e-3
    if end == "cpml":
        a_out = solver.mode_amplitudes(e, [incident, reflected], port + 30)[0]
        assert abs(a_back) < 1e-3
        np.testing.assert_allclose(a_out / a_in, incident["phi"] ** 30, atol=1e-10)
    else:
        wall = solver.Nz - 1
        expected = -(incident["phi"] ** (2 * (wall - port)))
        np.testing.assert_allclose(a_back / a_in, expected, atol=1e-10)


@pytest.mark.parametrize("direction", ["+", "-"])
def test_mode_power(direction):
    """
    Propagating modes are normalized to carry 1 W (sign = direction) with
    the discrete FIT Poynting flux, which is exactly conserved: the injected
    TE10 of a 2 x 1 cm guide carries +-1 W through every half plane. It
    differs from the continuum P = a b |E0|^2 beta / (4 omega mu0) only by the
    z discretization factor sin(beta dz) / (beta dz).
    """
    a, b, length, frequency = 0.02, 0.01, 0.3, 10e9
    grid = GridFIT3D(0, a, 0, b, -length / 2, length / 2, 11, 6, 81, verbose=0)
    solver = SolverFIT3D_FD(
        grid,
        bc_low=["pec", "pec", "cpml"],
        bc_high=["pec", "pec", "cpml"],
        n_pml=10,
        verbose=0,
    )
    sign = 1 if direction == "+" else -1
    mode = solver.solve_modes(frequency, -sign * 0.05, n_modes=1, direction=direction)[
        0
    ]
    port = mode["layer"]
    e = solver.excite_mode(mode)
    flux = [solver.power_flux(e, frequency, port + sign * j) for j in (5, 15, 25)]

    dz = length / 80
    beta = abs(mode["beta"].real)
    ey = mode["e"][solver.N : 2 * solver.N].reshape(
        (solver.Nx, solver.Ny, solver.Nz), order="F"
    )[:, 0, port]
    e0 = np.abs(ey).max() / (b / 5)
    continuum = a * b * e0**2 * beta / (4 * 2 * np.pi * frequency * mu_0)

    np.testing.assert_allclose(flux, sign, atol=1e-3)  # CPML reflection ~2e-5
    np.testing.assert_allclose(
        continuum * np.sin(beta * dz) / (beta * dz), 1.0, rtol=2e-3
    )


def test_excite_mode_with_ez(tmp_path):
    """
    TM01 (with Ez) of a conformal round PEC pipe (r = 11 mm, h = 2 mm),
    injected along -z at 12 GHz: the total-field region is the whole z layers
    up to the port, matching the layers used by mode_amplitudes, so the
    injected amplitude is 1. Forward and backward TM01 share their
    transverse E (phase convention); their Ez are opposite at the same
    position, i.e. on the edge half a cell above the plane
    Ez_b = -Ez_f (phi_b / phi_f)^(1/2) = -Ez_f / phi_f.
    """
    radius, length, frequency = 0.011, 0.2, 12e9
    stl = tmp_path / "pipe.stl"
    pv.Cylinder(
        radius=radius, height=length + 0.02, direction=(0, 0, 1), resolution=180
    ).triangulate().save(stl)
    grid = GridFIT3D(
        -0.013,
        0.013,
        -0.013,
        0.013,
        -length / 2,
        length / 2,
        14,
        14,
        81,
        stl_solids={"pipe": str(stl)},
        stl_materials={"pipe": "vacuum"},
        stl_material_types={"pipe": "normal"},
        bg_material_type="pec",
        geometry_mode="conformal",
        verbose=0,
    )
    solver = SolverFIT3D_FD(
        grid,
        bg="pec",
        use_stl=True,
        bc_low=["pec", "pec", "cpml"],
        bc_high=["pec", "pec", "cpml"],
        n_pml=10,
        verbose=0,
    )
    N = solver.N

    def tm01(direction):
        modes = solver.solve_modes(frequency, 0.04, n_modes=3, direction=direction)
        return max(modes, key=lambda mode: np.abs(mode["e"][2 * N :]).max())

    backward, forward = tm01("-"), tm01("+")
    port = backward["layer"]
    e = solver.excite_mode(backward)
    a_forward, a_backward = solver.mode_amplitudes(e, [forward, backward], port)

    scale = np.abs(forward["e"]).max()
    np.testing.assert_allclose(
        backward["e"][: 2 * N], forward["e"][: 2 * N], atol=1e-8 * scale
    )
    np.testing.assert_allclose(
        backward["e"][2 * N :],
        -forward["e"][2 * N :] / forward["phi"],
        atol=1e-8 * scale,
    )
    assert abs(a_backward - 1) < 1e-3
    assert abs(a_forward) < 1e-3


def test_mode_amplitudes_neighbour():
    """
    A -z mode injected at a port below the domain centre: its total-field
    region is the layers up to the port, so the decomposition must use the
    neighbour below (neighbour=-1, towards the structure). The default
    neighbour (towards the domain centre) would lie on the scattered side.
    """
    a, b, length, frequency = 0.02, 0.01, 0.3, 10e9
    grid = GridFIT3D(0, a, 0, b, -length / 2, length / 2, 11, 6, 81, verbose=0)
    solver = SolverFIT3D_FD(
        grid,
        bc_low=["pec", "pec", "cpml"],
        bc_high=["pec", "pec", "cpml"],
        n_pml=10,
        verbose=0,
    )
    incident = solver.solve_modes(frequency, -0.05, n_modes=1, direction="-")[0]
    reflected = solver.solve_modes(frequency, -0.05, n_modes=1, direction="+")[0]
    e = solver.excite_mode(incident)
    port = incident["layer"]
    a_reflected, a_incident = solver.mode_amplitudes(
        e, [reflected, incident], port, neighbour=-1
    )
    assert abs(a_incident - 1) < 1e-3
    assert abs(a_reflected) < 1e-3
