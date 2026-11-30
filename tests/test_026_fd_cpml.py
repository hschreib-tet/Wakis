"""
CPML boundaries of the frequency-domain solver: TE10 wave in a rectangular
PEC guide terminated by CPML layers at both z ends.
"""

import numpy as np
import pytest
from scipy.constants import c
from scipy.constants import epsilon_0 as eps_0
from scipy.sparse import csr_matrix, diags, hstack, vstack
from scipy.sparse.linalg import spsolve

from wakis import GridFIT3D, WakeSolver
from wakis.solverFIT3D_FD import SolverFIT3D_FD

A_GUIDE, B_GUIDE, LENGTH = 0.02, 0.01, 0.30
FREQUENCY = 10e9  # 1.33 times the TE10 cutoff c / (2 a)


def _guide(n_pml):
    # 10 x 2 x 80 cells; TE10 does not vary along y.
    grid = GridFIT3D(
        0.0, A_GUIDE, 0.0, B_GUIDE, -LENGTH / 2, LENGTH / 2, 11, 3, 81, verbose=0
    )
    return SolverFIT3D_FD(
        grid,
        bc_low=["pec", "pec", "cpml"],
        bc_high=["pec", "pec", "cpml"],
        n_pml=n_pml,
        verbose=0,
    )


def _te10_source(solver, k):
    """Jy sheet with the TE10 profile sin(pi x / a) on the z plane k."""
    jy = np.zeros((solver.Nx, solver.Ny, solver.Nz))
    jy[:, :-1, k] = np.sin(np.pi * solver.grid.x / A_GUIDE)[:, None]
    source = np.zeros(3 * solver.N, dtype=np.complex128)
    source[solver.N : 2 * solver.N] = jy.ravel(order="F")
    return source


@pytest.mark.parametrize("n_pml, max_reflection", [(6, 1e-2), (10, 1e-3)])
def test_cpml_absorbs_te10(n_pml, max_reflection):
    """
    A TE10 sheet source radiates towards both CPML ends. Between the source
    and the high-side layer, Ey on the guide axis must be a single forward
    wave with the discrete FIT propagation constant
    (2/dz) sin(beta dz/2) = sqrt(k0^2 - kc^2), kc = (2/dx) sin(pi dx/(2a)),
    and the backward wave reflected by the layer must be small. The
    reflection decreases with the layer thickness.
    """
    solver = _guide(n_pml)
    k_source = n_pml + 5
    omega = 2 * np.pi * FREQUENCY
    e = solver.solve(omega, _te10_source(solver, k_source))

    dx = A_GUIDE / (solver.Nx - 1)
    dz = LENGTH / (solver.Nz - 1)
    kc = 2 / dx * np.sin(np.pi * dx / (2 * A_GUIDE))
    beta = 2 / dz * np.arcsin(dz / 2 * np.sqrt((omega / c) ** 2 - kc**2))

    ey = e[solver.N : 2 * solver.N].reshape(
        (solver.Nx, solver.Ny, solver.Nz), order="F"
    )[solver.Nx // 2, 0, :]
    sel = np.arange(k_source + 4, solver.Nz - n_pml - 2)
    z = solver.grid.z[sel]
    waves = np.column_stack([np.exp(-1j * beta * z), np.exp(1j * beta * z)])
    (forward, backward), *_ = np.linalg.lstsq(waves, ey[sel], rcond=None)

    residual = np.linalg.norm(waves @ [forward, backward] - ey[sel])
    assert residual < 1e-8 * np.linalg.norm(ey[sel])
    assert abs(backward / forward) < max_reflection


def test_cpml_matches_stretched_coordinates():
    """
    The CPML enters the system as diagonal material scalings
    (``_pml_scaling``). This must equal the stretched-coordinate form, in
    which every difference along w is divided by s_w at the position of its
    result (half points for the primal curl, nodes for the dual curl):
    identical fields outside the layers, and inside e = s_u e_stretched.
    """
    solver = _guide(6)
    omega = 2 * np.pi * FREQUENCY
    source = _te10_source(solver, 11)
    e = solver.solve(omega, source)

    N = solver.N
    s_node = solver.kappa.toarray() + solver.sigmaPml.toarray() / (
        solver.alpha.toarray() + 1j * omega * eps_0
    )
    s_half = solver.tkappa.toarray() + solver.tsigmaPml.toarray() / (
        solver.talpha.toarray() + 1j * omega * eps_0
    )
    zero = csr_matrix((N, N))

    def curl_along(axis):
        """Part of the masked curl C that differentiates along ``axis``."""
        P = [zero, zero, zero]
        P[axis] = (solver.Px, solver.Py, solver.Pz)[axis]
        Px, Py, Pz = P
        C = vstack(
            [
                hstack([zero, -Pz, Py]),
                hstack([Pz, zero, -Px]),
                hstack([-Py, Px, zero]),
            ]
        )
        return C.tocsr() @ solver.Dbc

    stretch_node = s_node.reshape(3, N)
    stretch_half = s_half.reshape(3, N)
    C = sum(diags(np.tile(1 / stretch_half[a], 3)) @ curl_along(a) for a in range(3))
    C_dual = sum(
        diags(np.tile(1 / stretch_node[a], 3)) @ curl_along(a).T for a in range(3)
    )
    free = solver.free_E_idx
    A = (
        solver.Msigma
        + 1j * omega * solver.Meps
        + 1 / (1j * omega) * (C_dual[free] @ solver.Mnu @ C[:, free])
    )
    e_stretched = np.zeros(3 * N, dtype=np.complex128)
    e_stretched[free] = spsolve(A.tocsc(), -source[free])

    # E_u lies at the midpoint of a primal edge along u: s_u at half points.
    np.testing.assert_allclose(
        e, s_half * e_stretched, rtol=0, atol=1e-10 * abs(e).max()
    )


def _empty_pipe_impedance(length, n_z, bc):
    """Impedance of a 2 x 2 cm PEC pipe for an on-axis beta = 1 beam."""
    half = 0.01
    grid = GridFIT3D(
        -half, half, -half, half, -length / 2, length / 2, 7, 7, n_z, verbose=0
    )
    solver = SolverFIT3D_FD(
        grid,
        bc_low=["pec", "pec", bc],
        bc_high=["pec", "pec", bc],
        n_pml=8,
        verbose=0,
    )
    # k * 0.3 m = 6 pi: consistent with z periodicity for both lengths.
    wake = WakeSolver(beta=1.0, xsource=0.0, ysource=0.0, xtest=0.0, ytest=0.0)
    return solver.impedance_sweep(np.array([3 * c / 0.3]), wake=wake)[1][0]


def test_cpml_beam_empty_pipe():
    """
    An ultrarelativistic beam in an empty PEC pipe has no impedance in the
    continuum. With CPML ends the beam runs between TF/SF planes. Below the
    pipe cutoff no power may leak (real part ~ 0). The imaginary part is the
    numerical longitudinal space-charge impedance of the FIT z dispersion,
    proportional to the total-field length, plus a length-independent plane
    term: its slope over the pipe length must equal Z/L of the same pipe
    with periodic z (beam everywhere, no planes).
    """
    dz = 0.3 / 60
    per_length = _empty_pipe_impedance(0.3, 61, "periodic") / 0.3
    short = _empty_pipe_impedance(0.3, 61, "cpml")
    long = _empty_pipe_impedance(0.6, 121, "cpml")

    assert abs(short.real) < 1e-4 and abs(long.real) < 1e-4
    np.testing.assert_allclose((long - short) / (60 * dz), per_length, rtol=1e-8)


def test_cpml_unsupported_solves():
    """With CPML the lossless eigensolver must raise, and the beam sweep for
    beta < 1, which the TF/SF templates do not cover."""
    solver = _guide(6)
    with pytest.raises(NotImplementedError, match="CPML"):
        solver.solve_eigenmodes(n_modes=2, target_frequency=FREQUENCY)
    with pytest.raises(NotImplementedError, match="beta=1"):
        solver.impedance_sweep(
            np.array([FREQUENCY]),
            wake=WakeSolver(beta=0.9, xsource=0.01, ysource=0.0),
        )
