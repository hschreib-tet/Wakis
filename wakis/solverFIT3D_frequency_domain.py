# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

import os
import warnings

import numpy as np
from scipy.sparse import bmat, diags
from scipy.sparse.linalg import eigsh, spsolve

from .routines_frequency_domain import RoutinesFrequencyDomainMixin
from .solverFIT3D import SolverFIT3D

try:
    # Optional: Intel MKL PARDISO, a multithreaded sparse direct solver with
    # nested-dissection ordering, much faster than SciPy's SuperLU for 3D FIT.
    from pypardiso import PyPardisoSolver
except ImportError:
    PyPardisoSolver = None

# Memory of a sparse direct factorization of a 3D FIT system with N unknowns,
# alpha * N^(4/3) bytes (nested-dissection scaling). Calibrated on boxes and
# cavities up to 7e4 unknowns: PARDISO 0.6-0.7 kB, SciPy's SuperLU 0.5-1.1 kB
# (growing with N). A rough estimate for both.
MEMORY_PER_UNKNOWN_4_3 = 1e3


def _physical_memory():
    """Total physical memory [bytes], or None where it cannot be read."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return None


class SolverFIT3DFrequencyDomain(
    RoutinesFrequencyDomainMixin,
    SolverFIT3D,
):
    def __init__(self, *args, use_pardiso=None, **kwargs):
        """
        Frequency-domain FIT solver on the system matrices of SolverFIT3D.

        Takes the arguments of SolverFIT3D, plus:

        Parameters
        ----------
        use_pardiso : bool or None, optional
            Linear solver for ``solve``: True uses Intel MKL PARDISO
            (package ``pypardiso``), False SciPy's SuperLU. None (default)
            uses PARDISO if ``pypardiso`` is installed.
        """
        if use_pardiso and PyPardisoSolver is None:
            raise ImportError("use_pardiso=True needs the package 'pypardiso'.")
        self.use_pardiso = (
            PyPardisoSolver is not None if use_pardiso is None else use_pardiso
        )

        bc_low = kwargs.get(
            "bc_low",
            ["Periodic", "Periodic", "Periodic"],
        )

        bc_high = kwargs.get(
            "bc_high",
            ["Periodic", "Periodic", "Periodic"],
        )

        supported_bcs = {
            "periodic",
            "pec",
            "electric",
            "pmc",
            "magnetic",
        }

        requested_bcs = {bc.lower() for bc in (*bc_low, *bc_high)}

        unsupported_bcs = requested_bcs - supported_bcs

        if unsupported_bcs:
            raise NotImplementedError(
                "SolverFIT3DFrequencyDomain currently supports only "
                "Periodic, PEC/Electric and PMC/Magnetic "
                f"boundary conditions. Unsupported: "
                f"{sorted(unsupported_bcs)}"
            )

        super().__init__(*args, **kwargs)

        self._build_active_e_dofs()
        self._assemble_operators()
        self._check_memory()

    def _check_memory(self):
        """
        Estimate the memory of one factorization of the system matrix.

        Unlike time stepping, whose memory grows linearly with the number of
        cells, a direct solve needs about 1 kB * N^(4/3) for N unknowns
        (``memory_estimate`` [bytes]); e.g. 4.6 GB for 1e5 and 100 GB for 1e6
        unknowns. Warns if this exceeds half of the physical memory.
        """
        n_unknowns = len(self.free_E_idx)
        self.memory_estimate = MEMORY_PER_UNKNOWN_4_3 * n_unknowns ** (4 / 3)
        if self.verbose:
            print(
                f"Frequency-domain system: {n_unknowns} unknowns, about "
                f"{self.memory_estimate / 1e9:.2g} GB per factorization."
            )
        memory = _physical_memory()
        if memory is not None and self.memory_estimate > 0.5 * memory:
            warnings.warn(
                f"The factorization of the {n_unknowns} unknowns needs about "
                f"{self.memory_estimate / 1e9:.2g} GB, more than half of the "
                f"{memory / 1e9:.2g} GB of physical memory. Coarsen the mesh or "
                "use a machine with more memory.",
                stacklevel=2,
            )

    def _build_active_e_dofs(self):
        """
        Build the active electric degree-of-freedom set.

        Electric DOFs are inactive if they belong to a PEC material, to an
        electric Dirichlet boundary (PEC wall or periodic high-side copy),
        or to a zero-length ghost edge of the symmetric FIT stencil.
        """

        active_material = self.iDeps.diagonal() != 0.0

        # PEC walls and periodic high-side copies are imposed on the curl:
        # _apply_bc_to_C multiplies C by the electric boundary mask, which
        # zeros their columns. A zero column therefore marks a boundary DOF,
        # except in 1D setups, where Ez has no curl coupling at all.
        if sum(P.nnz == 0 for P in (self.Px, self.Py, self.Pz)) >= 2:
            raise NotImplementedError(
                "SolverFIT3DFrequencyDomain needs at least two axes with more than one cell."
            )
        active_boundary = np.asarray(abs(self.C).sum(axis=0)).ravel() != 0

        # The last primal edge along each axis has zero length (L = 0).
        active_edge = self.Ds.diagonal() != 0.0

        self.active_E = active_material & active_boundary & active_edge

        self.free_E_idx = np.flatnonzero(self.active_E)

    def _assemble_operators(self):
        """
        Assemble the frequency-independent FIT operators.

        Only the electric unknown space is reduced. Magnetic DOFs remain
        in the full space because magnetic/PMC boundary conditions are
        already incorporated as zero rows in the curl matrix C.

        Builds

            Mnu
            Meps
            Msigma
            SL = C_red.T @ Mnu @ C_red

        with

            C_red = C[:, free_E_idx].
        """

        # ----------------------------------------------------------
        # Reduced curl matrix
        #
        # Only electric DOFs are eliminated. The rows of C remain in
        # the full magnetic space.
        # ----------------------------------------------------------

        C = self.C.tocsr()

        self.C_red = C[
            :,
            self.free_E_idx,
        ].tocsr()

        # ----------------------------------------------------------
        # Magnetic reluctance matrix
        #
        # Mnu = tDs * iDmu * iDa
        #
        # Mnu remains in the full magnetic space.
        # ----------------------------------------------------------

        Mnu_diag = self.tDs.diagonal() * self.iDmu.diagonal() * self.iDa.diagonal()

        if np.any(~np.isfinite(Mnu_diag)):
            raise RuntimeError("Non-finite entries found in magnetic material matrix.")

        self.Mnu = diags(Mnu_diag).tocsr()

        # ----------------------------------------------------------
        # Electric permittivity matrix
        #
        # Meps = inv(Ds * iDeps * itDa)
        #
        # Only active electric DOFs are retained.
        # ----------------------------------------------------------

        inverse_Meps_diag = (
            self.Ds.diagonal() * self.iDeps.diagonal() * self.itDa.diagonal()
        )

        inverse_Meps_red = inverse_Meps_diag[self.free_E_idx]

        if np.any(~np.isfinite(inverse_Meps_red)):
            raise RuntimeError("Non-finite entries found in electric material matrix.")

        if np.any(inverse_Meps_red <= 0.0):
            raise RuntimeError(
                "Non-positive electric material/geometry "
                "entry found on an active electric DOF."
            )

        self.Meps = diags(1.0 / inverse_Meps_red).tocsr()

        # ----------------------------------------------------------
        # Electric conductivity matrix
        #
        # Msigma = tDa * Dsigma * inv(Ds)
        #
        # Since itDa = inv(tDa):
        #
        # Msigma_diag = sigma / (Ds * itDa)
        # ----------------------------------------------------------

        conductivity_geometry = self.Ds.diagonal() * self.itDa.diagonal()

        conductivity_geometry_red = conductivity_geometry[self.free_E_idx]

        if np.any(~np.isfinite(conductivity_geometry_red)):
            raise RuntimeError("Non-finite conductivity geometry factor.")

        if np.any(conductivity_geometry_red <= 0.0):
            raise RuntimeError(
                "Non-positive conductivity geometry factor on an active electric DOF."
            )

        Msigma_diag = (
            self.Dsigma.diagonal()[self.free_E_idx] / conductivity_geometry_red
        )

        self.Msigma = diags(Msigma_diag).tocsr()

        # ----------------------------------------------------------
        # Curl-curl / stiffness matrix
        #
        # C_red : (3N) x NE
        # Mnu   : (3N) x (3N)
        # SL    : NE x NE
        # ----------------------------------------------------------

        self.SL = (self.C_red.transpose() @ self.Mnu @ self.C_red).tocsr()

    def build_system_matrix(
        self,
        omega,
    ):
        """
        Build the reduced frequency-domain FIT system matrix.

        The phasor convention is exp(+j*omega*t):

            A(omega)
                = Msigma
                + j*omega*Meps
                + 1/(j*omega) * SL
        """

        omega = float(omega)

        if not np.isfinite(omega):
            raise ValueError("omega must be finite.")

        if omega <= 0.0:
            raise ValueError("omega must be greater than zero.")

        return (
            self.Msigma + 1j * omega * self.Meps + 1.0 / (1j * omega) * self.SL
        ).tocsr()

    def solve(self, omega, source):
        """
        Solve the frequency-domain FIT system

            A(omega) e = -j

        where e contains electric grid voltages and j is the
        integrated electric current source on the dual faces.

        Parameters
        ----------
        omega : float
            Angular frequency [rad/s].

        source : array_like
            Full electric source vector with shape (3*N,).
            Entries have units of ampere.

        Returns
        -------
        e : ndarray
            Full electric grid-voltage vector with shape (3*N,).
            Inactive PEC DOFs are zero.
        """

        source = np.asarray(source)

        if source.shape != (3 * self.N,):
            raise ValueError(
                f"source must have shape {(3 * self.N,)}, got {source.shape}."
            )

        A = self.build_system_matrix(omega)

        source_red = source[self.free_E_idx]

        e_red = self._solve_reduced(A, -source_red)

        e = np.zeros(
            3 * self.N,
            dtype=np.complex128,
        )

        e[self.free_E_idx] = e_red

        return e

    def _solve_reduced(self, A, b):
        """
        Solve the reduced complex system A x = b.

        PARDISO (``pypardiso``) takes real matrices only, so the complex
        system is solved in its real form
        [[Re A, -Im A], [Im A, Re A]] [Re x; Im x] = [Re b; Im b].
        MKL's memory is released after the solve.
        """
        if not self.use_pardiso:
            return spsolve(A, b)

        n = A.shape[0]
        A = A.tocsr()
        real_form = bmat([[A.real, -A.imag], [A.imag, A.real]], format="csr")
        pardiso = PyPardisoSolver()
        try:
            x = pardiso.solve(real_form, np.concatenate([b.real, b.imag]))
        finally:
            pardiso.free_memory(everything=True)
        return x[:n] + 1j * x[n:]

    def solve_eigenmodes(
        self,
        n_modes=6,
        target_frequency=None,
    ):
        """
        Solve the lossless generalized electric-field eigenvalue problem.

        The source-free frequency-domain FIT system is

            SL @ e = omega**2 * Meps @ e,

        where ``e`` is the reduced electric grid-voltage vector.

        Parameters
        ----------
        n_modes : int, optional
            Number of eigenmodes to compute.

        target_frequency : float, optional
            Target frequency in Hz. If provided, shift-invert is used to
            find the eigenmodes closest to this frequency.

            If omitted, the smallest-magnitude eigenvalues are requested.
            This may return curl-curl nullspace modes unless the nullspace
            has been removed separately.

        Returns
        -------
        frequencies : ndarray
            Eigenfrequencies in Hz, sorted in ascending order.

        modes : ndarray
            Reduced electric grid-voltage eigenvectors. Shape is
            ``(n_active_E_dofs, n_modes)``.

        eigenvalues : ndarray
            Eigenvalues ``omega**2``.
        """

        # ----------------------------------------------------------
        # Lossless formulation only
        # ----------------------------------------------------------

        if self.Msigma.nnz != 0:
            if np.any(np.abs(self.Msigma.diagonal()) > 0.0):
                raise NotImplementedError(
                    "The current eigenmode solver supports only "
                    "lossless systems with Msigma = 0."
                )

        # ----------------------------------------------------------
        # Generalized eigenvalue problem
        #
        #     SL e = lambda Meps e
        #
        # with
        #
        #     lambda = omega^2
        # ----------------------------------------------------------

        if target_frequency is not None:
            target_frequency = float(target_frequency)

            if not np.isfinite(target_frequency) or target_frequency <= 0.0:
                raise ValueError(
                    "target_frequency must be finite and greater than zero."
                )

            omega_target = 2.0 * np.pi * target_frequency

            sigma = omega_target**2

            eigenvalues, modes = eigsh(
                self.SL,
                k=n_modes,
                M=self.Meps,
                sigma=sigma,
                which="LM",
            )

        else:
            eigenvalues, modes = eigsh(
                self.SL,
                k=n_modes,
                M=self.Meps,
                which="SM",
            )

        # ----------------------------------------------------------
        # Sort
        # ----------------------------------------------------------

        order = np.argsort(eigenvalues)

        eigenvalues = eigenvalues[order]
        modes = modes[:, order]

        # ----------------------------------------------------------
        # Convert omega^2 -> frequency
        # ----------------------------------------------------------

        positive = eigenvalues > 0.0

        frequencies = np.full(
            eigenvalues.shape,
            np.nan,
            dtype=float,
        )

        frequencies[positive] = np.sqrt(eigenvalues[positive]) / (2.0 * np.pi)

        return (
            frequencies,
            modes,
            eigenvalues,
        )
