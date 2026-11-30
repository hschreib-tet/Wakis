# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

import numpy as np
from scipy.constants import epsilon_0 as eps_0
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh, spsolve

from .conformal.intersections import face_polygons
from .routines_FD import RoutinesFDMixin
from .solverFIT3D import SolverFIT3D


class SolverFIT3D_FD(
    RoutinesFDMixin,
    SolverFIT3D,
):
    # CPML faces become a complex coordinate stretch (_pml_scaling).
    time_domain = False

    def __init__(self, *args, **kwargs):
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
            "cpml",
        }

        requested_bcs = {bc.lower() for bc in (*bc_low, *bc_high)}

        unsupported_bcs = requested_bcs - supported_bcs

        if unsupported_bcs:
            raise NotImplementedError(
                "SolverFIT3D_FD currently supports only "
                "Periodic, PEC/Electric, PMC/Magnetic and CPML "
                f"boundary conditions. Unsupported: "
                f"{sorted(unsupported_bcs)}"
            )

        super().__init__(*args, **kwargs)

        self._build_active_e_dofs()
        self._assemble_fd_operators()
        self._build_sibc_geometry()

        if self.has_sibc and self.activate_cpml:
            # Any omega > 0 marks the same stretched faces.
            _, lam_H = self._pml_scaling(2 * np.pi * self.fmax)
            if np.any(self.sibc_g[lam_H != 1.0] > 0):
                raise NotImplementedError(
                    "SIBC walls inside the CPML layers are not supported; "
                    "end the SIBC geometry before the CPML interface."
                )

    def _build_active_e_dofs(self):
        """Build active electric DOFs from material, boundary and geometry.

        Electric DOFs are inactive if they belong to a PEC or SIBC wall
        (ieps = 0: in conformal mode, edges without a measured part outside
        the conductor and eliminated short cut edges), to an electric
        Dirichlet boundary (PEC wall or periodic high-side copy), or to a
        zero-length ghost edge of the symmetric FIT stencil. PEC and SIBC
        walls are excluded alike; the SIBC impedance enters the operator
        through D_Zs.
        """
        active_material = self.iDeps.diagonal() != 0.0
        active_boundary = self.bc_mask_E.toarray().astype(bool)

        # The last primal edge along each axis has zero length (L = 0).
        active_edge = self.Ds.diagonal() != 0.0

        self.active_E = active_material & active_boundary & active_edge
        self.free_E_idx = np.flatnonzero(self.active_E)

    def _assemble_fd_operators(self):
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

    def _build_sibc_geometry(self):
        """Prepare scalar SIBC coefficients on *primal faces* once.

        Stored magnetic unknown Hx(i,j,k) is the flux through primal face
        (i,j,k), as defined by the curl matrix C. With the symmetric FIT
        stencil every physical primal face, including the domain-boundary
        faces on both sides, has a stored magnetic DOF.

        The SIBC faces are the primal faces whose cut data
        (``grid.face_fractions``) lists an SIBC wall next to one normal
        region. First-order approximation: H is taken tangential to the
        wall, with its face-normal component as the FIT unknown. Geometry
        coefficient g = l / (A sin(theta)), with l the length of the wall
        line in the face, theta the angle between wall and face, and A the
        face area used in Mnu (floored with the area-floor treatment), so
        both terms convert b -> H identically. The normal-region
        permeability used in the conversion b -> H is saved separately; the
        SIBC material permeability belongs in Zs, not here.
        """
        self.sibc_g = np.zeros(3 * self.N, dtype=float)
        self.sibc_sigma = np.zeros(3 * self.N, dtype=float)
        self.sibc_mu_wall = np.zeros(3 * self.N, dtype=float)
        self.sibc_mu_field = np.ones(3 * self.N, dtype=float)
        self.has_sibc = False

        if not self.use_stl or self.grid.geometry_mode != "conformal":
            return
        types = self.region_material_types
        is_sibc = np.array([types[r] == "sibc" for r in range(len(types))])
        is_normal, _ = self.grid._region_type_flags()
        parts = self.grid.face_fractions["primal"]
        wall_faces = np.unique(parts.face[is_sibc[parts.region]])
        if not len(wall_faces):
            return
        if not self.grid.edge_intersections:
            raise ValueError(
                f"SIBC needs the wall length in every cut face, which "
                f"conformal_method={self.grid.conformal_method!r} does not "
                "provide; use conformal_method='raytracing'."
            )

        # The two parts of every SIBC face, sorted by face.
        rows = np.flatnonzero(np.isin(parts.face, wall_faces))
        rows = rows[np.argsort(parts.face[rows], kind="stable")]
        _, n_parts = np.unique(parts.face[rows], return_counts=True)
        if np.any(n_parts != 2):
            raise RuntimeError("Ambiguous SIBC faces: more than two regions.")
        pair = rows.reshape(-1, 2)
        region = parts.region[pair]
        wall_side = np.argmax(is_sibc[region], axis=1)
        wall = region[np.arange(len(pair)), wall_side]
        field = region[np.arange(len(pair)), 1 - wall_side]
        # SIBC next to another conductor has no field side: no SIBC term.
        keep = is_normal[field]
        if np.any(is_sibc[field]):
            raise RuntimeError("Ambiguous SIBC faces: two SIBC regions.")
        face = parts.face[pair[keep, 0]]
        wall, field = wall[keep], field[keep]
        normal = parts.normal[pair[keep, 0]]

        axis = face // self.N
        length = np.zeros(len(face))
        for a, direction in enumerate("xyz"):
            on_axis = axis == a
            length[on_axis] = self._wall_lengths(direction, face[on_axis])
        # Use the same face area as the reluctance matrix Mnu (iDa), i.e.
        # the area that converts b -> H in the regular FIT term. With
        # conformal_stabilization="area_floor" this is the floored area; the
        # SIBC term must use the same H.
        area = 1.0 / self.iA.toarray()[face]
        norm = np.linalg.norm(normal, axis=1)
        if not np.all(np.isfinite(length) & (length > 0) & (area > 0)):
            raise RuntimeError("Invalid SIBC geometry: missing wall length.")
        if not np.all(np.isfinite(norm) & (norm > 0)):
            raise RuntimeError("Missing SIBC interface normal.")
        cos_theta = normal[np.arange(len(face)), axis] / norm
        sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta**2))
        if np.any(sin_theta <= 1e-10):
            raise RuntimeError("Degenerate SIBC angle: wall parallel to a face.")

        materials = self.region_material_properties
        if (
            np.any(materials["sigma"][wall] <= 0)
            or np.any(materials["mu_r"][wall] <= 0)
            or np.any(materials["mu_r"][field] <= 0)
        ):
            raise ValueError("Invalid SIBC material: sigma and mu_r must be > 0.")
        # Primal faces carry their H DOF at their own flat index.
        self.sibc_g[face] = length / (area * sin_theta)
        self.sibc_sigma[face] = materials["sigma"][wall]
        self.sibc_mu_wall[face] = materials["mu_r"][wall]
        self.sibc_mu_field[face] = materials["mu_r"][field]
        self.has_sibc = bool(np.any(self.sibc_g > 0))

    def _wall_lengths(self, direction, face):
        """
        Length of the wall line in primal faces (flat field indices) with
        normal ``direction``: the straight line between the two cut points
        of the ray-tracing crossings, as in the face split. NaN where the
        face is not split. To be read from the shared cut data instead once
        it carries an interface length (ImpedanCEI/Wakis#125).
        """
        index = np.column_stack(
            np.unravel_index(face % self.N, (self.Nx, self.Ny, self.Nz), order="F")
        )
        split = face_polygons(
            self.grid,
            "primal",
            direction,
            index,
            self.grid.edge_intersections["primal"],
        )
        # Each side runs from one cut point to the other (first and last vertex).
        side = split["vertices"][:, 0]
        length = np.full(len(face), np.nan)
        length[split["position"]] = np.linalg.norm(side[:, 0] - side[:, -1], axis=1)
        return length

    def _build_sibc_diagonal(self, omega):
        """Diagonal D_Zs for exp(+j omega t), good-conductor Leontovich SIBC."""
        D = np.ones(3 * self.N, dtype=np.complex128)
        if not self.has_sibc:
            return D
        from scipy.constants import mu_0

        active = self.sibc_g > 0
        z_s = np.sqrt(
            1j * omega * mu_0 * self.sibc_mu_wall[active] / self.sibc_sigma[active]
        )
        D[active] += (
            self.sibc_g[active] * z_s / (1j * omega * mu_0 * self.sibc_mu_field[active])
        )
        if not np.all(np.isfinite(D)) or np.any(np.abs(D) == 0):
            raise RuntimeError("Non-finite or zero D_Zs diagonal")
        return D

    def _pml_scaling(self, omega):
        """
        Diagonal CPML scalings of the electric and magnetic material matrices.

        Each CPML face stretches its normal coordinate w by the complex
        factor s_w = kappa_w + sigma_w / (alpha_w + j omega eps_0) for
        exp(+j omega t), with the profiles of ``_initialize_CPML``. In FIT
        the stretch makes every edge length complex, s_w dw, sampled at the
        edge midpoint: primal edges at the half-point profiles (``tkappa``,
        ...) and dual edges at the nodes (``kappa``, ...). Hence

            Meps_u = eps tA_u / L_u  scales with  s_v s_w / s_u,
            Mnu_u  = tL_u / (mu A_u) scales with  s_u / (s_v s_w),

        and the unknown e becomes the voltage along the stretched edge,
        equal to the physical voltage outside the layers, where s = 1.
        The scaled system stays complex symmetric.

        Parameters
        ----------
        omega : float
            Angular frequency [rad/s].

        Returns
        -------
        lam_E, lam_H : ndarray
            Complex factors s_v s_w / s_u on the full electric and magnetic
            spaces, shape (3*N,); Meps is multiplied by lam_E, Mnu divided
            by lam_H.
        """
        s_node = self.kappa.toarray() + self.sigmaPml.toarray() / (
            self.alpha.toarray() + 1j * omega * eps_0
        )
        s_half = self.tkappa.toarray() + self.tsigmaPml.toarray() / (
            self.talpha.toarray() + 1j * omega * eps_0
        )
        s_node = s_node.reshape(3, self.N)
        s_half = s_half.reshape(3, self.N)

        # E_u lies at the midpoint of a primal edge along u and at the nodes
        # across it; H_u at a node along u and at the half points across it.
        lam_E = np.empty((3, self.N), dtype=np.complex128)
        lam_H = np.empty((3, self.N), dtype=np.complex128)
        for u in range(3):
            v, w = [a for a in range(3) if a != u]
            lam_E[u] = s_node[v] * s_node[w] / s_half[u]
            lam_H[u] = s_half[v] * s_half[w] / s_node[u]
        return lam_E.ravel(), lam_H.ravel()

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

        With CPML faces, Msigma + j*omega*Meps is multiplied by lam_E and
        the reluctance in SL divided by lam_H (see ``_pml_scaling``); with
        SIBC walls the reluctance is divided by D_Zs.
        """

        omega = float(omega)

        if not np.isfinite(omega):
            raise ValueError("omega must be finite.")

        if omega <= 0.0:
            raise ValueError("omega must be greater than zero.")

        mass = self.Msigma + 1j * omega * self.Meps
        mnu_eff = self.Mnu.diagonal()
        if self.has_sibc:
            mnu_eff = mnu_eff / self._build_sibc_diagonal(omega)
        if self.activate_cpml:
            lam_E, lam_H = self._pml_scaling(omega)
            mass = diags(lam_E[self.free_E_idx]) @ mass
            mnu_eff = mnu_eff / lam_H

        if self.has_sibc or self.activate_cpml:
            stiffness = self.C_red.transpose() @ diags(mnu_eff) @ self.C_red
        else:
            stiffness = self.SL

        return (mass + 1.0 / (1j * omega) * stiffness).tocsr()

    def solve(self, omega, source, matrix=None):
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

        matrix : sparse matrix, optional
            System matrix ``build_system_matrix(omega)``, if already built.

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

        A = self.build_system_matrix(omega) if matrix is None else matrix

        source_red = source[self.free_E_idx]

        e_red = spsolve(
            A,
            -source_red,
        )

        e = np.zeros(
            3 * self.N,
            dtype=np.complex128,
        )

        e[self.free_E_idx] = e_red

        return e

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

        if self.has_sibc:
            raise NotImplementedError(
                "Frequency-dependent SIBC is not supported by the lossless eigenmode solver."
            )
        if self.activate_cpml:
            raise NotImplementedError(
                "CPML makes the eigenvalue problem frequency dependent; "
                "it is not supported by the lossless eigenmode solver."
            )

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
