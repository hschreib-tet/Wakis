import time

import numpy as np
from scipy.constants import c as c_light
from tqdm import tqdm

from .field import Field
from .sources.beam import Beam


class RoutinesFDMixin:
    def impedance_sweep(
        self,
        frequencies,
        wake=None,
        field_monitor=None,
        current=1.0,
    ):
        """
        Compute the longitudinal beam-coupling impedance directly
        in the frequency domain.

        With a CPML face in z the beam runs only between the time-domain
        TF/SF planes (``Beam``), one cell inside the layers: the solution is
        the total field between the planes and the scattered field outside,
        and the impedance is integrated between the planes. This requires
        beta = 1 and a straight vacuum pipe at both planes; field monitors
        then store the scattered field outside the planes.

        Parameters
        ----------
        frequencies : array_like
            Frequencies [Hz] at which the longitudinal impedance
            is evaluated.

        wake : WakeSolver, optional
            WakeSolver object providing beta, source position and
            test position. If omitted, self.wake is used.

        field_monitor : FieldMonitor, optional
            Frequency-domain field monitor. Its configured
            frequencies are solved in addition to the impedance
            sweep frequencies and the corresponding complex
            electric field distributions are stored.

        current : float, optional
            Beam current amplitude [A]. Default is 1 A.

        Returns
        -------
        frequencies : ndarray
            Requested impedance frequencies [Hz].

        Z_long : ndarray
            Longitudinal impedance [Ohm].
        """

        # ----------------------------------------------------------
        # Input
        # ----------------------------------------------------------

        frequencies = np.asarray(
            frequencies,
            dtype=float,
        )

        if frequencies.ndim != 1:
            raise ValueError("frequencies must be a one-dimensional array.")

        if len(frequencies) == 0:
            raise ValueError("frequencies must not be empty.")

        if np.any(~np.isfinite(frequencies)):
            raise ValueError("frequencies contains non-finite values.")

        if np.any(frequencies <= 0.0):
            raise ValueError("All frequencies must be greater than zero.")

        if current == 0.0:
            raise ValueError("current must be non-zero.")

        # ----------------------------------------------------------
        # Wake / beam parameters
        # ----------------------------------------------------------

        if wake is not None:
            self.wake = wake

        if self.wake is None:
            raise AttributeError(
                "Wake solver information not passed to SolverFIT3D_FD."
            )

        beta = self.wake.beta

        if beta <= 0.0:
            raise ValueError("wake.beta must be greater than zero.")

        velocity = beta * c_light

        xs = self.wake.xsource
        ys = self.wake.ysource

        xt = self.wake.xtest
        yt = self.wake.ytest

        # Ez(i, j, :) lies on the primal grid lines (grid.x[i], grid.y[j]),
        # as for the time-domain beam source.
        x_ez = self.grid.x
        y_ez = self.grid.y

        ixs = np.abs(x_ez - xs).argmin()

        iys = np.abs(y_ez - ys).argmin()

        ixt = np.abs(x_ez - xt).argmin()

        iyt = np.abs(y_ez - yt).argmin()

        # Physical Ez edges k = 0 ... Nz-2 at the primal edge midpoints
        # tz[1:Nz], as for the time-domain beam source. The last stored Ez
        # is a zero-length ghost edge of the symmetric FIT stencil.
        ez_path = slice(0, self.Nz - 1)

        # A beam cut at a CPML face violates charge continuity. As in time
        # domain, it then runs only between two TF/SF planes.
        use_tfsf = "cpml" in (self.bc_low[2].lower(), self.bc_high[2].lower())
        if use_tfsf:
            ez_path, e_template, z_template, total_field = self._tfsf_incident(
                xs, ys, beta, ixs, iys
            )
        z_path = self.tz[ez_path.start + 1 : ez_path.stop + 1]

        # ----------------------------------------------------------
        # Frequencies to solve
        # ----------------------------------------------------------

        if field_monitor is not None:
            monitor_frequencies = np.asarray(
                field_monitor.frequencies,
                dtype=float,
            )

            solve_frequencies = np.unique(
                np.concatenate(
                    (
                        frequencies,
                        monitor_frequencies,
                    )
                )
            )

        else:
            monitor_frequencies = np.array(
                [],
                dtype=float,
            )

            solve_frequencies = np.unique(frequencies)

        # Map the requested impedance frequencies back to the
        # original user-defined ordering.
        sweep_indices = {float(f): i for i, f in enumerate(frequencies)}

        # ----------------------------------------------------------
        # Source and monitor fields
        # ----------------------------------------------------------

        source = Field(
            self.Nx,
            self.Ny,
            self.Nz,
            dtype=np.complex128,
        )

        E_monitor = None

        if field_monitor is not None:
            E_monitor = Field(
                self.Nx,
                self.Ny,
                self.Nz,
                dtype=np.complex128,
            )

        zero_source = np.zeros(
            3 * self.N,
            dtype=np.complex128,
        )

        # ----------------------------------------------------------
        # Check beam trajectory once
        # ----------------------------------------------------------

        source.fromarray(zero_source.copy())

        source[
            ixs,
            iys,
            ez_path,
            "z",
        ] = 1.0

        beam_source_idx = np.flatnonzero(np.abs(source.toarray()) > 0.0)

        active_lookup = np.zeros(
            3 * self.N,
            dtype=bool,
        )

        active_lookup[self.free_E_idx] = True

        inactive_source_idx = beam_source_idx[~active_lookup[beam_source_idx]]

        if inactive_source_idx.size:
            raise RuntimeError(
                f"{inactive_source_idx.size} beam-source "
                "DOFs are inactive. Check source trajectory "
                "and PEC geometry."
            )

        # ----------------------------------------------------------
        # Result arrays
        # ----------------------------------------------------------

        Z_long = np.zeros(
            len(frequencies),
            dtype=np.complex128,
        )

        Ds_diag = self.Ds.diagonal()

        # ----------------------------------------------------------
        # Frequency sweep
        # ----------------------------------------------------------

        t0 = time.time()

        print("Running electromagnetic frequency-domain sweep...")

        for f in tqdm(solve_frequencies):
            omega = 2.0 * np.pi * f

            k = omega / velocity

            source.fromarray(zero_source.copy())

            # Beam travelling in +z with exp(+j omega t)
            source[
                ixs,
                iys,
                ez_path,
                "z",
            ] = current * np.exp(-1j * k * z_path)

            if use_tfsf:
                # Total field between the planes, scattered field outside:
                # A e = -Q j + (A Q - Q A) e_inc, where the commutator acts
                # only on DOFs coupled across a TF/SF plane.
                A = self.build_system_matrix(omega)
                free = self.free_E_idx
                e_inc = current * e_template[free] * np.exp(-1j * k * z_template[free])
                q = total_field[free]
                coupling = A @ (q * e_inc) - q * (A @ e_inc)
                source_array = source.toarray()
                source_array[free] -= coupling
                source.fromarray(source_array)

            # ------------------------------------------------------
            # Solve for electric grid voltages e = Ds E
            # ------------------------------------------------------

            e = self.solve(
                omega,
                source.toarray(),
            )

            # ------------------------------------------------------
            # Longitudinal impedance
            # ------------------------------------------------------

            e_field = Field(
                self.Nx,
                self.Ny,
                self.Nz,
                dtype=np.complex128,
            )

            if float(f) in sweep_indices:
                test_phase = np.exp(1j * k * z_path)

                e_field.fromarray(e)

                Z_long[sweep_indices[float(f)]] = (
                    -e_field[
                        ixt,
                        iyt,
                        ez_path,
                        "z",
                    ]
                    @ test_phase
                    / current
                )

            # ------------------------------------------------------
            # Field monitor
            # ------------------------------------------------------

            if field_monitor is not None and np.any(
                np.isclose(
                    monitor_frequencies,
                    f,
                    rtol=1e-12,
                    atol=0.0,
                )
            ):
                # Convert grid voltage e [V]
                # back to physical E field [V/m].
                E_array = np.divide(
                    e,
                    Ds_diag,
                    out=np.zeros_like(e),
                    where=Ds_diag != 0.0,
                )

                E_monitor.fromarray(E_array)

                field_monitor.store(
                    E_monitor,
                    f,
                )

        # ----------------------------------------------------------
        # Store results
        # ----------------------------------------------------------

        self.f = frequencies.copy()
        self.Z_long = Z_long.copy()

        self.wake.f = frequencies.copy()
        self.wake.Z = Z_long.copy()

        self.fd_simulation_time = time.time() - t0

        return (
            frequencies,
            Z_long,
        )

    def _tfsf_incident(self, xs, ys, beta, ixs, iys):
        """
        Incident beam field per unit current for the TF/SF planes.

        Uses the time-domain TF/SF planes and transverse TEM templates of
        ``Beam`` (beta = 1, 2D Poisson solve on each plane, straight vacuum
        pipe at the planes). The template of the low plane is used below the
        middle of the domain, that of the high plane above; only the DOFs
        next to the planes enter the TF/SF source.

        Returns
        -------
        ez_path : slice
            Beam Ez edges, between the two planes.
        e_template : ndarray
            Incident grid voltages per ampere at z = 0, shape (3*N,).
        z_template : ndarray
            z position of each electric DOF for the phase exp(-j k z).
        total_field : ndarray of bool
            Total-field DOFs: transverse E on the planes and between them,
            Ez on the beam edges.
        """
        # The bunch length does not enter the transverse templates.
        beam = Beam(xsource=xs, ysource=ys, beta=beta, sigmaz=self.wake.sigmaz)
        beam.ixs, beam.iys = ixs, iys
        beam._tfsf_field_templates = {}
        beam._set_tfsf_planes(self)
        start, stop = beam.j_start, beam.j_stop
        beam._calculate_tfsf_injected_fields(self, start, "low")
        beam._calculate_tfsf_injected_fields(self, stop, "high")

        # Templates are E per beam current density; the beam current
        # density of 1 A is 1 / (tdx tdy) on the beam's dual face.
        low = beam._tfsf_field_templates["low"]
        high = beam._tfsf_field_templates["high"]
        upper = np.arange(self.Nz) >= (start + stop) // 2
        unit = 1.0 / (self.tdx[ixs] * self.tdy[iys])
        e_template = np.zeros((3, self.Nx, self.Ny, self.Nz))
        for axis, direction in enumerate("xy"):
            field = np.where(upper, high[axis][..., None], low[axis][..., None])
            e_template[axis] = field * self.L.to_matrix(direction) * unit

        # Ex, Ey lie on the primal z nodes; the TEM template has no Ez.
        z_template = np.zeros((3, self.Nx, self.Ny, self.Nz))
        z_template[:2] = self.z
        total_field = np.zeros((3, self.Nx, self.Ny, self.Nz), dtype=bool)
        total_field[:2, :, :, start : stop + 1] = True
        total_field[2, :, :, start:stop] = True

        def flat(array):
            return np.concatenate([a.ravel(order="F") for a in array])

        return (
            slice(start, stop),
            flat(e_template),
            flat(z_template),
            flat(total_field),
        )

    def eigenmode_longitudinal_impedance(
        self,
        frequencies,
        eigenfrequencies,
        eigenvectors,
        wake=None,
        skip_cells=0,
        include_sibc=False,
        sibc_mode="resonance",
        return_modal_parameters=False,
    ):
        """
        Compute the longitudinal impedance from electric eigenmodes.

        Optionally include diagonal first-order SIBC modal admittances,
        evaluated at each eigenfrequency or at every evaluation frequency.

        The modal expansion is based on

            SL @ e_n = omega_n**2 * Meps @ e_n

        and the phasor convention exp(+j*omega*t).

        Parameters
        ----------
        frequencies : array_like
            Frequencies [Hz] at which the impedance is evaluated.

        eigenfrequencies : array_like
            Eigenfrequencies [Hz].

        eigenvectors : ndarray
            Reduced electric grid-voltage eigenvectors with shape

                (n_active_E_dofs, n_modes).

        wake : WakeSolver, optional
            WakeSolver object providing beta, source position and
            test position. If omitted, ``self.wake`` is used.

        skip_cells : int, optional
            Number of cells excluded at each end of the longitudinal
            integration path. Default is zero.

        include_sibc : bool, optional
            Include the diagonal SIBC perturbation for each PEC mode,
            evaluated at its own eigenfrequency (narrowband approximation).
            Default is False, matching the original lossless calculation.

        sibc_mode : {"resonance", "frequency"}, optional
            SIBC correction frequency evaluation: ``"resonance"`` freezes
            each Y_n at its PEC eigenfrequency (fast narrowband model);
            ``"frequency"`` evaluates Y_n(f) over the full spectrum.
            Ignored if include_sibc=False.

        return_modal_parameters : bool, optional
            If True, also return a dictionary containing the complex
            modal SIBC admittances, loss conductances, quality factors,
            and first-order frequency shifts. Default is False.

        Returns
        -------
        Z_long : ndarray
            Total longitudinal impedance [Ohm].

        Z_modes : ndarray
            Individual modal impedance contributions with shape

                (n_modes, n_frequencies).

        modal_parameters : dict, optional
            Returned only if ``return_modal_parameters=True``.
        """

        frequencies = np.asarray(
            frequencies,
            dtype=float,
        )

        eigenfrequencies = np.asarray(
            eigenfrequencies,
            dtype=float,
        )

        eigenvectors = np.asarray(
            eigenvectors,
        )

        if frequencies.ndim != 1:
            raise ValueError("frequencies must be one-dimensional.")

        if eigenfrequencies.ndim != 1:
            raise ValueError("eigenfrequencies must be one-dimensional.")

        if eigenvectors.ndim != 2:
            raise ValueError("eigenvectors must be a two-dimensional array.")

        if eigenvectors.shape[0] != len(self.free_E_idx):
            raise ValueError(
                "First eigenvector dimension must equal the "
                "number of active electric DOFs."
            )

        if eigenvectors.shape[1] != len(eigenfrequencies):
            raise ValueError("Number of eigenvectors and eigenfrequencies must agree.")

        if np.any(frequencies <= 0.0):
            raise ValueError("All evaluation frequencies must be positive.")

        if np.any(eigenfrequencies <= 0.0):
            raise ValueError("All supplied eigenfrequencies must be positive.")

        # ----------------------------------------------------------
        # Wake / beam parameters
        # ----------------------------------------------------------

        if wake is not None:
            self.wake = wake

        if self.wake is None:
            raise AttributeError("Wake solver information not provided.")

        beta = self.wake.beta

        if beta <= 0.0:
            raise ValueError("wake.beta must be greater than zero.")

        velocity = beta * c_light

        # Ez lines on the primal grid lines (see impedance_sweep).
        x_ez = self.grid.x
        y_ez = self.grid.y

        ixs = np.abs(x_ez - self.wake.xsource).argmin()

        iys = np.abs(y_ez - self.wake.ysource).argmin()

        ixt = np.abs(x_ez - self.wake.xtest).argmin()

        iyt = np.abs(y_ez - self.wake.ytest).argmin()

        # ----------------------------------------------------------
        # Longitudinal integration path
        # ----------------------------------------------------------

        if skip_cells < 0:
            raise ValueError("skip_cells must be non-negative.")

        # Physical Ez edges k = 0 ... Nz-2 at the primal edge midpoints
        # tz[1:Nz]; the last stored Ez is a zero-length ghost edge.
        n_edges = self.Nz - 1

        if 2 * skip_cells >= n_edges:
            raise ValueError("skip_cells removes the complete z path.")

        z_slice = slice(skip_cells, n_edges - skip_cells)

        z_path = self.tz[1 : self.Nz][z_slice]

        # ----------------------------------------------------------
        # Reconstruct longitudinal grid voltages of each mode
        # ----------------------------------------------------------

        n_modes = len(eigenfrequencies)

        mode_source = np.zeros(
            (
                n_modes,
                len(z_path),
            ),
            dtype=np.complex128,
        )

        mode_test = np.zeros_like(mode_source)

        mode_field = Field(
            self.Nx,
            self.Ny,
            self.Nz,
            dtype=np.complex128,
        )

        full_mode = np.zeros(
            3 * self.N,
            dtype=np.complex128,
        )

        for n in range(n_modes):
            full_mode.fill(0.0)

            full_mode[self.free_E_idx] = eigenvectors[:, n]

            mode_field.fromarray(full_mode)

            mode_source[n] = mode_field[
                ixs,
                iys,
                z_slice,
                "z",
            ]

            mode_test[n] = mode_field[
                ixt,
                iyt,
                z_slice,
                "z",
            ]

        # ----------------------------------------------------------
        # Modal electric coefficients
        #
        # C_n = e_n^H Meps e_n
        #
        # This makes the result independent of eigenvector
        # normalization.
        # ----------------------------------------------------------

        Cn = np.zeros(
            n_modes,
            dtype=float,
        )

        for n in range(n_modes):
            mode = eigenvectors[
                :,
                n,
            ]

            Cn[n] = np.real(
                np.vdot(
                    mode,
                    self.Meps @ mode,
                )
            )

        if np.any(Cn <= 0.0):
            raise RuntimeError("Non-positive modal electric coefficient found.")

        # ----------------------------------------------------------
        # Beam coupling
        # ----------------------------------------------------------

        omega = 2.0 * np.pi * frequencies

        k = omega / velocity

        phase_plus = np.exp(
            1j
            * np.outer(
                k,
                z_path,
            )
        )

        phase_minus = np.exp(
            -1j
            * np.outer(
                k,
                z_path,
            )
        )

        # Test voltage:
        #
        #   T_n = sum e_n exp(+j k z)
        #
        test_coupling = mode_test @ phase_plus.T

        # Source overlap:
        #
        #   S_n = sum e_n^* exp(-j k z)
        #
        source_coupling = np.conjugate(mode_source) @ phase_minus.T

        # ----------------------------------------------------------
        # Modal impedance
        # ----------------------------------------------------------

        omega_n = 2.0 * np.pi * eigenfrequencies

        # Parallel-LC modal admittance (same as the original lossless
        # formula after multiplying numerator and denominator by j*omega).
        Ln = 1.0 / (Cn * omega_n**2)
        Y_lc = 1j * omega[None, :] * Cn[:, None] + 1.0 / (
            1j * omega[None, :] * Ln[:, None]
        )

        if sibc_mode not in ("resonance", "frequency"):
            raise ValueError("sibc_mode must be 'resonance' or 'frequency'.")

        # Reference admittances at each PEC eigenfrequency, for physical
        # modal parameters Q_n and delta omega_n in either SIBC mode.
        Yn = np.zeros(n_modes, dtype=np.complex128)
        Y_sibc = np.zeros((n_modes, len(frequencies)), dtype=np.complex128)

        if include_sibc:
            if not getattr(self, "has_sibc", False):
                raise ValueError(
                    "include_sibc=True requires a solver with SIBC "
                    "geometry (self.has_sibc is False)."
                )

            # Delta A(w) = C_red.T diag(Mnu*(1/D(w)-1)) C_red/(j*w)
            # Project on PEC eigenvectors. Conjugation in |curl e|**2
            # matches vdot(curl_n, DeltaM @ curl_n).
            curls = self.C_red @ eigenvectors
            curl_power = np.abs(curls) ** 2
            mnu_diag = np.asarray(self.Mnu.diagonal())

            def modal_sibc_admittance(omega_value):
                D = self._build_sibc_diagonal(float(omega_value))
                delta_mnu = mnu_diag * (1.0 / D - 1.0)
                return (curl_power.T @ delta_mnu) / (1j * omega_value)

            # Evaluate at resonance for diagnostics, irrespective of mode.
            for n, omega_mode in enumerate(omega_n):
                Yn[n] = modal_sibc_admittance(omega_mode)[n]

            if sibc_mode == "resonance":
                Y_sibc = np.broadcast_to(Yn[:, None], Y_sibc.shape)
            else:
                # No full FD linear solve is needed for this evaluation.
                for i, omega_value in enumerate(omega):
                    Y_sibc[:, i] = modal_sibc_admittance(omega_value)

        Y_total = Y_lc + Y_sibc
        with np.errstate(divide="ignore", invalid="ignore"):
            Z_modes = test_coupling * source_coupling / Y_total

        Z_long = np.sum(Z_modes, axis=0)

        if not return_modal_parameters:
            return Z_long, Z_modes

        Gn = np.real(Yn)
        Bn = np.imag(Yn)
        Qn = np.full(n_modes, np.inf, dtype=float)
        positive_loss = Gn > 0
        Qn[positive_loss] = (
            omega_n[positive_loss] * Cn[positive_loss] / Gn[positive_loss]
        )
        # First-order shift; positive Im(delta_omega) denotes decay for
        # the exp(+j*omega*t) convention.
        delta_omega = 1j * Yn / (2.0 * Cn)
        modal_parameters = {
            "Cn": Cn,
            "Ln": Ln,
            "Yn": Yn,  # values at each eigenfrequency
            "sibc_mode": sibc_mode,
            "Gn": Gn,
            "Bn": Bn,
            "Qn": Qn,
            "delta_omega": delta_omega,
            "shift_hz": np.real(delta_omega) / (2.0 * np.pi),
        }
        return Z_long, Z_modes, modal_parameters
