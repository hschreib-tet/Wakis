import time

import numpy as np
import scipy.sparse as sp
from scipy.constants import c as c_light
from scipy.constants import epsilon_0 as eps_0
from scipy.constants import mu_0
from scipy.sparse.linalg import LinearOperator, eigs, splu, spsolve
from tqdm import tqdm

from .field import Field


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

        With a CPML face in z the beam runs only between TF/SF planes one
        cell inside the layers: the solution is the total field between the
        planes and the scattered field outside (also in field monitors). The
        incident field is the exact discrete beam field of the uniform pipe
        at each plane (``_pipe_beam_field``), for any beta. The returned
        impedance is that of the structure: the total-field impedance
        between the planes minus the impedance of the same length of uniform
        pipe, whose per-length value is stored in ``Z_pipe_per_length``.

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

        Notes
        -----
        With CPML in z, ``self.Z_pipe_per_length`` [Ohm/m] has shape
        ``(len(frequencies), 2)``: the uniform-pipe impedance per unit length
        at the low and high plane (NaN without a plane). It contains the
        direct and indirect space charge (zero for beta = 1 in the continuum),
        a resistive wall of SIBC pipes, and the numerical space charge of the
        FIT z dispersion. Below the middle between the planes the low pipe is
        the reference, above it the high pipe.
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

        beam = self._beam_setup()
        ixs, iys, ixt, iyt = beam["ixs"], beam["iys"], beam["ixt"], beam["iyt"]
        ez_path, z_path = beam["ez_path"], beam["z_path"]
        use_tfsf, velocity = beam["use_tfsf"], beam["velocity"]
        if use_tfsf:
            start, stop = beam["start"], beam["stop"]
            Z_pipe_per_length = np.full((len(frequencies), 2), np.nan, dtype=complex)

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

            A = self.build_system_matrix(omega)
            beam_source, e_inc = self._beam_source(A, omega, beam, current)
            if use_tfsf:
                ez_inc = e_inc[2 * self.N :].reshape(
                    (self.Nx, self.Ny, self.Nz), order="F"
                )[ixt, iyt]
                e_pipe_test = {
                    plane: np.where(beam["reference"] == plane, ez_inc, 0)
                    for plane in beam["planes"]
                }

            # ------------------------------------------------------
            # Solve for electric grid voltages e = Ds E
            # ------------------------------------------------------

            e = self.solve(omega, beam_source, matrix=A)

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

                ez_total = e_field[ixt, iyt, ez_path, "z"]

                if use_tfsf:
                    # Subtract the uniform pipe over the same length; its Ez
                    # at the test position is the reference pipe's on each edge.
                    ez_pipe = np.zeros(self.Nz, dtype=np.complex128)
                    for side, plane in enumerate((start, stop)):
                        if plane not in e_pipe_test:
                            continue
                        ez_pipe += e_pipe_test[plane]
                        dz = self.z[plane + 1] - self.z[plane]
                        Z_pipe_per_length[sweep_indices[float(f)], side] = (
                            -e_pipe_test[plane][plane]
                            * np.exp(1j * k * self.tz[plane + 1])
                            / (current * dz)
                        )
                    ez_total = ez_total - ez_pipe[ez_path]

                Z_long[sweep_indices[float(f)]] = -ez_total @ test_phase / current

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

        if use_tfsf:
            self.Z_pipe_per_length = Z_pipe_per_length

        self.fd_simulation_time = time.time() - t0

        return (
            frequencies,
            Z_long,
        )

    def _beam_setup(self):
        """
        Beam and test positions and the TF/SF planes of ``self.wake``.

        With a CPML face in z the beam runs only between TF/SF planes one
        cell inside the layers (a beam cut at the layer would violate charge
        continuity); the rows coupled across a plane then contain no
        stretched entries. A z face without CPML has no plane.
        """
        beta = self.wake.beta
        if beta <= 0.0:
            raise ValueError("wake.beta must be greater than zero.")

        # Ez(i, j, :) lies on the primal grid lines (grid.x[i], grid.y[j]),
        # as for the time-domain beam source.
        beam = {
            "velocity": beta * c_light,
            "ixs": np.abs(self.grid.x - self.wake.xsource).argmin(),
            "iys": np.abs(self.grid.y - self.wake.ysource).argmin(),
            "ixt": np.abs(self.grid.x - self.wake.xtest).argmin(),
            "iyt": np.abs(self.grid.y - self.wake.ytest).argmin(),
        }
        # Physical Ez edges k = 0 ... Nz-2 at the primal edge midpoints
        # tz[1:Nz], as for the time-domain beam source. The last stored Ez
        # is a zero-length ghost edge of the symmetric FIT stencil.
        ez_path = slice(0, self.Nz - 1)
        low_plane = self.bc_low[2].lower() == "cpml"
        high_plane = self.bc_high[2].lower() == "cpml"
        beam["use_tfsf"] = low_plane or high_plane
        if beam["use_tfsf"]:
            start = self.n_pml + 1 if low_plane else 0
            stop = self.Nz - self.n_pml - 2 if high_plane else self.Nz - 1
            planes = [p for p, used in ((start, low_plane), (stop, high_plane)) if used]
            ez_path = slice(start, stop)
            total_field = np.zeros((3, self.Nx, self.Ny, self.Nz), dtype=bool)
            total_field[:2, :, :, start : stop + 1] = True
            total_field[2, :, :, start:stop] = True
            # Reference pipe of each z layer: low plane below the middle.
            layer = np.arange(self.Nz)
            beam.update(
                start=start,
                stop=stop,
                planes=planes,
                total_field=np.concatenate([a.ravel(order="F") for a in total_field]),
                reference=np.where(layer >= (start + stop) // 2, planes[-1], planes[0]),
            )
        beam["ez_path"] = ez_path
        beam["z_path"] = self.tz[ez_path.start + 1 : ez_path.stop + 1]
        return beam

    def _beam_source(self, A, omega, beam, current):
        """
        Source vector of the beam at one frequency, for ``solve``.

        Returns the full source vector and the incident field (None without
        TF/SF planes). With TF/SF planes the incident field is the exact
        discrete beam field of the uniform pipe at each plane, continued to
        the layers of its side, and the source contains -Q j and the TF/SF
        term: A e = -Q j + (A Q - Q A) e_inc.
        """
        k = omega / beam["velocity"]
        source = np.zeros((3, self.Nx, self.Ny, self.Nz), dtype=np.complex128)
        # Beam travelling in +z with exp(+j omega t)
        source[2, beam["ixs"], beam["iys"], beam["ez_path"]] = current * np.exp(
            -1j * k * beam["z_path"]
        )
        source = np.concatenate([a.ravel(order="F") for a in source])
        if not beam["use_tfsf"]:
            return source, None

        layer = np.arange(self.Nz)
        e_inc = np.zeros(3 * self.N, dtype=np.complex128)
        for plane in beam["planes"]:
            e_inc += self._pipe_beam_field(
                A,
                plane,
                k,
                beam["ixs"],
                beam["iys"],
                current,
                layers=layer[beam["reference"] == plane],
            )
        source[self.free_E_idx] -= self._tfsf_coupling(A, e_inc, beam["total_field"])
        return source, e_inc

    def _layer_dofs(self, k):
        """Full indices of z layer k: Ex, Ey on node plane k and Ez on edge k."""
        plane = np.arange(self.Nx * self.Ny) + k * self.Nx * self.Ny
        return np.concatenate([plane + axis * self.N for axis in range(3)])

    def _layer_blocks(self, A, plane):
        """
        Coupling blocks of z layer ``plane`` in a z-uniform guide.

        Returns the active-DOF mask of the layer and the blocks
        B_-1, B_0, B_+1 of A that couple its rows to layers plane - 1, plane,
        plane + 1. The guide must be uniform at the plane: the rows of the
        next layer towards the domain centre must have the same active DOFs
        and blocks; otherwise a ValueError is raised.
        """
        reduced = np.full(3 * self.N, -1)
        reduced[self.free_E_idx] = np.arange(len(self.free_E_idx))
        inner = plane + 1 if plane < self.Nz // 2 else plane - 1
        index = {
            m: reduced[self._layer_dofs(m)]
            for m in range(min(plane, inner) - 1, max(plane, inner) + 2)
        }
        active = index[plane] >= 0
        for m, rows in index.items():
            if not np.array_equal(rows >= 0, active):
                raise ValueError(
                    f"z layer {plane} needs a uniform guide: the active electric "
                    f"DOFs of layer {m} differ. Extend the straight pipe."
                )
        index = {m: rows[active] for m, rows in index.items()}

        def blocks(m):
            return [A[index[m]][:, index[m + shift]] for shift in (-1, 0, 1)]

        plane_blocks = blocks(plane)
        scale = abs(plane_blocks[1]).max()
        for block, inner_block in zip(plane_blocks, blocks(inner)):
            if abs(block - inner_block).max() > 1e-10 * scale:
                raise ValueError(
                    f"z layer {plane} needs a uniform guide: the FIT operator "
                    f"differs between layers {plane} and {inner}. Extend the "
                    "straight pipe."
                )
        return active, plane_blocks

    def _tfsf_coupling(self, A, e_inc, total_field):
        """
        TF/SF term (A Q - Q A) e_inc on the reduced DOFs.

        Q is the diagonal mask ``total_field`` (full space). The term is
        nonzero only on DOFs coupled across the TF/SF boundary; with it, the
        solution is the total field where Q = 1 and the scattered field
        elsewhere, provided e_inc solves the rows next to the boundary.
        """
        e_inc = e_inc[self.free_E_idx]
        q = total_field[self.free_E_idx]
        return A @ (q * e_inc) - q * (A @ e_inc)

    def excite_mode(self, mode, amplitude=1.0):
        """
        Field of a waveguide mode injected through its port plane.

        The mode (from ``solve_modes``) is the incident field of a TF/SF
        boundary at its plane: the total-field region is the z layers from
        the port plane on in the direction the mode travels (a layer holds Ex,
        Ey on its node plane and Ez on the edge above it), the other side
        holds only the scattered field. The incident
        field is the Bloch continuation phi^m e of the mode on the layers
        next to the plane, an exact solution of the discrete equations of the
        uniform guide, so the injection is unidirectional to rounding.

        Parameters
        ----------
        mode : dict
            Mode from ``solve_modes``.
        amplitude : complex, optional
            Mode amplitude at the port plane. Default 1.

        Returns
        -------
        e : ndarray
            Full electric grid-voltage vector, shape (3*N,).
        """
        omega = 2.0 * np.pi * mode["frequency"]
        plane, phi = mode["layer"], mode["phi"]
        A = self.build_system_matrix(omega)

        total_field = np.zeros((3, self.Nx, self.Ny, self.Nz), dtype=bool)
        # Whole z layers (Ex, Ey on node plane m, Ez on edge m), as used by
        # mode_amplitudes; any split is exact for an exact incident field.
        if mode["direction"] == "+":
            total_field[:, :, :, plane:] = True
        else:
            total_field[:, :, :, : plane + 1] = True
        total_field = np.concatenate([a.ravel(order="F") for a in total_field])

        # The TF/SF term reaches one layer beyond the neighbours of the plane.
        e_inc = np.zeros(3 * self.N, dtype=np.complex128)
        offset = self.Nx * self.Ny
        for m in range(max(plane - 2, 0), min(plane + 3, self.Nz)):
            e_inc += np.roll(mode["e"], (m - plane) * offset) * phi ** (m - plane)

        source = np.zeros(3 * self.N, dtype=np.complex128)
        source[self.free_E_idx] = -amplitude * self._tfsf_coupling(
            A, e_inc, total_field
        )
        return self.solve(omega, source, matrix=A)

    def power_flux(self, e, frequency, layer):
        """
        Time-averaged power [W] through the z half plane above ``layer``.

        For the region of all electric DOFs up to node plane ``layer``, the
        FIT power balance leaves as boundary term
        P = 1/2 Re sum (e_x h_y^* - e_y h_x^*), with e_x, e_y on node plane
        ``layer`` and h_x, h_y the dual-edge voltages of the faces at the
        half plane above it (same index). It uses no areas, so conformal cuts
        are included. h = -(1/(j omega)) Mnu C e; the half plane must lie
        outside the CPML layers and away from SIBC faces.

        Parameters
        ----------
        e : ndarray
            Full electric grid-voltage vector, shape (3*N,).
        frequency : float
            Frequency [Hz].
        layer : int
            z index of the node plane below the half plane.

        Returns
        -------
        float
            Power along +z [W].
        """
        omega = 2.0 * np.pi * frequency
        n_layer = self.Nx * self.Ny
        plane = np.arange(n_layer) + layer * n_layer
        h = -(self.Mnu @ (self.C @ e)) / (1j * omega)
        e_x, e_y = e[plane], e[plane + self.N]
        h_x, h_y = h[plane], h[plane + self.N]
        return 0.5 * np.real(np.sum(e_x * np.conj(h_y) - e_y * np.conj(h_x)))

    def mode_amplitudes(self, e, modes, layer, neighbour=None):
        """
        Amplitudes of waveguide modes in a field, at a z layer.

        In a z-uniform guide the field is a sum of discrete modes,
        e_m = sum_n a_n phi_n^(m - layer) e_n. The amplitudes a_n at
        ``layer`` are the least-squares fit of this sum to the field on
        ``layer`` and one neighbouring layer; with all modes that are
        present, the fit is exact. Both layers must lie on the same side of
        any TF/SF boundary: at a port, use the neighbour towards the
        structure, which is in the total-field region of every excitation.

        Parameters
        ----------
        e : ndarray
            Full electric grid-voltage vector, shape (3*N,).
        modes : list of dict
            Modes from ``solve_modes`` of this cross-section, forward and
            backward; they may come from any layer of the uniform guide.
        layer : int
            z layer at which the amplitudes are referred.
        neighbour : {-1, 1}, optional
            Side of the second layer. Default: towards the domain centre.

        Returns
        -------
        ndarray of complex
            Amplitude of each mode at ``layer``.
        """
        if neighbour is None:
            neighbour = 1 if layer < self.Nz // 2 else -1
        if neighbour not in (-1, 1):
            raise ValueError("neighbour must be -1 or 1.")
        inner = layer + neighbour
        offset = self.Nx * self.Ny
        rows = self._layer_dofs(layer)
        columns = []
        for mode in modes:
            shift = (layer - mode["layer"]) * offset
            profile = mode["e"][rows - shift]
            columns.append(
                np.concatenate([profile, mode["phi"] ** (inner - layer) * profile])
            )
        field = np.concatenate([e[rows], e[rows + (inner - layer) * offset]])
        amplitudes, *_ = np.linalg.lstsq(np.column_stack(columns), field, rcond=None)
        return amplitudes

    def solve_modes(self, frequency, z, n_modes=2, direction="+"):
        """
        Waveguide modes of the z-uniform guide at the z node nearest to ``z``.

        In a guide that is uniform along z, a source-free field with the
        Bloch form e_m = phi^m e_hat in z layer m solves the rows of one
        layer if (B_-1 + phi B_0 + phi^2 B_+1) e_hat = 0, with the blocks of
        the solver's A(omega) (``_layer_blocks``). This quadratic eigenvalue
        problem is solved on the port plane only, linearized to twice its
        size, for the eigenvalues phi nearest to exp(-j k_max dz), where
        k_max is the largest plane-wave wavenumber in the plane. The modes
        are thus exact discrete modes of the 3D operator, including conformal
        cuts, materials and SIBC; they include evanescent and lossy modes.

        Parameters
        ----------
        frequency : float
            Frequency [Hz].
        z : float
            Position of the port plane [m]; the nearest z node is used.
        n_modes : int, optional
            Number of modes to return. Default 2.
        direction : {'+', '-'}, optional
            Modes travelling or decaying along +z or -z. Default '+'.

        Returns
        -------
        list of dict
            Modes sorted propagating first (by decreasing |Re beta|), then
            evanescent (by increasing attenuation), each with ``beta`` [1/m]
            (complex, from phi = exp(-j beta dz)), ``neff`` = beta / k0,
            ``phi``, ``frequency``, ``direction``, ``layer`` (z index) and
            ``e`` (grid voltages of the layer, full vector of shape (3*N,),
            largest transverse entry real and positive, so forward and backward
            modes share their transverse E). Propagating modes are normalized to carry
            1 W at amplitude 1 (``power_flux``); evanescent modes, which carry
            no power alone, keep a unit-norm profile.
        """
        if direction not in ("+", "-"):
            raise ValueError("direction must be '+' or '-'.")
        sign = 1 if direction == "+" else -1
        omega = 2.0 * np.pi * frequency
        plane = int(np.argmin(np.abs(self.z - z)))
        A = self.build_system_matrix(omega)
        active, (B_m, B_0, B_p) = self._layer_blocks(A, plane)
        dz = self.z[plane + 1] - self.z[plane]

        # Linearization: [0 I; -B_m -B_0] x = phi [I 0; 0 B_p] x, x = [e; phi e].
        n = B_0.shape[0]
        eye = sp.identity(n, format="csc")
        zero = sp.csc_matrix((n, n))
        L = sp.bmat([[zero, eye], [-B_m, -B_0]], format="csc")
        M = sp.bmat([[eye, zero], [zero, B_p]], format="csc")

        # Shift-invert about the fastest possible forward wave, which finds
        # the lowest-order propagating modes, and about phi = 1 (cutoff),
        # which finds the modes near cutoff on both sides.
        index = self._layer_dofs(plane)[active]
        speed2 = self.ieps.toarray()[index] * self.imu.toarray()[index] * eps_0 * mu_0
        n_max = np.sqrt(np.max(1.0 / np.abs(speed2[speed2 != 0])))
        n_eig = min(4 * n_modes + 4, 2 * n - 2)
        phis, vectors = [], []
        for sigma in (np.exp(-1j * sign * n_max * omega / c_light * dz), 1.0):
            lu = splu((L - sigma * M).tocsc())
            op = LinearOperator(
                L.shape, matvec=lambda x, lu=lu: lu.solve(M @ x), dtype=complex
            )
            nu, x = eigs(op, k=n_eig, which="LM")
            phis.append(sigma + 1.0 / nu)
            vectors.append(x[:n])
        phis, vectors = np.concatenate(phis), np.hstack(vectors)
        # The singular blocks add unphysical eigenvalues phi = 0 and infinity.
        keep = (np.abs(phis) > 1e-6) & (np.abs(phis) < 1e6)
        phis, vectors = phis[keep], vectors[:, keep]
        # Both shifts may find the same mode, and degenerate modes share phi:
        # keep an orthonormal basis of the eigenvectors of each distinct phi.
        groups = {}
        for phi, vector in zip(phis, vectors.T):
            key = next((g for g in groups if abs(g - phi) < 1e-8 * abs(phi)), phi)
            groups.setdefault(key, []).append(vector / np.linalg.norm(vector))
        phis, vectors = [], []
        for phi, group in groups.items():
            u, sv, _ = np.linalg.svd(np.column_stack(group), full_matrices=False)
            for vector in u[:, sv > 1e-6 * sv[0]].T:
                phis.append(phi)
                vectors.append(vector)
        vectors = np.column_stack(vectors)

        k0 = omega / c_light
        modes = []
        for phi, vector in zip(phis, vectors.T):
            beta = 1j * np.log(phi) / dz
            # Along `direction`: decaying, or propagating with sign * beta > 0.
            if abs(abs(phi) - 1.0) > 1e-8 and sign * beta.imag > 0:
                continue
            if abs(abs(phi) - 1.0) <= 1e-8 and sign * beta.real <= 0:
                continue
            e = np.zeros(3 * self.N, dtype=np.complex128)
            e[index] = vector
            # Phase convention: the largest transverse E entry is real and
            # positive, so forward and backward modes share their transverse E
            # (their Ez and transverse H have opposite signs).
            # Symmetric modes have several equally large entries: take the
            # first, which is the same at every port and for both directions.
            transverse = np.abs(e[: 2 * self.N])
            first = np.flatnonzero(transverse >= (1 - 1e-6) * transverse.max())[0]
            peak = e[first]
            e *= abs(peak) / peak
            # Propagating modes carry 1 W along their direction at amplitude 1:
            # the flux of the mode continued to the next layer.
            if abs(abs(phi) - 1.0) <= 1e-8:
                pair = e + phi * np.roll(e, self.Nx * self.Ny)
                e /= np.sqrt(abs(self.power_flux(pair, frequency, plane)))
            modes.append(
                {
                    "beta": beta,
                    "neff": beta / k0,
                    "phi": phi,
                    "frequency": frequency,
                    "direction": direction,
                    "layer": plane,
                    "e": e,
                }
            )

        # Propagating modes by decreasing beta, then evanescent ones by
        # increasing attenuation.
        def order(mode):
            propagating = abs(abs(mode["phi"]) - 1.0) <= 1e-8
            beta = sign * mode["beta"]
            return (0, -beta.real) if propagating else (1, -beta.imag)

        modes.sort(key=order)
        return modes[:n_modes]

    def _pipe_beam_field(self, A, plane, k, ixs, iys, current, layers):
        """
        Discrete beam field of the uniform pipe at a TF/SF plane.

        In a pipe that is uniform along z, the rows of layer m of the
        reduced system couple only layers m - 1, m, m + 1 through the same
        blocks B_-1, B_0, B_+1 for every m, and the beam current advances by
        phi = exp(-j k dz) per layer. The forced solution therefore has the
        Bloch form e_m = phi^m e_hat, and the rows of one layer close:

            (B_-1 / phi + B_0 + phi B_+1) e_hat = -j_hat.

        The blocks are cut from the solver's own A(omega), so the field is
        the exact solution of the 3D discrete equations of the infinitely
        long pipe, including its metrics, conformal cuts, materials and SIBC
        terms. The rows of the next layer towards the structure must equal
        those of the plane layer; otherwise a ValueError is raised.

        Parameters
        ----------
        A : sparse matrix
            Reduced system matrix at this frequency.
        plane : int
            z layer of the TF/SF plane.
        k : float
            Beam wavenumber omega / v [rad/m].
        ixs, iys : int
            Transverse indices of the beam's Ez line.
        current : float
            Beam current [A].
        layers : array_like of int
            z layers to fill with the Bloch continuation.

        Returns
        -------
        e_inc : ndarray
            Full electric vector, shape (3*N,), nonzero on ``layers``.
        """
        active, plane_blocks = self._layer_blocks(A, plane)
        dz = self.z[plane + 1] - self.z[plane]
        phi = np.exp(-1j * k * dz)
        A_slab = plane_blocks[0] / phi + plane_blocks[1] + phi * plane_blocks[2]

        # Beam current on the Ez edge of the plane layer, with its phase.
        j_layer = np.zeros(3 * self.Nx * self.Ny, dtype=np.complex128)
        j_layer[2 * self.Nx * self.Ny + ixs + iys * self.Nx] = current * np.exp(
            -1j * k * self.tz[plane + 1]
        )
        e_hat = spsolve(A_slab.tocsc(), -j_layer[active])

        e_inc = np.zeros(3 * self.N, dtype=np.complex128)
        full = self._layer_dofs(plane)[active]
        offset = self.Nx * self.Ny
        for m in layers:
            e_inc[full + (m - plane) * offset] = phi ** (m - plane) * e_hat
        return e_inc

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
