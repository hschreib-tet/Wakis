# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

import time
import warnings

import numpy as np
from scipy.constants import c as c_light
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

from .field import Field
from .wakeSolver import WakeSolver

# Smallest |Z| for relative errors, relative to the largest sampled |Z|
_RELATIVE_FLOOR = 1e-6
# Smallest resonance width |Re p| relative to |p|: the frequency resolution
# of (nearly) lossless resonances, Q = 1 / (2 _RELATIVE_WIDTH)
_RELATIVE_WIDTH = 1e-6


class RoutinesFrequencyDomainMixin:
    def _beam_lines(self, wake, check_source=False):
        """
        Beam velocity, flat indices and z positions of the source and test
        Ez lines, and the transverse gradient weights.

        Ez(i, j, :) lies on the primal grid line (grid.x[i], grid.y[j]), as
        for the time-domain beam source. The physical Ez edges k = 0 ... Nz-2
        lie at the primal edge midpoints tz[1:Nz]; the last stored Ez is a
        zero-length ghost edge of the symmetric FIT stencil. The source line
        covers all physical edges; as in time domain, ``wake.skip_cells``
        trims only the integration path of the test lines, at both ends.

        ``tests`` has shape (2, 3, n_path): the test line (i, j) with its
        neighbours i-1, i+1 in x (``tests[0]``) and j-1, j+1 in y
        (``tests[1]``); ``tests[0, 1]`` is the test line itself. ``weights``
        (2, 3) are the 3-point first-derivative weights of
        ``WakeSolver.calc_trans_WP`` on these lines. With ``check_source``,
        a beam line crossing inactive DOFs (e.g. a PEC solid) raises a
        RuntimeError.
        """
        if wake is not None:
            self.wake = wake
        if self.wake is None:
            raise AttributeError(
                "No WakeSolver given to SolverFrequencyDomain (wake=...)."
            )
        if self.wake.beta <= 0.0:
            raise ValueError("wake.beta must be greater than zero.")

        x, y = self.grid.x, self.grid.y

        def line(i, j):
            k = np.arange(self.Nz - 1)
            return 2 * self.N + i + j * self.Nx + k * self.Nx * self.Ny

        source = line(
            np.abs(x - self.wake.xsource).argmin(),
            np.abs(y - self.wake.ysource).argmin(),
        )
        i = np.abs(x - self.wake.xtest).argmin()
        j = np.abs(y - self.wake.ytest).argmin()
        if not (0 < i < self.Nx - 1 and 0 < j < self.Ny - 1):
            raise ValueError(
                "The transverse impedance needs an Ez grid line on each side of "
                "the test position in x and y; move (xtest, ytest) inside."
            )
        tests = np.array(
            [
                [line(i + d, j) for d in (-1, 0, 1)],
                [line(i, j + d) for d in (-1, 0, 1)],
            ]
        )
        weights = np.array(
            [
                WakeSolver._central_diff_weights(x[i - 1 : i + 2]),
                WakeSolver._central_diff_weights(y[j - 1 : j + 2]),
            ]
        )
        n_edges = self.Nz - 1
        skip = self.wake.skip_cells
        if skip < 0 or 2 * skip >= n_edges:
            raise ValueError(
                "wake.skip_cells must be >= 0 and leave part of the z path."
            )
        path = slice(skip, n_edges - skip)
        z = self.tz[1 : self.Nz]
        inactive = np.count_nonzero(~self.active_E[source])
        if check_source and inactive:
            raise RuntimeError(
                f"{inactive} beam-source DOFs are inactive. Check the source "
                "position and the PEC geometry."
            )
        velocity = self.wake.beta * c_light
        return velocity, source, z, tests[..., path], z[path], weights

    def _impedance_at(self, f, lines):
        """
        Solve for the 1 A beam-current harmonic at frequency ``f`` [Hz] on
        the ``lines`` of ``_beam_lines``. Returns ``(Z_long, Zx, Zy)`` [Ohm]
        and the full grid voltages ``e``.
        """
        velocity, source_line, z, tests, z_test, weights = lines
        omega = 2.0 * np.pi * f
        k = omega / velocity
        source = np.zeros(3 * self.N, dtype=np.complex128)
        source[source_line] = np.exp(-1j * k * z)
        e = self.solve(omega, source)
        # Longitudinal impedance on the test line and its neighbours
        Z_tests = -e[tests] @ np.exp(1j * k * z_test)
        Zx, Zy = np.sum(weights * Z_tests, axis=1) / k
        return (Z_tests[0, 1], Zx, Zy), e

    def impedance_sweep(self, frequencies, wake=None, field_monitor=None):
        """
        Longitudinal and transverse beam-coupling impedance from a direct
        solve per frequency.

        A beam-current harmonic of 1 A travels along +z on the Ez line
        nearest to (xsource, ysource), J_z = exp(-j k z) [A] with
        k = omega / (beta c) (convention exp(+j omega t)). The longitudinal
        impedance is the voltage seen by a test particle on the Ez line
        nearest to (xtest, ytest), Z = -sum e_z exp(+j k z) / (1 A), with
        e_z the Ez grid voltages of all physical edges. The transverse
        impedance follows from the Panofsky-Wenzel theorem,
        Zx = (v / omega) dZ/dxtest and Zy = (v / omega) dZ/dytest, with the
        3-point derivative over the neighbouring Ez lines of the same solve,
        as ``WakeSolver.calc_trans_WP`` does in time domain. Like the
        time-domain ``wake.Zx``, it is not divided by the source offset.

        Parameters
        ----------
        frequencies : array_like
            Frequencies [Hz], positive.
        wake : WakeSolver, optional
            Beam velocity (beta), source and test positions, and
            ``skip_cells``, which trims the integration path of the test
            lines at both ends as in time domain. Default: ``self.wake``.
        field_monitor : FieldMonitor, optional
            Receives the solved E field [V/m] at its frequencies, which are
            solved in addition to ``frequencies``. The field is that of the
            1 A beam-current harmonic; by linearity, it scales with the
            beam-current spectrum.

        Returns
        -------
        frequencies : ndarray
            The requested frequencies [Hz].
        Z_long : ndarray
            Longitudinal impedance [Ohm], also stored in ``self.Z_long``
            and ``wake.Z`` (with ``self.f`` and ``wake.f``).
        Zx, Zy : ndarray
            Transverse impedances [Ohm], also stored in ``self.Zx``,
            ``self.Zy`` and ``wake.Zx``, ``wake.Zy`` (with ``wake.fx``,
            ``wake.fy``).

        Raises
        ------
        ValueError
            If the test position has no Ez grid line on each side in x or y,
            or ``wake.skip_cells`` leaves no integration path.
        RuntimeError
            If the beam line crosses inactive DOFs, e.g. a PEC solid.
        """
        frequencies = np.asarray(frequencies, dtype=float)
        if frequencies.ndim != 1 or len(frequencies) == 0:
            raise ValueError("frequencies must be a non-empty 1D array.")
        if np.any(~np.isfinite(frequencies)) or np.any(frequencies <= 0.0):
            raise ValueError("frequencies must be finite and positive.")

        lines = self._beam_lines(wake, check_source=True)

        monitor_frequencies = (
            np.asarray(field_monitor.frequencies, dtype=float)
            if field_monitor is not None
            else np.array([])
        )
        solve_frequencies = np.unique(
            np.concatenate([frequencies, monitor_frequencies])
        )
        sweep_index = {float(f): i for i, f in enumerate(frequencies)}
        monitor_index = {float(f): i for i, f in enumerate(monitor_frequencies)}
        Z_long, Zx, Zy = np.zeros((3, len(frequencies)), dtype=np.complex128)

        t0 = time.time()
        if self.verbose:
            print("Running frequency-domain impedance sweep...")
        for f in tqdm(solve_frequencies, disable=not self.verbose):
            impedances, e = self._impedance_at(f, lines)
            if float(f) in sweep_index:
                n = sweep_index[float(f)]
                Z_long[n], Zx[n], Zy[n] = impedances
            if float(f) in monitor_index:
                self._store_monitor_field(field_monitor, e, monitor_index[float(f)])

        self.f = frequencies.copy()
        self.Z_long = Z_long.copy()
        self.wake.f = frequencies.copy()
        self.wake.Z = Z_long.copy()
        self.Zx, self.Zy = Zx.copy(), Zy.copy()
        self.wake.fx, self.wake.fy = frequencies.copy(), frequencies.copy()
        self.wake.Zx, self.wake.Zy = Zx.copy(), Zy.copy()
        self.simulation_time = time.time() - t0
        return frequencies, Z_long, Zx, Zy

    def adaptive_impedance_sweep(
        self,
        fmin,
        fmax,
        wake=None,
        tol=1e-2,
        n_initial=9,
        max_samples=60,
        n_points=1001,
        field_monitor=None,
    ):
        """
        Longitudinal and transverse impedance over [fmin, fmax] from few
        direct solves, with a rational model fitted by vector fitting.

        Each solve is that of ``impedance_sweep``. The longitudinal and
        transverse impedances share the poles (the natural frequencies of
        the structure) and are fitted jointly with IDDEFIX's
        ``iterative_vector_fit``. All errors, including the fit weights,
        are relative to the local |Z| of each impedance, maximized over
        the three: a high-Q peak exceeds the tails of the other modes by
        about Q, and errors relative to the largest value would hide them.
        Below 1e-6 of the largest sampled |Z| they become absolute, so
        that zeros and numerical noise (e.g. Zx on the symmetry axis) do
        not drive the fit. Starting from ``n_initial`` equidistant samples,
        one frequency is added per step:

        1. a fitted resonance in the band without a sample within its
           half width at half maximum, the highest first, at half its
           half width from the pole, else
        2. the frequency where the current and the previous model differ
           most.

        Resonances are the poles in the band whose peak height exceeds
        ``tol`` times the model at their frequency. The sweep stops when

        - the current model predicted the last two samples, before they
          were solved, within ``tol`` (an error estimate on data the fit
          has not seen),
        - the models of the last two steps differ by less than ``tol``,
        - every resonance has a sample within its half width, and the
          resonances of the last two models pair up one to one, with
          poles closer than ``tol`` half widths (fr and Q) and residues
          within ``tol``,

        or after ``max_samples`` solves. The errors are estimates, not
        bounds. A resonance between the initial samples is detected from
        its reactive tail, about (R/Q) / (2 df / fr) at a distance df,
        which does not depend on Q; ``n_initial`` therefore matters for
        weak modes (small R/Q), not for sharp ones. The width of a
        resonance is limited to 1e-6 of its frequency, the resolution of
        (nearly) lossless resonances: without losses, fr and R/Q are
        converged, the peak height and Q are not (Q above 5e5 is not
        resolved). Samples are placed off the fitted poles, where a
        lossless resonance would be singular.

        Parameters
        ----------
        fmin, fmax : float
            Frequency band [Hz], ``0 < fmin < fmax``.
        wake : WakeSolver, optional
            As in ``impedance_sweep``. Default: ``self.wake``.
        tol : float
            Relative error at which the sampling stops.
        n_initial : int
            Number of equidistant initial samples, including ``fmin`` and
            ``fmax``.
        max_samples : int
            Largest number of solves, including ``field_monitor``
            frequencies.
        n_points : int
            Number of equidistant frequencies at which the model is
            evaluated for ``wake``. Its spacing is also the smallest
            spacing between samples.
        field_monitor : FieldMonitor, optional
            As in ``impedance_sweep``; its frequencies are solved first and
            used in the fit.

        Returns
        -------
        frequencies : ndarray
            The solved frequencies [Hz], sorted.
        Z_long, Zx, Zy : ndarray
            Solved impedances [Ohm], also stored in ``self.f``,
            ``self.Z_long``, ``self.Zx``, ``self.Zy``. ``wake.f``,
            ``wake.Z``, ``wake.fx``, ``wake.Zx``, ``wake.fy``, ``wake.Zy``
            receive the model on ``n_points`` frequencies instead. The
            models are stored as ``iddefix.PoleResidue`` in
            ``self.impedance_model`` (keys ``"Z"``, ``"Zx"``, ``"Zy"``),
            the error estimate of each added sample in
            ``self.sampling_errors``.

        Raises
        ------
        ImportError
            If IDDEFIX is not installed.
        ValueError
            For an invalid band or sample counts, and as in
            ``impedance_sweep``.
        RuntimeError
            As in ``impedance_sweep``.
        """
        from iddefix import PoleResidue
        from iddefix.vectorFitting import iterative_vector_fit

        if not 0.0 < fmin < fmax:
            raise ValueError("The band must satisfy 0 < fmin < fmax.")
        if not 3 <= n_initial <= max_samples:
            raise ValueError("Need 3 <= n_initial <= max_samples.")
        lines = self._beam_lines(wake, check_source=True)
        f_model = np.linspace(fmin, fmax, n_points)
        spacing = f_model[1] - f_model[0]

        monitor_frequencies = (
            np.asarray(field_monitor.frequencies, dtype=float)
            if field_monitor is not None
            else np.array([])
        )
        monitor_index = {float(f): i for i, f in enumerate(monitor_frequencies)}
        samples = {}

        def solve_at(f):
            samples[float(f)], e = self._impedance_at(f, lines)
            if float(f) in monitor_index:
                self._store_monitor_field(field_monitor, e, monitor_index[float(f)])

        t0 = time.time()
        if self.verbose:
            print("Running adaptive frequency-domain impedance sweep...")
        for f in np.unique(
            np.concatenate([np.linspace(fmin, fmax, n_initial), monitor_frequencies])
        ):
            solve_at(f)

        planes = {"Z": "longitudinal", "Zx": "transverse", "Zy": "transverse"}
        errors, previous, previous_resonances = [], None, None
        while True:
            frequencies = np.array(sorted(samples))
            impedances = np.array([samples[f] for f in frequencies])
            # Errors relative to the local |Z|: a high-Q peak exceeds the
            # tails of the other modes by about Q, so errors relative to the
            # largest value would hide them. The floor keeps zeros and noise
            # (e.g. Zx on the symmetry axis) out of the fit.
            floor = _RELATIVE_FLOOR * np.abs(impedances).max()

            def relative(deviation, reference):
                return np.max(
                    np.abs(deviation) / np.maximum(np.abs(reference), floor), axis=-1
                )

            # The transverse models fit Z / j (IDDEFIX convention).
            fit, _ = iterative_vector_fit(
                frequencies,
                impedances / np.array([1, 1j, 1j]),
                max_poles=2 * ((len(frequencies) - 2) // 2),
                error_limit=tol / 10,
                weights=1 / np.maximum(np.abs(impedances), floor),
            )
            models = {
                name: PoleResidue(
                    plane,
                    fit.poles,
                    fit.residues[m],
                    fit.direct_term[m],
                    fit.proportional_term[m],
                )
                for m, (name, plane) in enumerate(planes.items())
            }

            def evaluate(f):
                return np.column_stack([m.get_impedance(f) for m in models.values()])

            values = evaluate(f_model)
            change = (
                np.full(n_points, np.inf)
                if previous is None
                else relative(values - previous, values)
            )
            nearest = np.min(np.abs(f_model[:, None] - frequencies), axis=1)
            change[nearest < spacing] = 0.0

            # Resonances: in-band pole pairs whose peak height |r| / width
            # is above tol of the model at their half width, per impedance.
            # The width |Re p| is limited to the frequency resolution, as
            # lossless resonances have none.
            upper = (fit.poles.imag > 2 * np.pi * fmin) & (
                fit.poles.imag < 2 * np.pi * fmax
            )
            poles = fit.poles[upper]
            widths = np.maximum(-poles.real, _RELATIVE_WIDTH * np.abs(poles))
            heights = (np.abs(fit.residues[:, upper]) / widths).T
            half_width = evaluate((poles.imag + widths) / (2 * np.pi))
            significant = relative(heights, half_width) > tol
            poles, widths, heights = (
                poles[significant],
                widths[significant],
                heights[significant],
            )
            # A resonance is unresolved without a sample within its half
            # width at half maximum, width / 2 pi.
            f_poles = poles.imag / (2 * np.pi)
            unresolved = np.min(
                np.abs(f_poles[:, None] - frequencies), axis=1
            ) > widths / (2 * np.pi)
            residues = fit.residues[:, upper][:, significant]
            resonance_change = _resonance_change(
                poles, widths, residues, previous_resonances, floor
            )

            converged = (
                len(errors) >= 2
                and max(errors[-2:]) < tol
                and change.max() < tol
                and resonance_change < tol
                and not unresolved.any()
            )
            if self.verbose:
                print(
                    f"{len(frequencies)} samples, {fit.poles.size} poles, "
                    f"error {errors[-1] if errors else np.nan:.1e}, "
                    f"resonance change {resonance_change:.1e}"
                )
            if converged or len(samples) >= max_samples:
                break

            if unresolved.any():
                # Within the half width, but off the fitted pole: a lossless
                # pole there would be a singularity of the fit.
                n = np.argmax(np.where(unresolved, heights.max(axis=1), -1))
                f_new = f_poles[n] + 0.5 * widths[n] / (2 * np.pi)
            else:
                f_new = f_model[np.argmax(change)]
            predicted = evaluate(np.array([f_new]))[0]
            solve_at(f_new)
            errors.append(float(relative(predicted - samples[f_new], samples[f_new])))
            previous, previous_resonances = values, (poles, residues)

        if not converged:
            warnings.warn(
                f"Adaptive sweep stopped at max_samples={max_samples} with "
                f"error estimate {errors[-1]:.1e} > tol={tol:.1e}.",
                stacklevel=2,
            )

        Z_long, Zx, Zy = impedances.T
        self.f, self.Z_long, self.Zx, self.Zy = frequencies, Z_long, Zx, Zy
        self.impedance_model = models
        self.sampling_errors = errors
        self.wake.f, self.wake.fx, self.wake.fy = (f_model.copy() for _ in range(3))
        self.wake.Z, self.wake.Zx, self.wake.Zy = values.T.copy()
        self.simulation_time = time.time() - t0
        return frequencies, Z_long.copy(), Zx.copy(), Zy.copy()

    def _store_monitor_field(self, field_monitor, e, index):
        """
        Store the E field [V/m] of grid voltages ``e`` in a FieldMonitor.

        The field goes into the monitor's accumulator arrays of shape
        (n_freq, Nx, Ny, Nz), at the frequency ``index``, where the
        time-domain DFT accumulates its spectra; ``get_components`` returns
        them as for a time-domain run.
        """
        components = self._field_components(e)
        if field_monitor.Ex_acc is None:
            field_monitor.shape = (self.Nx, self.Ny, self.Nz)
            field_monitor.xp = np
            shape = (len(field_monitor.frequencies), *field_monitor.shape)
            for name in ("Ex_acc", "Ey_acc", "Ez_acc"):
                setattr(field_monitor, name, np.zeros(shape, dtype=np.complex128))
        for name in ("Ex", "Ey", "Ez"):
            getattr(field_monitor, f"{name}_acc")[index] = components[name]

    def _field_components(self, e):
        """
        E field [V/m] of full grid voltages ``e`` (shape (3*N,)), as
        {'Ex', 'Ey', 'Ez'} with arrays of shape (Nx, Ny, Nz): the voltages are
        divided by the edge lengths, zero-length ghost edges give zero.
        """
        lengths = self.Ds.diagonal()
        E = Field(self.Nx, self.Ny, self.Nz, dtype=e.dtype)
        E.fromarray(np.divide(e, lengths, out=np.zeros_like(e), where=lengths != 0))
        return {f"E{d}": E.to_matrix(d) for d in "xyz"}

    def eigenmode_impedance(
        self, frequencies, eigenfrequencies, eigenvectors, wake=None
    ):
        """
        Longitudinal and transverse impedance from lossless eigenmodes
        (modal expansion).

        With the eigenpairs tCMnuC e_n = omega_n^2 Meps e_n of
        ``solve_eigenmodes``, the beam of ``impedance_sweep`` excites each
        mode with the overlap S_n = sum conj(e_n,z) exp(-j k z) on the source
        line and is seen with T_n = sum e_n,z exp(+j k z) on the test line:

            Z_n = j omega T_n S_n / (C_n (omega_n^2 - omega^2)),
            C_n = e_n^H Meps e_n,

        independent of the eigenvector normalization. Lossless: each term
        is purely reactive with a pole at omega_n. The transverse impedance
        follows from T_n on the neighbouring Ez lines as in
        ``impedance_sweep``: Zx = (v / omega) dZ/dxtest, likewise Zy.

        Parameters
        ----------
        frequencies : array_like
            Evaluation frequencies [Hz], positive.
        eigenfrequencies : array_like
            Eigenfrequencies [Hz], positive.
        eigenvectors : ndarray
            Reduced eigenvectors, shape (n_active_E_dofs, n_modes).
        wake : WakeSolver, optional
            Beam velocity, positions and ``skip_cells``. Default:
            ``self.wake``.

        Returns
        -------
        Z_long, Zx, Zy : ndarray
            Longitudinal and transverse impedances [Ohm], summed over the
            modes.
        """
        frequencies = np.asarray(frequencies, dtype=float)
        eigenfrequencies = np.asarray(eigenfrequencies, dtype=float)
        eigenvectors = np.asarray(eigenvectors)
        if frequencies.ndim != 1 or eigenfrequencies.ndim != 1:
            raise ValueError("frequencies and eigenfrequencies must be 1D.")
        if eigenvectors.shape != (len(self.free_E_idx), len(eigenfrequencies)):
            raise ValueError(
                "eigenvectors must have shape (n_active_E_dofs, n_modes) with one "
                "column per eigenfrequency."
            )
        if np.any(frequencies <= 0.0) or np.any(eigenfrequencies <= 0.0):
            raise ValueError("frequencies and eigenfrequencies must be positive.")
        velocity, source_line, z, tests, z_test, weights = self._beam_lines(wake)

        # Ez of each mode on the beam lines; inactive DOFs carry zero.
        reduced = np.full(3 * self.N, -1)
        reduced[self.free_E_idx] = np.arange(len(self.free_E_idx))

        def on_lines(lines):
            """Ez of each mode on the lines, shape (*lines.shape, n_modes)."""
            rows = reduced[lines]
            values = eigenvectors[np.maximum(rows, 0)]
            return np.where(rows[..., None] >= 0, values, 0.0)

        Cn = np.real(np.sum(np.conj(eigenvectors) * (self.Meps @ eigenvectors), axis=0))
        if np.any(Cn <= 0.0):
            raise RuntimeError("Non-positive modal electric coefficient found.")

        omega = 2.0 * np.pi * frequencies
        k = omega / velocity
        source_coupling = np.conj(on_lines(source_line)).T @ np.exp(
            -1j * np.outer(z, k)
        )
        test_coupling = np.einsum(
            "abzn,zf->abnf", on_lines(tests), np.exp(1j * np.outer(z_test, k))
        )
        omega_n = 2.0 * np.pi * eigenfrequencies
        with np.errstate(divide="ignore", invalid="ignore"):
            modal = (
                1j
                * omega[None, :]
                * source_coupling
                / (Cn[:, None] * (omega_n[:, None] ** 2 - omega[None, :] ** 2))
            )
        # Longitudinal impedance on the test line and its neighbours
        Z_tests = np.sum(test_coupling * modal, axis=2)
        Zx, Zy = np.einsum("ab,abf->af", weights, Z_tests) / k
        return Z_tests[0, 1], Zx, Zy


def _resonance_change(poles, widths, residues, previous, floor):
    """
    Largest change of the resonances from the ``previous`` model, ``inf``
    if they cannot be paired one to one.

    The poles are paired by an optimal assignment on their distance in
    units of their ``widths`` [rad/s] (|Re p|, at least the frequency
    resolution), |p - p_prev| / width, which measures the shift of fr
    against the bandwidth and the relative change of Q together. The
    residues (shape (3, n_poles)) change relative to their own magnitude,
    as peak heights |r| / width above ``floor`` [Ohm].
    """
    if previous is None or len(previous[0]) != len(poles):
        return np.inf
    if len(poles) == 0:
        return 0.0
    previous_poles, previous_residues = previous
    distance = np.abs(poles[:, None] - previous_poles) / widths[:, None]
    rows, cols = linear_sum_assignment(distance)
    residues = residues[:, rows]
    residue_change = np.abs(residues - previous_residues[:, cols]) / np.maximum(
        np.abs(residues), floor * widths[rows]
    )
    return float(max(distance[rows, cols].max(), residue_change.max()))
