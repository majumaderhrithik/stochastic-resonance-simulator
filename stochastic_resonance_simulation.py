import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import periodogram
import seaborn as sns
from matplotlib.gridspec import GridSpec

# Plot style
try:
    plt.style.use("seaborn-v0_8-whitegrid")
except Exception:
    try:
        plt.style.use("seaborn-whitegrid")
    except Exception:
        pass

try:
    sns.set_context("notebook", font_scale=1.2)
except Exception:
    pass


class StochasticResonanceSimulator:
    """
    Simulate and analyze stochastic resonance in a bistable double-well system.
    """

    def __init__(self, a=1.0, b=1.0, dt=0.01, T=500, seed=42):
        self.a = a
        self.b = b
        self.dt = dt
        self.T = T
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self._update_time_grid()

    def _update_time_grid(self):
        self.time = np.arange(0, self.T, self.dt)
        self.n_steps = len(self.time)

    def potential(self, x):
        return -0.5 * self.a * x**2 + 0.25 * self.b * x**4

    def force(self, x):
        return self.a * x - self.b * x**3

    def simulate_trajectory(self, signal_amp, signal_freq, D):
        """
        Simulate trajectory using Euler-Maruyama method.
        """
        x = np.zeros(self.n_steps)
        x[0] = self.rng.uniform(-1, 1)

        signal = signal_amp * np.sin(2 * np.pi * signal_freq * self.time)

        for i in range(1, self.n_steps):
            deterministic = self.force(x[i - 1]) + signal[i - 1]
            stochastic = np.sqrt(2 * D * self.dt) * self.rng.normal()
            x[i] = x[i - 1] + deterministic * self.dt + stochastic

        return x, signal

    def calculate_snr(self, x, signal_freq):
        """
        Calculate SNR from power spectral density.
        """
        f, psd = periodogram(x, fs=1 / self.dt, window="hamming", scaling="density")

        signal_idx = np.argmin(np.abs(f - signal_freq))
        signal_power = psd[signal_idx]

        noise_mask = (f > 0.01) & (np.abs(f - signal_freq) > 0.01)
        noise_power = np.mean(psd[noise_mask])

        if noise_power <= 0 or signal_power <= 0:
            return -np.inf

        return 10 * np.log10(signal_power / noise_power)

    def run_full_analysis(self, signal_amp=0.1, signal_freq=0.1, noise_levels=None):
        if noise_levels is None:
            noise_levels = np.logspace(-3, 1, 20)

        results = {
            "noise_levels": noise_levels,
            "snr": np.zeros_like(noise_levels, dtype=float),
            "trajectories": [],
            "signals": [],
            "stored_noise_indices": [],
            "signal_amp": signal_amp,
            "signal_freq": signal_freq,
        }

        for i, D in enumerate(noise_levels):
            x, signal = self.simulate_trajectory(signal_amp, signal_freq, D)
            results["snr"][i] = self.calculate_snr(x, signal_freq)

            if i % 5 == 0 or i == len(noise_levels) - 1:
                results["trajectories"].append(x)
                results["signals"].append(signal)
                results["stored_noise_indices"].append(i)

        return results

    def visualize_double_well(self):
        x = np.linspace(-2, 2, 1000)
        potential = self.potential(x)
        force = self.force(x)

        fig, ax = plt.subplots(2, 1, figsize=(10, 8))

        ax[0].plot(x, potential, linewidth=2)
        ax[0].set_xlabel("Position x")
        ax[0].set_ylabel("Potential V(x)")
        ax[0].set_title("Double-Well Potential")
        ax[0].grid(True)

        stable_points = [np.sqrt(self.a / self.b), -np.sqrt(self.a / self.b)]
        for sp in stable_points:
            ax[0].plot(sp, self.potential(sp), "ro", markersize=8)

        ax[1].plot(x, force, linewidth=2)
        ax[1].set_xlabel("Position x")
        ax[1].set_ylabel("Force F(x)")
        ax[1].set_title("Force from Potential")
        ax[1].grid(True)

        ax[1].axhline(y=0, color="k", linestyle="--", alpha=0.5)
        for sp in stable_points:
            ax[1].plot(sp, 0, "ro", markersize=8)
        ax[1].plot(0, 0, "bo", markersize=8)

        plt.tight_layout()
        return fig

    def visualize_results(self, results):
        noise_levels = results["noise_levels"]
        snr = results["snr"]

        fig = plt.figure(figsize=(18, 14))
        gs = GridSpec(3, 3, figure=fig)

        ax_snr = fig.add_subplot(gs[0, :])
        ax_snr.semilogx(noise_levels, snr, "o-", linewidth=2)
        ax_snr.set_xlabel("Noise Intensity (D)")
        ax_snr.set_ylabel("SNR (dB)")
        ax_snr.set_title("Stochastic Resonance: SNR vs Noise Intensity")
        ax_snr.grid(True)

        optimal_idx = np.argmax(snr)
        optimal_noise = noise_levels[optimal_idx]
        ax_snr.plot(optimal_noise, snr[optimal_idx], "r*", markersize=15)
        ax_snr.annotate(
            f"Optimal noise: {optimal_noise:.4f}",
            xy=(optimal_noise, snr[optimal_idx]),
            xytext=(optimal_noise * 2, snr[optimal_idx] - 2),
            arrowprops=dict(facecolor="black", shrink=0.05, width=1.5, headwidth=8),
            fontsize=12,
        )

        trajectories = results["trajectories"]
        signals = results["signals"]
        stored_noise_indices = results["stored_noise_indices"]

        show_indices = [0, len(noise_levels) // 4, optimal_idx, len(noise_levels) - 1]
        show_traj_indices = []

        for idx in show_indices:
            closest = min(stored_noise_indices, key=lambda x: abs(x - idx))
            show_traj_indices.append(stored_noise_indices.index(closest))

        t_start = int(self.n_steps * 0.6)
        cycles_to_show = 20
        signal_freq = results["signal_freq"]
        t_end = min(self.n_steps, t_start + int(cycles_to_show / (signal_freq * self.dt)))

        for i, traj_idx in enumerate(show_traj_indices):
            actual_noise_idx = stored_noise_indices[traj_idx]
            D = noise_levels[actual_noise_idx]

            x = trajectories[traj_idx]
            signal = signals[traj_idx]

            row = 1 + i // 2
            col = i % 2
            ax = fig.add_subplot(gs[row, col])

            time_segment = self.time[t_start:t_end]
            ax.plot(time_segment, x[t_start:t_end], label="System State")
            ax.plot(time_segment, 3 * signal[t_start:t_end], label="Input Signal x3")

            stable_states = [np.sqrt(self.a / self.b), -np.sqrt(self.a / self.b)]
            for state in stable_states:
                ax.axhline(y=state, color="k", linestyle="--", alpha=0.3)

            ax.set_title(f"D = {D:.6f}, SNR = {snr[actual_noise_idx]:.2f} dB")
            ax.set_xlabel("Time")
            ax.set_ylabel("Amplitude")
            ax.legend(loc="upper right")
            ax.grid(True, alpha=0.3)

        optimal_traj_idx = stored_noise_indices.index(
            min(stored_noise_indices, key=lambda x: abs(x - optimal_idx))
        )
        x_optimal = trajectories[optimal_traj_idx]

        ax_psd = fig.add_subplot(gs[1:, 2])
        f, psd = periodogram(x_optimal, fs=1 / self.dt, scaling="density")

        cutoff = len(f) // 10
        ax_psd.semilogy(f[:cutoff], psd[:cutoff], linewidth=1.5)
        ax_psd.set_title("Power Spectral Density (Optimal Noise)")
        ax_psd.set_xlabel("Frequency")
        ax_psd.set_ylabel("PSD")
        ax_psd.grid(True)

        signal_idx = np.argmin(np.abs(f - signal_freq))
        ax_psd.plot(f[signal_idx], psd[signal_idx], "r*", markersize=10)
        ax_psd.annotate(
            f"Signal\nf = {signal_freq}",
            xy=(f[signal_idx], psd[signal_idx]),
            xytext=(f[signal_idx] * 1.3, psd[signal_idx]),
            arrowprops=dict(facecolor="black", shrink=0.05),
            fontsize=10,
        )

        plt.tight_layout(h_pad=2, w_pad=2)
        return fig

    def theoretical_snr(self, noise_levels, signal_amp):
        """
        Theoretical SNR from linear response / Kramers-rate style approximation.
        """
        a = self.a
        b = self.b
        delta_V = a**2 / (4 * b)

        r_k = np.zeros_like(noise_levels, dtype=float)

        for i, D in enumerate(noise_levels):
            if D > 0:
                r_k[i] = np.sqrt(a) / (2 * np.pi) * np.exp(-delta_V / D)

        snr_theory = signal_amp**2 * r_k / (2 * noise_levels)
        snr_theory = np.maximum(snr_theory, 1e-20)
        snr_db = 10 * np.log10(snr_theory)
        return snr_db

    def compare_with_theory(self, results):
        noise_levels = results["noise_levels"]
        snr_sim = results["snr"]
        snr_theory = self.theoretical_snr(noise_levels, results["signal_amp"])

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.semilogx(noise_levels, snr_sim, "o-", linewidth=2, label="Simulation")
        ax.semilogx(noise_levels, snr_theory, "--", linewidth=2, label="Theory")

        ax.set_xlabel("Noise Intensity (D)")
        ax.set_ylabel("SNR (dB)")
        ax.set_title("Stochastic Resonance: Simulation vs Theory")
        ax.grid(True)
        ax.legend()

        opt_idx_sim = np.argmax(snr_sim)
        opt_noise_sim = noise_levels[opt_idx_sim]

        valid_theory = np.isfinite(snr_theory) & ~np.isnan(snr_theory)
        if np.any(valid_theory):
            theory_vals = snr_theory[valid_theory]
            theory_noise = noise_levels[valid_theory]
            opt_idx_theory = np.argmax(theory_vals)
            opt_noise_theory = theory_noise[opt_idx_theory]

            ax.plot(opt_noise_sim, snr_sim[opt_idx_sim], "b*", markersize=10)
            ax.plot(opt_noise_theory, theory_vals[opt_idx_theory], "r*", markersize=10)

            ax.annotate(
                f"Optimal (sim): {opt_noise_sim:.4f}",
                xy=(opt_noise_sim, snr_sim[opt_idx_sim]),
                xytext=(opt_noise_sim * 2, snr_sim[opt_idx_sim] - 5),
                arrowprops=dict(facecolor="blue", shrink=0.05),
                fontsize=10,
            )

            ax.annotate(
                f"Optimal (theory): {opt_noise_theory:.4f}",
                xy=(opt_noise_theory, theory_vals[opt_idx_theory]),
                xytext=(opt_noise_theory * 2, theory_vals[opt_idx_theory] + 5),
                arrowprops=dict(facecolor="red", shrink=0.05),
                fontsize=10,
            )

        plt.tight_layout()
        return fig

    def create_phase_space_visualization(self, results):
        noise_levels = results["noise_levels"]
        trajectories = results["trajectories"]
        stored_noise_indices = results["stored_noise_indices"]

        opt_idx = np.argmax(results["snr"])
        closest_opt = min(stored_noise_indices, key=lambda x: abs(x - opt_idx))
        opt_traj_idx = stored_noise_indices.index(closest_opt)

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        traj_choices = [0, opt_traj_idx, len(trajectories) - 1]
        titles = ["Low Noise", "Optimal Noise", "High Noise"]

        for i, traj_idx in enumerate(traj_choices):
            actual_noise_idx = stored_noise_indices[traj_idx]
            D = noise_levels[actual_noise_idx]

            x = trajectories[traj_idx]
            v = np.zeros_like(x)
            v[1:] = (x[1:] - x[:-1]) / self.dt

            if len(x) > 10000:
                step = max(1, len(x) // 10000)
                axes[i].plot(x[::step], v[::step], "b.", alpha=0.3, markersize=1)
            else:
                axes[i].plot(x, v, "b.", alpha=0.3, markersize=1)

            stable_points = [np.sqrt(self.a / self.b), -np.sqrt(self.a / self.b)]
            for sp in stable_points:
                axes[i].plot(sp, 0, "ro", markersize=8)

            xx = np.linspace(-2, 2, 100)
            pot = self.potential(xx)
            pot_scaled = (pot - pot.min()) / (pot.max() - pot.min()) * 2 - 1
            axes[i].plot(xx, pot_scaled, "g-", alpha=0.5, linewidth=2)

            axes[i].set_title(f"{titles[i]}: D = {D:.6f}")
            axes[i].set_xlabel("Position (x)")
            axes[i].set_ylabel("Velocity (v)")
            axes[i].grid(True, alpha=0.3)
            axes[i].set_xlim(-2, 2)
            axes[i].set_ylim(-2, 2)

        plt.tight_layout()
        return fig

    def create_heatmap_visualization(self, signal_amp=0.1, noise_range=None, freq_range=None):
        if noise_range is None:
            noise_range = np.logspace(-2.5, 0.5, 15)
        if freq_range is None:
            freq_range = np.linspace(0.02, 0.2, 10)

        snr_matrix = np.zeros((len(freq_range), len(noise_range)))

        original_T = self.T
        original_time = self.time.copy()
        original_n_steps = self.n_steps

        try:
            for i, freq in enumerate(freq_range):
                for j, noise in enumerate(noise_range):
                    self.T = 200
                    self._update_time_grid()

                    x, _ = self.simulate_trajectory(signal_amp, freq, noise)
                    snr_matrix[i, j] = self.calculate_snr(x, freq)
        finally:
            self.T = original_T
            self.time = original_time
            self.n_steps = original_n_steps

        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(
            snr_matrix,
            aspect="auto",
            origin="lower",
            cmap="viridis",
            extent=[
                np.log10(noise_range[0]),
                np.log10(noise_range[-1]),
                freq_range[0],
                freq_range[-1],
            ],
        )

        cbar = fig.colorbar(im)
        cbar.set_label("SNR (dB)")

        ax.set_xlabel("Log10(Noise Intensity)")
        ax.set_ylabel("Signal Frequency")
        ax.set_title("Stochastic Resonance: SNR vs Noise and Frequency")

        log_ticks = np.linspace(np.log10(noise_range[0]), np.log10(noise_range[-1]), 5)
        ax.set_xticks(log_ticks)
        ax.set_xticklabels([f"{10**x:.3f}" for x in log_ticks])

        plt.tight_layout()
        return fig


if __name__ == "__main__":
    sim = StochasticResonanceSimulator(a=1.0, b=1.0)

    fig_dw = sim.visualize_double_well()
    fig_dw.savefig("double_well_potential.png", dpi=300, bbox_inches="tight")

    results = sim.run_full_analysis(
        signal_amp=0.1,
        signal_freq=0.1,
        noise_levels=np.logspace(-2.5, 0.8, 30),
    )

    fig_results = sim.visualize_results(results)
    fig_results.savefig("stochastic_resonance_results.png", dpi=300, bbox_inches="tight")

    fig_theory = sim.compare_with_theory(results)
    fig_theory.savefig("stochastic_resonance_theory_comparison.png", dpi=300, bbox_inches="tight")

    fig_phase = sim.create_phase_space_visualization(results)
    fig_phase.savefig("stochastic_resonance_phase_space.png", dpi=300, bbox_inches="tight")

    fig_heatmap = sim.create_heatmap_visualization(
        signal_amp=0.1,
        noise_range=np.logspace(-2.5, 0.5, 15),
        freq_range=np.linspace(0.02, 0.2, 10),
    )
    fig_heatmap.savefig("stochastic_resonance_heatmap.png", dpi=300, bbox_inches="tight")

    plt.show()