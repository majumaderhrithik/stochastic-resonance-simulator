import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.fft import fft, fftfreq
from scipy.signal import periodogram
import seaborn as sns
from matplotlib.gridspec import GridSpec

# Set the style for better visualizations
# Try to use seaborn styles if available, but handle potential errors
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except:
    try:
        plt.style.use('seaborn-whitegrid')  # For older versions
    except:
        pass  # Fall back to default style if neither is available

try:
    sns.set_context("notebook", font_scale=1.2)
except:
    pass  # Skip if seaborn is not available or doesn't support this

class StochasticResonanceSimulator:
    """
    A class to simulate and analyze stochastic resonance in a bistable system.
    """
    
    def __init__(self, a=1.0, b=1.0):
        """
        Initialize with parameters for the double-well potential V(x) = -a*x^2/2 + b*x^4/4
        """
        self.a = a  # Controls the barrier height
        self.b = b  # Controls the width of the wells
        
        # System parameters
        self.dt = 0.01  # Time step
        self.T = 500  # Total simulation time
        self.time = np.arange(0, self.T, self.dt)
        self.n_steps = len(self.time)
        
    def potential(self, x):
        """Calculate the double-well potential"""
        return -0.5 * self.a * x**2 + 0.25 * self.b * x**4
    
    def force(self, x):
        """Calculate the force from the potential"""
        return self.a * x - self.b * x**3
    
    def dynamics(self, x, t, signal_amp, signal_freq, D):
        """Define the system dynamics with periodic forcing and noise"""
        signal = signal_amp * np.sin(2 * np.pi * signal_freq * t)
        return self.force(x) + signal
    
    def simulate_trajectory(self, signal_amp, signal_freq, D):
        """
        Simulate the system trajectory with given parameters
        
        Parameters:
        - signal_amp: Amplitude of the periodic signal
        - signal_freq: Frequency of the periodic signal
        - D: Noise intensity (diffusion coefficient)
        
        Returns:
        - x: System state at each time point
        - signal: The input periodic signal
        """
        # Set random seed for reproducibility
        np.random.seed(42)
        
        # Initialize state array
        x = np.zeros(self.n_steps)
        x[0] = np.random.uniform(-1, 1)  # Random initial condition
        
        # Create signal array
        signal = signal_amp * np.sin(2 * np.pi * signal_freq * self.time)
        
        # Euler-Maruyama method for stochastic differential equation
        for i in range(1, self.n_steps):
            # Deterministic step
            deterministic = self.force(x[i-1]) + signal[i-1]
            
            # Stochastic step (Wiener process)
            stochastic = np.sqrt(2 * D * self.dt) * np.random.normal()
            
            # Update state
            x[i] = x[i-1] + deterministic * self.dt + stochastic
        
        return x, signal
    
    def calculate_snr(self, x, signal_freq):
        """Calculate signal-to-noise ratio using power spectral density"""
        # Calculate power spectral density
        f, psd = periodogram(x, fs=1/self.dt, window='hamming', scaling='density')
        
        # Find the peak at the signal frequency
        signal_idx = np.argmin(np.abs(f - signal_freq))
        
        # Calculate SNR: ratio of power at signal frequency to average noise power
        signal_power = psd[signal_idx]
        
        # Calculate noise power (excluding the signal peak and very low frequencies)
        noise_mask = (f > 0.01) & (np.abs(f - signal_freq) > 0.01)
        noise_power = np.mean(psd[noise_mask])
        
        # Return SNR in dB
        return 10 * np.log10(signal_power / noise_power)
    
    def run_full_analysis(self, signal_amp=0.1, signal_freq=0.1, noise_levels=None):
        """
        Run a full analysis of stochastic resonance for various noise levels
        
        Parameters:
        - signal_amp: Amplitude of the periodic signal
        - signal_freq: Frequency of the periodic signal
        - noise_levels: Array of noise intensities to analyze
        
        Returns:
        - results: Dictionary containing analysis results
        """
        if noise_levels is None:
            noise_levels = np.logspace(-3, 1, 20)  # Log-spaced noise levels
        
        # Initialize results dict
        results = {
            'noise_levels': noise_levels,
            'snr': np.zeros_like(noise_levels),
            'trajectories': [],
            'signals': [],
            'signal_amp': signal_amp,
            'signal_freq': signal_freq
        }
        
        # Run simulations for each noise level
        for i, D in enumerate(noise_levels):
            # Run simulation
            x, signal = self.simulate_trajectory(signal_amp, signal_freq, D)
            
            # Calculate SNR
            results['snr'][i] = self.calculate_snr(x, signal_freq)
            
            # Store trajectory and signal (for selected noise levels)
            if i % 5 == 0 or i == len(noise_levels) - 1:
                results['trajectories'].append(x)
                results['signals'].append(signal)
        
        return results

    def visualize_double_well(self):
        """Visualize the double-well potential"""
        x = np.linspace(-2, 2, 1000)
        potential = self.potential(x)
        force = self.force(x)
        
        fig, ax = plt.subplots(2, 1, figsize=(10, 8))
        
        # Plot potential
        ax[0].plot(x, potential, 'b-', linewidth=2)
        ax[0].set_xlabel('Position x')
        ax[0].set_ylabel('Potential V(x)')
        ax[0].set_title('Double-Well Potential')
        ax[0].grid(True)
        
        # Add markers for stable equilibria
        stable_points = [np.sqrt(self.a/self.b), -np.sqrt(self.a/self.b)]
        for sp in stable_points:
            ax[0].plot(sp, self.potential(sp), 'ro', markersize=8)
            
        # Plot force
        ax[1].plot(x, force, 'g-', linewidth=2)
        ax[1].set_xlabel('Position x')
        ax[1].set_ylabel('Force F(x)')
        ax[1].set_title('Force from Potential')
        ax[1].grid(True)
        
        # Mark zero-crossings of force (equilibria)
        ax[1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        for sp in stable_points:
            ax[1].plot(sp, 0, 'ro', markersize=8)
        ax[1].plot(0, 0, 'bo', markersize=8)  # Unstable equilibrium
        
        plt.tight_layout()
        plt.show()
    
    def visualize_results(self, results):
        """Create comprehensive visualizations of the simulation results"""
        noise_levels = results['noise_levels']
        snr = results['snr']
        
        # Create figure with GridSpec for complex layout
        fig = plt.figure(figsize=(18, 14))
        gs = GridSpec(3, 3, figure=fig)
        
        # 1. Plot SNR vs. noise intensity (main stochastic resonance curve)
        ax_snr = fig.add_subplot(gs[0, :])
        ax_snr.semilogx(noise_levels, snr, 'o-', linewidth=2)
        ax_snr.set_xlabel('Noise Intensity (D)')
        ax_snr.set_ylabel('SNR (dB)')
        ax_snr.set_title('Stochastic Resonance: Signal-to-Noise Ratio vs. Noise Intensity')
        ax_snr.grid(True)
        
        # Find optimal noise level
        optimal_idx = np.argmax(snr)
        optimal_noise = noise_levels[optimal_idx]
        ax_snr.plot(optimal_noise, snr[optimal_idx], 'r*', markersize=15)
        ax_snr.annotate(f'Optimal noise: {optimal_noise:.4f}',
                       xy=(optimal_noise, snr[optimal_idx]),
                       xytext=(optimal_noise*2, snr[optimal_idx]-2),
                       arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=8),
                       fontsize=12)
        
        # 2. Plot trajectories and signals for selected noise levels
        show_indices = [0, len(noise_levels)//4, optimal_idx, -1]  # Show specific noise levels
        trajectories = results['trajectories']
        signals = results['signals']
        
        # Determine indices for the trajectories we've stored
        traj_noise_indices = list(range(0, len(noise_levels), 5)) + [len(noise_levels)-1]
        traj_noise_indices = sorted(list(set(traj_noise_indices)))  # Remove duplicates
        
        # Map show_indices to the closest available trajectory indices
        show_traj_indices = []
        for idx in show_indices:
            closest = min(traj_noise_indices, key=lambda x: abs(x-idx))
            show_traj_indices.append(traj_noise_indices.index(closest))
        
        # Time segment to visualize (avoid showing the entire long simulation)
        t_start = int(self.n_steps * 0.6)  # Show latter part of simulation
        t_end = t_start + int(20 / (results['signal_freq'] * self.dt))  # Show ~20 cycles
        
        # Create subplots for each noise level
        for i, traj_idx in enumerate(show_traj_indices):
            actual_noise_idx = traj_noise_indices[traj_idx]
            D = noise_levels[actual_noise_idx]
            
            # Get trajectory and signal
            x = trajectories[traj_idx]
            signal = signals[traj_idx]
            
            # Create subplot
            row = 1 + i // 2
            col = i % 2
            ax = fig.add_subplot(gs[row, col])
            
            # Plot trajectory and signal
            time_segment = self.time[t_start:t_end]
            ax.plot(time_segment, x[t_start:t_end], 'b-', label='System State')
            ax.plot(time_segment, signal[t_start:t_end]*3, 'r-', label='Input Signal (amplified for visibility)')
            
            # Add horizontal lines for stable states
            stable_states = [np.sqrt(self.a/self.b), -np.sqrt(self.a/self.b)]
            for state in stable_states:
                ax.axhline(y=state, color='k', linestyle='--', alpha=0.3)
            
            ax.set_title(f'Noise Intensity D = {D:.6f}, SNR = {snr[actual_noise_idx]:.2f} dB')
            ax.set_xlabel('Time')
            ax.set_ylabel('Amplitude')
            ax.legend(loc='upper right')
            ax.grid(True, alpha=0.3)
        
        # 3. Power spectral density plot for optimal noise
        # Find the optimal trajectory
        optimal_traj_idx = traj_noise_indices.index(min(traj_noise_indices, key=lambda x: abs(x-optimal_idx)))
        x_optimal = trajectories[optimal_traj_idx]
        
        # Calculate PSD
        ax_psd = fig.add_subplot(gs[1:, 2])
        f, psd = periodogram(x_optimal, fs=1/self.dt, scaling='density')
        
        # Plot PSD
        ax_psd.semilogy(f[:int(len(f)/10)], psd[:int(len(f)/10)], 'g-', linewidth=1.5)
        ax_psd.set_title('Power Spectral Density (Optimal Noise)')
        ax_psd.set_xlabel('Frequency')
        ax_psd.set_ylabel('PSD')
        ax_psd.grid(True)
        
        # Mark the signal frequency
        signal_freq = results['signal_freq']
        signal_idx = np.argmin(np.abs(f - signal_freq))
        ax_psd.plot(f[signal_idx], psd[signal_idx], 'r*', markersize=10)
        ax_psd.annotate(f'Signal\nf = {signal_freq}',
                       xy=(f[signal_idx], psd[signal_idx]),
                       xytext=(f[signal_idx]*1.3, psd[signal_idx]),
                       arrowprops=dict(facecolor='black', shrink=0.05),
                       fontsize=10)
        
        plt.tight_layout(h_pad=2, w_pad=2)
        return fig
    
    def theoretical_snr(self, noise_levels, signal_amp):
        """
        Calculate theoretical SNR according to linear response theory for small signals
        """
        # Parameters for the double-well potential
        a = self.a
        b = self.b
        
        # Barrier height
        delta_V = a**2 / (4 * b)
        
        # Kramer's rate
        r_k = np.zeros_like(noise_levels)
        for i, D in enumerate(noise_levels):
            if D > 0:  # Avoid division by zero
                r_k[i] = np.sqrt(a) / (2 * np.pi) * np.exp(-delta_V / D)
        
        # Theoretical SNR (proportional to signal amplitude squared and Kramer's rate)
        snr_theory = signal_amp**2 * r_k / (2 * D)
        
        # Convert to dB
        snr_db = 10 * np.log10(snr_theory)
        
        return snr_db
    
    def compare_with_theory(self, results):
        """Compare simulation results with theoretical predictions"""
        noise_levels = results['noise_levels']
        snr_sim = results['snr']
        
        # Calculate theoretical SNR
        snr_theory = self.theoretical_snr(noise_levels, results['signal_amp'])
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot simulation and theoretical results
        ax.semilogx(noise_levels, snr_sim, 'bo-', linewidth=2, label='Simulation')
        ax.semilogx(noise_levels, snr_theory, 'r--', linewidth=2, label='Theory')
        
        # Add labels and title
        ax.set_xlabel('Noise Intensity (D)')
        ax.set_ylabel('SNR (dB)')
        ax.set_title('Stochastic Resonance: Simulation vs. Theory')
        ax.grid(True)
        ax.legend()
        
        # Find optimal noise levels
        opt_idx_sim = np.argmax(snr_sim)
        opt_noise_sim = noise_levels[opt_idx_sim]
        
        # For theory, handle the case where theoretical SNR might be NaN or infinite
        valid_theory = ~np.isnan(snr_theory) & np.isfinite(snr_theory)
        if np.any(valid_theory):
            opt_idx_theory = np.argmax(snr_theory[valid_theory])
            opt_noise_theory = noise_levels[valid_theory][opt_idx_theory]
            
            # Mark optimal points
            ax.plot(opt_noise_sim, snr_sim[opt_idx_sim], 'b*', markersize=10)
            ax.plot(opt_noise_theory, snr_theory[valid_theory][opt_idx_theory], 'r*', markersize=10)
            
            # Add annotations
            ax.annotate(f'Optimal (sim): {opt_noise_sim:.4f}',
                      xy=(opt_noise_sim, snr_sim[opt_idx_sim]),
                      xytext=(opt_noise_sim*2, snr_sim[opt_idx_sim]-5),
                      arrowprops=dict(facecolor='blue', shrink=0.05),
                      fontsize=10)
            
            ax.annotate(f'Optimal (theory): {opt_noise_theory:.4f}',
                      xy=(opt_noise_theory, snr_theory[valid_theory][opt_idx_theory]),
                      xytext=(opt_noise_theory*2, snr_theory[valid_theory][opt_idx_theory]+5),
                      arrowprops=dict(facecolor='red', shrink=0.05),
                      fontsize=10)
        
        plt.tight_layout()
        return fig
    
    def create_phase_space_visualization(self, results):
        """
        Create a phase space visualization showing how the system behaves
        under different noise conditions
        """
        # Get trajectories for different noise levels
        noise_levels = results['noise_levels']
        trajectories = results['trajectories']
        traj_noise_indices = list(range(0, len(noise_levels), 5)) + [len(noise_levels)-1]
        traj_noise_indices = sorted(list(set(traj_noise_indices)))  # Remove duplicates
        
        # Find optimal noise level
        opt_idx = np.argmax(results['snr'])
        closest_opt_traj = min(traj_noise_indices, key=lambda x: abs(x-opt_idx))
        opt_traj_idx = traj_noise_indices.index(closest_opt_traj)
        
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Select noise levels: low, optimal, high
        noise_indices = [0, opt_traj_idx, -1]
        titles = ['Low Noise', 'Optimal Noise', 'High Noise']
        
        # Create phase space plots
        for i, idx in enumerate(noise_indices):
            traj_idx = idx
            actual_noise_idx = traj_noise_indices[traj_idx]
            D = noise_levels[actual_noise_idx]
            
            # Get trajectory
            x = trajectories[traj_idx]
            
            # Calculate velocity (derivative)
            v = np.zeros_like(x)
            v[1:] = (x[1:] - x[:-1]) / self.dt
            
            # Create phase space plot - use a reduced dataset to avoid memory issues
            # Sample only a fraction of the points for very large datasets
            if len(x) > 10000:
                step = len(x) // 10000
                axes[i].plot(x[::step], v[::step], 'b.', alpha=0.3, markersize=1)
            else:
                axes[i].plot(x, v, 'b.', alpha=0.3, markersize=1)
            
            # Mark stable points
            stable_points = [np.sqrt(self.a/self.b), -np.sqrt(self.a/self.b)]
            for sp in stable_points:
                axes[i].plot(sp, 0, 'ro', markersize=8)
            
            # Plot potential in the background
            xx = np.linspace(-2, 2, 100)
            pot = self.potential(xx)
            pot_scaled = (pot - pot.min()) / (pot.max() - pot.min()) * 2 - 1  # Scale to [-1, 1]
            axes[i].plot(xx, pot_scaled, 'g-', alpha=0.5, linewidth=2)
            
            axes[i].set_title(f'{titles[i]}: D = {D:.6f}')
            axes[i].set_xlabel('Position (x)')
            axes[i].set_ylabel('Velocity (v)')
            axes[i].grid(True, alpha=0.3)
            axes[i].set_xlim(-2, 2)
            axes[i].set_ylim(-2, 2)
        
        plt.tight_layout()
        return fig
    
    def create_heatmap_visualization(self, signal_amp=0.1, noise_range=None, freq_range=None):
        """
        Create a heatmap showing SNR as a function of both noise level and signal frequency
        """
        # Define ranges if not provided
        if noise_range is None:
            noise_range = np.logspace(-2.5, 0.5, 15)  # 15 noise levels
        if freq_range is None:
            freq_range = np.linspace(0.02, 0.2, 10)   # 10 frequencies
        
        # Initialize SNR matrix
        snr_matrix = np.zeros((len(freq_range), len(noise_range)))
        
        # Run simulations for each combination
        for i, freq in enumerate(freq_range):
            for j, noise in enumerate(noise_range):
                # Run a shorter simulation for speed
                original_T = self.T
                self.T = 200  # Shorter simulation
                self.time = np.arange(0, self.T, self.dt)
                self.n_steps = len(self.time)
                
                # Run simulation
                x, _ = self.simulate_trajectory(signal_amp, freq, noise)
                
                # Calculate SNR
                snr_matrix[i, j] = self.calculate_snr(x, freq)
                
                # Restore original simulation length
                self.T = original_T
                self.time = np.arange(0, self.T, self.dt)
                self.n_steps = len(self.time)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Create heatmap
        im = ax.imshow(
            snr_matrix, 
            aspect='auto', 
            origin='lower',
            cmap='viridis',
            extent=[np.log10(noise_range[0]), np.log10(noise_range[-1]), 
                   freq_range[0], freq_range[-1]]
        )
        
        # Add colorbar
        cbar = fig.colorbar(im)
        cbar.set_label('SNR (dB)')
        
        # Add labels and title
        ax.set_xlabel('Log10(Noise Intensity)')
        ax.set_ylabel('Signal Frequency')
        ax.set_title('Stochastic Resonance: SNR vs. Noise and Frequency')
        
        # Create custom x-ticks for better readability
        log_ticks = np.linspace(np.log10(noise_range[0]), np.log10(noise_range[-1]), 5)
        ax.set_xticks(log_ticks)
        ax.set_xticklabels([f'{10**x:.3f}' for x in log_ticks])
        
        plt.tight_layout()
        return fig

# Run a comprehensive analysis and create visualizations
if __name__ == "__main__":
    # Create simulator
    sim = StochasticResonanceSimulator(a=1.0, b=1.0)
    
    # Show double-well potential
    sim.visualize_double_well()
    
    # Run simulations with various noise levels
    results = sim.run_full_analysis(
        signal_amp=0.1,      # Weak signal amplitude
        signal_freq=0.1,     # Signal frequency
        noise_levels=np.logspace(-2.5, 0.8, 30)  # Range of noise intensities
    )
    
    # Create and display visualizations
    fig_results = sim.visualize_results(results)
    plt.savefig('stochastic_resonance_results.png', dpi=300, bbox_inches='tight')
    
    # Compare with theory
    fig_theory = sim.compare_with_theory(results)
    plt.savefig('stochastic_resonance_theory_comparison.png', dpi=300, bbox_inches='tight')
    
    # Create phase space visualization
    fig_phase = sim.create_phase_space_visualization(results)
    plt.savefig('stochastic_resonance_phase_space.png', dpi=300, bbox_inches='tight')
    
    # Create heatmap visualization
    fig_heatmap = sim.create_heatmap_visualization(
        signal_amp=0.1,
        noise_range=np.logspace(-2.5, 0.5, 15),
        freq_range=np.linspace(0.02, 0.2, 10)
    )
    plt.savefig('stochastic_resonance_heatmap.png', dpi=300, bbox_inches='tight')
    
    plt.show()