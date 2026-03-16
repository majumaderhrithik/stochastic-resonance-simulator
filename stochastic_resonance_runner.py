from stochastic_resonance_simulation import StochasticResonanceSimulator
import matplotlib.pyplot as plt
import numpy as np

# Create simulator with customizable parameters
# a = 1.0, b = 1.0 creates a standard double-well potential
sim = StochasticResonanceSimulator(a=1.0, b=1.0)

print("Running Stochastic Resonance Analysis...")

# Step 1: Visualize the double-well potential
print("Visualizing double-well potential...")
sim.visualize_double_well()

# Step 2: Run simulations with various noise levels
print("Running simulations across multiple noise levels...")
results = sim.run_full_analysis(
    signal_amp=0.1,      # Weak signal amplitude
    signal_freq=0.1,     # Signal frequency
    noise_levels=np.logspace(-2.5, 0.8, 20)  # Reduced number of noise intensities for faster computation
)

# Step 3: Create and display comprehensive visualizations
print("Creating main results visualization...")
fig_results = sim.visualize_results(results)
plt.savefig('stochastic_resonance_results.png', dpi=300, bbox_inches='tight')
plt.close(fig_results)

# Step 4: Compare with theoretical predictions
print("Comparing simulation with theoretical predictions...")
fig_theory = sim.compare_with_theory(results)
plt.savefig('stochastic_resonance_theory_comparison.png', dpi=300, bbox_inches='tight')
plt.close(fig_theory)

# Step 5: Create phase space visualization
print("Creating phase space visualization...")
fig_phase = sim.create_phase_space_visualization(results)
plt.savefig('stochastic_resonance_phase_space.png', dpi=300, bbox_inches='tight')
plt.close(fig_phase)

# Step 6: Create heatmap showing SNR as function of noise and frequency
print("Creating SNR heatmap visualization...")
fig_heatmap = sim.create_heatmap_visualization(
    signal_amp=0.1,
    noise_range=np.logspace(-2.5, 0.5, 10),  # Reduced from 15 to 10
    freq_range=np.linspace(0.02, 0.2, 8)     # Reduced from 10 to 8
)
plt.savefig('stochastic_resonance_heatmap.png', dpi=300, bbox_inches='tight')
plt.close(fig_heatmap)

print("Analysis complete! All visualizations have been saved.")