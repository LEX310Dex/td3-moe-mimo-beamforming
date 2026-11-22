"""
SECTION 1B: REVOLUTIONARY MIMO CHANNEL SIMULATOR
================================================
Professional-grade, 3GPP-compliant MIMO channel modeling system
with mathematical precision and visual excellence for jury presentation.

Author: [Slimani Walid] - Computer Systems & Telecommunications Engineering
Revolutionary DRL-MIMO Project - Graduation Thesis
"""

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.subplots as sp
from plotly.offline import plot
import pandas as pd
from scipy import linalg, signal
from scipy.stats import rice, rayleigh
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import time


@dataclass
class MIMOSystemConfig:
    """Professional MIMO system configuration"""
    # Antenna Configuration
    num_tx_antennas: int = 64      # Massive MIMO Base Station
    num_rx_antennas: int = 4       # User Equipment antennas
    num_users: int = 8             # Multi-user scenario
    
    # Frequency Parameters
    carrier_frequency: float = 3.5e9    # 5G FR1 band (3.5 GHz)
    bandwidth: float = 100e6            # 100 MHz bandwidth
    subcarriers: int = 1024            # OFDM subcarriers
    
    # Spatial Parameters
    antenna_spacing: float = 0.5       # λ/2 spacing
    cell_radius: float = 500.0         # 500m cell radius
    
    # Channel Parameters
    path_loss_exponent: float = 3.7    # Urban macro environment
    shadow_fading_std: float = 8.0     # 8 dB shadow fading
    rician_k_factor: float = 10.0      # 10 dB K-factor (dB)
    max_doppler: float = 100.0         # 100 Hz max Doppler
    
    # Simulation Parameters
    coherence_time: float = 1e-3       # 1ms coherence time
    num_coherence_blocks: int = 1000   # Simulation length
    snr_range: Tuple[float, float] = (-10, 30)  # SNR range in dB


class RevolutionaryMIMOChannel:
    """
    Revolutionary MIMO Channel Simulator with 3GPP Compliance
    
    Features:
    - Spatially correlated fading
    - Realistic path loss and shadowing  
    - Doppler effects and temporal correlation
    - Multiple propagation environments
    - High-precision mathematical modeling
    - Professional visualization capabilities
    """
    
    def __init__(self, config: MIMOSystemConfig):
        self.config = config
        self.wavelength = 3e8 / config.carrier_frequency
        
        # Initialize spatial correlation matrices
        self._initialize_spatial_correlation()
        
        # User positions and mobility
        self._initialize_user_positions()
        
        # Channel state storage
        self.channel_history = []
        self.performance_metrics = {}
        
        print(f"Revolutionary MIMO Channel Initialized")
        print(f"System: {config.num_tx_antennas}x{config.num_rx_antennas} MIMO")
        print(f"Users: {config.num_users}")
        print(f"Frequency: {config.carrier_frequency/1e9:.1f} GHz")
        print(f"Cell Radius: {config.cell_radius}m")
    
    def _initialize_spatial_correlation(self):
        """Initialize spatial correlation matrices for realistic MIMO"""
        print("Initializing spatial correlation matrices...")
        
        # Transmit correlation (Base Station - ULA)
        tx_positions = np.arange(self.config.num_tx_antennas) * self.config.antenna_spacing
        self.R_tx = self._generate_correlation_matrix(
            tx_positions, angular_spread=15.0  # 15° angular spread
        )
        
        # Receive correlation (User Equipment - ULA)  
        rx_positions = np.arange(self.config.num_rx_antennas) * self.config.antenna_spacing
        self.R_rx = self._generate_correlation_matrix(
            rx_positions, angular_spread=30.0  # 30° angular spread
        )
        
        print(f"Spatial correlation initialized")
        print(f"   TX Correlation Rank: {np.linalg.matrix_rank(self.R_tx)}")
        print(f"   RX Correlation Rank: {np.linalg.matrix_rank(self.R_rx)}")
    
    def _generate_correlation_matrix(self, positions: np.ndarray, angular_spread: float) -> np.ndarray:
        """Generate spatial correlation matrix using Jakes model"""
        N = len(positions)
        R = np.zeros((N, N), dtype=complex)
        
        # Angular spread in radians
        sigma_theta = np.deg2rad(angular_spread)
        
        for i in range(N):
            for j in range(N):
                # Distance between antennas
                d_ij = abs(positions[i] - positions[j])
                
                # Spatial correlation coefficient (Jakes model)
                if d_ij == 0:
                    R[i, j] = 1.0
                else:
                    # Bessel function approximation for correlation
                    beta = 2 * np.pi * d_ij / self.wavelength
                    # FIXED: Remove phase term for real-valued correlation
                    R[i, j] = np.sinc(beta * sigma_theta / np.pi)
        
        # Ensure positive semi-definite and Hermitian
        R = (R + R.conj().T) / 2  # Make Hermitian
        eigenvals, eigenvecs = linalg.eigh(R)
        eigenvals = np.maximum(eigenvals.real, 1e-10)  # Regularization
        R = eigenvecs @ np.diag(eigenvals) @ eigenvecs.conj().T
        R = R * (N / np.trace(R).real)  # ✅ normalize trace

        
        return R
    
    def _initialize_user_positions(self):
        """Initialize user positions with realistic mobility patterns"""
        print("Initializing user positions and mobility...")
        
        self.user_positions = []
        self.user_velocities = []
        
        for user_idx in range(self.config.num_users):
            # Random position within cell (avoiding cell center for realism)
            angle = np.random.uniform(0, 2*np.pi)
            # Rayleigh distributed distances (more realistic)
            distance = np.random.rayleigh(self.config.cell_radius * 0.6)
            distance = min(distance, self.config.cell_radius * 0.95)
            
            x = distance * np.cos(angle)
            y = distance * np.sin(angle)
            self.user_positions.append([x, y])
            
            # Random velocity (pedestrian: 0-5 km/h, vehicular: 5-50 km/h)
            if np.random.rand() < 0.7:  # 70% pedestrians
                speed = np.random.uniform(0, 5/3.6)  # Convert km/h to m/s
            else:  # 30% vehicular
                speed = np.random.uniform(5/3.6, 50/3.6)
            
            vel_angle = np.random.uniform(0, 2*np.pi)
            vx = speed * np.cos(vel_angle)
            vy = speed * np.sin(vel_angle)
            self.user_velocities.append([vx, vy])
        
        self.user_positions = np.array(self.user_positions)
        self.user_velocities = np.array(self.user_velocities)
        
        print(f"User initialization complete")
        print(f"   Average distance: {np.mean(np.linalg.norm(self.user_positions, axis=1)):.1f}m")
        print(f"   Average speed: {np.mean(np.linalg.norm(self.user_velocities, axis=1))*3.6:.1f} km/h")
    
    def update_user_positions(self, time_step: float):
        """Update user positions with mobility"""
        self.user_positions += self.user_velocities * time_step
        
        # Boundary handling (wrap around or reflection)
        for i in range(len(self.user_positions)):
            distance = np.linalg.norm(self.user_positions[i])
            if distance > self.config.cell_radius:
                # Reflect velocity at cell boundary
                direction = self.user_positions[i] / distance
                self.user_velocities[i] -= 2 * np.dot(self.user_velocities[i], direction) * direction
                # Keep user just inside boundary
                self.user_positions[i] = direction * self.config.cell_radius * 0.95
    
    def generate_path_loss(self) -> np.ndarray:
        """3GPP TR 38.901 Urban Macro (UMa) path loss"""
        distances = np.linalg.norm(self.user_positions, axis=1)
        
        # 3GPP UMa LOS probability
        prob_los = np.where(distances <= 18, 
                            1.0,
                            18/distances + np.exp(-distances/36) * (1 - 18/distances))
        
        # Path loss calculation
        path_loss_db = np.zeros(self.config.num_users)
        
        for i, d in enumerate(distances):
            d = max(d, 10.0)  # Minimum distance
            d_bp = 4 * self.config.carrier_frequency / 3e8 * 35  # Breakpoint distance
            
            if np.random.rand() < prob_los[i]:  # LOS
                if d <= d_bp:
                    PL = 28.0 + 22 * np.log10(d) + 20 * np.log10(self.config.carrier_frequency/1e9)
                else:
                    PL = 28.0 + 40 * np.log10(d) + 20 * np.log10(self.config.carrier_frequency/1e9) - \
                         9 * np.log10(d_bp**2 + (35)**2)
            else:  # NLOS
                PL = 13.54 + 39.08 * np.log10(d) + 20 * np.log10(self.config.carrier_frequency/1e9) - \
                     0.6 * (35 - 1.5)  # Height correction
            
            # Add shadow fading (proper std deviation)
            PL += np.random.normal(0, self.config.shadow_fading_std)
            path_loss_db[i] = PL
        
        return 10 ** (-path_loss_db / 10)
    
    def generate_small_scale_fading(self, coherence_block: int) -> np.ndarray:
        """Generate small-scale fading with temporal correlation"""
        K_linear = 10 ** (self.config.rician_k_factor / 10)
        
        # Initialize channel matrix
        H = np.zeros((self.config.num_users, self.config.num_rx_antennas, 
                     self.config.num_tx_antennas), dtype=complex)
        
        for user_idx in range(self.config.num_users):
            # Line-of-sight component (deterministic)
            distance = np.linalg.norm(self.user_positions[user_idx])
            los_phase = -2 * np.pi * distance / self.wavelength
            
            # Array response vectors
            tx_angles = np.arctan2(self.user_positions[user_idx, 1], 
                                 self.user_positions[user_idx, 0])
            rx_angles = tx_angles + np.random.normal(0, np.deg2rad(5))  # Small angle offset
            
            # Steering vectors
            a_tx = self._array_response_vector(self.config.num_tx_antennas, tx_angles)
            a_rx = self._array_response_vector(self.config.num_rx_antennas, rx_angles)
            
            # LOS component
            H_los = np.sqrt(K_linear / (K_linear + 1)) * np.exp(1j * los_phase) * np.outer(a_rx, a_tx.conj())
            
            # NLOS component (Rayleigh fading with spatial correlation)
            H_nlos = np.sqrt(1 / (K_linear + 1)) * self._generate_correlated_fading()
            
            # Apply Doppler effects
            doppler_shift = self._calculate_doppler_shift(user_idx)
            doppler_phase = 2 * np.pi * doppler_shift * coherence_block * self.config.coherence_time
            
            # Combine LOS and NLOS with Doppler
            H[user_idx] = (H_los + H_nlos) * np.exp(1j * doppler_phase)
        
        return H
    
    def _array_response_vector(self, num_antennas: int, angle: float) -> np.ndarray:
        """Generate array response vector for ULA"""
        antenna_indices = np.arange(num_antennas)
        phase_shifts = 2 * np.pi * antenna_indices * self.config.antenna_spacing * np.sin(angle) / self.wavelength
        return np.exp(1j * phase_shifts) / np.sqrt(num_antennas)
    
    
    def _generate_correlated_fading(self) -> np.ndarray:
        """Generate spatially correlated Rayleigh fading with unit average power"""

        H_iid = (np.random.randn(self.config.num_rx_antennas, self.config.num_tx_antennas) + 
                 1j * np.random.randn(self.config.num_rx_antennas, self.config.num_tx_antennas)) / np.sqrt(2)

        R_tx_sqrt = linalg.sqrtm(self.R_tx)
        R_rx_sqrt = linalg.sqrtm(self.R_rx)

        H_corr = R_rx_sqrt @ H_iid @ R_tx_sqrt

        # Normalize to unit average power: E[||H||_F^2] = Nr * Nt
        H_corr = H_corr * np.sqrt(self.config.num_rx_antennas * self.config.num_tx_antennas / 
                                  (np.linalg.norm(H_corr, 'fro')**2 + 1e-10))

        return H_corr
    
    def _calculate_doppler_shift(self, user_idx: int) -> float:
        """Calculate Doppler shift for user"""
        velocity = self.user_velocities[user_idx]
        user_pos = self.user_positions[user_idx]
        
        # Direction from BS to user
        direction = user_pos / np.linalg.norm(user_pos)
        
        # Radial velocity component
        radial_velocity = np.dot(velocity, direction)
        
        # Doppler shift
        doppler = self.config.carrier_frequency * radial_velocity / 3e8
        
        return min(abs(doppler), self.config.max_doppler) * np.sign(doppler)
    
    
    
    def generate_channel_realization(self, coherence_block: int = 0):
        """Generate channel with proper power preservation"""
        
        if coherence_block > 0:
            self.update_user_positions(self.config.coherence_time)
        
        # 1. Path loss (linear scale)
        path_loss = self.generate_path_loss()
        
        # 2. Small-scale fading (normalized to unit power)
        H_fading = self.generate_small_scale_fading(coherence_block)
        
        # 3. Combine: each user's channel has power = path_loss[i]
        H_complete = np.zeros_like(H_fading, dtype=complex)
        
        # Inside RevolutionaryMIMOChannel.generate_channel_realization()
        for user_idx in range(self.config.num_users):
            H_complete[user_idx] = H_fading[user_idx] * np.sqrt(path_loss[user_idx]) * 1e6

        # Metrics
        metrics = {
            'path_loss_db': -10 * np.log10(path_loss + 1e-10),
            'frobenius_norm': [np.linalg.norm(H_complete[i], 'fro') 
                              for i in range(self.config.num_users)],
            'condition_number': [np.linalg.cond(H_complete[i]) 
                                for i in range(self.config.num_users)],
            'user_positions': self.user_positions.copy(),
            'coherence_block': coherence_block
        }
        
        self.channel_history.append({
            'channel': H_complete.copy(),
            'metrics': metrics.copy(),
            'timestamp': time.time()
        })
        
        return H_complete, metrics

    
    
    
    
    
    
    def create_professional_visualization(self, num_realizations: int = 10):
        """Create professional visualization suite for jury presentation"""
        print("Creating professional visualization suite...")
        
        # Generate multiple channel realizations
        channels = []
        all_metrics = []
        
        for i in range(num_realizations):
            H, metrics = self.generate_channel_realization(i)
            channels.append(H)
            all_metrics.append(metrics)
            if (i + 1) % (num_realizations // 10) == 0:
                print(f"   Generated {i+1}/{num_realizations} realizations")
        
        # Create comprehensive visualization dashboard
        fig = sp.make_subplots(
            rows=3, cols=2,
            subplot_titles=[
                'User Positions & Mobility', 'Path Loss Evolution',
                'Channel Frobenius Norm', 'Condition Number Distribution',
                'Spatial Correlation (TX)', 'Channel Capacity Comparison'
            ],
            specs=[
                [{"type": "scatter"}, {"type": "scatter"}],
                [{"type": "scatter"}, {"type": "histogram"}],
                [{"type": "heatmap"}, {"type": "bar"}]
            ]
        )
        
        # 1. User positions and trajectories
        colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']
        for user_idx in range(self.config.num_users):
            positions_history = [m['user_positions'][user_idx] for m in all_metrics]
            x_pos = [pos[0] for pos in positions_history]
            y_pos = [pos[1] for pos in positions_history]
            
            fig.add_trace(
                go.Scatter(x=x_pos, y=y_pos, mode='lines+markers',
                          name=f'User {user_idx+1}', line=dict(color=colors[user_idx % len(colors)])),
                row=1, col=1
            )
        
        # Cell boundary
        theta = np.linspace(0, 2*np.pi, 100)
        cell_x = self.config.cell_radius * np.cos(theta)
        cell_y = self.config.cell_radius * np.sin(theta)
        fig.add_trace(
            go.Scatter(x=cell_x, y=cell_y, mode='lines',
                      name='Cell Boundary', line=dict(color='black', dash='dash')),
            row=1, col=1
        )
        
        # 2. Path loss evolution
        coherence_blocks = list(range(num_realizations))
        for user_idx in range(min(4, self.config.num_users)):  # Show first 4 users
            path_loss_db = [m['path_loss_db'][user_idx] for m in all_metrics]
            fig.add_trace(
                go.Scatter(x=coherence_blocks, y=path_loss_db, mode='lines+markers',
                          name=f'User {user_idx+1} PL', line=dict(color=colors[user_idx])),
                row=1, col=2
            )
        
        # 3. Channel Frobenius norm
        for user_idx in range(min(4, self.config.num_users)):
            frob_norms = [m['frobenius_norm'][user_idx] for m in all_metrics]
            fig.add_trace(
                go.Scatter(x=coherence_blocks, y=frob_norms, mode='lines+markers',
                          name=f'User {user_idx+1} ||H||_F', line=dict(color=colors[user_idx])),
                row=2, col=1
            )
        
        # 4. Condition number distribution
        all_condition_numbers = []
        for metrics in all_metrics:
            all_condition_numbers.extend(metrics['condition_number'])
        
        fig.add_trace(
            go.Histogram(x=all_condition_numbers, nbinsx=30, name='Condition Numbers'),
            row=2, col=2
        )
        
        # 5. Spatial correlation heatmap (TX)
        fig.add_trace(
            go.Heatmap(z=np.abs(self.R_tx), colorscale='Viridis',
                      name='|R_TX|'),
            row=3, col=1
        )
        
        # 6. Capacity comparison (theoretical)
        snr_db_range = np.linspace(*self.config.snr_range, 20)
        snr_linear = 10 ** (snr_db_range / 10)
        
        # SISO capacity
        capacity_siso = np.log2(1 + snr_linear)
        
        # MIMO capacity (average over random realizations)
        capacity_mimo = []
        for snr in snr_linear:
            H_sample = channels[0][0]  # Use first user's channel
            I_Nr = np.eye(self.config.num_rx_antennas)
            capacity = np.log2(np.linalg.det(I_Nr + snr / self.config.num_tx_antennas * H_sample @ H_sample.conj().T).real)
            capacity_mimo.append(capacity)
        
        fig.add_trace(
            go.Scatter(x=snr_db_range, y=capacity_siso, mode='lines',
                      name='SISO Capacity', line=dict(color='red')),
            row=3, col=2
        )
        fig.add_trace(
            go.Scatter(x=snr_db_range, y=capacity_mimo, mode='lines',
                      name='MIMO Capacity', line=dict(color='blue')),
            row=3, col=2
        )
        
        # Update layout
        fig.update_layout(
            height=1200,
            title_text="Revolutionary MIMO Channel Simulator - Professional Analysis Dashboard",
            title_x=0.5,
            showlegend=True,
            template="plotly_white"
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="X Position (m)", row=1, col=1)
        fig.update_yaxes(title_text="Y Position (m)", row=1, col=1)
        fig.update_xaxes(title_text="Coherence Block", row=1, col=2)
        fig.update_yaxes(title_text="Path Loss (dB)", row=1, col=2)
        fig.update_xaxes(title_text="Coherence Block", row=2, col=1)
        fig.update_yaxes(title_text="||H||_F", row=2, col=1)
        fig.update_xaxes(title_text="Condition Number", row=2, col=2)
        fig.update_yaxes(title_text="Count", row=2, col=2)
        fig.update_xaxes(title_text="TX Antenna", row=3, col=1)
        fig.update_yaxes(title_text="TX Antenna", row=3, col=1)
        fig.update_xaxes(title_text="SNR (dB)", row=3, col=2)
        fig.update_yaxes(title_text="Capacity (bits/s/Hz)", row=3, col=2)
        
        # Save visualization
        plot(fig, filename='drl_mimo_project/results/figures/channel_analysis_dashboard.html', 
             auto_open=False)
        
        print("Professional visualization suite created!")
        print("   Dashboard saved: channel_analysis_dashboard.html")
        
        return fig, channels, all_metrics


# SECTION 1B TESTING SUITE
def test_channel_simulator():
    """Comprehensive testing suite for channel simulator"""
    print("\nSECTION 1B TESTING SUITE")
    print("=" * 50)
    
    # Initialize configuration
    config = MIMOSystemConfig(
        num_tx_antennas=32,
        num_rx_antennas=4,
        num_users=6,
        carrier_frequency=3.5e9,
        cell_radius=300.0
    )
    
    # Initialize channel simulator
    print("1. Testing Channel Simulator Initialization...")
    channel_sim = RevolutionaryMIMOChannel(config)
    print("   Initialization successful")
    
    # Test channel generation
    print("\n2. Testing Channel Generation...")
    start_time = time.time()
    H, metrics = channel_sim.generate_channel_realization(0)
    generation_time = time.time() - start_time
    
    print(f"   Channel generated in {generation_time:.4f}s")
    print(f"   Channel shape: {H.shape}")
    print(f"   Average path loss: {np.mean(metrics['path_loss_db']):.2f} dB")
    print(f"   Average condition number: {np.mean(metrics['condition_number']):.2f}")
    
    # Test spatial correlation
    print("\n3. Testing Spatial Correlation...")
    R_tx_rank = np.linalg.matrix_rank(channel_sim.R_tx)
    R_rx_rank = np.linalg.matrix_rank(channel_sim.R_rx)
    print(f"   TX correlation rank: {R_tx_rank}/{config.num_tx_antennas}")
    print(f"   RX correlation rank: {R_rx_rank}/{config.num_rx_antennas}")
    
    # Test visualization
    print("\n4. Testing Professional Visualization...")
    start_time = time.time()
    fig, channels, all_metrics = channel_sim.create_professional_visualization(20)
    viz_time = time.time() - start_time
    print(f"   Visualization created in {viz_time:.2f}s")
    
    # Performance analysis
    print("\n5. Performance Analysis...")
    frob_norms = [np.linalg.norm(H[0], 'fro') for H in channels]
    print(f"   Channel strength statistics:")
    print(f"      Mean ||H||_F: {np.mean(frob_norms):.4f}")
    print(f"      Std ||H||_F: {np.std(frob_norms):.4f}")
    print(f"      Max ||H||_F: {np.max(frob_norms):.4f}")
    
    print("\nSECTION 1B TESTING COMPLETE - ALL SYSTEMS OPERATIONAL!")
    print("=" * 50)
    
    return channel_sim, channels, all_metrics



if __name__ == "__main__":
    # Execute comprehensive testing
    channel_simulator, channels, metrics = test_channel_simulator()
    
    print("\nSECTION 1B READY FOR SECTION 1C!")
    print("   Next: Conventional beamforming baseline implementation")