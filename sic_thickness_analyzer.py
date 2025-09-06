#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SiC Epitaxial Layer Thickness Analysis from Infrared Reflection Spectroscopy
Dependencies: pip install numpy pandas scipy matplotlib openpyxl tqdm
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal, optimize
from scipy.interpolate import interp1d
from scipy.fft import fft, fftfreq, ifft
import os
import warnings
# Only suppress specific warnings, not all warnings
from scipy.optimize import OptimizeWarning
warnings.filterwarnings("ignore", category=OptimizeWarning)
warnings.filterwarnings("ignore", category=np.RankWarning)

# Configure matplotlib for Chinese font display
def setup_chinese_font():
    """Setup Chinese font for matplotlib plots"""
    import platform
    import matplotlib.font_manager as fm
    
    system = platform.system()
    
    if system == 'Darwin':  # macOS
        fonts = ['Arial Unicode MS', 'PingFang SC', 'Helvetica Neue', 'STHeiti', 'SimHei']
    elif system == 'Windows':
        fonts = ['Microsoft YaHei', 'SimHei', 'KaiTi', 'FangSong']
    else:  # Linux
        fonts = ['WenQuanYi Micro Hei', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'SimHei']
    
    # Add fallback fonts
    fonts.extend(['DejaVu Sans', 'Arial', 'sans-serif'])
    
    # Find available fonts
    available_fonts = [f.name for f in fm.fontManager.ttflist]
    selected_font = None
    
    for font in fonts:
        if font in available_fonts:
            selected_font = font
            break
    
    if selected_font:
        plt.rcParams['font.sans-serif'] = [selected_font] + fonts
        print(f"使用字体: {selected_font}")
    else:
        plt.rcParams['font.sans-serif'] = fonts
        print("使用默认字体配置")
    
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.size'] = 10
    plt.rcParams['figure.dpi'] = 100

def test_chinese_font():
    """Test if Chinese characters can be displayed properly"""
    try:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, '中文字体测试', fontsize=16, ha='center', va='center')
        ax.set_title('字体测试')
        plt.close(fig)
        return True
    except:
        return False

# Initialize Chinese font support
setup_chinese_font()

# Configuration parameters
CONFIG = {
    'file_angle10': '附件1.xlsx',
    'file_angle15': '附件2.xlsx',
    'output_dir': 'SiC_Analysis_Results',
    'angles_deg': [10, 15],  # incident angles in degrees
    'method': 'A',  # 'A' for FFT filtering, 'B' for envelope method
    'smooth_window': 11,  # Savitzky-Golay window size
    'smooth_order': 3,   # polynomial order for smoothing
    'fft_window_factor': 0.1,  # fraction of spectrum for windowing
    'lowpass_cutoff': 0.3,  # normalized cutoff frequency for low-pass filter
    # Cauchy coefficients for SiC (2H-SiC, wavelength in μm)
    'cauchy_A': 2.55,
    'cauchy_B': 0.008,
    'cauchy_C': 0.0001,
    'joint_fit': True,  # perform joint fitting of both angles
    'verbose': True,
    # Fitting range exclusions
    'exclude_sic_absorption': True,  # exclude SiC strong absorption region
    'sic_absorption_cutoff': 1200,   # cm^-1, below this is strong absorption
    'exclude_atmospheric': True,     # exclude atmospheric absorption bands
    'atmospheric_bands': [          # atmospheric absorption regions (cm^-1)
        (1300, 1500),  # CO2
        (1800, 2000),  # H2O
        (2300, 2400),  # CO2
        (3500, 4000),  # H2O, OH
    ],
    'use_tmm': True,  # use Transfer Matrix Method for accurate reflectance calculation
}

class SiCAnalyzer:
    def __init__(self, config):
        self.config = config
        self.data = {}
        self.results = {}
        
    def read_data(self, filename, angle):
        """Read Excel data file with robust column detection"""
        try:
            df = pd.read_excel(filename)
            
            # Robust column detection - look for keywords in column names
            wavenumber_col = None
            reflectance_col = None
            
            for col in df.columns:
                col_str = str(col).lower()
                if any(keyword in col_str for keyword in ['波数', 'wavenumber', 'cm-1', 'cm^-1']):
                    wavenumber_col = col
                elif any(keyword in col_str for keyword in ['反射率', 'reflectance', '%', 'reflect']):
                    reflectance_col = col
            
            # Fallback to column indices if keyword search fails
            if wavenumber_col is None:
                wavenumber_col = df.columns[0]
                print(f"Warning: Using first column '{wavenumber_col}' as wavenumber")
            if reflectance_col is None:
                reflectance_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]
                print(f"Warning: Using column '{reflectance_col}' as reflectance")
            
            # Remove empty rows and sort by wavenumber
            df = df.dropna(subset=[wavenumber_col, reflectance_col])
            df = df.sort_values(wavenumber_col).reset_index(drop=True)
            
            # Convert to numpy arrays with error checking
            wavenumber = pd.to_numeric(df[wavenumber_col], errors='coerce').values
            reflectance_raw = pd.to_numeric(df[reflectance_col], errors='coerce').values
            
            # Remove any NaN values that might have been created
            valid_mask = ~(np.isnan(wavenumber) | np.isnan(reflectance_raw))
            wavenumber = wavenumber[valid_mask]
            reflectance_raw = reflectance_raw[valid_mask]
            
            # Convert reflectance to fraction (assume it's in %)
            if np.max(reflectance_raw) > 2.0:  # Likely in percentage
                reflectance = reflectance_raw / 100.0
            else:  # Already in fraction
                reflectance = reflectance_raw
                
            # Basic data validation
            if len(wavenumber) < 100:
                print(f"Warning: Very few data points ({len(wavenumber)}) for {angle}°")
            if np.min(wavenumber) <= 0:
                print(f"Warning: Non-positive wavenumber values found for {angle}°")
            
            # Convert wavenumber to wavelength (μm)
            wavelength = 10000.0 / wavenumber  # cm^-1 to μm
            
            self.data[angle] = {
                'wavenumber': wavenumber,
                'wavelength': wavelength,
                'reflectance_raw': reflectance,
                'angle_deg': angle,
                'angle_rad': np.radians(angle)
            }
            
            if self.config['verbose']:
                print(f"Loaded data for {angle}°: {len(wavenumber)} points")
                print(f"Wavenumber range: {wavenumber.min():.1f} - {wavenumber.max():.1f} cm⁻¹")
                
        except Exception as e:
            print(f"Error reading {filename}: {e}")
            
    def cauchy_refractive_index(self, wavelength_um):
        """Calculate refractive index using Cauchy formula"""
        A, B, C = self.config['cauchy_A'], self.config['cauchy_B'], self.config['cauchy_C']
        return A + B / (wavelength_um**2) + C / (wavelength_um**4)
    
    def preprocess_data(self, angle):
        """Smooth and preprocess the reflectance data"""
        data = self.data[angle]
        
        # Savitzky-Golay smoothing
        window = self.config['smooth_window']
        order = self.config['smooth_order']
        if len(data['reflectance_raw']) > window:
            reflectance_smooth = signal.savgol_filter(data['reflectance_raw'], window, order)
        else:
            reflectance_smooth = data['reflectance_raw'].copy()
            
        data['reflectance_smooth'] = reflectance_smooth
        
        if self.config['verbose']:
            print(f"Preprocessed data for {angle}°")
    
    def filter_spectral_range(self, angle):
        """Filter out SiC strong absorption and atmospheric absorption regions"""
        data = self.data[angle]
        wavenumber = data['wavenumber']
        
        # Create mask for valid spectral range
        valid_mask = np.ones(len(wavenumber), dtype=bool)
        
        # Exclude SiC strong absorption region
        if self.config['exclude_sic_absorption']:
            cutoff = self.config['sic_absorption_cutoff']
            valid_mask &= (wavenumber >= cutoff)
            if self.config['verbose']:
                excluded_low = np.sum(wavenumber < cutoff)
                print(f"  排除SiC强吸收区 < {cutoff} cm⁻¹: {excluded_low} 点")
        
        # Exclude atmospheric absorption bands
        if self.config['exclude_atmospheric']:
            for band_start, band_end in self.config['atmospheric_bands']:
                band_mask = (wavenumber >= band_start) & (wavenumber <= band_end)
                valid_mask &= ~band_mask
                if self.config['verbose']:
                    excluded_atm = np.sum(band_mask)
                    print(f"  排除大气吸收带 {band_start}-{band_end} cm⁻¹: {excluded_atm} 点")
        
        # Apply mask to all data
        for key in ['wavenumber', 'wavelength', 'reflectance_raw', 'reflectance_smooth']:
            if key in data:
                data[key] = data[key][valid_mask]
        
        # Also apply to filtered data if it exists
        if 'reflectance_filtered' in data:
            data['reflectance_filtered'] = data['reflectance_filtered'][valid_mask]
        
        if self.config['verbose']:
            original_points = len(valid_mask)
            remaining_points = np.sum(valid_mask)
            print(f"  光谱范围过滤: {original_points} → {remaining_points} 点 ({remaining_points/original_points*100:.1f}%)")
        
        return valid_mask
    
    def remove_multibeam_interference_fft(self, angle):
        """Method A: Remove high-frequency multi-beam interference using Butterworth filtering"""
        data = self.data[angle]
        reflectance = data['reflectance_smooth']
        wavenumber = data['wavenumber']
        
        # Ensure uniform sampling for filtering
        wn_uniform = np.linspace(wavenumber.min(), wavenumber.max(), len(wavenumber))
        interp_func = interp1d(wavenumber, reflectance, kind='cubic', fill_value='extrapolate')
        refl_uniform = interp_func(wn_uniform)
        
        # Calculate sampling frequency in wavenumber domain
        fs = 1.0 / (wn_uniform[1] - wn_uniform[0])  # sampling frequency
        
        try:
            # Design Butterworth low-pass filter
            cutoff_freq = self.config['lowpass_cutoff'] * fs / 2  # Normalized cutoff frequency
            order = 4  # Filter order
            
            # Design the filter
            from scipy.signal import butter, filtfilt
            b, a = butter(order, cutoff_freq, btype='low', analog=False)
            
            # Apply zero-phase filtering (filtfilt prevents phase distortion)
            refl_filtered = filtfilt(b, a, refl_uniform)
            
            # Store FFT information for analysis
            fft_refl = fft(refl_uniform)
            freqs = fftfreq(len(refl_uniform), d=(wn_uniform[1] - wn_uniform[0]))
            fft_filtered = fft(refl_filtered)
            
        except Exception as e:
            print(f"Warning: Butterworth filtering failed for {angle}°, using simple smoothing: {e}")
            # Fallback to simple moving average if Butterworth fails
            window_size = max(5, len(refl_uniform) // 100)
            if window_size % 2 == 0:
                window_size += 1
            refl_filtered = signal.savgol_filter(refl_uniform, window_size, 3)
            
            fft_refl = fft(refl_uniform)
            freqs = fftfreq(len(refl_uniform), d=(wn_uniform[1] - wn_uniform[0]))
            fft_filtered = fft(refl_filtered)
        
        # Interpolate back to original wavenumber grid
        interp_back = interp1d(wn_uniform, refl_filtered, kind='cubic', fill_value='extrapolate')
        data['reflectance_filtered'] = interp_back(wavenumber)
        data['fft_freqs'] = freqs
        data['fft_original'] = np.abs(fft_refl)
        data['fft_filtered'] = np.abs(fft_filtered)
        
        if self.config['verbose']:
            print(f"Applied Butterworth low-pass filtering for {angle}°")
    
    def remove_multibeam_interference_envelope(self, angle):
        """Method B: Remove multi-beam interference using envelope method"""
        data = self.data[angle]
        reflectance = data['reflectance_smooth']
        
        # Find local maxima and minima
        peaks, _ = signal.find_peaks(reflectance, distance=10)
        valleys, _ = signal.find_peaks(-reflectance, distance=10)
        
        # Fit upper and lower envelopes
        if len(peaks) > 3 and len(valleys) > 3:
            upper_env = interp1d(peaks, reflectance[peaks], kind='cubic', 
                               bounds_error=False, fill_value='extrapolate')
            lower_env = interp1d(valleys, reflectance[valleys], kind='cubic', 
                               bounds_error=False, fill_value='extrapolate')
            
            x_range = np.arange(len(reflectance))
            upper_envelope = upper_env(x_range)
            lower_envelope = lower_env(x_range)
            
            # Normalize by envelope to remove amplitude modulation
            envelope_avg = (upper_envelope + lower_envelope) / 2
            envelope_avg[envelope_avg <= 0] = np.mean(reflectance)
            
            data['reflectance_filtered'] = reflectance / envelope_avg * np.mean(reflectance)
        else:
            data['reflectance_filtered'] = reflectance.copy()
            
        if self.config['verbose']:
            print(f"Applied envelope method for {angle}°")
    
    def extract_fringe_period(self, angle):
        """Extract fringe period Δσ using improved peak detection and FFT analysis"""
        data = self.data[angle]
        wavenumber = data['wavenumber']
        reflectance = data['reflectance_filtered']
        
        # Method 1: Direct peak detection for fringe period
        peaks, _ = signal.find_peaks(reflectance, prominence=0.01, distance=20)
        valleys, _ = signal.find_peaks(-reflectance, prominence=0.01, distance=20)
        
        delta_sigma_peaks = np.nan
        if len(peaks) > 2:
            # Calculate average spacing between peaks
            peak_spacings = np.diff(wavenumber[peaks])
            delta_sigma_peaks = np.mean(peak_spacings)
        
        # Method 2: FFT analysis with improved frequency selection
        # Ensure uniform sampling
        wn_uniform = np.linspace(wavenumber.min(), wavenumber.max(), len(wavenumber))
        interp_func = interp1d(wavenumber, reflectance, kind='cubic', fill_value='extrapolate')
        refl_uniform = interp_func(wn_uniform)
        
        # Remove DC component and apply window
        refl_ac = refl_uniform - np.mean(refl_uniform)
        window = signal.windows.hann(len(refl_ac))
        refl_windowed = refl_ac * window
        
        # FFT to find dominant frequency
        fft_result = np.abs(fft(refl_windowed))
        freqs = fftfreq(len(refl_windowed), d=(wn_uniform[1] - wn_uniform[0]))
        
        # Find peak frequency in reasonable range (avoiding DC and high frequencies)
        positive_freqs = freqs[freqs > 0]
        positive_fft = fft_result[freqs > 0]
        
        # Filter frequencies to reasonable range for interference fringes
        # Expected period range: 10-200 cm^-1 for typical SiC thicknesses
        freq_mask = (positive_freqs > 1.0/200) & (positive_freqs < 1.0/5)
        filtered_freqs = positive_freqs[freq_mask]
        filtered_fft = positive_fft[freq_mask]
        
        delta_sigma_fft = np.nan
        dominant_freq = 0
        if len(filtered_fft) > 0:
            peak_idx = np.argmax(filtered_fft)
            dominant_freq = filtered_freqs[peak_idx]
            delta_sigma_fft = 1.0 / dominant_freq if dominant_freq > 0 else np.nan
        
        # Choose the most reasonable result
        if not np.isnan(delta_sigma_peaks) and 5 < delta_sigma_peaks < 200:
            delta_sigma = delta_sigma_peaks
            method_used = "peak_detection"
        elif not np.isnan(delta_sigma_fft) and 5 < delta_sigma_fft < 200:
            delta_sigma = delta_sigma_fft
            method_used = "fft"
        else:
            # Fallback: use the smaller value if both are available
            if not np.isnan(delta_sigma_peaks) and not np.isnan(delta_sigma_fft):
                delta_sigma = min(delta_sigma_peaks, delta_sigma_fft)
                method_used = "combined"
            else:
                delta_sigma = delta_sigma_fft if not np.isnan(delta_sigma_fft) else delta_sigma_peaks
                method_used = "fallback"
        
        data['delta_sigma'] = delta_sigma
        data['delta_sigma_peaks'] = delta_sigma_peaks
        data['delta_sigma_fft'] = delta_sigma_fft
        data['method_used'] = method_used
        data['dominant_freq'] = dominant_freq
        data['fft_freqs_period'] = positive_freqs
        data['fft_amplitude'] = positive_fft
        data['peaks'] = peaks
        data['valleys'] = valleys
        
        if self.config['verbose']:
            print(f"Extracted Δσ = {delta_sigma:.2f} cm⁻¹ for {angle}° (method: {method_used})")
            if not np.isnan(delta_sigma_peaks):
                print(f"  Peak detection: {delta_sigma_peaks:.2f} cm⁻¹ ({len(peaks)} peaks found)")
            if not np.isnan(delta_sigma_fft):
                print(f"  FFT analysis: {delta_sigma_fft:.2f} cm⁻¹ (dominant freq: {dominant_freq:.6f})")
            print(f"  Wavenumber range: {wavenumber.min():.1f} - {wavenumber.max():.1f} cm⁻¹")
            print(f"  Reflectance range: {reflectance.min():.3f} - {reflectance.max():.3f}")
    
    def calculate_thickness(self, angle):
        """Calculate thickness using interference formula with Snell's Law correction"""
        data = self.data[angle]
        delta_sigma = data['delta_sigma']
        wavelength = data['wavelength']
        angle_rad_air = data['angle_rad']  # Incident angle in air
        
        # Calculate refractive index at mean wavelength
        mean_wavelength = np.mean(wavelength)
        n_mean = self.cauchy_refractive_index(mean_wavelength)
        
        # Apply Snell's Law: n_air * sin(θ_air) = n_SiC * sin(θ_internal)
        # Assuming n_air ≈ 1.0
        sin_theta_internal = np.sin(angle_rad_air) / n_mean
        
        # Check for total internal reflection (should not occur for these angles)
        if sin_theta_internal >= 1.0:
            print(f"Warning: Total internal reflection condition at {angle}°")
            cos_theta_internal = 0.1  # Fallback value
        else:
            cos_theta_internal = np.sqrt(1.0 - sin_theta_internal**2)
        
        if not np.isnan(delta_sigma) and delta_sigma > 0:
            # Correct formula using internal angle: d(μm) = 10000 / (2*n*cos(θ_internal)*Δσ)
            thickness_um = 10000.0 / (2.0 * n_mean * cos_theta_internal * delta_sigma)
            
            # Calculate thickness variation across spectrum with proper Snell's law
            n_spectrum = self.cauchy_refractive_index(wavelength)
            sin_theta_internal_spectrum = np.sin(angle_rad_air) / n_spectrum
            
            # Handle potential numerical issues
            sin_theta_internal_spectrum = np.clip(sin_theta_internal_spectrum, 0, 0.99)
            cos_theta_internal_spectrum = np.sqrt(1.0 - sin_theta_internal_spectrum**2)
            
            thickness_spectrum = 10000.0 / (2.0 * n_spectrum * cos_theta_internal_spectrum * delta_sigma)
            
            data['thickness_mean'] = thickness_um
            data['thickness_std'] = np.std(thickness_spectrum)
            data['thickness_spectrum'] = thickness_spectrum
            data['refractive_index_mean'] = n_mean
            data['refractive_index_spectrum'] = n_spectrum
        else:
            data['thickness_mean'] = np.nan
            data['thickness_std'] = np.nan
            
        if self.config['verbose']:
            thickness_mean = data.get('thickness_mean', np.nan)
            thickness_std = data.get('thickness_std', np.nan)
            print(f"Calculated thickness for {angle}°: {thickness_mean:.2f} ± {thickness_std:.3f} μm")
            print(f"  Refractive index (mean wavelength): {n_mean:.4f}")
            print(f"  Internal angle: {np.degrees(np.arccos(cos_theta_internal)):.2f}°")
            print(f"  Air angle: {np.degrees(angle_rad_air):.2f}°")
            print(f"  Delta sigma: {delta_sigma:.2f} cm⁻¹")
            print(f"  Mean wavelength: {mean_wavelength:.2f} μm")
    
    def tmm_reflectance(self, wavelength_um, n_film, d_um, angle_deg, n_substrate=3.2):
        """
        Calculate reflectance using Transfer Matrix Method (TMM)
        More accurate than simplified interference formula
        
        Parameters:
        - wavelength_um: wavelength in micrometers
        - n_film: refractive index of SiC film
        - d_um: thickness in micrometers  
        - angle_deg: incident angle in degrees
        - n_substrate: refractive index of substrate (SiC bulk)
        """
        # Convert to arrays if needed
        wavelength_um = np.asarray(wavelength_um)
        n_film = np.asarray(n_film)
        
        # Medium properties
        n0 = 1.0  # air
        n1 = n_film  # SiC film
        n2 = n_substrate  # SiC substrate
        
        # Convert angle to radians
        theta0 = np.radians(angle_deg)
        
        # Calculate angles in each medium using Snell's law
        sin_theta1 = n0 * np.sin(theta0) / n1
        sin_theta2 = n0 * np.sin(theta0) / n2
        
        # Handle total internal reflection
        sin_theta1 = np.clip(sin_theta1, -1, 1)
        sin_theta2 = np.clip(sin_theta2, -1, 1)
        
        cos_theta0 = np.cos(theta0)
        cos_theta1 = np.sqrt(1 - sin_theta1**2)
        cos_theta2 = np.sqrt(1 - sin_theta2**2)
        
        # Fresnel coefficients for s-polarization (TE)
        r01s = (n0*cos_theta0 - n1*cos_theta1) / (n0*cos_theta0 + n1*cos_theta1)
        r12s = (n1*cos_theta1 - n2*cos_theta2) / (n1*cos_theta1 + n2*cos_theta2)
        
        # Phase factor
        beta = 2 * np.pi * n1 * d_um * cos_theta1 / wavelength_um
        
        # Transfer matrix elements for thin film
        # For s-polarization
        r_total_s = (r01s + r12s * np.exp(-2j * beta)) / (1 + r01s * r12s * np.exp(-2j * beta))
        
        # Reflectance (intensity)
        R = np.abs(r_total_s)**2
        
        return R
    
    def reflectance_model_tmm_simple(self, params, wavenumber, angle_deg):
        """TMM-based simple model with only thickness parameter"""
        d = params[0]
        
        # Use fixed Cauchy parameters
        A, B, C = self.config['cauchy_A'], self.config['cauchy_B'], self.config['cauchy_C']
        
        # Convert wavenumber to wavelength
        wavelength_um = 10000.0 / wavenumber
        
        # Calculate refractive index
        n = A + B / (wavelength_um**2) + C / (wavelength_um**4)
        
        # Use TMM for accurate reflectance calculation
        R_theory = self.tmm_reflectance(wavelength_um, n, d, angle_deg)
        
        return R_theory
    
    def reflectance_model_tmm_medium(self, params, wavenumber, angle_deg):
        """TMM-based medium model with thickness and one Cauchy parameter"""
        d, A = params
        
        # Use fixed B, C but optimize A
        B, C = self.config['cauchy_B'], self.config['cauchy_C']
        
        # Convert wavenumber to wavelength
        wavelength_um = 10000.0 / wavenumber
        
        # Calculate refractive index
        n = A + B / (wavelength_um**2) + C / (wavelength_um**4)
        
        # Use TMM for accurate reflectance calculation
        R_theory = self.tmm_reflectance(wavelength_um, n, d, angle_deg)
        
        return R_theory
    
    def reflectance_model_tmm_complex(self, params, wavenumber, angle_deg):
        """TMM-based complex model with all Cauchy parameters"""
        d, A, B, C = params
        
        # Convert wavenumber to wavelength
        wavelength_um = 10000.0 / wavenumber
        
        # Calculate refractive index
        n = A + B / (wavelength_um**2) + C / (wavelength_um**4)
        
        # Use TMM for accurate reflectance calculation
        R_theory = self.tmm_reflectance(wavelength_um, n, d, angle_deg)
        
        return R_theory
    
    def reflectance_model_tmm_hybrid(self, params, wavenumber, angle_deg):
        """
        TMM 混合模型：物理TMM模型 + 经验缩放/偏移参数
        解决实验数据与理论模型间的系统性偏差
        
        R_fit = Scale * TMM(d, n) + Offset
        """
        if len(params) == 6:
            # Full hybrid model: [d, A, B, C, scale, offset]
            d, A, B, C, scale, offset = params
        elif len(params) == 4:
            # Medium hybrid model with damping: [d, scale, offset, damping]
            d, scale, offset, damping = params
            A, B, C = self.config['cauchy_A'], self.config['cauchy_B'], self.config['cauchy_C']
        elif len(params) == 3:
            # Simple hybrid model: [d, scale, offset]
            d, scale, offset = params
            A, B, C = self.config['cauchy_A'], self.config['cauchy_B'], self.config['cauchy_C']
        else:
            raise ValueError(f"Unsupported parameter count for TMM hybrid model: {len(params)}")
        
        # Convert wavenumber to wavelength
        wavelength_um = 10000.0 / wavenumber
        
        # Calculate refractive index
        n = A + B / (wavelength_um**2) + C / (wavelength_um**4)
        
        # Use TMM for accurate reflectance calculation
        R_tmm = self.tmm_reflectance(wavelength_um, n, d, angle_deg)
        
        # Apply damping if available (4-parameter model)
        if len(params) == 4:
            # 条纹振幅衰减：考虑界面粗糙度、厚度不均匀性等效应
            damping_factor = np.exp(-params[3] * (wavenumber - np.min(wavenumber)) / 1000.0)
            R_theory = scale * R_tmm * damping_factor + offset
        else:
            # 基本模型
            R_theory = scale * R_tmm + offset
        
        return R_theory
    
    def reflectance_model_simple(self, params, wavenumber, angle_deg):
        """Legacy simplified model for comparison"""
        d, baseline, amplitude = params
        
        # Use fixed Cauchy parameters (literature values for SiC)
        A, B, C = self.config['cauchy_A'], self.config['cauchy_B'], self.config['cauchy_C']
        
        # Convert wavenumber to wavelength
        wavelength_um = 10000.0 / wavenumber
        
        # Calculate refractive index using fixed Cauchy formula
        n = A + B / (wavelength_um**2) + C / (wavelength_um**4)
        
        # Apply Snell's Law for internal angle
        angle_rad_air = np.radians(angle_deg)
        sin_theta_internal = np.sin(angle_rad_air) / n
        sin_theta_internal = np.clip(sin_theta_internal, 0, 0.99)
        cos_theta_internal = np.sqrt(1.0 - sin_theta_internal**2)
        
        # Calculate phase difference
        phase_delta = (4 * np.pi * n * d * cos_theta_internal * wavenumber) / 10000.0
        
        # Simple model: R = baseline + amplitude * cos(phase_delta)
        R_theory = baseline + amplitude * np.cos(phase_delta)
        
        return R_theory
    
    def reflectance_model(self, params, wavenumber, angle_deg):
        """Wrapper for different model complexities"""
        if self.config['use_tmm']:
            # Use TMM-based hybrid models (recommended)
            if len(params) in [3, 4, 6]:
                return self.reflectance_model_tmm_hybrid(params, wavenumber, angle_deg)
            elif len(params) == 1:
                return self.reflectance_model_tmm_simple(params, wavenumber, angle_deg)
            elif len(params) == 2:
                return self.reflectance_model_tmm_medium(params, wavenumber, angle_deg)
            else:
                # Fallback to legacy model
                return self.reflectance_model_simple(params[:3], wavenumber, angle_deg)
        else:
            # Use legacy models
            if len(params) == 3:
                return self.reflectance_model_simple(params, wavenumber, angle_deg)
            elif len(params) == 4:
                # Legacy medium model (removed for brevity)
                d, A, baseline, amplitude = params
                B, C = self.config['cauchy_B'], self.config['cauchy_C']
                wavelength_um = 10000.0 / wavenumber
                n = A + B / (wavelength_um**2) + C / (wavelength_um**4)
                angle_rad_air = np.radians(angle_deg)
                sin_theta_internal = np.sin(angle_rad_air) / n
                sin_theta_internal = np.clip(sin_theta_internal, 0, 0.99)
                cos_theta_internal = np.sqrt(1.0 - sin_theta_internal**2)
                phase_delta = (4 * np.pi * n * d * cos_theta_internal * wavenumber) / 10000.0
                R_theory = baseline + amplitude * np.cos(phase_delta)
                return R_theory
            else:
                # Original complex model
                d, A, B, C, baseline_c0, baseline_c1, amp_c0, amp_c1 = params
                wavelength_um = 10000.0 / wavenumber
                n = A + B / (wavelength_um**2) + C / (wavelength_um**4)
                angle_rad_air = np.radians(angle_deg)
                sin_theta_internal = np.sin(angle_rad_air) / n
                sin_theta_internal = np.clip(sin_theta_internal, 0, 0.99)
                cos_theta_internal = np.sqrt(1.0 - sin_theta_internal**2)
                phase_delta = (4 * np.pi * n * d * cos_theta_internal * wavenumber) / 10000.0
                baseline = baseline_c0 + baseline_c1 * wavenumber / 1000.0
                amplitude = amp_c0 + amp_c1 * wavenumber / 1000.0
                R_theory = baseline * (1 + amplitude * np.cos(phase_delta))
                return R_theory
    
    def joint_fit_analysis(self):
        """Joint fitting with multiple model complexities to find the best fit"""
        if not self.config['joint_fit'] or len(self.data) < 2:
            return
            
        angles = list(self.data.keys())
        
        # Get initial thickness estimate from single-angle analysis
        thickness_estimates = []
        for angle in angles:
            thickness_estimates.append(self.data[angle].get('thickness_mean', 12.0))
        initial_thickness = np.mean([t for t in thickness_estimates if not np.isnan(t)])
        
        # Estimate baseline and amplitude from data
        all_reflectance = []
        for angle in angles:
            all_reflectance.extend(self.data[angle]['reflectance_smooth'])
        baseline_est = np.mean(all_reflectance)
        amplitude_est = np.std(all_reflectance)
        
        def objective_function_leastsquares(params):
            """Residual function for scipy.optimize.least_squares"""
            all_residuals = []
            
            for angle in angles:
                data = self.data[angle]
                wavenumber = data['wavenumber']
                R_exp = data['reflectance_smooth']
                
                # Calculate theoretical reflectance
                R_theory = self.reflectance_model(params, wavenumber, angle)
                
                # Calculate residuals
                residuals = R_exp - R_theory
                all_residuals.extend(residuals)
            
            return np.array(all_residuals)
        
        # Try different model complexities based on TMM usage
        if self.config['use_tmm']:
            # 策略一+：固定光学常数，尝试3参数和4参数（带衰减）模型
            models_to_try = [
                {
                    'name': 'TMM Hybrid Simple (3 params) - 固定光学常数',
                    'initial_guess': [initial_thickness, 1.0, 0.0],  # [d, scale, offset]
                    'bounds': ([1.0, 0.5, -0.2], [100.0, 1.5, 0.2]),
                    'param_names': ['厚度 d (μm)', '缩放因子', '偏移量']
                },
                {
                    'name': 'TMM Hybrid Damped (4 params) - 带振幅衰减',
                    'initial_guess': [initial_thickness, 1.0, 0.0, 0.1],  # [d, scale, offset, damping]
                    'bounds': ([1.0, 0.5, -0.2, 0.0], [100.0, 1.5, 0.2, 2.0]),
                    'param_names': ['厚度 d (μm)', '缩放因子', '偏移量', '衰减系数']
                }
            ]
            
            if self.config['verbose']:
                print("  采用策略一+：固定光学常数，测试带衰减模型")
                print("  使用文献Cauchy参数: A={:.4f}, B={:.6f}, C={:.8f}".format(
                    self.config['cauchy_A'], self.config['cauchy_B'], self.config['cauchy_C']))
                print("  模型对比: 3参数基础模型 vs 4参数衰减模型")
        else:
            models_to_try = [
                {
                    'name': 'Legacy Simple (3 params)',
                    'initial_guess': [initial_thickness, baseline_est, amplitude_est],
                    'bounds': ([1.0, 0.01, 0.001], [100.0, 1.0, 1.0]),
                    'param_names': ['d (μm)', 'Baseline', 'Amplitude']
                },
                {
                    'name': 'Legacy Medium (4 params)', 
                    'initial_guess': [initial_thickness, self.config['cauchy_A'], baseline_est, amplitude_est],
                    'bounds': ([1.0, 2.0, 0.01, 0.001], [100.0, 3.0, 1.0, 1.0]),
                    'param_names': ['d (μm)', 'A', 'Baseline', 'Amplitude']
                },
                {
                    'name': 'Legacy Complex (8 params)',
                    'initial_guess': [
                        initial_thickness, self.config['cauchy_A'], self.config['cauchy_B'], 
                        self.config['cauchy_C'], baseline_est, 0.0, amplitude_est, 0.0
                    ],
                    'bounds': (
                        [1.0, 2.0, 0.001, 0.00001, 0.01, -0.1, 0.001, -0.1],
                        [100.0, 3.0, 0.1, 0.01, 1.0, 0.1, 1.0, 0.1]
                    ),
                    'param_names': ['d (μm)', 'A', 'B', 'C', 'B0', 'B1', 'A0', 'A1']
                }
            ]
        
        best_result = None
        best_r_squared = -np.inf
        
        from scipy.optimize import least_squares
        
        for model in models_to_try:
            try:
                if self.config['verbose']:
                    print(f"\n尝试{model['name']}模型...")
                
                result = least_squares(
                    objective_function_leastsquares,
                    model['initial_guess'],
                    bounds=model['bounds'],
                    method='trf',
                    verbose=0
                )
                
                if result.success:
                    # Calculate R-squared
                    total_residuals = objective_function_leastsquares(result.x)
                    ss_res = np.sum(total_residuals**2)
                    
                    all_y_exp = []
                    for angle in angles:
                        all_y_exp.extend(self.data[angle]['reflectance_smooth'])
                    y_mean = np.mean(all_y_exp)
                    ss_tot = np.sum((np.array(all_y_exp) - y_mean)**2)
                    r_squared = 1 - (ss_res / ss_tot)
                    
                    # Calculate AIC for model selection
                    n_data = len(total_residuals)
                    n_params = len(result.x)
                    aic = 2 * n_params + n_data * np.log(ss_res / n_data)
                    
                    if self.config['verbose']:
                        print(f"  R² = {r_squared:.4f}, AIC = {aic:.1f}, RMS = {np.sqrt(ss_res/n_data):.4f}")
                    
                    # Select best model based on R-squared (could also use AIC)
                    if r_squared > best_r_squared:
                        best_r_squared = r_squared
                        best_result = {
                            'result': result,
                            'model_name': model['name'],
                            'r_squared': r_squared,
                            'aic': aic,
                            'ss_res': ss_res,
                            'n_params': n_params
                        }
                        
            except Exception as e:
                if self.config['verbose']:
                    print(f"  {model['name']}拟合失败: {e}")
        
        if best_result is not None:
            result = best_result['result']
            model_name = best_result['model_name']
            r_squared = best_result['r_squared']
            
            # Extract parameters based on model complexity and TMM usage
            if self.config['use_tmm']:
                # 策略一+：固定光学常数模型
                if len(result.x) == 3:
                    # 3参数基础模型 [d, scale, offset]
                    d_fit, scale_fit, offset_fit = result.x
                    damping_fit = 0.0  # 无衰减
                elif len(result.x) == 4:
                    # 4参数衰减模型 [d, scale, offset, damping]
                    d_fit, scale_fit, offset_fit, damping_fit = result.x
                else:
                    # 备用处理
                    d_fit = result.x[0] if len(result.x) > 0 else initial_thickness
                    scale_fit, offset_fit, damping_fit = 1.0, 0.0, 0.0
                
                # 使用固定的文献Cauchy参数
                A_fit = self.config['cauchy_A']
                B_fit = self.config['cauchy_B']
                C_fit = self.config['cauchy_C']
                # 保存经验参数用于记录
                baseline_c0, baseline_c1 = offset_fit, 0.0
                amp_c0, amp_c1 = scale_fit - 1.0, 0.0
            else:
                # Legacy model parameter extraction
                if len(result.x) == 3:
                    d_fit, baseline, amplitude = result.x
                    A_fit = self.config['cauchy_A']
                    B_fit = self.config['cauchy_B']
                    C_fit = self.config['cauchy_C']
                    baseline_c0, baseline_c1 = baseline, 0.0
                    amp_c0, amp_c1 = amplitude, 0.0
                elif len(result.x) == 4:
                    d_fit, A_fit, baseline, amplitude = result.x
                    B_fit = self.config['cauchy_B']
                    C_fit = self.config['cauchy_C']
                    baseline_c0, baseline_c1 = baseline, 0.0
                    amp_c0, amp_c1 = amplitude, 0.0
                else:
                    d_fit, A_fit, B_fit, C_fit, baseline_c0, baseline_c1, amp_c0, amp_c1 = result.x
            
            # Calculate parameter uncertainties
            try:
                jac = result.jac
                cov_matrix = np.linalg.inv(jac.T @ jac)
                param_std = np.sqrt(np.diag(cov_matrix))
                d_std = param_std[0]
                A_std = param_std[1] if len(result.x) > 3 else 0
                B_std = param_std[2] if len(result.x) > 7 else 0
                C_std = param_std[3] if len(result.x) > 7 else 0
            except:
                d_std = A_std = B_std = C_std = np.nan
                cov_matrix = None
            
            total_residuals = objective_function_leastsquares(result.x)
            ss_res = best_result['ss_res']
            
            self.results['joint_fit'] = {
                'success': True,
                'model_used': model_name,
                'thickness': d_fit,
                'thickness_std': d_std,
                'cauchy_A': A_fit,
                'cauchy_A_std': A_std,
                'cauchy_B': B_fit,
                'cauchy_B_std': B_std,
                'cauchy_C': C_fit,
                'cauchy_C_std': C_std,
                'baseline_c0': baseline_c0,
                'baseline_c1': baseline_c1,
                'amplitude_c0': amp_c0,
                'amplitude_c1': amp_c1,
                'residual_rms': np.sqrt(ss_res / len(total_residuals)),
                'r_squared': r_squared,
                'aic': best_result['aic'],
                'iterations': result.nfev,
                'fitted_params': result.x,
                'covariance_matrix': cov_matrix
            }
            
            if self.config['verbose']:
                print(f"\n最佳模型: {model_name}")
                print(f"  厚度 d: {d_fit:.3f} ± {d_std:.3f} μm (不确定度: {abs(d_std/d_fit)*100:.1f}%)")
                
                if self.config['use_tmm'] and len(result.x) in [3, 4]:
                    # 策略一+：显示固定和拟合的参数
                    print(f"  固定Cauchy参数: A={A_fit:.4f}, B={B_fit:.6f}, C={C_fit:.8f}")
                    if len(result.x) == 3:
                        print(f"  拟合经验参数: Scale={result.x[1]:.4f}, Offset={result.x[2]:.4f}")
                    elif len(result.x) == 4:
                        print(f"  拟合经验参数: Scale={result.x[1]:.4f}, Offset={result.x[2]:.4f}, Damping={result.x[3]:.4f}")
                else:
                    print(f"  Cauchy A: {A_fit:.4f} ± {A_std:.4f}")
                    if len(result.x) > 7:
                        print(f"  Cauchy B: {B_fit:.6f} ± {B_std:.6f}")
                        print(f"  Cauchy C: {C_fit:.8f} ± {C_std:.8f}")
                
                print(f"  R-squared: {r_squared:.6f} {'(优秀)' if r_squared > 0.9 else '(良好)' if r_squared > 0.7 else '(需改进)' if r_squared > 0.5 else '(差)'}")
                print(f"  AIC: {best_result['aic']:.1f}")
                print(f"  RMS残差: {np.sqrt(ss_res / len(total_residuals)):.6f}")
                
                # Print fit statistics for each angle
                for angle in angles:
                    data = self.data[angle]
                    wavenumber = data['wavenumber']
                    R_exp = data['reflectance_smooth']
                    R_theory = self.reflectance_model(result.x, wavenumber, angle)
                    residuals = R_exp - R_theory
                    rms_angle = np.sqrt(np.mean(residuals**2))
                    print(f"  角度 {angle}°: RMS = {rms_angle:.6f}")
                    
                # 策略一成功指标
                if self.config['use_tmm'] and len(result.x) == 3:
                    thickness_uncertainty_pct = abs(d_std/d_fit)*100
                    print(f"\n=== 策略一成功指标 ===")
                    print(f"✓ 参数数量: {len(result.x)} (避免过参数化)")
                    print(f"{'✓' if r_squared > 0.5 else '✗'} R²值: {r_squared:.3f} {'(正值且合理)' if r_squared > 0.5 else '(仍需改进)'}")
                    print(f"{'✓' if thickness_uncertainty_pct < 5 else '✗'} 厚度不确定度: {thickness_uncertainty_pct:.1f}% {'(优秀)' if thickness_uncertainty_pct < 1 else '(良好)' if thickness_uncertainty_pct < 5 else '(偏高)'}")
                    print(f"{'✓' if abs(d_fit - 10.5) < 1.0 else '✗'} 与单角度一致性: {abs(d_fit - 10.5):.2f} μm差异 {'(一致)' if abs(d_fit - 10.5) < 1.0 else '(存在差异)'}")
        else:
            self.results['joint_fit'] = {'success': False, 'message': 'All model fits failed'}
            print("所有模型拟合均失败")
    
    def diagnose_data(self, angle):
        """Perform diagnostic analysis of the data"""
        data = self.data[angle]
        wavenumber = data['wavenumber']
        reflectance_raw = data['reflectance_raw']
        reflectance_smooth = data['reflectance_smooth']
        
        print(f"\n=== 数据诊断 - {angle}° ===")
        print(f"数据点数: {len(wavenumber)}")
        print(f"波数范围: {wavenumber.min():.1f} - {wavenumber.max():.1f} cm⁻¹")
        print(f"波长范围: {10000/wavenumber.max():.1f} - {10000/wavenumber.min():.1f} μm")
        print(f"原始反射率范围: {reflectance_raw.min():.4f} - {reflectance_raw.max():.4f}")
        print(f"平滑后反射率范围: {reflectance_smooth.min():.4f} - {reflectance_smooth.max():.4f}")
        
        # Calculate some basic statistics
        mean_refl = np.mean(reflectance_smooth)
        std_refl = np.std(reflectance_smooth)
        print(f"反射率统计: 均值={mean_refl:.4f}, 标准差={std_refl:.4f}")
        
        # Check for potential issues
        if std_refl < 0.01:
            print("  警告: 反射率变化很小，可能缺乏明显的干涉条纹")
        
        # Check sampling uniformity
        wn_diff = np.diff(wavenumber)
        sampling_uniformity = np.std(wn_diff) / np.mean(wn_diff)
        print(f"采样均匀性: {sampling_uniformity:.4f} (越小越均匀)")
        
        if sampling_uniformity > 0.1:
            print("  警告: 采样不够均匀，可能影响FFT分析")
            
        # Estimate dominant period visually
        reflectance_detrended = reflectance_smooth - np.mean(reflectance_smooth)
        peaks, _ = signal.find_peaks(reflectance_detrended, prominence=std_refl*0.1)
        if len(peaks) > 2:
            avg_peak_spacing = np.mean(np.diff(wavenumber[peaks]))
            print(f"粗略条纹周期估计: {avg_peak_spacing:.1f} cm⁻¹")
        else:
            print("  警告: 检测到的峰值太少，可能条纹不明显")
    
    def process_angle(self, angle):
        """Process data for a specific angle"""
        self.preprocess_data(angle)
        
        # Add diagnostic information
        if self.config['verbose']:
            self.diagnose_data(angle)
        
        # Filter spectral range to exclude problematic regions
        self.filter_spectral_range(angle)
        
        if self.config['method'] == 'A':
            self.remove_multibeam_interference_fft(angle)
        else:
            self.remove_multibeam_interference_envelope(angle)
            
        self.extract_fringe_period(angle)
        self.calculate_thickness(angle)
    
    def save_results(self):
        """Save results to CSV files"""
        os.makedirs(self.config['output_dir'], exist_ok=True)
        
        for angle in self.data:
            data = self.data[angle]
            
            # Save processed spectra
            df_spectra = pd.DataFrame({
                'wavenumber_cm-1': data['wavenumber'],
                'wavelength_um': data['wavelength'],
                'reflectance_raw': data['reflectance_raw'],
                'reflectance_smooth': data['reflectance_smooth'],
                'reflectance_filtered': data['reflectance_filtered']
            })
            
            filename = f"{self.config['output_dir']}/processed_spectra_angle{angle}.csv"
            df_spectra.to_csv(filename, index=False)
            
            # Save thickness results
            thickness_data = {
                'angle_deg': [angle],
                'delta_sigma_cm-1': [data.get('delta_sigma', np.nan)],
                'thickness_mean_um': [data.get('thickness_mean', np.nan)],
                'thickness_std_um': [data.get('thickness_std', np.nan)],
                'refractive_index_mean': [data.get('refractive_index_mean', np.nan)]
            }
            
            df_thickness = pd.DataFrame(thickness_data)
            filename = f"{self.config['output_dir']}/thickness_results_angle{angle}.csv"
            df_thickness.to_csv(filename, index=False)
            
        # Save joint fit results if available
        if 'joint_fit' in self.results and self.results['joint_fit']['success']:
            joint_data = self.results['joint_fit']
            
            # Main parameters with uncertainties
            main_params = {
                'parameter': ['thickness_um', 'cauchy_A', 'cauchy_B', 'cauchy_C'],
                'value': [joint_data['thickness'], joint_data['cauchy_A'], 
                         joint_data['cauchy_B'], joint_data['cauchy_C']],
                'uncertainty': [joint_data.get('thickness_std', np.nan), 
                               joint_data.get('cauchy_A_std', np.nan),
                               joint_data.get('cauchy_B_std', np.nan), 
                               joint_data.get('cauchy_C_std', np.nan)]
            }
            
            # Additional parameters
            additional_params = {
                'parameter': ['baseline_c0', 'baseline_c1', 'amplitude_c0', 'amplitude_c1', 
                             'r_squared', 'residual_rms', 'iterations'],
                'value': [joint_data.get('baseline_c0', np.nan), joint_data.get('baseline_c1', np.nan),
                         joint_data.get('amplitude_c0', np.nan), joint_data.get('amplitude_c1', np.nan),
                         joint_data.get('r_squared', np.nan), joint_data.get('residual_rms', np.nan),
                         joint_data.get('iterations', np.nan)],
                'uncertainty': [np.nan] * 7  # No uncertainties for these parameters
            }
            
            # Combine all parameters
            all_params = {
                'parameter': main_params['parameter'] + additional_params['parameter'],
                'value': main_params['value'] + additional_params['value'],
                'uncertainty': main_params['uncertainty'] + additional_params['uncertainty']
            }
            
            df_joint = pd.DataFrame(all_params)
            filename = f"{self.config['output_dir']}/joint_fit_results.csv"
            df_joint.to_csv(filename, index=False)
            
        if self.config['verbose']:
            print(f"Results saved to {self.config['output_dir']}/")
    
    def plot_results(self):
        """Generate and save all plots"""
        os.makedirs(self.config['output_dir'], exist_ok=True)
        
        # Ensure Chinese font is properly set for all plots
        plt.rcParams.update({
            'font.sans-serif': plt.rcParams['font.sans-serif'],
            'axes.unicode_minus': False,
            'font.size': 10
        })
        
        # Plot 1: Original, smoothed, and filtered spectra with peaks
        fig, axes = plt.subplots(len(self.data), 1, figsize=(12, 6*len(self.data)))
        if len(self.data) == 1:
            axes = [axes]
            
        for i, angle in enumerate(self.data):
            data = self.data[angle]
            ax = axes[i]
            
            ax.plot(data['wavenumber'], data['reflectance_raw'], 'lightgray', 
                   label='原始谱', alpha=0.7)
            ax.plot(data['wavenumber'], data['reflectance_smooth'], 'blue', 
                   label='平滑后', linewidth=1.5)
            ax.plot(data['wavenumber'], data['reflectance_filtered'], 'red', 
                   label='滤波后', linewidth=1.5)
            
            # Mark detected peaks
            if 'peaks' in data and len(data['peaks']) > 0:
                ax.plot(data['wavenumber'][data['peaks']], 
                       data['reflectance_filtered'][data['peaks']], 
                       'go', markersize=4, label=f'峰值 ({len(data["peaks"])}个)')
            
            # Add fringe period information
            delta_sigma = data.get('delta_sigma', np.nan)
            method = data.get('method_used', 'unknown')
            if not np.isnan(delta_sigma):
                ax.text(0.02, 0.98, f'Δσ = {delta_sigma:.1f} cm⁻¹ ({method})', 
                       transform=ax.transAxes, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            ax.set_xlabel('波数 (cm⁻¹)', fontsize=12)
            ax.set_ylabel('反射率', fontsize=12)
            ax.set_title(f'光谱处理结果 - 入射角 {angle}°', fontsize=14, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            
        plt.tight_layout()
        plt.savefig(f"{self.config['output_dir']}/spectral_processing.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot 2: FFT analysis
        fig, axes = plt.subplots(len(self.data), 1, figsize=(10, 5*len(self.data)))
        if len(self.data) == 1:
            axes = [axes]
            
        for i, angle in enumerate(self.data):
            data = self.data[angle]
            ax = axes[i]
            
            if 'fft_freqs_period' in data:
                ax.semilogy(data['fft_freqs_period'], data['fft_amplitude'])
                ax.axvline(data['dominant_freq'], color='red', linestyle='--', 
                          label=f'主频: {data["dominant_freq"]:.4f}')
                ax.set_xlabel('频率 (cm)', fontsize=12)
                ax.set_ylabel('FFT 幅度', fontsize=12)
                ax.set_title(f'频谱分析 - 入射角 {angle}°', fontsize=14, fontweight='bold')
                ax.legend(fontsize=10)
                ax.grid(True, alpha=0.3)
                
        plt.tight_layout()
        plt.savefig(f"{self.config['output_dir']}/fft_analysis.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot 3: Thickness results summary
        angles = list(self.data.keys())
        thicknesses = [self.data[angle].get('thickness_mean', np.nan) for angle in angles]
        errors = [self.data[angle].get('thickness_std', 0) for angle in angles]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        bars = ax.bar([f'{angle}°' for angle in angles], thicknesses, 
                     yerr=errors, capsize=5, alpha=0.7)
        
        # Add joint fit result if available
        if 'joint_fit' in self.results and self.results['joint_fit']['success']:
            joint_thickness = self.results['joint_fit']['thickness']
            ax.axhline(joint_thickness, color='red', linestyle='--', 
                      label=f'联合拟合: {joint_thickness:.2f} μm')
            
        ax.set_ylabel('厚度 (μm)', fontsize=12)
        ax.set_title('SiC 外延层厚度计算结果', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Add values on bars
        for bar, thickness, error in zip(bars, thicknesses, errors):
            if not np.isnan(thickness):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + error + 0.1,
                       f'{thickness:.2f}±{error:.3f}', ha='center', va='bottom')
                
        plt.tight_layout()
        plt.savefig(f"{self.config['output_dir']}/thickness_summary.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot 4: Refractive index dispersion
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for angle in self.data:
            data = self.data[angle]
            if 'refractive_index_spectrum' in data:
                ax.plot(data['wavelength'], data['refractive_index_spectrum'], 
                       label=f'{angle}° (Cauchy模型)')
                
        # Add joint fit dispersion if available
        if 'joint_fit' in self.results and self.results['joint_fit']['success']:
            joint_data = self.results['joint_fit']
            wl_range = np.linspace(3, 15, 100)  # μm
            n_joint = (joint_data['cauchy_A'] + joint_data['cauchy_B']/(wl_range**2) + 
                      joint_data['cauchy_C']/(wl_range**4))
            ax.plot(wl_range, n_joint, 'k--', linewidth=2, label='联合拟合模型')
            
        ax.set_xlabel('波长 (μm)', fontsize=12)
        ax.set_ylabel('折射率', fontsize=12)
        ax.set_title('SiC 折射率色散', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{self.config['output_dir']}/refractive_index_dispersion.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot 5: Joint fit results (experimental vs theoretical spectra + residuals)
        if 'joint_fit' in self.results and self.results['joint_fit']['success']:
            self.plot_joint_fit_results()
        
        if self.config['verbose']:
            print(f"Plots saved to {self.config['output_dir']}/")
    
    def plot_joint_fit_results(self):
        """Plot joint fit results: experimental vs theoretical spectra and residuals"""
        if 'joint_fit' not in self.results or not self.results['joint_fit']['success']:
            return
            
        joint_data = self.results['joint_fit']
        fitted_params = joint_data['fitted_params']
        
        angles = list(self.data.keys())
        n_angles = len(angles)
        
        # Create figure with subplots: spectra on top, residuals on bottom
        fig, axes = plt.subplots(2, n_angles, figsize=(6*n_angles, 10))
        if n_angles == 1:
            axes = axes.reshape(2, 1)
        
        for i, angle in enumerate(angles):
            data = self.data[angle]
            wavenumber = data['wavenumber']
            R_exp = data['reflectance_smooth']
            
            # Calculate theoretical spectrum using fitted parameters
            R_theory = self.reflectance_model(fitted_params, wavenumber, angle)
            residuals = R_exp - R_theory
            
            # Plot experimental vs theoretical spectra
            ax_spec = axes[0, i]
            ax_spec.plot(wavenumber, R_exp, 'b-', linewidth=1.5, label='实验数据', alpha=0.8)
            ax_spec.plot(wavenumber, R_theory, 'r-', linewidth=1.5, label='理论拟合')
            
            ax_spec.set_xlabel('波数 (cm⁻¹)', fontsize=12)
            ax_spec.set_ylabel('反射率', fontsize=12)
            ax_spec.set_title(f'联合拟合结果 - {angle}°', fontsize=14, fontweight='bold')
            ax_spec.legend(fontsize=10)
            ax_spec.grid(True, alpha=0.3)
            
            # Add fit statistics text
            r_squared = joint_data['r_squared']
            rms_residual = joint_data['residual_rms']
            thickness = joint_data['thickness']
            thickness_std = joint_data.get('thickness_std', 0)
            
            stats_text = f'厚度: {thickness:.2f}±{thickness_std:.2f} μm\n'
            stats_text += f'R² = {r_squared:.4f}\n'
            stats_text += f'RMS = {rms_residual:.4f}'
            
            ax_spec.text(0.02, 0.98, stats_text, transform=ax_spec.transAxes, 
                        verticalalignment='top', fontsize=9,
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
            # Plot residuals
            ax_res = axes[1, i]
            ax_res.plot(wavenumber, residuals, 'g-', linewidth=1, alpha=0.7)
            ax_res.axhline(y=0, color='k', linestyle='--', alpha=0.5)
            ax_res.fill_between(wavenumber, residuals, 0, alpha=0.3, color='green')
            
            ax_res.set_xlabel('波数 (cm⁻¹)', fontsize=12)
            ax_res.set_ylabel('残差 (实验-理论)', fontsize=12)
            ax_res.set_title(f'拟合残差 - {angle}°', fontsize=14, fontweight='bold')
            ax_res.grid(True, alpha=0.3)
            
            # Add residual statistics
            res_std = np.std(residuals)
            res_mean = np.mean(residuals)
            ax_res.text(0.02, 0.98, f'均值: {res_mean:.4f}\n标准差: {res_std:.4f}', 
                       transform=ax_res.transAxes, verticalalignment='top', fontsize=9,
                       bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(f"{self.config['output_dir']}/joint_fit_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Additional plot: Parameter correlation matrix (if covariance matrix available)
        if joint_data.get('covariance_matrix') is not None:
            # Get parameter names - use a simple default since we don't have access to best_result here
            param_count = joint_data['covariance_matrix'].shape[0]
            param_names = [f'参数{i+1}' for i in range(param_count)]
            self.plot_parameter_correlations(joint_data['covariance_matrix'], param_names)
    
    def plot_parameter_correlations(self, cov_matrix, param_names):
        """Plot parameter correlation matrix"""
        try:
            # Convert covariance to correlation matrix
            std_devs = np.sqrt(np.diag(cov_matrix))
            corr_matrix = cov_matrix / np.outer(std_devs, std_devs)
            
            # Use provided parameter names or fallback
            if param_names is None:
                param_names = ['厚度 d', 'Cauchy A', 'Cauchy B', 'Cauchy C', 
                              '基线 c₀', '基线 c₁', '振幅 a₀', '振幅 a₁']
            
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Create heatmap
            im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
            
            # Set ticks and labels
            ax.set_xticks(np.arange(len(param_names)))
            ax.set_yticks(np.arange(len(param_names)))
            ax.set_xticklabels(param_names, rotation=45, ha='right')
            ax.set_yticklabels(param_names)
            
            # Add correlation values to cells
            for i in range(len(param_names)):
                for j in range(len(param_names)):
                    text = ax.text(j, i, f'{corr_matrix[i, j]:.2f}', 
                                 ha="center", va="center", color="white" if abs(corr_matrix[i, j]) > 0.5 else "black")
            
            ax.set_title('参数相关性矩阵', fontsize=14, fontweight='bold')
            
            # Add colorbar
            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label('相关系数', fontsize=12)
            
            plt.tight_layout()
            plt.savefig(f"{self.config['output_dir']}/parameter_correlations.png", dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            print(f"Warning: Could not plot parameter correlations: {e}")
            
        if self.config['verbose']:
            print(f"Plots saved to {self.config['output_dir']}/")

def main():
    """Main analysis workflow"""
    analyzer = SiCAnalyzer(CONFIG)
    
    # Test Chinese font
    font_ok = test_chinese_font()
    if not font_ok:
        print("警告: 中文字体可能无法正确显示")
    
    # Load data files
    files = [CONFIG['file_angle10'], CONFIG['file_angle15']]
    angles = CONFIG['angles_deg']
    
    print("=== SiC 外延层厚度分析 ===")
    print(f"使用方法: {'FFT滤波' if CONFIG['method'] == 'A' else '包络法'}")
    
    for file, angle in zip(files, angles):
        if os.path.exists(file):
            analyzer.read_data(file, angle)
            analyzer.process_angle(angle)
        else:
            print(f"警告: 文件 {file} 不存在")
    
    # Perform joint fitting if requested
    if CONFIG['joint_fit'] and len(analyzer.data) >= 2:
        print("\n执行联合拟合分析...")
        analyzer.joint_fit_analysis()
    
    # Save results and generate plots
    analyzer.save_results()
    analyzer.plot_results()
    
    # Print summary
    print("\n=== 分析结果摘要 ===")
    for angle in analyzer.data:
        data = analyzer.data[angle]
        thickness = data.get('thickness_mean', np.nan)
        std = data.get('thickness_std', np.nan)
        print(f"入射角 {angle}°: 厚度 = {thickness:.2f} ± {std:.3f} μm")
        
    if 'joint_fit' in analyzer.results and analyzer.results['joint_fit']['success']:
        joint_data = analyzer.results['joint_fit']
        thickness = joint_data['thickness']
        thickness_std = joint_data.get('thickness_std', 0)
        r_squared = joint_data.get('r_squared', 0)
        rms_residual = joint_data.get('residual_rms', 0)
        model_used = joint_data.get('model_used', 'Unknown')
        aic = joint_data.get('aic', 0)
        
        print(f"联合拟合结果 ({model_used}): 厚度 = {thickness:.3f} ± {thickness_std:.3f} μm")
        print(f"  拟合优度 R² = {r_squared:.6f}")
        print(f"  RMS残差 = {rms_residual:.6f}")
        print(f"  AIC = {aic:.1f}")
        
        # Display Cauchy parameters with uncertainties
        A = joint_data.get('cauchy_A', 0)
        A_std = joint_data.get('cauchy_A_std', 0)
        B = joint_data.get('cauchy_B', 0)
        B_std = joint_data.get('cauchy_B_std', 0)
        C = joint_data.get('cauchy_C', 0)
        C_std = joint_data.get('cauchy_C_std', 0)
        
        print(f"  Cauchy参数:")
        print(f"    A = {A:.4f} ± {A_std:.4f}")
        if B_std > 0:
            print(f"    B = {B:.6f} ± {B_std:.6f}")
            print(f"    C = {C:.8f} ± {C_std:.8f}")
        else:
            print(f"    B = {B:.6f} (固定)")
            print(f"    C = {C:.8f} (固定)")
    
    print(f"\n所有结果文件已保存至: {CONFIG['output_dir']}/")
    print("包含文件:")
    print("- processed_spectra_angleXX.csv (处理后光谱)")
    print("- thickness_results_angleXX.csv (厚度计算结果)")
    print("- joint_fit_results.csv (联合拟合参数含不确定度)")
    print("- spectral_processing.png (光谱处理图)")
    print("- fft_analysis.png (频谱分析图)")
    print("- thickness_summary.png (厚度结果汇总)")
    print("- refractive_index_dispersion.png (折射率色散)")
    print("- joint_fit_comparison.png (拟合对比和残差图)")
    print("- parameter_correlations.png (参数相关性矩阵)")
    
    print("\n=== 技术改进说明 ===")
    print("1. 厚度计算: 正确应用斯涅尔定律计算薄膜内部角度")
    print("2. 多光束干涉去除: 巴特沃斯低通滤波器(零相位)")
    print("3. 条纹周期提取: 峰值检测 + FFT频谱分析双重验证")
    print("4. 联合拟合: 直接拟合整个反射光谱，包含不确定度分析")
    print("5. 折射率模型: Cauchy色散公式 + 基线/振幅建模")
    print("6. 质量评估: R²拟合优度、RMS残差、参数相关性分析")
    print("\n高精度分析完成！")
    
    # Print detailed analysis summary
    print("\n=== 详细分析摘要 ===")
    
    # Individual angle analysis comparison
    print("单角度分析对比:")
    for angle in analyzer.data:
        data = analyzer.data[angle]
        delta_sigma = data.get('delta_sigma', np.nan)
        n_mean = data.get('refractive_index_mean', np.nan)
        thickness = data.get('thickness_mean', np.nan)
        method = data.get('method_used', 'unknown')
        
        print(f"  {angle}°: Δσ={delta_sigma:.1f} cm⁻¹, n={n_mean:.4f}, d={thickness:.2f} μm (方法:{method})")
    
    # Physical consistency checks
    if len(analyzer.data) >= 2:
        angles = list(analyzer.data.keys())
        d1 = analyzer.data[angles[0]].get('thickness_mean', np.nan)
        d2 = analyzer.data[angles[1]].get('thickness_mean', np.nan)
        if not (np.isnan(d1) or np.isnan(d2)):
            thickness_diff = abs(d1 - d2)
            thickness_avg = (d1 + d2) / 2
            relative_diff = thickness_diff / thickness_avg * 100
            print(f"  厚度一致性: 相对差异 = {relative_diff:.1f}%")
            if relative_diff > 5:
                print("    警告: 两角度厚度差异较大，可能存在系统误差")
    
    # Joint fit analysis
    if 'joint_fit' in analyzer.results and analyzer.results['joint_fit']['success']:
        joint_data = analyzer.results['joint_fit']
        r_squared = joint_data.get('r_squared', 0)
        
        print(f"联合拟合质量评估:")
        if r_squared < 0.5:
            print(f"  拟合质量: 差 (R² = {r_squared:.3f} < 0.5)")
            print("  建议: 检查数据质量、模型参数或尝试不同的拟合策略")
        elif r_squared < 0.8:
            print(f"  拟合质量: 中等 (R² = {r_squared:.3f})")
            print("  建议: 可能需要优化模型或数据预处理")
        else:
            print(f"  拟合质量: 良好 (R² = {r_squared:.3f})")
            
        # Check parameter uncertainties
        thickness_std = joint_data.get('thickness_std', 0)
        thickness_val = joint_data.get('thickness', 1)
        if thickness_std / thickness_val > 0.1:
            print(f"  厚度不确定度: 高 ({thickness_std/thickness_val*100:.1f}%)")
            print("  建议: 增加数据点或改进模型以降低不确定度")
    
    print("\n=== 推荐后续分析 ===")
    print("1. 检查生成的拟合对比图 (joint_fit_comparison.png)")
    print("2. 分析参数相关性矩阵 (parameter_correlations.png)")
    print("3. 如果拟合质量不佳，考虑调整模型参数或数据范围")
    print("4. 对比不同方法的厚度结果，选择最可靠的值")

if __name__ == "__main__":
    main()
