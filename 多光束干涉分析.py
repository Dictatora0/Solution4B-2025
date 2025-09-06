#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
硅外延层红外干涉法厚度测量：多光束干涉分析
"""

import pandas as pd
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import linregress
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300

class MultiBeamInterferenceAnalyzer:
    
    def __init__(self, data_10_path="附件3.xlsx", data_15_path="附件4.xlsx"):
        self.data_10 = pd.read_excel(data_10_path)
        self.data_15 = pd.read_excel(data_15_path)
        self.theta_10_rad = np.deg2rad(10)
        self.theta_15_rad = np.deg2rad(15)
        
        print("=" * 80)
        print("硅外延层红外干涉法厚度测量：多光束干涉分析")
        print("=" * 80)
        
    def analyze_multibeam_conditions(self):
        def analyze_spectrum(data, angle_str):
            wavenumbers = data.iloc[:, 0].values
            reflectance = data.iloc[:, 1].values
            
            reflectance_std = np.std(reflectance)
            reflectance_range = reflectance.max() - reflectance.min()
            
            adaptive_prominence = max(0.1 * reflectance_std, 0.02 * reflectance_range)
            wavenumber_step = np.median(np.diff(wavenumbers))
            typical_peak_width = 10.0
            adaptive_distance = max(5, int(typical_peak_width / wavenumber_step / 2))
            
            peaks, peak_props = find_peaks(reflectance, distance=adaptive_distance, 
                                         prominence=adaptive_prominence, 
                                         width=1, rel_height=0.5)
            valleys, _ = find_peaks(-reflectance, distance=adaptive_distance, 
                                             prominence=adaptive_prominence, width=1)
            
            contrast = 0
            avg_width = 0
            peak_quality = 0
            
            if len(peaks) > 3 and len(valleys) > 0:
                peak_heights = reflectance[peaks]
                min_valleys_needed = min(len(valleys), len(peaks))
                valley_depths = reflectance[valleys[:min_valleys_needed]]
                
                if len(valley_depths) > 0:
                    contrast = np.mean(peak_heights) - np.mean(valley_depths)
                    
                    if 'widths' in peak_props and len(peak_props['widths']) > 0:
                        peak_widths_points = peak_props['widths']
                        peak_widths_wavenumber = peak_widths_points * wavenumber_step
                        avg_width = np.mean(peak_widths_wavenumber)
                        
                        median_width = np.median(peak_widths_wavenumber)
                        reasonable_widths = peak_widths_wavenumber[
                            (peak_widths_wavenumber < 3 * median_width) & 
                            (peak_widths_wavenumber > median_width / 3)
                        ]
                        if len(reasonable_widths) > 0:
                            avg_width = np.mean(reasonable_widths)
                    else:
                        avg_width = typical_peak_width
                    
                    if len(peak_heights) > 1:
                        peak_quality = 1 - (np.std(peak_heights) / np.mean(peak_heights))
                    else:
                        peak_quality = 0
                    
                    contrast_threshold = 2 * reflectance_std
                    width_threshold = 2 * typical_peak_width
                    quality_threshold = 0.5
                    
                    has_high_contrast = contrast > contrast_threshold
                    has_sharp_peaks = avg_width < width_threshold and avg_width > 0
                    has_consistent_peaks = peak_quality > quality_threshold
                    
                    is_multibeam = has_high_contrast and has_sharp_peaks and len(peaks) >= 5
                    
                    return is_multibeam, peaks, valleys, {
                        'contrast': contrast,
                        'avg_width': avg_width,
                        'peak_quality': peak_quality,
                        'peak_count': len(peaks),
                        'valley_count': len(valleys)
                    }
            
            return False, peaks, valleys, {
                'contrast': 0,
                'avg_width': 0,
                'peak_quality': 0,
                'peak_count': len(peaks),
                'valley_count': len(valleys)
            }
        
        self.multibeam_10, self.peaks_10, self.valleys_10, self.stats_10 = analyze_spectrum(self.data_10, "10°")
        self.multibeam_15, self.peaks_15, self.valleys_15, self.stats_15 = analyze_spectrum(self.data_15, "15°")
        
        if self.multibeam_10 and self.multibeam_15:
            self.has_multibeam = True
        elif self.multibeam_10 or self.multibeam_15:
            self.has_multibeam = True
        else:
            self.has_multibeam = False
    
    def silicon_refractive_index(self, wavenumber_cm):
        wavelength_um = 1e4 / wavenumber_cm
        lambda_sq = wavelength_um**2
        
        A1, A2, A3 = 10.6684293, 0.0030434, 1.54133408
        B1, B2, B3 = 0.301516**2, 1.13475115**2, 1104**2
        
        n_squared = 1 + (A1 * lambda_sq)/(lambda_sq - B1) + \
                        (A2 * lambda_sq)/(lambda_sq - B2) + \
                        (A3 * lambda_sq)/(lambda_sq - B3)
        
        return np.sqrt(n_squared)
    
    def extract_interference_data(self):
        def extract_minima(data, valleys_idx, angle_str, _stats):
            wavenumbers = data.iloc[:, 0].values
            reflectance = data.iloc[:, 1].values
            
            valleys = valleys_idx
            
            if len(valleys) == 0:
                return np.array([]), np.array([]), np.array([])
            
            wavenumber_range = wavenumbers.max() - wavenumbers.min()
            edge_exclusion_ratio = 0.05
            
            valid_range_start = wavenumbers.min() + edge_exclusion_ratio * wavenumber_range
            valid_range_end = wavenumbers.max() - edge_exclusion_ratio * wavenumber_range
            
            valid_valleys = []
            for valley_idx in valleys:
                wn = wavenumbers[valley_idx]
                if valid_range_start <= wn <= valid_range_end:
                    valid_valleys.append(valley_idx)
            
            valid_valleys = np.array(valid_valleys)
            
            if len(valid_valleys) == 0:
                return np.array([]), np.array([]), np.array([])
            
            expected_interference_spacing = 2 / (2 * 3.4 * 10e-4)
            max_reasonable_spacing = expected_interference_spacing * 3
            
            if len(valid_valleys) > 1:
                valley_wavenumbers = wavenumbers[valid_valleys]
                spacings = np.diff(valley_wavenumbers)
                
                filtered_valleys = [valid_valleys[0]]
                for i in range(1, len(valid_valleys)):
                    current_spacing = valley_wavenumbers[i] - valley_wavenumbers[i-1]
                    if current_spacing < max_reasonable_spacing:
                        filtered_valleys.append(valid_valleys[i])
                
                valid_valleys = np.array(filtered_valleys)
            
            if len(valid_valleys) > 30:
                valley_depths = reflectance[valid_valleys]
                depth_indices = np.argsort(valley_depths)
                
                selected_count = min(30, len(valid_valleys))
                best_valleys_unsorted = valid_valleys[depth_indices[:selected_count]]
                valid_valleys = np.sort(best_valleys_unsorted)
            
            selected_wavenumbers = wavenumbers[valid_valleys]
            selected_reflectance = reflectance[valid_valleys]
            
            return valid_valleys, selected_wavenumbers, selected_reflectance
        
        self.indices_10, self.wavenumbers_10, self.reflectance_10 = extract_minima(
            self.data_10, self.valleys_10, "10°", self.stats_10
        )
        self.indices_15, self.wavenumbers_15, self.reflectance_15 = extract_minima(
            self.data_15, self.valleys_15, "15°", self.stats_15
        )
        
        min_points = min(len(self.wavenumbers_10), len(self.wavenumbers_15))
        self.wavenumbers_10 = self.wavenumbers_10[:min_points]
        self.wavenumbers_15 = self.wavenumbers_15[:min_points]
        self.reflectance_10 = self.reflectance_10[:min_points]
        self.reflectance_15 = self.reflectance_15[:min_points]
        
        self.orders_10 = np.arange(len(self.wavenumbers_10))
        self.orders_15 = np.arange(len(self.wavenumbers_15))
    
    def thickness_calculation_model(self):
        def linear_fit_analysis(wavenumbers, orders, angle, angle_str):
            n_values = [self.silicon_refractive_index(k) for k in wavenumbers]
            n_avg = np.mean(n_values)
            
            slope, intercept, r_value, _, _ = linregress(wavenumbers, orders)
            
            sin_theta_sq = np.sin(angle)**2
            sqrt_term = np.sqrt(n_avg**2 - sin_theta_sq)
            thickness_cm = slope / (2 * sqrt_term)
            thickness_um = thickness_cm * 1e4
            
            return thickness_um, r_value**2, slope, intercept, n_avg
        
        self.thickness_10, self.r2_10, self.slope_10, self.intercept_10, self.n_avg_10 = \
            linear_fit_analysis(self.wavenumbers_10, self.orders_10, self.theta_10_rad, "10°")
        
        self.thickness_15, self.r2_15, self.slope_15, self.intercept_15, self.n_avg_15 = \
            linear_fit_analysis(self.wavenumbers_15, self.orders_15, self.theta_15_rad, "15°")
        
        self.thickness_avg = (self.thickness_10 + self.thickness_15) / 2
        self.thickness_std = abs(self.thickness_10 - self.thickness_15) / 2
        self.relative_error = self.thickness_std / self.thickness_avg * 100
        
        print(f"\n基础线性拟合结果:")
        print(f"10°: {self.thickness_10:.2f} μm (R²={self.r2_10:.6f})")
        print(f"15°: {self.thickness_15:.2f} μm (R²={self.r2_15:.6f})")
        print(f"平均: {self.thickness_avg:.2f} ± {self.thickness_std:.2f} μm")
    
    def direct_spectral_fitting(self):
        def select_fitting_region(data, angle_str, n_periods=3):
            wavenumbers = data.iloc[:, 0].values
            reflectance = data.iloc[:, 1].values
            
            estimated_thickness = 10e-4
            n_avg = 3.4
            period_wavenumber = 1 / (2 * n_avg * estimated_thickness)
            
            fitting_range = n_periods * period_wavenumber
            center_wavenumber = (wavenumbers.min() + wavenumbers.max()) / 2
            
            start_wn = center_wavenumber - fitting_range / 2
            end_wn = center_wavenumber + fitting_range / 2
            
            mask = (wavenumbers >= start_wn) & (wavenumbers <= end_wn)
            selected_wn = wavenumbers[mask]
            selected_refl = reflectance[mask]
            
            return selected_wn, selected_refl
        
        wn_10, refl_10 = select_fitting_region(self.data_10, "10°")
        wn_15, refl_15 = select_fitting_region(self.data_15, "15°")
        
        def airy_reflectance_model(x_data, thickness, r1, r2, baseline_offset):
            wavenumbers = x_data[:, 0]
            thetas_rad = x_data[:, 1]
            
            n = self.silicon_refractive_index(wavenumbers)
            
            sin_theta_t = np.sin(thetas_rad) / n
            cos_theta_t = np.sqrt(1 - sin_theta_t**2)
            
            beta = 2 * np.pi * n * thickness * cos_theta_t * wavenumbers / 1e4
            
            numerator = r1**2 + r2**2 + 2*r1*r2*np.cos(2*beta)
            denominator = 1 + (r1*r2)**2 + 2*r1*r2*np.cos(2*beta)
            
            return (numerator / denominator) * 100 + baseline_offset
        
        all_wavenumbers = np.concatenate([wn_10, wn_15])
        all_reflectance = np.concatenate([refl_10, refl_15])
        all_angles_rad = np.concatenate([np.full_like(wn_10, self.theta_10_rad),
                                        np.full_like(wn_15, self.theta_15_rad)])
        x_data = np.column_stack([all_wavenumbers, all_angles_rad])
        
        thickness_init = 10e-4
        r1_init = 0.3
        r2_init = -0.1
        baseline_init = np.mean(all_reflectance)
        
        try:
            popt, pcov = curve_fit(
                airy_reflectance_model,
                x_data, all_reflectance,
                p0=[thickness_init, r1_init, r2_init, baseline_init],
                bounds=([1e-6, -0.8, -0.8, 0], [1e-3, 0.8, 0.8, 100]),
                maxfev=10000
            )
            
            thickness_fit, r1_fit, r2_fit, baseline_fit = popt
            thickness_fit_um = thickness_fit * 1e4
            
            y_pred = airy_reflectance_model(x_data, *popt)
            residuals = all_reflectance - y_pred
            rmse = np.sqrt(np.mean(residuals**2))
            r_squared = 1 - np.sum(residuals**2) / np.sum((all_reflectance - np.mean(all_reflectance))**2)
            
            param_errors = np.sqrt(np.diag(pcov))
            thickness_error_um = param_errors[0] * 1e4
            
            self.airy_thickness = thickness_fit_um
            self.airy_thickness_error = thickness_error_um
            self.airy_r1 = r1_fit
            self.airy_r2 = r2_fit
            self.airy_r_squared = r_squared
            self.airy_rmse = rmse
            
            return True
            
        except Exception:
            return False
    
    def advanced_nonlinear_fitting(self):
        def interference_model_simplified(x_data, thickness, phase_p0):
            wavenumbers, angles = x_data[:, 0], x_data[:, 1]
            
            orders = []
            for k, theta in zip(wavenumbers, angles):
                n = self.silicon_refractive_index(k)
                sin_theta_sq = np.sin(theta)**2
                sqrt_term = np.sqrt(n**2 - sin_theta_sq)
                
                phase_offset = phase_p0
                order = 2 * thickness * k * sqrt_term - phase_offset
                orders.append(order)
            
            return np.array(orders)
        
        all_wavenumbers = np.concatenate([self.wavenumbers_10, self.wavenumbers_15])
        all_orders = np.concatenate([self.orders_10, self.orders_15])
        all_angles = np.concatenate([
            np.full_like(self.wavenumbers_10, self.theta_10_rad),
            np.full_like(self.wavenumbers_15, self.theta_15_rad)
        ])
        
        x_data = np.column_stack([all_wavenumbers, all_angles])
        
        thickness_initial = self.thickness_avg * 1e-4
        phase_p0_initial = 0.0
        
        try:
            popt, pcov = curve_fit(
                interference_model_simplified,
                x_data, all_orders,
                p0=[thickness_initial, phase_p0_initial],
                bounds=([1e-6, -10], [1e-3, 10]),
                maxfev=10000
            )
            
            thickness_fit, phase_p0_fit = popt
            thickness_fit_um = thickness_fit * 1e4
            
            y_pred = interference_model_simplified(x_data, *popt)
            residuals = all_orders - y_pred
            rmse = np.sqrt(np.mean(residuals**2))
            r_squared = 1 - np.sum(residuals**2) / np.sum((all_orders - np.mean(all_orders))**2)
            
            param_errors = np.sqrt(np.diag(pcov))
            thickness_error_um = param_errors[0] * 1e4
            
            deviation_from_linear = abs(thickness_fit_um - self.thickness_avg)
            
            self.traditional_thickness = thickness_fit_um
            self.traditional_thickness_error = thickness_error_um
            self.phase_p0 = phase_p0_fit
            self.traditional_r_squared = r_squared
            self.traditional_rmse = rmse
            
            return True
            
        except Exception:
            self.traditional_thickness = self.thickness_avg
            self.traditional_thickness_error = self.thickness_std
            return False
    
    def create_final_figures(self):
        """只为最终选定的模型创建图表"""
        # 图表1: 干涉光谱
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        
        wavenumbers_10 = self.data_10.iloc[:, 0]
        reflectance_10 = self.data_10.iloc[:, 1]
        wavenumbers_15 = self.data_15.iloc[:, 0]
        reflectance_15 = self.data_15.iloc[:, 1]
        
        ax.plot(wavenumbers_10, reflectance_10, 'b-', label='10°入射角光谱', alpha=0.8, linewidth=1.5)
        ax.plot(wavenumbers_15, reflectance_15, 'r-', label='15°入射角光谱', alpha=0.8, linewidth=1.5)
        ax.plot(self.wavenumbers_10, self.reflectance_10, 'bo', markersize=6, label='10°干涉极小值', 
                markerfacecolor='white', markeredgewidth=2)
        ax.plot(self.wavenumbers_15, self.reflectance_15, 'ro', markersize=6, label='15°干涉极小值', 
                markerfacecolor='white', markeredgewidth=2)
        
        ax.set_xlabel('波数 (cm⁻¹)', fontsize=14)
        ax.set_ylabel('反射率 (%)', fontsize=14)
        ax.set_title('硅外延层红外干涉光谱及极值点识别', fontsize=16, fontweight='bold')
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        
        contrast_10 = self.stats_10['contrast'] if hasattr(self, 'stats_10') else 0
        contrast_15 = self.stats_15['contrast'] if hasattr(self, 'stats_15') else 0
        width_10 = self.stats_10['avg_width'] if hasattr(self, 'stats_10') else 0
        width_15 = self.stats_15['avg_width'] if hasattr(self, 'stats_15') else 0
        avg_width = (width_10 + width_15) / 2 if (width_10 > 0 and width_15 > 0) else max(width_10, width_15)
        
        ax.text(0.02, 0.98, f'干涉特征:\n10°对比度: {contrast_10:.1f}%\n15°对比度: {contrast_15:.1f}%\n平均峰宽: {avg_width:.1f} cm⁻¹', 
                transform=ax.transAxes, verticalalignment='top', 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), fontsize=10)
        
        plt.tight_layout()
        plt.savefig("1_干涉光谱及极值点.png", dpi=300, bbox_inches='tight')
        print("   已保存: 1_干涉光谱及极值点.png")
        plt.close()
        
        # 图表2: 线性拟合分析
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        
        ax.plot(self.wavenumbers_10, self.orders_10, 'bo-', label=f'10°数据 (R²={self.r2_10:.4f})', 
                markersize=8, linewidth=2, markerfacecolor='lightblue', markeredgewidth=2)
        ax.plot(self.wavenumbers_15, self.orders_15, 'ro-', label=f'15°数据 (R²={self.r2_15:.4f})', 
                markersize=8, linewidth=2, markerfacecolor='lightcoral', markeredgewidth=2)
        
        x_fit = np.linspace(min(self.wavenumbers_10.min(), self.wavenumbers_15.min()),
                           max(self.wavenumbers_10.max(), self.wavenumbers_15.max()), 100)
        y_fit_10 = self.slope_10 * x_fit + self.intercept_10
        y_fit_15 = self.slope_15 * x_fit + self.intercept_15
        ax.plot(x_fit, y_fit_10, 'b--', alpha=0.8, linewidth=3, label=f'10°拟合线')
        ax.plot(x_fit, y_fit_15, 'r--', alpha=0.8, linewidth=3, label=f'15°拟合线')
        
        ax.set_xlabel('波数 (cm⁻¹)', fontsize=14)
        ax.set_ylabel('相对干涉级次', fontsize=14)
        ax.set_title('双角度线性拟合分析', fontsize=16, fontweight='bold')
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("2_线性拟合分析.png", dpi=300, bbox_inches='tight')
        print("   已保存: 2_线性拟合分析.png")
        plt.close()
        
        # 图表3: 厚度结果对比
        fig, ax = plt.subplots(1, 1, figsize=(14, 8))
        
        methods = ['10°线性拟合', '15°线性拟合', '双角度平均']
        thicknesses = [self.thickness_10, self.thickness_15, self.thickness_avg]
        errors = [0.1, 0.1, self.thickness_std]
        colors = ['steelblue', 'crimson', 'forestgreen']
        
        if hasattr(self, 'airy_thickness') and 'Airy' in getattr(self, 'final_method', ''):
            methods.append('Airy函数拟合')
            thicknesses.append(self.airy_thickness)
            errors.append(self.airy_thickness_error)
            colors.append('purple')
        
        if hasattr(self, 'traditional_thickness') and '色散' in getattr(self, 'final_method', ''):
            methods.append('色散校正拟合')
            thicknesses.append(self.traditional_thickness)
            errors.append(self.traditional_thickness_error)
            colors.append('orange')
        
        bars = ax.bar(methods, thicknesses, yerr=errors, capsize=8, 
                     color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        
        ax.set_ylabel('厚度 (μm)', fontsize=14)
        ax.set_title('硅外延层厚度计算结果对比', fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        for bar, thickness, error in zip(bars, thicknesses, errors):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + error + 0.05,
                   f'{thickness:.2f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        final_thickness = getattr(self, 'thickness_final', self.thickness_avg)
        final_error = getattr(self, 'thickness_error', self.thickness_std)
        final_method = getattr(self, 'final_method', '双角度平均')
        ax.text(0.02, 0.98, f'最终结果:\n方法: {final_method}\n厚度: {final_thickness:.2f} ± {final_error:.2f} μm', 
                transform=ax.transAxes, verticalalignment='top', 
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8), fontsize=11, fontweight='bold')
        
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig("3_厚度计算结果对比.png", dpi=300, bbox_inches='tight')
        print("   已保存: 3_厚度计算结果对比.png")
        plt.close()
    
    def print_results(self):
        print("\n" + "=" * 80)
        print("最终分析结果")
        print("=" * 80)
        
        avg_r2 = (self.r2_10 + self.r2_15) / 2
        print(f"\n线性拟合质量: R² = {avg_r2:.6f}")
        print(f"数据一致性: {self.relative_error:.2f}%")
        
        if hasattr(self, 'airy_thickness'):
            airy_relative_error = self.airy_thickness_error / self.airy_thickness
            print(f"\nAiry函数拟合: {self.airy_thickness:.2f} ± {self.airy_thickness_error:.2f} μm (R²={self.airy_r_squared:.6f})")
            if airy_relative_error > 0.20 or self.airy_r_squared < 0.95:
                print("  状态: 未通过审查")
        
        if hasattr(self, 'traditional_thickness'):
            trad_relative_error = self.traditional_thickness_error / self.traditional_thickness
            print(f"非线性拟合: {self.traditional_thickness:.2f} ± {self.traditional_thickness_error:.2f} μm (R²={self.traditional_r_squared:.6f})")
            if trad_relative_error > 0.20 or self.traditional_r_squared < 0.95:
                print("  状态: 未通过审查")
        
        final_method = getattr(self, 'final_method', '双角度线性拟合平均值')
        final_thickness = getattr(self, 'thickness_final', self.thickness_avg)
        final_error = getattr(self, 'thickness_error', self.thickness_std)
        
        print(f"\n最终推荐结果: {final_thickness:.2f} ± {final_error:.2f} μm")
        print(f"选用方法: {final_method}")
        
        relative_final_error = final_error / final_thickness
        confidence_level = "极高" if relative_final_error < 0.05 else "高" if relative_final_error < 0.10 else "中等"
        print(f"置信度: {confidence_level} (相对误差 {relative_final_error:.1%})")
        
        print("=" * 80)


def main():
    try:
        analyzer = MultiBeamInterferenceAnalyzer()
        
        analyzer.analyze_multibeam_conditions()
        analyzer.extract_interference_data()
        analyzer.thickness_calculation_model()
        
        print("\n高级模型拟合:")
        airy_success = analyzer.direct_spectral_fitting()
        traditional_success = analyzer.advanced_nonlinear_fitting()
        
        # 拟合结果审查机制
        def is_fit_sane(value, error, r_squared):
            if value <= 0 or error <= 0:
                return False
            relative_error = abs(error / value)
            if relative_error > 0.20:
                return False
            if r_squared < 0.95:
                return False
            expected_thickness = analyzer.thickness_avg
            thickness_deviation = abs(value - expected_thickness) / expected_thickness
            if thickness_deviation > 0.5:
                return False
            return True
        
        best_method = None
        best_result = {}
        best_r_squared = 0
        
        # 评估各模型
        if airy_success:
            if is_fit_sane(analyzer.airy_thickness, analyzer.airy_thickness_error, 
                          analyzer.airy_r_squared):
                best_method = "Airy函数直接光谱拟合"
                best_result = {'d': analyzer.airy_thickness, 'err': analyzer.airy_thickness_error}
                best_r_squared = analyzer.airy_r_squared
                print("Airy函数拟合通过审查")
        
        if traditional_success and best_method is None:
            if is_fit_sane(analyzer.traditional_thickness, analyzer.traditional_thickness_error,
                          analyzer.traditional_r_squared):
                best_method = "色散校正非线性拟合"
                best_result = {'d': analyzer.traditional_thickness, 'err': analyzer.traditional_thickness_error}
                best_r_squared = analyzer.traditional_r_squared
                print("非线性拟合通过审查")
        
        if best_method is None:
            linear_avg_r2 = (analyzer.r2_10 + analyzer.r2_15) / 2
            best_method = "双角度线性拟合平均值"
            best_result = {'d': analyzer.thickness_avg, 'err': analyzer.thickness_std}
            best_r_squared = linear_avg_r2
            print("高级模型未通过审查，使用线性拟合结果")
        
        analyzer.thickness_final = best_result['d']
        analyzer.thickness_error = best_result['err']
        analyzer.final_method = best_method
        analyzer.final_r_squared = best_r_squared
        
        analyzer.create_final_figures()
        analyzer.print_results()
        
    except Exception as e:
        print(f"分析过程中发生错误: {e}")


if __name__ == "__main__":
    main()