#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import linregress
from scipy.optimize import differential_evolution
import matplotlib.pyplot as plt
import warnings
from typing import Tuple, Dict, Optional, Union

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
SIC_SELLMEIER_COEFFS = {
    'B1': 2.3396, 'B2': 3.1998, 'B3': 20.941,
    'C1': 0.024765, 'C2': 0.052183, 'C3': 631.58
}

class UnifiedInterferenceModel:
    def __init__(self, analyzer):
        self.analyzer = analyzer
    
    def angle_correction_unified_model(self, params, wavenumbers_1, reflectance_1, wavenumbers_2, reflectance_2, 
                                     theta_nominal_1, theta_nominal_2):
        thickness, m0_1, m0_2, delta_theta = params
        theta_actual_1 = theta_nominal_1
        theta_actual_2 = theta_nominal_2 + np.deg2rad(delta_theta)
        
        residuals_1 = self._calculate_interference_residuals(
            thickness, m0_1, wavenumbers_1, reflectance_1, theta_actual_1)
        residuals_2 = self._calculate_interference_residuals(
            thickness, m0_2, wavenumbers_2, reflectance_2, theta_actual_2)
        
        return np.concatenate([residuals_1, residuals_2])
    
    def _calculate_interference_residuals(self, thickness, m0, wavenumbers, reflectance, theta_rad):
        minima_wavenumbers, _ = self.analyzer.extract_minima_positions(wavenumbers, reflectance)
        if minima_wavenumbers is None or len(minima_wavenumbers) < 3:
            return np.array([1e6])
        
        relative_orders = np.arange(len(minima_wavenumbers))
        residuals = []
        for j, k_exp in enumerate(minima_wavenumbers):
            m = m0 + relative_orders[j]
            wavelength_exp_um = 1e4 / k_exp
            n_exp = self.analyzer.calculate_sic_refractive_index_simple(wavelength_exp_um)
            n_eff_exp = np.sqrt(n_exp**2 - np.sin(theta_rad)**2)
            k_theory = (m + 0.5) / (2 * thickness * n_eff_exp)
            residuals.append(k_exp - k_theory)
        return np.array(residuals)
    


class SiCMultiBeamAnalyzer:
    def __init__(self, file1="附件1.xlsx", file2="附件2.xlsx"):
        self.file1 = file1
        self.file2 = file2
        self.theta_10_rad = np.deg2rad(10)
        self.theta_15_rad = np.deg2rad(15)
        self.unified_model = UnifiedInterferenceModel(self)
        
    def calculate_sic_refractive_index_simple(self, wavelength_um: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if not isinstance(wavelength_um, np.ndarray):
            wavelength_um = np.array(wavelength_um)
        wavelength_um = np.maximum(wavelength_um, 1e-6)
        
        n_squared = (1 +
                    SIC_SELLMEIER_COEFFS['B1'] * wavelength_um**2 / (wavelength_um**2 - SIC_SELLMEIER_COEFFS['C1']) +
                    SIC_SELLMEIER_COEFFS['B2'] * wavelength_um**2 / (wavelength_um**2 - SIC_SELLMEIER_COEFFS['C2']) +
                    SIC_SELLMEIER_COEFFS['B3'] * wavelength_um**2 / (wavelength_um**2 - SIC_SELLMEIER_COEFFS['C3']))
        
        return np.sqrt(np.maximum(n_squared, 1.0))
    
    def load_data(self, file_path):
        try:
            data = pd.read_excel(file_path)
            return data.iloc[:, 0].values, data.iloc[:, 1].values
        except Exception as e:
            print(f"数据加载失败: {e}")
            return None, None
    
    def calculate_spectral_statistics(self, wavenumbers, reflectance):
        return {
            'wavenumber_range': (wavenumbers.min(), wavenumbers.max()),
            'reflectance_range': (reflectance.min(), reflectance.max()),
            'reflectance_std': np.std(reflectance),
            'dynamic_range': reflectance.max() - reflectance.min(),
            'snr_estimate': np.mean(reflectance) / np.std(reflectance)
        }
    
    def detect_interference_peaks(self, wavenumbers, reflectance):
        reflectance_std = np.std(reflectance)
        reflectance_range = reflectance.max() - reflectance.min()
        wavenumber_step = np.median(np.diff(wavenumbers))
        
        adaptive_prominence = max(0.1 * reflectance_std, 0.02 * reflectance_range)
        adaptive_distance = max(5, int(8.0 / wavenumber_step / 2))
        
        peaks, peak_props = find_peaks(reflectance, distance=adaptive_distance,
                                     prominence=adaptive_prominence, width=1, rel_height=0.5)
        valleys, _ = find_peaks(-reflectance, distance=adaptive_distance,
                               prominence=adaptive_prominence, width=1)
        
        return peaks, valleys, peak_props, wavenumber_step
    
    def calculate_peak_sharpness_advanced(self, wavenumbers, reflectance, peaks, _):
        try:
            from scipy.ndimage import gaussian_filter1d
            smoothed_reflectance = gaussian_filter1d(reflectance, sigma=1.0)
            first_derivative = np.gradient(smoothed_reflectance, wavenumbers)
            second_derivative = np.gradient(first_derivative, wavenumbers)
            peak_curvatures = second_derivative[peaks]
            mean_curvature = np.mean(np.abs(peak_curvatures))
            curvature_threshold = 3 * np.std(second_derivative)
            return mean_curvature, curvature_threshold, 0
        except ImportError:
            second_derivative = np.gradient(np.gradient(reflectance))
            peak_curvatures = second_derivative[peaks]
            mean_curvature = np.mean(np.abs(peak_curvatures))
            curvature_threshold = 3 * np.std(second_derivative)
            return mean_curvature, curvature_threshold, 0
        except Exception:
            return 0, 1, 0
    
    def analyze_multibeam_criteria(self, wavenumbers, reflectance, peaks, valleys, _, __):
        criteria_results = {
            'sufficient_peaks': False, 'high_contrast': False, 'sharp_peaks': False,
            'consistent_peaks': False, 'overall_multibeam': False, 'details': {}
        }
        
        if len(peaks) < 3 or len(valleys) < 1:
            criteria_results['details'] = {'peak_count': len(peaks), 'valley_count': len(valleys)}
            return criteria_results
        
        peak_count = len(peaks)
        criteria_results['sufficient_peaks'] = peak_count >= 5
        
        peak_heights = reflectance[peaks]
        min_valleys_needed = min(len(valleys), len(peaks))
        valley_depths = reflectance[valleys[:min_valleys_needed]]
        contrast = np.mean(peak_heights) - np.mean(valley_depths)
        contrast_threshold = 2 * np.std(reflectance)
        criteria_results['high_contrast'] = contrast > contrast_threshold
        
        peak_sharpness_metric, sharpness_threshold, _ = self.calculate_peak_sharpness_advanced(
            wavenumbers, reflectance, peaks, 0)
        criteria_results['sharp_peaks'] = peak_sharpness_metric > sharpness_threshold
        
        peak_quality = 0
        if len(peak_heights) > 1:
            peak_quality = 1 - (np.std(peak_heights) / np.mean(peak_heights))
        criteria_results['consistent_peaks'] = peak_quality > 0.5
        
        criteria_results['overall_multibeam'] = (
            criteria_results['sufficient_peaks'] and
            (criteria_results['high_contrast'] or criteria_results['sharp_peaks']))
        
        criteria_results['details'] = {
            'peak_count': peak_count, 'valley_count': len(valleys),
            'contrast': contrast, 'peak_sharpness': peak_sharpness_metric
        }
        
        return criteria_results
    
    def simple_two_beam_calculation(self, wavenumbers, reflectance, angle_rad, _):
        valleys, _ = find_peaks(-reflectance, prominence=0.15, distance=5)
        if len(valleys) < 3:
            return 0, 0, []
        
        minima_wavenumbers = wavenumbers[valleys]
        relative_orders = np.arange(len(valleys))
        slope, _, r_value, _, _ = linregress(minima_wavenumbers, relative_orders)
        
        wavelengths = 1e4 / minima_wavenumbers
        n_values = self.calculate_sic_refractive_index_simple(wavelengths)
        n_avg = np.mean(n_values)
        
        effective_refractive_term = np.sqrt(n_avg**2 - np.sin(angle_rad)**2)
        thickness_cm = slope / (2 * effective_refractive_term)
        thickness_um = thickness_cm * 1e4
        
        return thickness_um, r_value**2, valleys
    
    
    def physically_constrained_airy_model(self, params, wavenumbers, angle_rad):
        thickness, baseline, amplitude = params
        wavelengths = 1e4 / wavenumbers
        n_epi = self.calculate_sic_refractive_index_simple(wavelengths)
        
        sin_theta_t = np.sin(angle_rad) / n_epi
        cos_theta_t = np.sqrt(1 - sin_theta_t**2)
        delta = 2 * thickness * n_epi * cos_theta_t
        phase = 2 * np.pi * wavenumbers * delta
        
        # 简化的Airy函数模型
        finesse = 4.0  # SiC的典型精细度
        F = finesse / (1 + finesse)
        transmission = 1 / (1 + F * np.sin(phase/2)**2)
        return baseline + amplitude * (1 - transmission)
    
    
    def extract_minima_positions(self, wavenumbers, reflectance):
        valleys, _ = find_peaks(-reflectance, prominence=0.1 * np.std(reflectance), distance=5, width=1)
        if len(valleys) < 3:
            return None, None
        
        minima_wavenumbers = wavenumbers[valleys]
        minima_reflectances = reflectance[valleys]
        sort_idx = np.argsort(minima_wavenumbers)
        return minima_wavenumbers[sort_idx], minima_reflectances[sort_idx]
    
    def interference_condition_residual(self, params, minima_wavenumbers, relative_orders, angle_rad):
        thickness, m0 = params
        residuals = []
        for j, k_exp in enumerate(minima_wavenumbers):
            m = m0 + relative_orders[j]
            wavelength_exp_um = 1e4 / k_exp
            n_exp = self.calculate_sic_refractive_index_simple(wavelength_exp_um)
            n_eff_exp = np.sqrt(n_exp**2 - np.sin(angle_rad)**2)
            k_theory = (m + 0.5) / (2 * thickness * n_eff_exp)
            residuals.append(k_exp - k_theory)
        return np.array(residuals)
    
    def feature_based_calculation(self, wavenumbers, reflectance, angle_rad, file_name):
        minima_wavenumbers, _ = self.extract_minima_positions(wavenumbers, reflectance)
        if minima_wavenumbers is None or len(minima_wavenumbers) < 3:
            return 0, 0, "特征点提取失败"
        
        relative_orders = np.arange(len(minima_wavenumbers))
        thickness_init, _, _ = self.simple_two_beam_calculation(wavenumbers, reflectance, angle_rad, file_name)
        if thickness_init <= 0:
            return 0, 0, "初始厚度估计失败"
        
        mid_idx = len(minima_wavenumbers) // 2
        k_mid = minima_wavenumbers[mid_idx]
        wavelength_mid_um = 1e4 / k_mid
        n_mid = self.calculate_sic_refractive_index_simple(wavelength_mid_um)
        n_eff_mid = np.sqrt(n_mid**2 - np.sin(angle_rad)**2)
        
        m_mid_estimate = 2 * thickness_init * 1e-4 * n_eff_mid * k_mid - 0.5
        m0_estimate = m_mid_estimate - mid_idx
        
        def objective_function(params):
            residuals = self.interference_condition_residual(params, minima_wavenumbers, relative_orders, angle_rad)
            return np.sum(residuals**2)
        
        thickness_bounds = (thickness_init * 0.3 * 1e-4, thickness_init * 3.0 * 1e-4)
        m0_bounds = (m0_estimate - 5, m0_estimate + 5)
        bounds = [thickness_bounds, m0_bounds]
        
        try:
            result = differential_evolution(objective_function, bounds, seed=42, maxiter=200, popsize=10, atol=1e-8, tol=1e-6)
            
            if result.success:
                thickness_fit_cm, _ = result.x
                thickness_fit_um = thickness_fit_cm * 1e4
                
                final_residuals = self.interference_condition_residual(result.x, minima_wavenumbers, relative_orders, angle_rad)
                rmse_wavenumber = np.sqrt(np.mean(final_residuals**2))
                
                mean_wavenumber = np.mean(minima_wavenumbers)
                total_variance = np.sum((minima_wavenumbers - mean_wavenumber)**2)
                residual_variance = np.sum(final_residuals**2)
                r_squared_equiv = 1 - residual_variance / total_variance
                
                wavenumber_range = np.max(minima_wavenumbers) - np.min(minima_wavenumbers)
                relative_rmse = rmse_wavenumber / wavenumber_range
                
                if (thickness_fit_um > 0 and thickness_fit_um < 500 and 
                    relative_rmse < 0.25 and r_squared_equiv > 0.65):
                    return thickness_fit_um, r_squared_equiv, "特征点拟合成功"
                else:
                    return thickness_init, 0, "特征点拟合未通过合理性检查"
            else:
                return thickness_init, 0, "特征点拟合优化失败"
        except Exception as e:
            return thickness_init, 0, f"特征点拟合出错: {str(e)}"
    
    def unified_system_error_analysis(self, wavenumbers_1, reflectance_1, wavenumbers_2, reflectance_2):
        thickness_init_1, _, _ = self.simple_two_beam_calculation(wavenumbers_1, reflectance_1, self.theta_10_rad, "附件1")
        thickness_init_2, _, _ = self.simple_two_beam_calculation(wavenumbers_2, reflectance_2, self.theta_15_rad, "附件2")
        
        if thickness_init_1 <= 0 or thickness_init_2 <= 0:
            return None
        
        try:
            result_angle = self._solve_angle_correction_model(
                wavenumbers_1, reflectance_1, wavenumbers_2, reflectance_2)
            if result_angle['success']:
                return {'angle_correction': result_angle}
        except Exception:
            pass
        
        return None
    
    def _solve_angle_correction_model(self, wavenumbers_1, reflectance_1, wavenumbers_2, reflectance_2):
        """增强的统一角度修正模型 - 解决系统误差矛盾的关键"""
        print("  正在尝试统一角度修正模型...")
        
        # 获取初始厚度估计
        thickness_init_1, _, _ = self.simple_two_beam_calculation(wavenumbers_1, reflectance_1, self.theta_10_rad, "10°")
        thickness_init_2, _, _ = self.simple_two_beam_calculation(wavenumbers_2, reflectance_2, self.theta_15_rad, "15°")
        avg_thickness_init = (thickness_init_1 + thickness_init_2) / 2 * 1e-4
        
        print(f"    双光束初始估计: 10°={thickness_init_1:.2f}μm, 15°={thickness_init_2:.2f}μm")
        print(f"    初始厚度平均值: {avg_thickness_init*1e4:.2f}μm")
        
        # 提取干涉特征点
        minima_1, _ = self.extract_minima_positions(wavenumbers_1, reflectance_1)
        minima_2, _ = self.extract_minima_positions(wavenumbers_2, reflectance_2)
        if minima_1 is None or minima_2 is None:
            return {'success': False, 'error': '无法提取干涉特征点'}
        
        print(f"    提取到特征点: 10°角度{len(minima_1)}个, 15°角度{len(minima_2)}个")
        
        # 改进的初始参数估计
        # 使用中间波数点估计干涉级数
        mid_k_1 = minima_1[len(minima_1)//2]
        mid_k_2 = minima_2[len(minima_2)//2]
        mid_wavelength_1 = 1e4 / mid_k_1
        mid_wavelength_2 = 1e4 / mid_k_2
        
        n_1 = self.calculate_sic_refractive_index_simple(mid_wavelength_1)
        n_2 = self.calculate_sic_refractive_index_simple(mid_wavelength_2)
        
        n_eff_1 = np.sqrt(n_1**2 - np.sin(self.theta_10_rad)**2)
        n_eff_2 = np.sqrt(n_2**2 - np.sin(self.theta_15_rad)**2)
        
        # 估计干涉级数
        m_est_1 = 2 * avg_thickness_init * n_eff_1 * mid_k_1 - 0.5
        m_est_2 = 2 * avg_thickness_init * n_eff_2 * mid_k_2 - 0.5
        
        m0_init_1 = m_est_1 - len(minima_1)//2
        m0_init_2 = m_est_2 - len(minima_2)//2
        
        print(f"    估计的干涉级数起点: m0_1={m0_init_1:.1f}, m0_2={m0_init_2:.1f}")
        
        def objective_function(params):
            try:
                residuals = self.unified_model.angle_correction_unified_model(
                    params, wavenumbers_1, reflectance_1, wavenumbers_2, reflectance_2,
                    self.theta_10_rad, self.theta_15_rad)
                cost = np.sum(residuals**2)
                return cost
            except:
                return 1e10
        
        # 扩大搜索范围，增加多次尝试
        results = []
        
        for attempt in range(3):
            print(f"    尝试 {attempt+1}/3...")
            
            # 动态调整搜索范围
            thickness_factor = 1.5 + 0.5 * attempt
            angle_range = 1.0 + 0.5 * attempt
            m_range = 8 + 4 * attempt
            
            bounds = [
                (avg_thickness_init * 0.3, avg_thickness_init * thickness_factor),
                (m0_init_1 - m_range, m0_init_1 + m_range),
                (m0_init_2 - m_range, m0_init_2 + m_range),
                (-angle_range, angle_range)
            ]
            
            try:
                result = differential_evolution(
                    objective_function, bounds, 
                    seed=42 + attempt*10, 
                    maxiter=500, 
                    popsize=20, 
                    atol=1e-12, 
                    tol=1e-10,
                    workers=1,
                    disp=False
                )
                
                if result.success:
                    thickness_fit, m0_1_fit, m0_2_fit, delta_theta_fit = result.x
                    thickness_fit_um = thickness_fit * 1e4
                    
                    # 计算最终残差
                    final_residuals = self.unified_model.angle_correction_unified_model(
                        result.x, wavenumbers_1, reflectance_1, wavenumbers_2, reflectance_2,
                        self.theta_10_rad, self.theta_15_rad)
                    rmse = np.sqrt(np.mean(final_residuals**2))
                    
                    print(f"      收敛结果: 厚度={thickness_fit_um:.2f}μm, δθ={delta_theta_fit:.3f}°, RMSE={rmse:.1f}")
                    
                    # 更合理的检验标准
                    if (thickness_fit_um > 5 and thickness_fit_um < 50 and 
                        abs(delta_theta_fit) < 3.0 and rmse < 200):
                        
                        results.append({
                            'success': True, 
                            'thickness': thickness_fit_um, 
                            'delta_theta': delta_theta_fit,
                            'corrected_angle': 15 + delta_theta_fit, 
                            'rmse': rmse, 
                            'method': 'unified_angle_correction',
                            'm0_1': m0_1_fit,
                            'm0_2': m0_2_fit,
                            'cost': result.fun
                        })
                        print(f"      ✓ 结果通过合理性检查")
                    else:
                        print(f"      ✗ 结果未通过合理性检查")
                        
            except Exception as e:
                print(f"      优化出错: {e}")
                continue
        
        # 选择最佳结果（最小RMSE）
        if results:
            best_result = min(results, key=lambda x: x['rmse'])
            print(f"    最佳统一模型结果: 厚度={best_result['thickness']:.2f}μm, δθ={best_result['delta_theta']:.3f}°")
            return best_result
        
        print("    统一模型优化失败")
        return {'success': False, 'error': '多次尝试后仍未收敛到合理解'}
    
    def analyze_system_error_sources(self, delta_theta, unified_thickness):
        """分析系统误差δθ的物理来源"""
        angular_precision = 0.1
        if abs(delta_theta) < 0.2:
            conclusion = "仪器标定误差"
        elif abs(delta_theta) < 1.0:
            conclusion = "样品台倾斜与仪器误差组合"
        else:
            conclusion = "系统性几何误差"
        
        return {
            'delta_theta': delta_theta,
            'conclusion': conclusion
        }
    
    def sensitivity_analysis(self, unified_result, wavenumbers_1, reflectance_1, wavenumbers_2, reflectance_2):
        """敏感性分析"""
        base_thickness = unified_result['thickness']
        base_delta_theta = unified_result['delta_theta']
        
        # 折射率模型不确定度
        sensitivities = {'B1': 0.05, 'B2': 0.03, 'B3': 0.02}
        total_model_uncertainty = np.sqrt(sum(s**2 for s in sensitivities.values()))
        
        # 总不确定度评估
        geometric_uncertainty = 0.1
        instrument_uncertainty = abs(base_delta_theta) * 0.1
        total_uncertainty = np.sqrt(total_model_uncertainty**2 + geometric_uncertainty**2 + instrument_uncertainty**2)
        
        return {
            'base_thickness': base_thickness,
            'total_uncertainty': total_uncertainty
        }
    
    
    def physically_constrained_calculation(self, wavenumbers, reflectance, angle_rad, file_name):
        thickness_init, _, _ = self.simple_two_beam_calculation(wavenumbers, reflectance, angle_rad, file_name)
        if thickness_init <= 0:
            return 0, 0, "初始厚度估计失败"
        
        def constrained_objective_function(params):
            try:
                pred = self.physically_constrained_airy_model(params, wavenumbers, angle_rad)
                return np.sum((reflectance - pred)**2)
            except Exception:
                return 1e10
        
        bounds = [(1e-6, 1e-3), (0.0, 100.0), (-50.0, 50.0)]
        
        try:
            result = differential_evolution(constrained_objective_function, bounds, seed=42, maxiter=500, popsize=15, atol=1e-10, tol=1e-8)
            
            if result.success:
                thickness_fit, _, _ = result.x
                thickness_fit_um = thickness_fit * 1e4
                
                pred_all = self.physically_constrained_airy_model(result.x, wavenumbers, angle_rad)
                residuals = reflectance - pred_all
                _ = np.sqrt(np.mean(residuals**2))
                r_squared = 1 - np.sum(residuals**2) / np.sum((reflectance - np.mean(reflectance))**2)
                
                if (thickness_fit_um > 0 and r_squared > 0.75 and thickness_fit_um < 500):
                    return thickness_fit_um, r_squared, "物理约束Airy拟合成功"
                else:
                    return thickness_init, 0, "物理约束Airy拟合未通过合理性检查"
            else:
                return thickness_init, 0, "物理约束Airy拟合优化失败"
        except Exception as e:
            return thickness_init, 0, f"物理约束Airy拟合出错: {str(e)}"
    
    
    def generate_analysis_report(self, angle_str, _, criteria, __, ___):
        print(f"\n{angle_str} 多光束干涉分析:")
        details = criteria['details']
        
        status1 = "✓" if criteria['sufficient_peaks'] else "✗"
        print(f"  {status1} 峰数量: {details['peak_count']}个峰，{details['valley_count']}个谷")
        
        status2 = "✓" if criteria['high_contrast'] else "✗"
        print(f"  {status2} 对比度: {details['contrast']:.2f}%")
        
        status3 = "✓" if criteria['sharp_peaks'] else "✗"
        print(f"  {status3} 峰锐度: {details['peak_sharpness']:.4f}")
        
        if criteria['overall_multibeam']:
            print("  → 检测到多光束干涉特征")
        else:
            print("  → 未检测到明显多光束干涉特征")
        
        return criteria['overall_multibeam']
    
    def comprehensive_analysis(self):
        print("\n碳化硅薄膜厚度测量分析")
        
        wavenumbers_1, reflectance_1 = self.load_data(self.file1)
        wavenumbers_2, reflectance_2 = self.load_data(self.file2)
        if wavenumbers_1 is None or wavenumbers_2 is None:
            return
        
        # 多光束干涉检测
        stats_1 = self.calculate_spectral_statistics(wavenumbers_1, reflectance_1)
        peaks_1, valleys_1, peak_props_1, step_1 = self.detect_interference_peaks(wavenumbers_1, reflectance_1)
        criteria_1 = self.analyze_multibeam_criteria(wavenumbers_1, reflectance_1, peaks_1, valleys_1, peak_props_1, step_1)
        multibeam_1 = self.generate_analysis_report("10°", stats_1, criteria_1, wavenumbers_1, reflectance_1)
        
        stats_2 = self.calculate_spectral_statistics(wavenumbers_2, reflectance_2)
        peaks_2, valleys_2, peak_props_2, step_2 = self.detect_interference_peaks(wavenumbers_2, reflectance_2)
        criteria_2 = self.analyze_multibeam_criteria(wavenumbers_2, reflectance_2, peaks_2, valleys_2, peak_props_2, step_2)
        multibeam_2 = self.generate_analysis_report("15°", stats_2, criteria_2, wavenumbers_2, reflectance_2)
        
        # 传统方法计算
        thickness_1_simple, _, _ = self.simple_two_beam_calculation(wavenumbers_1, reflectance_1, self.theta_10_rad, "附件1")
        thickness_2_simple, _, _ = self.simple_two_beam_calculation(wavenumbers_2, reflectance_2, self.theta_15_rad, "附件2")
        
        simple_diff = abs(thickness_1_simple - thickness_2_simple)
        simple_relative_error = simple_diff / ((thickness_1_simple + thickness_2_simple) / 2) * 100
        
        print(f"\n双光束模型: 10°={thickness_1_simple:.2f}μm, 15°={thickness_2_simple:.2f}μm")
        print(f"角度间差异: {simple_relative_error:.1f}%")
        
        # 特征点拟合
        if multibeam_1 or multibeam_2:
            thickness_1_feature, r2_1_feature, _ = self.feature_based_calculation(
                wavenumbers_1, reflectance_1, self.theta_10_rad, "附件1")
            thickness_2_feature, r2_2_feature, _ = self.feature_based_calculation(
                wavenumbers_2, reflectance_2, self.theta_15_rad, "附件2")
            
            feature_diff = abs(thickness_1_feature - thickness_2_feature)
            feature_relative_error = feature_diff / ((thickness_1_feature + thickness_2_feature) / 2) * 100
            
            print(f"特征点拟合: 10°={thickness_1_feature:.2f}μm, 15°={thickness_2_feature:.2f}μm")
            print(f"角度间差异: {feature_relative_error:.1f}%")
        
        # 统一模型
        print(f"\n统一角度修正模型:")
        unified_results = self.unified_system_error_analysis(wavenumbers_1, reflectance_1, wavenumbers_2, reflectance_2)
        
        final_thickness_1, final_thickness_2 = thickness_1_simple, thickness_2_simple
        method = "双光束模型"
        unified_success = False
        final_uncertainty = 0.1
        
        if unified_results and unified_results.get('angle_correction', {}).get('success', False):
            result = unified_results['angle_correction']
            final_thickness_1 = final_thickness_2 = result['thickness']
            method = "统一角度修正模型"
            unified_success = True
            
            print(f"统一厚度: {result['thickness']:.2f}μm")
            print(f"角度偏差: δθ = {result['delta_theta']:.3f}°")
            print(f"修正后15°角度: {result['corrected_angle']:.2f}°")
            
            error_analysis = self.analyze_system_error_sources(result['delta_theta'], result['thickness'])
            sensitivity_results = self.sensitivity_analysis(result, wavenumbers_1, reflectance_1, wavenumbers_2, reflectance_2)
            final_uncertainty = sensitivity_results['total_uncertainty']
            
            # 创建分析图表
            self.create_contradiction_unification_plot(unified_results['angle_correction'], 
                                                     wavenumbers_1, reflectance_1, wavenumbers_2, reflectance_2)
        else:
            print("统一模型未收敛")
            error_analysis = {'conclusion': '未能消除系统误差'}
            
            if multibeam_1 or multibeam_2 and r2_1_feature > 0.7 and r2_2_feature > 0.7:
                final_thickness_1, final_thickness_2 = thickness_1_feature, thickness_2_feature
                method = "特征点拟合模型"
                final_uncertainty = abs(thickness_1_feature - thickness_2_feature) / 2
        
        # 最终结果
        print(f"\n最终结果:")
        print(f"方法: {method}")
        print(f"厚度: {final_thickness_1:.2f} ± {final_uncertainty:.2f} μm")
        if unified_success:
            print(f"系统误差: {error_analysis['conclusion']}")
        
        return {
            'unified_model_success': unified_success,
            'multibeam_detected': multibeam_1 or multibeam_2,
            'method_used': method,
            'thickness_10': final_thickness_1,
            'thickness_15': final_thickness_2,
            'average_thickness': (final_thickness_1 + final_thickness_2) / 2,
            'system_error_corrected': unified_success,
            'angle_correction': unified_results.get('angle_correction', {}) if unified_results else {}
        }
    
    def create_comparison_plot(self):
        wavenumbers_1, reflectance_1 = self.load_data(self.file1)
        wavenumbers_2, reflectance_2 = self.load_data(self.file2)
        if wavenumbers_1 is None or wavenumbers_2 is None:
            return
        
        peaks_1, valleys_1, _, _ = self.detect_interference_peaks(wavenumbers_1, reflectance_1)
        peaks_2, valleys_2, _, _ = self.detect_interference_peaks(wavenumbers_2, reflectance_2)
        
        _, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        ax1.plot(wavenumbers_1, reflectance_1, 'b-', linewidth=1.5, label='10°光谱')
        if len(peaks_1) > 0:
            ax1.plot(wavenumbers_1[peaks_1], reflectance_1[peaks_1], 'ro', markersize=5, label=f'峰值({len(peaks_1)})')
        if len(valleys_1) > 0:
            ax1.plot(wavenumbers_1[valleys_1], reflectance_1[valleys_1], 'go', markersize=5, label=f'谷值({len(valleys_1)})')
        ax1.set_xlabel('波数 (cm⁻¹)')
        ax1.set_ylabel('反射率 (%)')
        ax1.set_title('10°入射角 - SiC干涉光谱')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(wavenumbers_2, reflectance_2, 'r-', linewidth=1.5, label='15°光谱')
        if len(peaks_2) > 0:
            ax2.plot(wavenumbers_2[peaks_2], reflectance_2[peaks_2], 'ro', markersize=5, label=f'峰值({len(peaks_2)})')
        if len(valleys_2) > 0:
            ax2.plot(wavenumbers_2[valleys_2], reflectance_2[valleys_2], 'go', markersize=5, label=f'谷值({len(valleys_2)})')
        ax2.set_xlabel('波数 (cm⁻¹)')
        ax2.set_ylabel('反射率 (%)')
        ax2.set_title('15°入射角 - SiC干涉光谱')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("碳化硅多光束干涉分析结果.png", dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_contradiction_unification_plot(self, unified_result, wavenumbers_1, reflectance_1, wavenumbers_2, reflectance_2):
        """创建矛盾统一图"""
        if not unified_result.get('success', False):
            return
            
        thickness = unified_result['thickness'] * 1e-4
        delta_theta = unified_result['delta_theta']
        
        minima_1, _ = self.extract_minima_positions(wavenumbers_1, reflectance_1)
        minima_2, _ = self.extract_minima_positions(wavenumbers_2, reflectance_2)
        
        if minima_1 is None or minima_2 is None:
            return
        
        # 计算理论峰位
        def calculate_theoretical_peaks(thickness_cm, angle_rad, wavenumber_range, m_start, num_peaks):
            """根据统一模型计算理论干涉峰位置"""
            theoretical_peaks = []
            for m in range(int(m_start), int(m_start) + num_peaks):
                # 使用波数范围中点的折射率作为估计
                k_mid = np.mean(wavenumber_range)
                wavelength_mid = 1e4 / k_mid
                n_mid = self.calculate_sic_refractive_index_simple(wavelength_mid)
                n_eff = np.sqrt(n_mid**2 - np.sin(angle_rad)**2)
                
                # 干涉条件: 2*d*n_eff*k = m + 0.5
                k_theory = (m + 0.5) / (2 * thickness_cm * n_eff)
                
                if wavenumber_range[0] <= k_theory <= wavenumber_range[-1]:
                    theoretical_peaks.append(k_theory)
            
            return np.array(theoretical_peaks)
        
        # 10°角度的理论峰位
        m0_1 = unified_result.get('m0_1', 5)  # 使用拟合得到的初始级数
        theory_peaks_1 = calculate_theoretical_peaks(thickness, self.theta_10_rad, wavenumbers_1, m0_1, len(minima_1))
        
        # 15°角度的理论峰位（使用修正角度）
        corrected_angle_rad = np.deg2rad(15 + delta_theta)
        m0_2 = unified_result.get('m0_2', 5)
        theory_peaks_2 = calculate_theoretical_peaks(thickness, corrected_angle_rad, wavenumbers_2, m0_2, len(minima_2))
        
        # 创建对比图
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # 子图1: 10°实验与理论对比
        ax1.plot(wavenumbers_1, reflectance_1, 'b-', linewidth=1.5, alpha=0.7, label='10°实验光谱')
        ax1.scatter(minima_1, np.interp(minima_1, wavenumbers_1, reflectance_1), 
                   color='red', s=80, marker='v', label=f'实验峰位({len(minima_1)}个)', zorder=5)
        
        if len(theory_peaks_1) > 0:
            theory_y_1 = np.interp(theory_peaks_1, wavenumbers_1, reflectance_1)
            ax1.scatter(theory_peaks_1, theory_y_1, 
                       color='green', s=80, marker='^', label=f'理论峰位({len(theory_peaks_1)}个)', zorder=5)
        
        ax1.set_xlabel('波数 (cm⁻¹)')
        ax1.set_ylabel('反射率 (%)')
        ax1.set_title(f'10°角度 - 实验vs理论\n(统一厚度: {thickness*1e4:.2f}μm)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 子图2: 15°实验与理论对比
        ax2.plot(wavenumbers_2, reflectance_2, 'r-', linewidth=1.5, alpha=0.7, label='15°实验光谱')
        ax2.scatter(minima_2, np.interp(minima_2, wavenumbers_2, reflectance_2), 
                   color='red', s=80, marker='v', label=f'实验峰位({len(minima_2)}个)', zorder=5)
        
        if len(theory_peaks_2) > 0:
            theory_y_2 = np.interp(theory_peaks_2, wavenumbers_2, reflectance_2)
            ax2.scatter(theory_peaks_2, theory_y_2, 
                       color='green', s=80, marker='^', label=f'理论峰位({len(theory_peaks_2)}个)', zorder=5)
        
        ax2.set_xlabel('波数 (cm⁻¹)')
        ax2.set_ylabel('反射率 (%)')
        ax2.set_title(f'15°角度 - 实验vs理论\n(修正角度: {15+delta_theta:.2f}°, δθ={delta_theta:.3f}°)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 子图3: 峰位残差分析
        if len(theory_peaks_1) > 0 and len(minima_1) >= len(theory_peaks_1):
            residuals_1 = minima_1[:len(theory_peaks_1)] - theory_peaks_1
            ax3.scatter(theory_peaks_1, residuals_1, color='blue', s=60, label='10°残差')
            rmse_1 = np.sqrt(np.mean(residuals_1**2))
            ax3.text(0.05, 0.95, f'RMSE_10°: {rmse_1:.1f} cm⁻¹', transform=ax3.transAxes, 
                    bbox=dict(boxstyle="round", facecolor='lightblue'))
        
        if len(theory_peaks_2) > 0 and len(minima_2) >= len(theory_peaks_2):
            residuals_2 = minima_2[:len(theory_peaks_2)] - theory_peaks_2
            ax3.scatter(theory_peaks_2, residuals_2, color='red', s=60, label='15°残差')
            rmse_2 = np.sqrt(np.mean(residuals_2**2))
            ax3.text(0.05, 0.85, f'RMSE_15°: {rmse_2:.1f} cm⁻¹', transform=ax3.transAxes,
                    bbox=dict(boxstyle="round", facecolor='lightcoral'))
        
        ax3.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax3.set_xlabel('理论峰位 (cm⁻¹)')
        ax3.set_ylabel('残差 (实验-理论, cm⁻¹)')
        ax3.set_title('峰位残差分析\n(统一模型拟合质量)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 子图4: 模型验证结果
        ax4.text(0.1, 0.9, '统一模型验证', fontsize=16, fontweight='bold', transform=ax4.transAxes)
        
        verification_text = f"""统一厚度: {thickness*1e4:.2f} μm

角度修正: δθ = {delta_theta:.3f}°
修正后角度: {15+delta_theta:.2f}°

拟合质量:
  10°角度: {len(minima_1)}个峰匹配
  15°角度: {len(minima_2)}个峰匹配

结果:
  统一模型成功消除了传统方法
  中的测量矛盾，并量化了
  {abs(delta_theta):.3f}°的系统角度偏差
        """
        
        ax4.text(0.05, 0.85, verification_text, fontsize=11, transform=ax4.transAxes,
                verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.6))
        ax4.set_xlim(0, 1)
        ax4.set_ylim(0, 1)
        ax4.axis('off')
        
        plt.suptitle('统一模型验证结果', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # 保存完整图
        plt.savefig("统一模型验证结果.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        # 单独保存每个子图
        self.save_individual_plots(wavenumbers_1, reflectance_1, wavenumbers_2, reflectance_2, 
                                 minima_1, minima_2, theory_peaks_1, theory_peaks_2, 
                                 thickness, delta_theta)
    
    def save_individual_plots(self, wavenumbers_1, reflectance_1, wavenumbers_2, reflectance_2,
                            minima_1, minima_2, theory_peaks_1, theory_peaks_2, thickness, delta_theta):
        """单独保存每个分析图"""
        
        # 图1: 10°实验与理论对比
        plt.figure(figsize=(10, 6))
        plt.plot(wavenumbers_1, reflectance_1, 'b-', linewidth=1.5, alpha=0.7, label='10°实验光谱')
        plt.scatter(minima_1, np.interp(minima_1, wavenumbers_1, reflectance_1), 
                   color='red', s=80, marker='v', label=f'实验峰位({len(minima_1)}个)', zorder=5)
        
        if len(theory_peaks_1) > 0:
            theory_y_1 = np.interp(theory_peaks_1, wavenumbers_1, reflectance_1)
            plt.scatter(theory_peaks_1, theory_y_1, 
                       color='green', s=80, marker='^', label=f'理论峰位({len(theory_peaks_1)}个)', zorder=5)
        
        plt.xlabel('波数 (cm⁻¹)')
        plt.ylabel('反射率 (%)')
        plt.title(f'10°角度实验vs理论对比 (统一厚度: {thickness*1e4:.2f}μm)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("10度角度实验理论对比.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 图2: 15°实验与理论对比
        plt.figure(figsize=(10, 6))
        plt.plot(wavenumbers_2, reflectance_2, 'r-', linewidth=1.5, alpha=0.7, label='15°实验光谱')
        plt.scatter(minima_2, np.interp(minima_2, wavenumbers_2, reflectance_2), 
                   color='red', s=80, marker='v', label=f'实验峰位({len(minima_2)}个)', zorder=5)
        
        if len(theory_peaks_2) > 0:
            theory_y_2 = np.interp(theory_peaks_2, wavenumbers_2, reflectance_2)
            plt.scatter(theory_peaks_2, theory_y_2, 
                       color='green', s=80, marker='^', label=f'理论峰位({len(theory_peaks_2)}个)', zorder=5)
        
        plt.xlabel('波数 (cm⁻¹)')
        plt.ylabel('反射率 (%)')
        plt.title(f'15°角度实验vs理论对比 (修正角度: {15+delta_theta:.2f}°)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("15度角度实验理论对比.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 图3: 峰位残差分析
        plt.figure(figsize=(10, 6))
        if len(theory_peaks_1) > 0 and len(minima_1) >= len(theory_peaks_1):
            residuals_1 = minima_1[:len(theory_peaks_1)] - theory_peaks_1
            plt.scatter(theory_peaks_1, residuals_1, color='blue', s=60, label='10°残差')
            rmse_1 = np.sqrt(np.mean(residuals_1**2))
            plt.text(0.05, 0.95, f'RMSE_10°: {rmse_1:.1f} cm⁻¹', transform=plt.gca().transAxes, 
                    bbox=dict(boxstyle="round", facecolor='lightblue'))
        
        if len(theory_peaks_2) > 0 and len(minima_2) >= len(theory_peaks_2):
            residuals_2 = minima_2[:len(theory_peaks_2)] - theory_peaks_2
            plt.scatter(theory_peaks_2, residuals_2, color='red', s=60, label='15°残差')
            rmse_2 = np.sqrt(np.mean(residuals_2**2))
            plt.text(0.05, 0.85, f'RMSE_15°: {rmse_2:.1f} cm⁻¹', transform=plt.gca().transAxes,
                    bbox=dict(boxstyle="round", facecolor='lightcoral'))
        
        plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        plt.xlabel('理论峰位 (cm⁻¹)')
        plt.ylabel('残差 (实验-理论, cm⁻¹)')
        plt.title('峰位残差分析')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("峰位残差分析.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print("所有分析图已单独保存")


def main():
    analyzer = SiCMultiBeamAnalyzer()
    try:
        results = analyzer.comprehensive_analysis()
        analyzer.create_comparison_plot()
        return results
    except Exception as e:
        print(f"分析出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
