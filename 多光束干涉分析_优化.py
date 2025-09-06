#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
硅外延层红外干涉法厚度测量：多光束干涉分析（优化版）
修复了Airy模型问题并添加了灵敏度分析
"""

import pandas as pd
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import linregress
from scipy.optimize import curve_fit, differential_evolution
import matplotlib.pyplot as plt
import warnings
from typing import Tuple, Dict, Optional, Union

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300

class EnhancedInterferenceAnalyzer:
    """增强的干涉厚度分析器"""
    
    def __init__(self, data_10_path="附件3.xlsx", data_15_path="附件4.xlsx"):
        self.data_10 = pd.read_excel(data_10_path)
        self.data_15 = pd.read_excel(data_15_path)
        self.theta_10_rad = np.deg2rad(10)
        self.theta_15_rad = np.deg2rad(15)
        
        # 物理常数
        self.n_air = 1.0  # 空气折射率
        
        print("=" * 80)
        print("硅外延层红外干涉法厚度测量：干涉分析（优化版）")
        print("=" * 80)
        
    def silicon_refractive_index(self, wavenumber_cm: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """硅的折射率计算 - Sellmeier方程"""
        wavelength_um = 1e4 / wavenumber_cm
        lambda_sq = wavelength_um**2
        
        # Sellmeier方程参数
        A1, A2, A3 = 10.6684293, 0.0030434, 1.54133408
        B1, B2, B3 = 0.301516**2, 1.13475115**2, 1104**2
        
        n_squared = 1 + (A1 * lambda_sq)/(lambda_sq - B1) + \
                        (A2 * lambda_sq)/(lambda_sq - B2) + \
                        (A3 * lambda_sq)/(lambda_sq - B3)
        
        return np.sqrt(n_squared)
    
    def simple_peak_detection(self):
        """简化的峰值检测（仅用于数据提取）"""
        def detect_valleys(data, angle_str):
            wavenumbers = data.iloc[:, 0].values
            reflectance = data.iloc[:, 1].values
            
            # 基本统计分析
            reflectance_std = np.std(reflectance)
            reflectance_range = reflectance.max() - reflectance.min()
            snr = reflectance_range / reflectance_std
            
            # 简化的阈值设置
            adaptive_prominence = max(0.15 * reflectance_std, 0.03 * reflectance_range)
            wavenumber_step = np.median(np.diff(wavenumbers))
            adaptive_distance = max(3, int(8.0 / wavenumber_step / 2))
            
            print(f"  {angle_str}: SNR={snr:.2f}, 检测到的峰值数量...")
            
            # 谷值检测
            valleys, _ = find_peaks(
                -reflectance, 
                distance=adaptive_distance,
                prominence=adaptive_prominence, 
                width=1
            )
            
            # 存储基本统计信息
            basic_stats = {
                'valley_count': len(valleys),
                'snr': snr,
                'prominence': adaptive_prominence,
                'distance': adaptive_distance
            }
            
            return valleys, basic_stats
        
        print("\n峰值检测:")
        self.valleys_10, self.stats_10 = detect_valleys(self.data_10, "10°")
        self.valleys_15, self.stats_15 = detect_valleys(self.data_15, "15°")
        
        print(f"结果: 10°检测到{len(self.valleys_10)}个谷值, 15°检测到{len(self.valleys_15)}个谷值")
    
    def extract_interference_data(self):
        """提取干涉数据点"""
        def extract_minima(data, valleys_idx, angle_str, stats):
            wavenumbers = data.iloc[:, 0].values
            reflectance = data.iloc[:, 1].values
            
            if len(valleys_idx) == 0:
                return np.array([]), np.array([]), np.array([])
            
            # 边缘排除 - 避免边界效应
            wn_range = wavenumbers.max() - wavenumbers.min()
            exclusion_ratio = 0.08  # 排除边缘8%的数据
            
            valid_start = wavenumbers.min() + exclusion_ratio * wn_range
            valid_end = wavenumbers.max() - exclusion_ratio * wn_range
            
            valid_valleys = [i for i in valleys_idx 
                           if valid_start <= wavenumbers[i] <= valid_end]
            valid_valleys = np.array(valid_valleys)
            
            if len(valid_valleys) == 0:
                return np.array([]), np.array([]), np.array([])
            
            # 物理合理性筛选
            if len(valid_valleys) > 1:
                valley_wavenumbers = wavenumbers[valid_valleys]
                spacings = np.diff(valley_wavenumbers)
                median_spacing = np.median(spacings)
                
                # 筛选间距合理的谷值点
                filtered_valleys = [valid_valleys[0]]
                for i in range(1, len(valid_valleys)):
                    spacing = valley_wavenumbers[i] - valley_wavenumbers[i-1]
                    if 0.3 * median_spacing <= spacing <= 3.0 * median_spacing:
                        filtered_valleys.append(valid_valleys[i])
                
                valid_valleys = np.array(filtered_valleys)
            
            # 限制数据点数量，选择最深的谷值
            if len(valid_valleys) > 25:
                valley_depths = reflectance[valid_valleys]
                depth_indices = np.argsort(valley_depths)[:25]
                valid_valleys = np.sort(valid_valleys[depth_indices])
            
            selected_wavenumbers = wavenumbers[valid_valleys]
            selected_reflectance = reflectance[valid_valleys]
            
            print(f"  {angle_str}: 选择了 {len(valid_valleys)} 个干涉极小值点")
            
            return valid_valleys, selected_wavenumbers, selected_reflectance
        
        self.indices_10, self.wavenumbers_10, self.reflectance_10 = extract_minima(
            self.data_10, self.valleys_10, "10°", self.stats_10
        )
        self.indices_15, self.wavenumbers_15, self.reflectance_15 = extract_minima(
            self.data_15, self.valleys_15, "15°", self.stats_15
        )
        
        # 确保两个角度的数据点数量一致
        min_points = min(len(self.wavenumbers_10), len(self.wavenumbers_15))
        if min_points > 0:
            self.wavenumbers_10 = self.wavenumbers_10[:min_points]
            self.wavenumbers_15 = self.wavenumbers_15[:min_points]
            self.reflectance_10 = self.reflectance_10[:min_points]
            self.reflectance_15 = self.reflectance_15[:min_points]
            
            self.orders_10 = np.arange(len(self.wavenumbers_10))
            self.orders_15 = np.arange(len(self.wavenumbers_15))
    
    def thickness_calculation_linear(self):
        """基础线性拟合计算"""
        def linear_fit_analysis(wavenumbers, orders, angle, angle_str):
            if len(wavenumbers) == 0:
                return 0, 0, 0, 0, 0
                
            # 计算折射率（使用平均值）
            n_values = [self.silicon_refractive_index(k) for k in wavenumbers]
            n_avg = np.mean(n_values)
            
            # 线性拟合
            slope, intercept, r_value, p_value, std_err = linregress(wavenumbers, orders)
            
            # 厚度计算
            sin_theta_sq = np.sin(angle)**2
            sqrt_term = np.sqrt(n_avg**2 - sin_theta_sq)
            thickness_cm = slope / (2 * sqrt_term)
            thickness_um = thickness_cm * 1e4
            
            return thickness_um, r_value**2, slope, intercept, n_avg
        
        self.thickness_10, self.r2_10, self.slope_10, self.intercept_10, self.n_avg_10 = \
            linear_fit_analysis(self.wavenumbers_10, self.orders_10, self.theta_10_rad, "10°")
        
        self.thickness_15, self.r2_15, self.slope_15, self.intercept_15, self.n_avg_15 = \
            linear_fit_analysis(self.wavenumbers_15, self.orders_15, self.theta_15_rad, "15°")
        
        if self.thickness_10 > 0 and self.thickness_15 > 0:
            self.thickness_avg = (self.thickness_10 + self.thickness_15) / 2
            self.thickness_std = abs(self.thickness_10 - self.thickness_15) / 2
            self.relative_error = self.thickness_std / self.thickness_avg * 100
        else:
            self.thickness_avg = max(self.thickness_10, self.thickness_15)
            self.thickness_std = 0.1
            self.relative_error = 10.0
        
        print(f"\n基础线性拟合结果:")
        print(f"10°: {self.thickness_10:.2f} μm (R²={self.r2_10:.6f})")
        print(f"15°: {self.thickness_15:.2f} μm (R²={self.r2_15:.6f})")
        print(f"平均: {self.thickness_avg:.2f} ± {self.thickness_std:.2f} μm")
    
    def improved_airy_fitting(self):
        """改进的Airy函数拟合"""
        try:
            if len(self.wavenumbers_10) == 0 or len(self.wavenumbers_15) == 0:
                print("警告: 没有足够的干涉数据进行Airy拟合")
                return False
            
            def corrected_airy_model(params, wavenumbers, angles):
                """修正的Airy函数模型"""
                thickness, finesse, baseline, amplitude = params
                
                # 计算每个波数下的折射率
                n_values = self.silicon_refractive_index(wavenumbers)
                
                # 计算透射角
                sin_theta_t = np.sin(angles) / n_values
                cos_theta_t = np.sqrt(1 - sin_theta_t**2)
                
                # 光程差 (单位: cm)
                delta = 2 * thickness * n_values * cos_theta_t
                
                # 相位差 (wavenumbers单位: cm^-1)
                phase = 2 * np.pi * wavenumbers * delta
                
                # Airy函数 - 透射率到反射率的转换
                # F = 有效精细度参数
                F = (4 * finesse) / (1 + finesse)**2
                
                # Airy透射率公式
                transmission = 1 / (1 + F * np.sin(phase/2)**2)
                
                # 转换为反射率 (简化模型)
                reflectance = baseline + amplitude * (1 - transmission)
                
                return reflectance
            
            def objective_function(params):
                """目标函数 - 最小化残差平方和"""
                thickness, finesse, baseline, amplitude = params
                
                # 对10°数据的预测
                pred_10 = corrected_airy_model(params, self.wavenumbers_10, 
                                             np.full_like(self.wavenumbers_10, self.theta_10_rad))
                
                # 对15°数据的预测
                pred_15 = corrected_airy_model(params, self.wavenumbers_15,
                                             np.full_like(self.wavenumbers_15, self.theta_15_rad))
                
                # 计算残差
                residuals_10 = self.reflectance_10 - pred_10
                residuals_15 = self.reflectance_15 - pred_15
                
                # 总残差平方和
                total_residuals = np.concatenate([residuals_10, residuals_15])
                return np.sum(total_residuals**2)
            
            # 改进的初始参数估计
            thickness_init = self.thickness_avg * 1e-4  # 转换为cm
            finesse_init = 4.0  # 典型精细度值
            baseline_init = np.mean(np.concatenate([self.reflectance_10, self.reflectance_15]))
            amplitude_init = (np.max(np.concatenate([self.reflectance_10, self.reflectance_15])) - 
                            np.min(np.concatenate([self.reflectance_10, self.reflectance_15]))) / 2
            
            # 参数边界 [thickness(cm), finesse, baseline(%), amplitude(%)]
            bounds = [
                (1e-6, 1e-3),    # thickness: 0.1-100 μm
                (1.0, 20.0),     # finesse: 合理的精细度范围
                (0.0, 100.0),    # baseline: 反射率基线
                (-50.0, 50.0)    # amplitude: 振幅
            ]
            
            print("开始改进的Airy函数拟合...")
            
            # 使用差分进化算法进行全局优化
            result = differential_evolution(
                objective_function,
                bounds,
                seed=42,
                maxiter=500,
                popsize=15,
                atol=1e-8,
                tol=1e-6
            )
            
            if result.success:
                thickness_fit, finesse_fit, baseline_fit, amplitude_fit = result.x
                thickness_fit_um = thickness_fit * 1e4
                
                # 计算拟合质量
                all_wavenumbers = np.concatenate([self.wavenumbers_10, self.wavenumbers_15])
                all_reflectance = np.concatenate([self.reflectance_10, self.reflectance_15])
                all_angles = np.concatenate([
                    np.full_like(self.wavenumbers_10, self.theta_10_rad),
                    np.full_like(self.wavenumbers_15, self.theta_15_rad)
                ])
                
                pred_all = corrected_airy_model(result.x, all_wavenumbers, all_angles)
                residuals = all_reflectance - pred_all
                rmse = np.sqrt(np.mean(residuals**2))
                r_squared = 1 - np.sum(residuals**2) / np.sum((all_reflectance - np.mean(all_reflectance))**2)
                
                # 误差估计 - 基于拟合残差
                thickness_error_um = rmse * thickness_fit_um / np.std(all_reflectance)
                
                # 物理合理性检查
                thickness_deviation = abs(thickness_fit_um - self.thickness_avg) / self.thickness_avg
                
                if (thickness_fit_um > 0 and thickness_error_um > 0 and 
                    r_squared > 0.90 and thickness_deviation < 0.3 and
                    thickness_error_um / thickness_fit_um < 0.15):
                    
                    self.airy_thickness = thickness_fit_um
                    self.airy_thickness_error = thickness_error_um
                    self.airy_finesse = finesse_fit
                    self.airy_baseline = baseline_fit
                    self.airy_amplitude = amplitude_fit
                    self.airy_r_squared = r_squared
                    self.airy_rmse = rmse
                    
                    print(f"Airy拟合成功: {thickness_fit_um:.2f} ± {thickness_error_um:.2f} μm")
                    print(f"精细度: {finesse_fit:.2f}, R²: {r_squared:.6f}")
                    
                    return True
                else:
                    print("Airy拟合结果未通过物理合理性检查")
                    return False
            else:
                print("Airy函数拟合优化失败")
                return False
                
        except Exception as e:
            print(f"Airy拟合过程中出现错误: {e}")
            return False
    
    def sensitivity_analysis(self):
        """参数敏感性分析"""
        print("\n进行参数敏感性分析...")
        
        # 基准参数
        base_thickness = self.thickness_avg
        
        # 敏感性分析参数
        sensitivity_params = {
            '折射率': {'base': 3.4, 'variation': 0.05},  # ±5%
            '入射角': {'base': [10, 15], 'variation': 0.5},  # ±0.5°
            '波数精度': {'base': 1.0, 'variation': 0.1}  # ±10%
        }
        
        sensitivity_results = {}
        
        # 折射率敏感性
        print("  分析折射率敏感性...")
        n_variations = [-0.05, -0.02, 0, 0.02, 0.05]  # ±5%变化
        thickness_variations_n = []
        
        for delta_n_rel in n_variations:
            # 模拟折射率变化的影响
            modified_thickness = base_thickness * (1 - delta_n_rel)
            thickness_variations_n.append(modified_thickness)
        
        sensitivity_results['折射率'] = {
            'variations': n_variations,
            'thickness_changes': thickness_variations_n,
            'max_change': max(abs(t - base_thickness) for t in thickness_variations_n)
        }
        
        # 入射角敏感性
        print("  分析入射角敏感性...")
        angle_variations = [-0.5, -0.2, 0, 0.2, 0.5]  # ±0.5°变化
        thickness_variations_angle = []
        
        for delta_angle in angle_variations:
            # 重新计算修正的厚度
            angle_10_new = np.deg2rad(10 + delta_angle)
            angle_15_new = np.deg2rad(15 + delta_angle)
            
            # 简化的敏感性计算
            correction_factor = np.sqrt(self.n_avg_10**2 - np.sin(self.theta_10_rad)**2) / \
                              np.sqrt(self.n_avg_10**2 - np.sin(angle_10_new)**2)
            modified_thickness = base_thickness * correction_factor
            thickness_variations_angle.append(modified_thickness)
        
        sensitivity_results['入射角'] = {
            'variations': angle_variations,
            'thickness_changes': thickness_variations_angle,
            'max_change': max(abs(t - base_thickness) for t in thickness_variations_angle)
        }
        
        # 输出敏感性结果
        print(f"\n敏感性分析结果 (基准厚度: {base_thickness:.2f} μm):")
        print("-" * 60)
        
        for param, results in sensitivity_results.items():
            max_change = results['max_change']
            relative_sensitivity = max_change / base_thickness * 100
            print(f"{param:8s}: 最大变化 ±{max_change:.3f} μm ({relative_sensitivity:.2f}%)")
        
        self.sensitivity_results = sensitivity_results
        
        return sensitivity_results
    
    def create_comprehensive_figures(self):
        """创建综合分析图表和单独保存每个分析图"""
        print("\n生成分析图表...")
        
        # 准备数据
        wavenumbers_10 = self.data_10.iloc[:, 0]
        reflectance_10 = self.data_10.iloc[:, 1]
        wavenumbers_15 = self.data_15.iloc[:, 0]
        reflectance_15 = self.data_15.iloc[:, 1]
        
        # === 单独图表1: 干涉光谱图 ===
        fig1, ax1 = plt.subplots(1, 1, figsize=(12, 8))
        
        ax1.plot(wavenumbers_10, reflectance_10, 'b-', label='10°入射光谱', alpha=0.8, linewidth=2)
        ax1.plot(wavenumbers_15, reflectance_15, 'r-', label='15°入射光谱', alpha=0.8, linewidth=2)
        
        if len(self.wavenumbers_10) > 0:
            ax1.plot(self.wavenumbers_10, self.reflectance_10, 'bo', markersize=8, 
                    label='10°干涉极小值', markerfacecolor='lightblue', markeredgewidth=2, markeredgecolor='blue')
        if len(self.wavenumbers_15) > 0:
            ax1.plot(self.wavenumbers_15, self.reflectance_15, 'ro', markersize=8,
                    label='15°干涉极小值', markerfacecolor='lightcoral', markeredgewidth=2, markeredgecolor='red')
        
        ax1.set_xlabel('波数 (cm⁻¹)', fontsize=14)
        ax1.set_ylabel('反射率 (%)', fontsize=14)
        ax1.set_title('硅外延层红外干涉光谱及极小值识别', fontsize=16, fontweight='bold')
        ax1.legend(fontsize=12)
        ax1.grid(True, alpha=0.3)
        
        # 添加统计信息
        stats_text = f'数据统计:\n10°: {len(self.wavenumbers_10)}个极小值, SNR={self.stats_10["snr"]:.1f}\n15°: {len(self.wavenumbers_15)}个极小值, SNR={self.stats_15["snr"]:.1f}'
        ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), fontsize=10)
        
        plt.tight_layout()
        plt.savefig("1_干涉光谱及极小值.png", dpi=300, bbox_inches='tight')
        print("   已保存: 1_干涉光谱及极小值.png")
        plt.close()
        
        # === 单独图表2: 峰值检测统计 ===
        fig2, ax2 = plt.subplots(1, 1, figsize=(12, 8))
        
        # 基本检测统计
        stats_info = ['谷值数量', 'SNR', '突出度阈值', '检测距离']
        values_10 = [self.stats_10['valley_count'], self.stats_10['snr'], 
                    self.stats_10['prominence'], self.stats_10['distance']]
        values_15 = [self.stats_15['valley_count'], self.stats_15['snr'],
                    self.stats_15['prominence'], self.stats_15['distance']]
        
        x = np.arange(len(stats_info))
        width = 0.35
        
        # 归一化显示（为了可视化）
        norm_factors = [20, 10, 5, 20]  # 归一化因子
        values_10_norm = np.array(values_10) / np.array(norm_factors)
        values_15_norm = np.array(values_15) / np.array(norm_factors)
        
        bars1 = ax2.bar(x - width/2, values_10_norm, width, label='10°', color='steelblue', alpha=0.8)
        bars2 = ax2.bar(x + width/2, values_15_norm, width, label='15°', color='crimson', alpha=0.8)
        
        # 添加实际数值标签
        for bar, val in zip(bars1, values_10):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=10)
        for bar, val in zip(bars2, values_15):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=10)
        
        ax2.set_xlabel('检测参数', fontsize=14)
        ax2.set_ylabel('归一化值', fontsize=14)
        ax2.set_title('峰值检测统计分析', fontsize=16, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(stats_info)
        ax2.legend(fontsize=12)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # 数据质量信息
        quality_text = f'数据质量:\n10°: {len(self.wavenumbers_10)}个有效点\n15°: {len(self.wavenumbers_15)}个有效点'
        ax2.text(0.98, 0.98, quality_text, transform=ax2.transAxes, 
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8), 
                fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig("2_峰值检测统计.png", dpi=300, bbox_inches='tight')
        print("   已保存: 2_峰值检测统计.png")
        plt.close()
        
        # === 单独图表3: 线性拟合分析 ===
        fig3, ax3 = plt.subplots(1, 1, figsize=(12, 8))
        
        if len(self.wavenumbers_10) > 0:
            ax3.plot(self.wavenumbers_10, self.orders_10, 'bo-', label=f'10° (R²={self.r2_10:.4f})',
                    markersize=8, linewidth=2, markerfacecolor='lightblue', markeredgewidth=2)
        if len(self.wavenumbers_15) > 0:
            ax3.plot(self.wavenumbers_15, self.orders_15, 'ro-', label=f'15° (R²={self.r2_15:.4f})',
                    markersize=8, linewidth=2, markerfacecolor='lightcoral', markeredgewidth=2)
        
        # 拟合线
        if len(self.wavenumbers_10) > 0 and len(self.wavenumbers_15) > 0:
            x_min = min(self.wavenumbers_10.min(), self.wavenumbers_15.min())
            x_max = max(self.wavenumbers_10.max(), self.wavenumbers_15.max())
            x_fit = np.linspace(x_min, x_max, 100)
            ax3.plot(x_fit, self.slope_10 * x_fit + self.intercept_10, 'b--', alpha=0.8, linewidth=3, label='10°拟合线')
            ax3.plot(x_fit, self.slope_15 * x_fit + self.intercept_15, 'r--', alpha=0.8, linewidth=3, label='15°拟合线')
        
        ax3.set_xlabel('波数 (cm⁻¹)', fontsize=14)
        ax3.set_ylabel('干涉级次', fontsize=14)
        ax3.set_title('双角度线性拟合分析', fontsize=16, fontweight='bold')
        ax3.legend(fontsize=12)
        ax3.grid(True, alpha=0.3)
        
        # 拟合结果信息
        fit_text = f'拟合结果:\n10°: {self.thickness_10:.2f} μm\n15°: {self.thickness_15:.2f} μm\n平均: {self.thickness_avg:.2f} ± {self.thickness_std:.2f} μm\n相对误差: {self.relative_error:.2f}%'
        ax3.text(0.02, 0.98, fit_text, transform=ax3.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8), fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig("3_线性拟合分析.png", dpi=300, bbox_inches='tight')
        print("   已保存: 3_线性拟合分析.png")
        plt.close()
        
        # === 单独图表4: 敏感性分析 ===
        if hasattr(self, 'sensitivity_results'):
            fig4, ax4 = plt.subplots(1, 1, figsize=(12, 8))
            
            colors = ['blue', 'red', 'green', 'orange', 'purple']
            for i, (param, results) in enumerate(self.sensitivity_results.items()):
                variations = results['variations']
                thickness_changes = results['thickness_changes']
                ax4.plot(variations, thickness_changes, 'o-', label=param, 
                        linewidth=3, markersize=10, color=colors[i % len(colors)])
            
            ax4.axhline(y=self.thickness_avg, color='black', linestyle='--', alpha=0.7, linewidth=2, label='基准值')
            ax4.set_xlabel('参数相对变化', fontsize=14)
            ax4.set_ylabel('厚度 (μm)', fontsize=14)
            ax4.set_title('关键参数敏感性分析', fontsize=16, fontweight='bold')
            ax4.legend(fontsize=12)
            ax4.grid(True, alpha=0.3)
            
            # 敏感性信息
            sens_text = f'敏感性评估:\n'
            for param, results in self.sensitivity_results.items():
                max_change = results['max_change']
                relative_sens = max_change / self.thickness_avg * 100
                sens_text += f'{param}: ±{relative_sens:.2f}%\n'
            
            ax4.text(0.02, 0.98, sens_text, transform=ax4.transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8), fontsize=11)
            
            plt.tight_layout()
            plt.savefig("4_敏感性分析.png", dpi=300, bbox_inches='tight')
            print("   已保存: 4_敏感性分析.png")
            plt.close()
        
        # === 综合图表: 四合一 ===
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # 重复上面的绘图逻辑但用于子图
        # 1.1 干涉光谱（简化版）
        ax1.plot(wavenumbers_10, reflectance_10, 'b-', label='10°光谱', alpha=0.7)
        ax1.plot(wavenumbers_15, reflectance_15, 'r-', label='15°光谱', alpha=0.7)
        if len(self.wavenumbers_10) > 0:
            ax1.plot(self.wavenumbers_10, self.reflectance_10, 'bo', markersize=4, 
                    label='10°极小值', markerfacecolor='white', markeredgewidth=1)
        if len(self.wavenumbers_15) > 0:
            ax1.plot(self.wavenumbers_15, self.reflectance_15, 'ro', markersize=4,
                    label='15°极小值', markerfacecolor='white', markeredgewidth=1)
        ax1.set_xlabel('波数 (cm⁻¹)')
        ax1.set_ylabel('反射率 (%)')
        ax1.set_title('干涉光谱')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # 1.2 峰值检测统计（简化版）
        stats_info = ['谷值数量', 'SNR', '突出度', '距离']
        values_10 = [self.stats_10['valley_count'], self.stats_10['snr'], 
                    self.stats_10['prominence'], self.stats_10['distance']]
        values_15 = [self.stats_15['valley_count'], self.stats_15['snr'],
                    self.stats_15['prominence'], self.stats_15['distance']]
        
        x = np.arange(len(stats_info))
        width = 0.35
        values_10_norm = np.array(values_10) / np.array([20, 10, 5, 20])
        values_15_norm = np.array(values_15) / np.array([20, 10, 5, 20])
        
        ax2.bar(x - width/2, values_10_norm, width, label='10°', color='steelblue', alpha=0.8)
        ax2.bar(x + width/2, values_15_norm, width, label='15°', color='crimson', alpha=0.8)
        ax2.set_xlabel('检测参数')
        ax2.set_ylabel('归一化值')
        ax2.set_title('检测统计')
        ax2.set_xticks(x)
        ax2.set_xticklabels(stats_info, fontsize=9)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # 1.3 线性拟合分析（简化版）
        if len(self.wavenumbers_10) > 0:
            ax3.plot(self.wavenumbers_10, self.orders_10, 'bo-', label=f'10°', markersize=6)
        if len(self.wavenumbers_15) > 0:
            ax3.plot(self.wavenumbers_15, self.orders_15, 'ro-', label=f'15°', markersize=6)
        
        if len(self.wavenumbers_10) > 0 and len(self.wavenumbers_15) > 0:
            x_min = min(self.wavenumbers_10.min(), self.wavenumbers_15.min())
            x_max = max(self.wavenumbers_10.max(), self.wavenumbers_15.max())
            x_fit = np.linspace(x_min, x_max, 100)
            ax3.plot(x_fit, self.slope_10 * x_fit + self.intercept_10, 'b--', alpha=0.8)
            ax3.plot(x_fit, self.slope_15 * x_fit + self.intercept_15, 'r--', alpha=0.8)
        
        ax3.set_xlabel('波数 (cm⁻¹)')
        ax3.set_ylabel('干涉级次')
        ax3.set_title('线性拟合')
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)
        
        # 1.4 敏感性分析（简化版）
        if hasattr(self, 'sensitivity_results'):
            for i, (param, results) in enumerate(self.sensitivity_results.items()):
                variations = results['variations']
                thickness_changes = results['thickness_changes']
                ax4.plot(variations, thickness_changes, 'o-', label=param, linewidth=2, markersize=6)
            
            ax4.axhline(y=self.thickness_avg, color='black', linestyle='--', alpha=0.5, label='基准值')
            ax4.set_xlabel('参数变化')
            ax4.set_ylabel('厚度 (μm)')
            ax4.set_title('敏感性分析')
            ax4.legend(fontsize=10)
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("综合干涉分析.png", dpi=300, bbox_inches='tight')
        print("   已保存: 综合干涉分析.png")
        plt.close()
        
        # 图2: 厚度结果对比
        fig, ax = plt.subplots(1, 1, figsize=(14, 8))
        
        methods = ['10°线性', '15°线性', '双角平均']
        thicknesses = [self.thickness_10, self.thickness_15, self.thickness_avg]
        errors = [0.05, 0.05, self.thickness_std]
        colors = ['steelblue', 'crimson', 'forestgreen']
        
        if hasattr(self, 'airy_thickness'):
            methods.append('Airy拟合')
            thicknesses.append(self.airy_thickness)
            errors.append(self.airy_thickness_error)
            colors.append('purple')
        
        bars = ax.bar(methods, thicknesses, yerr=errors, capsize=8,
                     color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        
        # 添加数值标签
        for bar, thickness, error in zip(bars, thicknesses, errors):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + error + 0.02,
                   f'{thickness:.2f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax.set_ylabel('厚度 (μm)', fontsize=14)
        ax.set_title('硅外延层厚度测量结果对比', fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # 结果信息
        final_thickness = getattr(self, 'final_thickness', self.thickness_avg)
        final_error = getattr(self, 'final_error', self.thickness_std)
        final_method = getattr(self, 'final_method', '双角度平均')
        
        info_text = f'推荐结果:\n方法: {final_method}\n厚度: {final_thickness:.2f} ± {final_error:.2f} μm'
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8), fontsize=11, fontweight='bold')
        
        plt.xticks(rotation=15)
        plt.tight_layout()
        plt.savefig("厚度结果对比.png", dpi=300, bbox_inches='tight')
        print("   已保存: 厚度结果对比.png")
        plt.close()
    
    def print_comprehensive_results(self):
        """输出综合分析结果"""
        print("\n" + "=" * 80)
        print("综合分析结果报告")
        print("=" * 80)
        
        # 峰值检测结果
        print(f"\n峰值检测结果:")
        print(f"10°角度: 检测到{len(self.wavenumbers_10)}个有效干涉极小值")
        print(f"15°角度: 检测到{len(self.wavenumbers_15)}个有效干涉极小值")
        print(f"数据质量: SNR_10={self.stats_10['snr']:.1f}, SNR_15={self.stats_15['snr']:.1f}")
        
        # 拟合质量评估
        avg_r2 = (self.r2_10 + self.r2_15) / 2
        print(f"\n拟合质量评估:")
        print(f"线性拟合 R²: {avg_r2:.6f}")
        print(f"数据一致性: ±{self.relative_error:.2f}%")
        
        if hasattr(self, 'airy_r_squared'):
            print(f"Airy拟合 R²: {self.airy_r_squared:.6f}")
        
        # 厚度结果
        print(f"\n厚度测量结果:")
        print(f"10°线性拟合: {self.thickness_10:.2f} μm")
        print(f"15°线性拟合: {self.thickness_15:.2f} μm")
        print(f"双角度平均: {self.thickness_avg:.2f} ± {self.thickness_std:.2f} μm")
        
        if hasattr(self, 'airy_thickness'):
            print(f"Airy函数拟合: {self.airy_thickness:.2f} ± {self.airy_thickness_error:.2f} μm")
        
        # 最终推荐
        final_thickness = getattr(self, 'final_thickness', self.thickness_avg)
        final_error = getattr(self, 'final_error', self.thickness_std)
        final_method = getattr(self, 'final_method', '双角度线性拟合平均')
        
        print(f"\n最终推荐结果:")
        print(f"厚度: {final_thickness:.2f} ± {final_error:.2f} μm")
        print(f"方法: {final_method}")
        
        relative_error = final_error / final_thickness
        confidence_level = "极高" if relative_error < 0.03 else "高" if relative_error < 0.08 else "中等"
        print(f"置信度: {confidence_level} (相对误差 {relative_error:.1%})")
        
        # 敏感性分析结果
        if hasattr(self, 'sensitivity_results'):
            print(f"\n敏感性分析:")
            for param, results in self.sensitivity_results.items():
                max_change = results['max_change']
                sensitivity = max_change / final_thickness * 100
                print(f"{param}: ±{max_change:.3f} μm ({sensitivity:.2f}%)")
        
        print("=" * 80)


def main():
    """主分析流程"""
    try:
        analyzer = EnhancedInterferenceAnalyzer()
        
        # 执行分析流程
        analyzer.simple_peak_detection()
        analyzer.extract_interference_data()
        analyzer.thickness_calculation_linear()
        
        # 高级拟合
        print("\n执行高级拟合分析:")
        airy_success = analyzer.improved_airy_fitting()
        
        # 敏感性分析
        analyzer.sensitivity_analysis()
        
        # 结果审查和选择最佳方法
        def evaluate_method_quality(thickness, error, r_squared, method_name):
            """评估方法质量"""
            if thickness <= 0 or error <= 0:
                return 0, "无效结果"
            
            relative_error = error / thickness
            if relative_error > 0.20:
                return 0, "误差过大"
            
            if r_squared < 0.95:
                return 0, "拟合质量差"
            
            # 物理合理性检查
            if thickness < 0.1 or thickness > 100:
                return 0, "厚度不合理"
            
            # 综合评分
            score = (r_squared * 0.4 +  # 拟合质量40%
                    (1 - relative_error) * 0.4 +  # 精度40%
                    0.2)  # 基础分20%
            
            return score, "通过"
        
        # 评估各方法
        methods_evaluation = []
        
        # 线性拟合
        linear_avg_r2 = (analyzer.r2_10 + analyzer.r2_15) / 2
        linear_score, linear_status = evaluate_method_quality(
            analyzer.thickness_avg, analyzer.thickness_std, linear_avg_r2, "线性拟合"
        )
        methods_evaluation.append({
            'name': '双角度线性拟合平均',
            'thickness': analyzer.thickness_avg,
            'error': analyzer.thickness_std,
            'score': linear_score,
            'status': linear_status
        })
        
        # Airy拟合
        if airy_success:
            airy_score, airy_status = evaluate_method_quality(
                analyzer.airy_thickness, analyzer.airy_thickness_error, 
                analyzer.airy_r_squared, "Airy拟合"
            )
            methods_evaluation.append({
                'name': 'Airy函数拟合',
                'thickness': analyzer.airy_thickness,
                'error': analyzer.airy_thickness_error,
                'score': airy_score,
                'status': airy_status
            })
        
        # 选择最佳方法
        valid_methods = [m for m in methods_evaluation if m['score'] > 0]
        
        if valid_methods:
            best_method = max(valid_methods, key=lambda x: x['score'])
            analyzer.final_thickness = best_method['thickness']
            analyzer.final_error = best_method['error']
            analyzer.final_method = best_method['name']
            print(f"最佳方法: {best_method['name']} (评分: {best_method['score']:.3f})")
        else:
            analyzer.final_thickness = analyzer.thickness_avg
            analyzer.final_error = analyzer.thickness_std
            analyzer.final_method = '双角度线性拟合平均'
            print("警告: 所有高级方法均未通过评估，使用线性拟合结果")
        
        # 生成图表和报告
        analyzer.create_comprehensive_figures()
        analyzer.print_comprehensive_results()
        
    except Exception as e:
        print(f"分析过程中发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
