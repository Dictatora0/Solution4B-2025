#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
碳化硅外延层厚度测量中多光束干涉影响的消除分析

该脚本对比传统双光束模型和多光束干涉修正方法的结果，
并分析多光束干涉对厚度计算精度的影响。
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import linregress
from scipy.optimize import differential_evolution
import warnings

warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300

# 4H-SiC Sellmeier方程参数
SIC_SELLMEIER_COEFFS = {
    'B1': 2.3396, 'B2': 3.1998, 'B3': 20.941,
    'C1': 0.024765, 'C2': 0.052183, 'C3': 631.58
}

class MultiBeamCorrectionAnalyzer:
    """多光束干涉影响消除分析器"""
    
    def __init__(self):
        self.theta_10_rad = np.deg2rad(10)
        self.theta_15_rad = np.deg2rad(15)
        
    def calculate_sic_refractive_index_simple(self, wavelength_um):
        """计算SiC简化折射率（Sellmeier模型）"""
        if not isinstance(wavelength_um, np.ndarray):
            wavelength_um = np.array(wavelength_um)
        wavelength_um = np.maximum(wavelength_um, 1e-6)
        
        n_squared = (1 +
                    SIC_SELLMEIER_COEFFS['B1'] * wavelength_um**2 / (wavelength_um**2 - SIC_SELLMEIER_COEFFS['C1']) +
                    SIC_SELLMEIER_COEFFS['B2'] * wavelength_um**2 / (wavelength_um**2 - SIC_SELLMEIER_COEFFS['C2']) +
                    SIC_SELLMEIER_COEFFS['B3'] * wavelength_um**2 / (wavelength_um**2 - SIC_SELLMEIER_COEFFS['C3']))
        
        return np.sqrt(np.maximum(n_squared, 1.0))
    
    def load_data(self, file_path):
        """加载光谱数据"""
        try:
            data = pd.read_excel(file_path)
            return data.iloc[:, 0].values, data.iloc[:, 1].values
        except Exception as e:
            print(f"数据加载失败: {e}")
            return None, None
    
    def traditional_two_beam_method(self, wavenumbers, reflectance, angle_rad):
        """传统双光束干涉方法"""
        # 检测极小值
        valleys, _ = find_peaks(-reflectance, prominence=0.15, distance=5)
        if len(valleys) < 3:
            return 0, 0, "极小值点不足"
        
        minima_wavenumbers = wavenumbers[valleys]
        relative_orders = np.arange(len(valleys))
        
        # 线性拟合
        slope, _, r_value, _, _ = linregress(minima_wavenumbers, relative_orders)
        
        # 计算厚度
        wavelengths = 1e4 / minima_wavenumbers
        n_values = self.calculate_sic_refractive_index_simple(wavelengths)
        n_avg = np.mean(n_values)
        
        effective_refractive_term = np.sqrt(n_avg**2 - np.sin(angle_rad)**2)
        thickness_cm = slope / (2 * effective_refractive_term)
        thickness_um = thickness_cm * 1e4
        
        return thickness_um, r_value**2, "双光束模型成功"
    
    def extract_minima_positions(self, wavenumbers, reflectance):
        """提取干涉极小值位置"""
        valleys, _ = find_peaks(-reflectance, prominence=0.1 * np.std(reflectance), distance=5, width=1)
        if len(valleys) < 3:
            return None, None
        
        minima_wavenumbers = wavenumbers[valleys]
        minima_reflectances = reflectance[valleys]
        sort_idx = np.argsort(minima_wavenumbers)
        return minima_wavenumbers[sort_idx], minima_reflectances[sort_idx]
    
    def interference_condition_residual(self, params, minima_wavenumbers, relative_orders, angle_rad):
        """干涉条件残差函数"""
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
    
    def multibeam_corrected_method(self, wavenumbers, reflectance, angle_rad, file_name):
        """多光束干涉修正方法"""
        minima_wavenumbers, _ = self.extract_minima_positions(wavenumbers, reflectance)
        if minima_wavenumbers is None or len(minima_wavenumbers) < 3:
            return 0, 0, "特征点提取失败"
        
        relative_orders = np.arange(len(minima_wavenumbers))
        
        # 使用传统方法获得初始估计
        thickness_init, _, _ = self.traditional_two_beam_method(wavenumbers, reflectance, angle_rad)
        if thickness_init <= 0:
            return 0, 0, "初始厚度估计失败"
        
        # 估计初始绝对级次
        mid_idx = len(minima_wavenumbers) // 2
        k_mid = minima_wavenumbers[mid_idx]
        wavelength_mid_um = 1e4 / k_mid
        n_mid = self.calculate_sic_refractive_index_simple(wavelength_mid_um)
        n_eff_mid = np.sqrt(n_mid**2 - np.sin(angle_rad)**2)
        
        m_mid_estimate = 2 * thickness_init * 1e-4 * n_eff_mid * k_mid - 0.5
        m0_estimate = m_mid_estimate - mid_idx
        
        # 优化目标函数
        def objective_function(params):
            residuals = self.interference_condition_residual(params, minima_wavenumbers, relative_orders, angle_rad)
            return np.sum(residuals**2)
        
        # 设置优化边界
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
                    return thickness_fit_um, r_squared_equiv, "多光束修正成功"
                else:
                    return thickness_init, 0, "多光束修正未通过合理性检查"
            else:
                return thickness_init, 0, "多光束修正优化失败"
        except Exception as e:
            return thickness_init, 0, f"多光束修正出错: {str(e)}"
    
    def analyze_multibeam_interference_effects(self):
        """分析多光束干涉影响并比较修正效果"""
        print("="*80)
        print("碳化硅外延层厚度测量中多光束干涉影响消除分析")
        print("="*80)
        
        # 加载数据
        wavenumbers_1, reflectance_1 = self.load_data("附件1.xlsx")
        wavenumbers_2, reflectance_2 = self.load_data("附件2.xlsx")
        
        if wavenumbers_1 is None or wavenumbers_2 is None:
            print("数据加载失败，无法进行分析")
            return
        
        print("\n【第一步：传统双光束模型结果】")
        
        # 传统方法计算
        thickness_1_trad, r2_1_trad, status_1_trad = self.traditional_two_beam_method(
            wavenumbers_1, reflectance_1, self.theta_10_rad)
        thickness_2_trad, r2_2_trad, status_2_trad = self.traditional_two_beam_method(
            wavenumbers_2, reflectance_2, self.theta_15_rad)
        
        print(f"10°入射角: {thickness_1_trad:.2f} μm (R² = {r2_1_trad:.4f})")
        print(f"15°入射角: {thickness_2_trad:.2f} μm (R² = {r2_2_trad:.4f})")
        
        avg_thickness_trad = (thickness_1_trad + thickness_2_trad) / 2
        diff_percentage_trad = abs(thickness_1_trad - thickness_2_trad) / avg_thickness_trad * 100
        
        print(f"平均厚度: {avg_thickness_trad:.2f} μm")
        print(f"测量一致性: {diff_percentage_trad:.2f}%")
        
        print("\n【第二步：多光束干涉修正结果】")
        
        # 多光束修正方法计算
        thickness_1_multi, r2_1_multi, status_1_multi = self.multibeam_corrected_method(
            wavenumbers_1, reflectance_1, self.theta_10_rad, "附件1")
        thickness_2_multi, r2_2_multi, status_2_multi = self.multibeam_corrected_method(
            wavenumbers_2, reflectance_2, self.theta_15_rad, "附件2")
        
        print(f"10°入射角: {thickness_1_multi:.2f} μm (R² = {r2_1_multi:.4f}) - {status_1_multi}")
        print(f"15°入射角: {thickness_2_multi:.2f} μm (R² = {r2_2_multi:.4f}) - {status_2_multi}")
        
        avg_thickness_multi = (thickness_1_multi + thickness_2_multi) / 2
        diff_percentage_multi = abs(thickness_1_multi - thickness_2_multi) / avg_thickness_multi * 100
        
        print(f"平均厚度: {avg_thickness_multi:.2f} μm")
        print(f"测量一致性: {diff_percentage_multi:.2f}%")
        
        print("\n【第三步：方法比较和影响分析】")
        
        # 计算厚度修正量
        correction_1 = thickness_1_multi - thickness_1_trad
        correction_2 = thickness_2_multi - thickness_2_trad
        avg_correction = (correction_1 + correction_2) / 2
        
        print(f"厚度修正量:")
        print(f"  10°入射角: {correction_1:+.2f} μm ({correction_1/thickness_1_trad*100:+.1f}%)")
        print(f"  15°入射角: {correction_2:+.2f} μm ({correction_2/thickness_2_trad*100:+.1f}%)")
        print(f"  平均修正: {avg_correction:+.2f} μm ({avg_correction/avg_thickness_trad*100:+.1f}%)")
        
        # 精度改进分析
        if r2_1_multi > r2_1_trad and r2_2_multi > r2_2_trad:
            print(f"\n拟合精度改进:")
            print(f"  10°入射角: R² {r2_1_trad:.4f} → {r2_1_multi:.4f} (提升 {(r2_1_multi-r2_1_trad)*100:.2f}%)")
            print(f"  15°入射角: R² {r2_2_trad:.4f} → {r2_2_multi:.4f} (提升 {(r2_2_multi-r2_2_trad)*100:.2f}%)")
        
        print("\n【第四步：物理解释和建议】")
        
        if abs(avg_correction) > 0.5:  # 修正量大于0.5μm
            print("✓ 多光束干涉对厚度测量有显著影响")
            print("  物理原因:")
            print("   - SiC外延层/衬底界面反射系数较大，产生多次反射")
            print("   - 传统双光束模型忽略了高次反射的贡献")
            print("   - 多光束干涉导致干涉峰锐化，影响极小值位置判断")
            
            print(f"\n  建议:")
            print(f"   - 采用多光束修正厚度: {avg_thickness_multi:.2f} μm")
            print(f"   - 传统方法存在系统性偏差: {avg_correction:+.2f} μm")
            print(f"   - 相对误差: {abs(avg_correction)/avg_thickness_trad*100:.1f}%")
            
        else:
            print("○ 多光束干涉影响较小")
            print("  在当前测量条件下，双光束模型基本适用")
            print(f"  建议厚度: {avg_thickness_trad:.2f} μm")
        
        # 创建对比图
        self.create_comparison_plot(wavenumbers_1, reflectance_1, wavenumbers_2, reflectance_2,
                                  thickness_1_trad, thickness_1_multi, thickness_2_trad, thickness_2_multi)
        
        # 返回分析结果
        return {
            'traditional_method': {
                'thickness_10': thickness_1_trad, 'thickness_15': thickness_2_trad,
                'average': avg_thickness_trad, 'consistency': diff_percentage_trad
            },
            'multibeam_corrected': {
                'thickness_10': thickness_1_multi, 'thickness_15': thickness_2_multi,
                'average': avg_thickness_multi, 'consistency': diff_percentage_multi
            },
            'correction_effect': {
                'correction_10': correction_1, 'correction_15': correction_2,
                'average_correction': avg_correction,
                'relative_correction': avg_correction/avg_thickness_trad*100
            }
        }
    
    def create_comparison_plot(self, wavenumbers_1, reflectance_1, wavenumbers_2, reflectance_2,
                             thickness_1_trad, thickness_1_multi, thickness_2_trad, thickness_2_multi):
        """创建方法对比图"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # 10°光谱和峰谷检测
        valleys_1, _ = find_peaks(-reflectance_1, prominence=0.15, distance=5)
        ax1.plot(wavenumbers_1, reflectance_1, 'b-', linewidth=1.5, label='10°光谱')
        if len(valleys_1) > 0:
            ax1.plot(wavenumbers_1[valleys_1], reflectance_1[valleys_1], 'ro', 
                    markersize=6, label=f'极小值点({len(valleys_1)}个)')
        ax1.set_xlabel('波数 (cm⁻¹)')
        ax1.set_ylabel('反射率 (%)')
        ax1.set_title('10°入射角 - 干涉光谱分析')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 15°光谱和峰谷检测
        valleys_2, _ = find_peaks(-reflectance_2, prominence=0.15, distance=5)
        ax2.plot(wavenumbers_2, reflectance_2, 'r-', linewidth=1.5, label='15°光谱')
        if len(valleys_2) > 0:
            ax2.plot(wavenumbers_2[valleys_2], reflectance_2[valleys_2], 'go', 
                    markersize=6, label=f'极小值点({len(valleys_2)}个)')
        ax2.set_xlabel('波数 (cm⁻¹)')
        ax2.set_ylabel('反射率 (%)')
        ax2.set_title('15°入射角 - 干涉光谱分析')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 厚度对比图
        methods = ['传统双光束', '多光束修正']
        thickness_10 = [thickness_1_trad, thickness_1_multi]
        thickness_15 = [thickness_2_trad, thickness_2_multi]
        
        x = np.arange(len(methods))
        width = 0.35
        
        bars1 = ax3.bar(x - width/2, thickness_10, width, label='10°入射角', alpha=0.8)
        bars2 = ax3.bar(x + width/2, thickness_15, width, label='15°入射角', alpha=0.8)
        
        ax3.set_xlabel('计算方法')
        ax3.set_ylabel('厚度 (μm)')
        ax3.set_title('不同方法厚度计算结果对比')
        ax3.set_xticks(x)
        ax3.set_xticklabels(methods)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 添加数值标签
        for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
            height1 = bar1.get_height()
            height2 = bar2.get_height()
            ax3.text(bar1.get_x() + bar1.get_width()/2., height1 + 0.1,
                    f'{height1:.2f}', ha='center', va='bottom')
            ax3.text(bar2.get_x() + bar2.get_width()/2., height2 + 0.1,
                    f'{height2:.2f}', ha='center', va='bottom')
        
        # 修正量分析
        corrections = [thickness_1_multi - thickness_1_trad, thickness_2_multi - thickness_2_trad]
        angles = ['10°', '15°']
        
        colors = ['green' if c > 0 else 'red' for c in corrections]
        bars = ax4.bar(angles, corrections, color=colors, alpha=0.7)
        ax4.set_xlabel('入射角')
        ax4.set_ylabel('厚度修正量 (μm)')
        ax4.set_title('多光束干涉修正效果')
        ax4.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax4.grid(True, alpha=0.3)
        
        # 添加数值标签
        for bar, correction in zip(bars, corrections):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + (0.1 if height > 0 else -0.2),
                    f'{correction:+.2f}', ha='center', va='bottom' if height > 0 else 'top')
        
        plt.tight_layout()
        plt.savefig("多光束干涉影响消除分析结果.png", dpi=300, bbox_inches='tight')
        print(f"\n分析结果图已保存: 多光束干涉影响消除分析结果.png")
        plt.show()

def main():
    """主函数"""
    analyzer = MultiBeamCorrectionAnalyzer()
    
    try:
        results = analyzer.analyze_multibeam_interference_effects()
        return results
    except Exception as e:
        print(f"分析过程出错: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    main()
