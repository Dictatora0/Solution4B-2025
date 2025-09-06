#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
硅外延层厚度计算程序
基于干涉光谱的数学模型和算法实现
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter
from scipy.optimize import curve_fit
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class SiliconEpitaxialThicknessCalculator:
    """硅外延层厚度计算器"""
    
    def __init__(self, n_silicon=3.42, theta=0):
        """
        初始化计算器
        
        参数:
        n_silicon: 硅的折射率，默认3.42（中红外波段）
        theta: 入射角（弧度），默认0（垂直入射）
        """
        self.n_silicon = n_silicon
        self.theta = theta
        self.sqrt_term = np.sqrt(n_silicon**2 - np.sin(theta)**2)
        
    def smooth_data(self, wavenumber, reflectance, window_length=11, polyorder=3):
        """
        数据预处理：平滑处理
        
        参数:
        wavenumber: 波数数组
        reflectance: 反射率数组
        window_length: 平滑窗口长度
        polyorder: 多项式阶数
        
        返回:
        平滑后的反射率数组
        """
        if len(reflectance) < window_length:
            window_length = len(reflectance) if len(reflectance) % 2 == 1 else len(reflectance) - 1
        
        smoothed = savgol_filter(reflectance, window_length, polyorder)
        return smoothed
    
    def find_interference_peaks(self, wavenumber, reflectance, height=None, distance=10, prominence=0.01):
        """
        寻找干涉峰值（改进版）
        
        参数:
        wavenumber: 波数数组
        reflectance: 反射率数组
        height: 峰值高度阈值
        distance: 峰值间最小距离
        prominence: 峰值突出度
        
        返回:
        peak_wavenumbers: 峰值对应的波数
        peak_indices: 峰值索引
        """
        # 自适应参数设置
        if distance is None:
            distance = max(5, len(reflectance) // 200)  # 自适应距离
        if prominence is None:
            prominence = np.std(reflectance) * 0.5  # 自适应突出度
        
        # 寻找极大值
        peaks_max, properties_max = find_peaks(reflectance, height=height, distance=distance, prominence=prominence)
        
        # 寻找极小值（通过寻找负值的极大值）
        peaks_min, properties_min = find_peaks(-reflectance, height=height, distance=distance, prominence=prominence)
        
        # 合并所有峰值并排序
        if len(peaks_max) > 0 and len(peaks_min) > 0:
            all_peaks = np.concatenate([peaks_max, peaks_min])
        elif len(peaks_max) > 0:
            all_peaks = peaks_max
        elif len(peaks_min) > 0:
            all_peaks = peaks_min
        else:
            # 如果没有找到峰值，降低要求重新搜索
            peaks_max, _ = find_peaks(reflectance, distance=distance//2, prominence=prominence*0.3)
            peaks_min, _ = find_peaks(-reflectance, distance=distance//2, prominence=prominence*0.3)
            if len(peaks_max) > 0 and len(peaks_min) > 0:
                all_peaks = np.concatenate([peaks_max, peaks_min])
            elif len(peaks_max) > 0:
                all_peaks = peaks_max
            else:
                all_peaks = peaks_min if len(peaks_min) > 0 else np.array([])
        
        all_peaks = np.sort(all_peaks)
        peak_wavenumbers = wavenumber[all_peaks]
        
        return peak_wavenumbers, all_peaks
    
    def calculate_thickness_linear_fit(self, peak_wavenumbers):
        """
        通过线性拟合计算厚度
        
        参数:
        peak_wavenumbers: 峰值波数数组
        
        返回:
        thickness: 计算得到的厚度
        fit_params: 拟合参数
        r_squared: 决定系数
        """
        # 将峰值按波数排序
        sorted_peaks = np.sort(peak_wavenumbers)
        
        # 创建干涉级次序列 j = 0, 1, 2, ...
        j_values = np.arange(len(sorted_peaks))
        
        # 线性拟合: j = A * k_j - m_0
        # 其中 A = 2d * sqrt(n^2 - sin^2(theta))
        X = sorted_peaks.reshape(-1, 1)
        y = j_values
        
        reg = LinearRegression()
        reg.fit(X, y)
        
        slope_A = reg.coef_[0]
        intercept = reg.intercept_
        
        # 计算厚度
        thickness = slope_A / (2 * self.sqrt_term)
        
        # 计算R²
        y_pred = reg.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot)
        
        fit_params = {
            'slope': slope_A,
            'intercept': intercept,
            'thickness_um': thickness * 1e6,  # 转换为微米
            'r_squared': r_squared
        }
        
        return thickness, fit_params, r_squared
    
    def calculate_thickness_alternative(self, peak_wavenumbers):
        """
        备选方法：使用相邻峰值对计算厚度
        基于干涉条件：2nd*sqrt(n²-sin²θ) = m*λ = m/k
        相邻峰值的级次差为1，所以：2nd*sqrt(n²-sin²θ) = 1/(k2-k1)
        
        参数:
        peak_wavenumbers: 峰值波数数组
        
        返回:
        thickness_values: 各峰值对计算的厚度数组
        mean_thickness: 平均厚度
        std_thickness: 厚度标准差
        """
        sorted_peaks = np.sort(peak_wavenumbers)
        thickness_values = []
        
        # 使用更稳定的计算方法
        for i in range(len(sorted_peaks) - 1):
            k1, k2 = sorted_peaks[i], sorted_peaks[i + 1]
            # 对于相邻峰值，干涉级次相差1
            # 2nd*sqrt(n²-sin²θ) = 1/(k2-k1) * k1*k2/(k1+k2) * 2
            # 简化为：d = 1/(2*sqrt(n²-sin²θ)*(k2-k1))
            if abs(k2 - k1) > 1e-6:  # 避免除零
                thickness = 1 / (2 * self.sqrt_term * (k2 - k1))
                if 0 < thickness < 1e-2:  # 合理的厚度范围 (< 10mm)
                    thickness_values.append(thickness)
        
        if len(thickness_values) == 0:
            return np.array([]), 0, 0
            
        thickness_values = np.array(thickness_values)
        mean_thickness = np.mean(thickness_values)
        std_thickness = np.std(thickness_values)
        
        return thickness_values, mean_thickness, std_thickness
    
    def plot_analysis_results(self, wavenumber, reflectance, smoothed_reflectance, 
                            peak_wavenumbers, thickness, fit_params, filename=None):
        """
        绘制分析结果图
        
        参数:
        wavenumber: 波数数组
        reflectance: 原始反射率
        smoothed_reflectance: 平滑后反射率
        peak_wavenumbers: 峰值波数
        thickness: 计算得到的厚度
        fit_params: 拟合参数
        filename: 保存文件名
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. 原始数据和平滑数据对比
        ax1.plot(wavenumber, reflectance, 'b-', alpha=0.5, label='原始数据')
        ax1.plot(wavenumber, smoothed_reflectance, 'r-', linewidth=2, label='平滑数据')
        ax1.scatter(peak_wavenumbers, np.interp(peak_wavenumbers, wavenumber, smoothed_reflectance), 
                   color='green', s=50, zorder=5, label='检测到的峰值')
        ax1.set_xlabel('波数 (cm⁻¹)')
        ax1.set_ylabel('反射率')
        ax1.set_title('光谱数据和峰值检测')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 线性拟合结果
        sorted_peaks = np.sort(peak_wavenumbers)
        j_values = np.arange(len(sorted_peaks))
        
        ax2.scatter(sorted_peaks, j_values, color='blue', s=50, label='实际数据点')
        x_fit = np.linspace(sorted_peaks.min(), sorted_peaks.max(), 100)
        y_fit = fit_params['slope'] * x_fit + fit_params['intercept']
        ax2.plot(x_fit, y_fit, 'r-', linewidth=2, label=f'线性拟合 (R² = {fit_params["r_squared"]:.4f})')
        ax2.set_xlabel('波数 (cm⁻¹)')
        ax2.set_ylabel('干涉级次 j')
        ax2.set_title('线性拟合确定干涉级次')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 厚度计算结果文本显示
        ax3.axis('off')
        result_text = f"""
计算结果摘要：

检测到的峰值数量: {len(peak_wavenumbers)}
线性拟合斜率 A: {fit_params['slope']:.6f}
拟合截距: {fit_params['intercept']:.3f}
决定系数 R²: {fit_params['r_squared']:.6f}

计算得到的厚度:
{fit_params['thickness_um']:.2f} μm

使用参数:
硅折射率 n = {self.n_silicon}
入射角 θ = {np.degrees(self.theta):.1f}°
sqrt(n²-sin²θ) = {self.sqrt_term:.4f}
        """
        ax3.text(0.1, 0.9, result_text, transform=ax3.transAxes, fontsize=12,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        # 4. 残差分析
        y_pred = fit_params['slope'] * sorted_peaks + fit_params['intercept']
        residuals = j_values - y_pred
        
        ax4.scatter(sorted_peaks, residuals, color='red', s=50)
        ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax4.set_xlabel('波数 (cm⁻¹)')
        ax4.set_ylabel('残差')
        ax4.set_title('拟合残差分析')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if filename:
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"分析结果图已保存为: {filename}")
        
        plt.show()
        
        return fig

def analyze_excel_data(excel_file, calculator, sheet_name=None):
    """
    分析Excel文件中的光谱数据
    
    参数:
    excel_file: Excel文件路径
    calculator: SiliconEpitaxialThicknessCalculator实例
    sheet_name: 工作表名称
    
    返回:
    分析结果字典
    """
    try:
        # 读取Excel文件
        if sheet_name:
            df = pd.read_excel(excel_file, sheet_name=sheet_name)
        else:
            df = pd.read_excel(excel_file)
        
        print(f"成功读取文件: {excel_file}")
        print(f"数据形状: {df.shape}")
        print(f"列名: {list(df.columns)}")
        
        # 假设第一列是波数，第二列是反射率
        # 根据实际数据结构调整
        wavenumber = df.iloc[:, 0].values
        reflectance = df.iloc[:, 1].values
        
        # 移除NaN值
        mask = ~(np.isnan(wavenumber) | np.isnan(reflectance))
        wavenumber = wavenumber[mask]
        reflectance = reflectance[mask]
        
        # 数据预处理
        smoothed_reflectance = calculator.smooth_data(wavenumber, reflectance)
        
        # 寻找峰值
        peak_wavenumbers, peak_indices = calculator.find_interference_peaks(
            wavenumber, smoothed_reflectance
        )
        
        print(f"检测到 {len(peak_wavenumbers)} 个干涉峰值")
        
        if len(peak_wavenumbers) < 3:
            print("警告: 检测到的峰值数量过少，可能影响计算精度")
        
        # 计算厚度
        thickness, fit_params, r_squared = calculator.calculate_thickness_linear_fit(peak_wavenumbers)
        
        # 备选计算方法
        thickness_alt, mean_thickness_alt, std_thickness_alt = calculator.calculate_thickness_alternative(peak_wavenumbers)
        
        # 生成分析图
        filename = excel_file.replace('.xlsx', '_分析结果.png')
        calculator.plot_analysis_results(
            wavenumber, reflectance, smoothed_reflectance, 
            peak_wavenumbers, thickness, fit_params, filename
        )
        
        results = {
            'filename': excel_file,
            'peak_count': len(peak_wavenumbers),
            'peak_wavenumbers': peak_wavenumbers,
            'thickness_um': fit_params['thickness_um'],
            'r_squared': r_squared,
            'fit_params': fit_params,
            'alternative_thickness_um': mean_thickness_alt * 1e6,
            'thickness_std_um': std_thickness_alt * 1e6 if len(thickness_alt) > 0 else 0
        }
        
        return results
        
    except Exception as e:
        print(f"分析文件 {excel_file} 时出错: {str(e)}")
        return None

def generate_detailed_report(all_results, calculator):
    """生成详细的分析报告"""
    report = []
    report.append("="*80)
    report.append("硅外延层厚度分析详细报告")
    report.append("="*80)
    report.append("")
    
    # 算法说明
    report.append("1. 算法原理:")
    report.append("-"*40)
    report.append("基于干涉光谱的数学模型:")
    report.append("   2nd√(n²-sin²θ) = m·λ = m/k")
    report.append("   其中: d=厚度, n=折射率, θ=入射角, m=干涉级次, k=波数")
    report.append("")
    report.append("线性拟合方法:")
    report.append("   j = A·k_j - m₀")
    report.append("   其中: A = 2d√(n²-sin²θ), j为峰值序号")
    report.append("   厚度计算: d = A/(2√(n²-sin²θ))")
    report.append("")
    
    # 分析参数
    report.append("2. 分析参数:")
    report.append("-"*40)
    report.append(f"   硅折射率 n = {calculator.n_silicon}")
    report.append(f"   入射角 θ = {np.degrees(calculator.theta):.1f}°")
    report.append(f"   计算因子 √(n²-sin²θ) = {calculator.sqrt_term:.4f}")
    report.append("")
    
    # 详细结果
    report.append("3. 详细分析结果:")
    report.append("-"*40)
    
    for i, result in enumerate(all_results, 1):
        filename = result['filename'].split('/')[-1]
        report.append(f"\n样品 {i}: {filename}")
        report.append(f"   检测峰值数量: {result['peak_count']}")
        report.append(f"   线性拟合斜率: {result['fit_params']['slope']:.6f}")
        report.append(f"   拟合截距: {result['fit_params']['intercept']:.3f}")
        report.append(f"   拟合质量 R²: {result['r_squared']:.6f}")
        report.append(f"   计算厚度: {result['thickness_um']:.2f} μm")
        
        if result['thickness_std_um'] > 0:
            report.append(f"   备选方法厚度: {result['alternative_thickness_um']:.2f} ± {result['thickness_std_um']:.2f} μm")
        
        # 拟合质量评估
        if result['r_squared'] > 0.95:
            quality = "优秀"
        elif result['r_squared'] > 0.90:
            quality = "良好"
        elif result['r_squared'] > 0.80:
            quality = "一般"
        else:
            quality = "较差"
        report.append(f"   拟合质量评估: {quality}")
        
        # 峰值分布分析
        peaks = result['peak_wavenumbers']
        if len(peaks) > 1:
            peak_spacing = np.diff(np.sort(peaks))
            avg_spacing = np.mean(peak_spacing)
            std_spacing = np.std(peak_spacing)
            report.append(f"   峰值间距统计: {avg_spacing:.1f} ± {std_spacing:.1f} cm⁻¹")
    
    # 综合统计
    if len(all_results) > 1:
        report.append("\n4. 多样品统计分析:")
        report.append("-"*40)
        
        thicknesses = [r['thickness_um'] for r in all_results]
        r_squareds = [r['r_squared'] for r in all_results]
        peak_counts = [r['peak_count'] for r in all_results]
        
        report.append(f"   样品数量: {len(all_results)}")
        report.append(f"   厚度统计:")
        report.append(f"     平均值: {np.mean(thicknesses):.2f} μm")
        report.append(f"     标准差: {np.std(thicknesses):.2f} μm")
        report.append(f"     变异系数: {(np.std(thicknesses)/np.mean(thicknesses)*100):.1f}%")
        report.append(f"     范围: {np.min(thicknesses):.2f} - {np.max(thicknesses):.2f} μm")
        
        report.append(f"   拟合质量统计:")
        report.append(f"     平均R²: {np.mean(r_squareds):.4f}")
        report.append(f"     最小R²: {np.min(r_squareds):.4f}")
        
        report.append(f"   峰值数量统计:")
        report.append(f"     平均峰值数: {np.mean(peak_counts):.0f}")
        report.append(f"     峰值数范围: {np.min(peak_counts)} - {np.max(peak_counts)}")
    
    # 结论和建议
    report.append("\n5. 结论和建议:")
    report.append("-"*40)
    
    if len(all_results) == 1:
        result = all_results[0]
        report.append(f"   测量厚度: {result['thickness_um']:.2f} μm")
        if result['r_squared'] > 0.90:
            report.append("   测量质量: 拟合质量良好，结果可靠")
        else:
            report.append("   测量质量: 拟合质量一般，建议检查数据质量或调整参数")
    else:
        mean_thickness = np.mean([r['thickness_um'] for r in all_results])
        std_thickness = np.std([r['thickness_um'] for r in all_results])
        cv = std_thickness / mean_thickness * 100
        
        report.append(f"   平均厚度: {mean_thickness:.2f} μm")
        report.append(f"   测量精度: ±{std_thickness:.2f} μm (变异系数: {cv:.1f}%)")
        
        if cv < 5:
            report.append("   测量一致性: 优秀，样品厚度均匀")
        elif cv < 10:
            report.append("   测量一致性: 良好，样品厚度较均匀")
        elif cv < 20:
            report.append("   测量一致性: 一般，样品厚度存在一定差异")
        else:
            report.append("   测量一致性: 较差，样品厚度差异较大")
    
    report.append("\n6. 技术说明:")
    report.append("-"*40)
    report.append("    本程序基于干涉光谱原理计算硅外延层厚度")
    report.append("    使用线性拟合方法确定干涉级次，提高计算精度")
    report.append("    自动检测干涉峰值，适应不同数据质量")
    report.append("    R²值反映拟合质量，>0.9为良好，>0.95为优秀")
    report.append("    建议使用多个样品进行交叉验证")
    report.append("")
    
    return "\n".join(report)

def main():
    """主函数"""
    print("=" * 60)
    print("硅外延层厚度计算程序")
    print("基于干涉光谱的数学模型和算法")
    print("=" * 60)
    
    # 初始化计算器
    calculator = SiliconEpitaxialThicknessCalculator(n_silicon=3.42, theta=0)
    
    # 分析附件3和附件4
    files_to_analyze = [
        '/Users/lifulin/Desktop/Solution4B/附件3.xlsx',
        '/Users/lifulin/Desktop/Solution4B/附件4.xlsx'
    ]
    
    all_results = []
    
    for file_path in files_to_analyze:
        print(f"\n正在分析文件: {file_path}")
        print("-" * 40)
        
        result = analyze_excel_data(file_path, calculator)
        if result:
            all_results.append(result)
            
            print(f"文件: {result['filename']}")
            print(f"检测到的峰值数量: {result['peak_count']}")
            print(f"计算得到的厚度: {result['thickness_um']:.2f} μm")
            print(f"拟合质量 R²: {result['r_squared']:.6f}")
            if result['thickness_std_um'] > 0:
                print(f"备选方法厚度: {result['alternative_thickness_um']:.2f} ± {result['thickness_std_um']:.2f} μm")
        else:
            print(f"无法分析文件: {file_path}")
    
    # 生成并保存详细报告
    if all_results:
        detailed_report = generate_detailed_report(all_results, calculator)
        print("\n" + detailed_report)
        
        # 保存报告到文件
        report_filename = '/Users/lifulin/Desktop/Solution4B/硅外延层厚度分析详细报告.txt'
        with open(report_filename, 'w', encoding='utf-8') as f:
            f.write(detailed_report)
        print(f"\n详细报告已保存至: {report_filename}")

if __name__ == "__main__":
    main()
