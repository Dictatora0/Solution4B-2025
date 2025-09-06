#!/usr/bin/env python3
"""
理论模型验证分析
深入检查全谱拟合中理论反射率模型的各个组成部分
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
import sys
import os

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入自定义函数
from 第二问2 import calculate_sic_refractive_index, wavenumber_to_wavelength

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def analyze_refractive_index_model():
    """分析折射率模型的行为"""
    print("=== 1. 折射率模型分析 ===")
    
    # 测试波数范围
    wavenumber = np.linspace(500, 3500, 1000)
    wavelength = wavenumber_to_wavelength(wavenumber)
    
    # 计算不同掺杂类型的折射率
    n_p = calculate_sic_refractive_index(wavenumber, doping_concentration=1e17, doping_type='p')
    n_n = calculate_sic_refractive_index(wavenumber, doping_concentration=1e17, doping_type='n')
    n_undoped = calculate_sic_refractive_index(wavenumber, doping_concentration=0, doping_type='n')
    
    print(f"波数范围: {wavenumber.min():.1f} - {wavenumber.max():.1f} cm^-1")
    print(f"波长范围: {wavelength.min():.1f} - {wavelength.max():.1f} μm")
    print(f"p型折射率范围: {n_p.min():.6f} - {n_p.max():.6f}")
    print(f"n型折射率范围: {n_n.min():.6f} - {n_n.max():.6f}")
    print(f"本征折射率范围: {n_undoped.min():.6f} - {n_undoped.max():.6f}")
    
    # 检查是否存在复数值
    if np.any(np.iscomplex(n_p)) or np.any(np.iscomplex(n_n)) or np.any(np.iscomplex(n_undoped)):
        print("⚠️  警告：折射率存在复数值！")
        print(f"p型复数点数: {np.sum(np.iscomplex(n_p))}")
        print(f"n型复数点数: {np.sum(np.iscomplex(n_n))}")
        print(f"本征复数点数: {np.sum(np.iscomplex(n_undoped))}")
    else:
        print("✓ 折射率全部为实数")
    
    # 绘制折射率色散曲线
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.plot(wavenumber, n_p, 'r-', label='p型 (1e17 cm⁻³)', linewidth=2)
    plt.plot(wavenumber, n_n, 'b-', label='n型 (1e17 cm⁻³)', linewidth=2)
    plt.plot(wavenumber, n_undoped, 'g--', label='本征SiC', linewidth=2)
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('折射率')
    plt.title('SiC折射率色散曲线')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 2)
    plt.plot(wavenumber, n_p - n_undoped, 'r-', label='p型 - 本征', linewidth=2)
    plt.plot(wavenumber, n_n - n_undoped, 'b-', label='n型 - 本征', linewidth=2)
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('折射率差值')
    plt.title('掺杂对折射率的影响')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 检查导数连续性
    dn_dnu_p = np.gradient(n_p, wavenumber)
    dn_dnu_n = np.gradient(n_n, wavenumber)
    
    plt.subplot(2, 2, 3)
    plt.plot(wavenumber, dn_dnu_p, 'r-', label='p型 dn/dν', linewidth=2)
    plt.plot(wavenumber, dn_dnu_n, 'b-', label='n型 dn/dν', linewidth=2)
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('dn/dν')
    plt.title('折射率色散斜率')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 检查异常值
    plt.subplot(2, 2, 4)
    plt.plot(wavelength, n_p, 'r-', label='p型', linewidth=2)
    plt.plot(wavelength, n_n, 'b-', label='n型', linewidth=2)
    plt.xlabel('波长 (μm)')
    plt.ylabel('折射率')
    plt.title('折射率 vs 波长')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('折射率模型验证分析.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return wavenumber, n_p, n_n, n_undoped

def analyze_fresnel_coefficients(wavenumber, n1, theta_i_deg=10.0, n0=1.0, n2=2.65):
    """分析Fresnel反射系数"""
    print(f"\n=== 2. Fresnel系数分析 (入射角 {theta_i_deg}°) ===")
    
    theta_i = np.radians(theta_i_deg)
    
    # 计算折射角
    sin_theta_1 = n0 * np.sin(theta_i) / n1  # 空气到薄膜
    sin_theta_2 = n1 * np.sin(np.arcsin(np.clip(sin_theta_1, -0.99, 0.99))) / n2  # 薄膜到基底
    
    # 检查全反射
    total_reflection_1 = np.sum(np.abs(sin_theta_1) > 1)
    total_reflection_2 = np.sum(np.abs(sin_theta_2) > 1)
    
    print(f"sin(θ₁)范围: {sin_theta_1.min():.6f} - {sin_theta_1.max():.6f}")
    print(f"sin(θ₂)范围: {sin_theta_2.min():.6f} - {sin_theta_2.max():.6f}")
    print(f"全反射情况 - 界面1: {total_reflection_1} 点, 界面2: {total_reflection_2} 点")
    
    # 安全计算cos值
    cos_theta_1 = np.sqrt(1 - np.clip(sin_theta_1**2, 0, 0.9801))  # 限制在0.99以内
    cos_theta_2 = np.sqrt(1 - np.clip(sin_theta_2**2, 0, 0.9801))
    
    # 计算Fresnel反射系数 (s偏振)
    r01 = (n0 * np.cos(theta_i) - n1 * cos_theta_1) / (n0 * np.cos(theta_i) + n1 * cos_theta_1)
    r12 = (n1 * cos_theta_1 - n2 * cos_theta_2) / (n1 * cos_theta_1 + n2 * cos_theta_2)
    
    print(f"r₀₁范围: {r01.min():.6f} - {r01.max():.6f}")
    print(f"r₁₂范围: {r12.min():.6f} - {r12.max():.6f}")
    print(f"|r₀₁|²范围: {(np.abs(r01)**2).min():.6f} - {(np.abs(r01)**2).max():.6f}")
    print(f"|r₁₂|²范围: {(np.abs(r12)**2).min():.6f} - {(np.abs(r12)**2).max():.6f}")
    
    # 检查Fresnel系数的物理合理性
    if np.any(np.abs(r01) > 1) or np.any(np.abs(r12) > 1):
        print("⚠️  警告：Fresnel系数绝对值超过1！")
    else:
        print("✓ Fresnel系数在物理合理范围内")
    
    # 绘制Fresnel系数
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.plot(wavenumber, r01, 'b-', linewidth=2, label='r₀₁')
    plt.plot(wavenumber, r12, 'r-', linewidth=2, label='r₁₂')
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('Fresnel反射系数')
    plt.title('Fresnel反射系数')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 2)
    plt.plot(wavenumber, np.abs(r01)**2, 'b-', linewidth=2, label='|r₀₁|²')
    plt.plot(wavenumber, np.abs(r12)**2, 'r-', linewidth=2, label='|r₁₂|²')
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('反射率')
    plt.title('界面反射率')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 3)
    plt.plot(wavenumber, np.degrees(np.arcsin(sin_theta_1)), 'b-', linewidth=2, label='θ₁ (薄膜内)')
    plt.plot(wavenumber, np.degrees(np.arcsin(sin_theta_2)), 'r-', linewidth=2, label='θ₂ (基底内)')
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('折射角 (°)')
    plt.title('光线折射角')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 4)
    plt.plot(wavenumber, n1, 'g-', linewidth=2, label='n₁ (薄膜)')
    plt.axhline(y=n0, color='b', linestyle='--', label=f'n₀ = {n0} (空气)')
    plt.axhline(y=n2, color='r', linestyle='--', label=f'n₂ = {n2} (基底)')
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('折射率')
    plt.title('各层折射率')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('Fresnel系数验证分析.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return r01, r12, sin_theta_1, cos_theta_1

def analyze_airy_formula(wavenumber, n1, thickness_um, r01, r12, cos_theta_1):
    """分析Airy公式的各个组成部分"""
    print(f"\n=== 3. Airy公式分析 (厚度 {thickness_um:.4f} μm) ===")
    
    # 计算相位因子β
    wavelength_um = wavenumber_to_wavelength(wavenumber)
    beta = 2 * np.pi * n1 * thickness_um * cos_theta_1 / wavelength_um
    
    print(f"相位因子β范围: {beta.min():.2f} - {beta.max():.2f}")
    print(f"相位周期数: {beta.max()/(2*np.pi):.1f} 个周期")
    
    # 计算Airy公式各项
    numerator = r01 + r12 * np.exp(2j * beta)
    denominator = 1 + r01 * r12 * np.exp(2j * beta)
    
    # 复反射系数
    r_complex = numerator / denominator
    
    # 反射率
    reflectance = np.abs(r_complex)**2
    
    print(f"复反射系数模长范围: {np.abs(r_complex).min():.6f} - {np.abs(r_complex).max():.6f}")
    print(f"反射率范围: {reflectance.min():.6f} - {reflectance.max():.6f}")
    print(f"反射率均值: {np.mean(reflectance):.6f}")
    print(f"反射率标准差: {np.std(reflectance):.6f}")
    
    # 分析干涉条纹
    # 寻找极大值和极小值
    from scipy.signal import find_peaks
    
    peaks, _ = find_peaks(reflectance, height=np.mean(reflectance), distance=10)
    valleys, _ = find_peaks(-reflectance, height=-np.mean(reflectance), distance=10)
    
    print(f"干涉条纹分析:")
    print(f"  峰值数量: {len(peaks)}")
    print(f"  谷值数量: {len(valleys)}")
    
    if len(peaks) > 1:
        peak_intervals = np.diff(wavenumber[peaks])
        print(f"  峰值间隔: {np.mean(peak_intervals):.1f} ± {np.std(peak_intervals):.1f} cm⁻¹")
    
    if len(valleys) > 1:
        valley_intervals = np.diff(wavenumber[valleys])
        print(f"  谷值间隔: {np.mean(valley_intervals):.1f} ± {np.std(valley_intervals):.1f} cm⁻¹")
    
    # 理论预期的干涉周期
    # Δν = 1/(2*n*d*cos(θ))，其中ν是波数 (cm⁻¹)，d是厚度 (cm)
    thickness_cm = thickness_um * 1e-4  # 转换为cm
    expected_interval = 1 / (2 * np.mean(n1) * thickness_cm * np.mean(cos_theta_1))
    print(f"  理论预期间隔: {expected_interval:.1f} cm⁻¹")
    
    # 绘制Airy公式分析图
    plt.figure(figsize=(15, 12))
    
    plt.subplot(3, 3, 1)
    plt.plot(wavenumber, reflectance, 'b-', linewidth=1)
    if len(peaks) > 0:
        plt.plot(wavenumber[peaks], reflectance[peaks], 'ro', markersize=4, label=f'峰值 ({len(peaks)})')
    if len(valleys) > 0:
        plt.plot(wavenumber[valleys], reflectance[valleys], 'go', markersize=4, label=f'谷值 ({len(valleys)})')
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('反射率')
    plt.title('理论反射率谱')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(3, 3, 2)
    plt.plot(wavenumber, beta, 'r-', linewidth=2)
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('相位因子 β')
    plt.title('相位因子β')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(3, 3, 3)
    plt.plot(wavenumber, np.cos(2*beta), 'g-', linewidth=1, label='cos(2β)')
    plt.plot(wavenumber, np.sin(2*beta), 'm--', linewidth=1, label='sin(2β)')
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('三角函数值')
    plt.title('相位函数')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(3, 3, 4)
    plt.plot(wavenumber, np.abs(numerator), 'b-', linewidth=2, label='|分子|')
    plt.plot(wavenumber, np.abs(denominator), 'r-', linewidth=2, label='|分母|')
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('模长')
    plt.title('Airy公式分子分母')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(3, 3, 5)
    plt.plot(wavenumber, np.real(r_complex), 'b-', linewidth=1, label='实部')
    plt.plot(wavenumber, np.imag(r_complex), 'r-', linewidth=1, label='虚部')
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('复反射系数')
    plt.title('复反射系数')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(3, 3, 6)
    plt.plot(wavenumber, np.angle(r_complex), 'g-', linewidth=1)
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('相位 (rad)')
    plt.title('反射相位')
    plt.grid(True, alpha=0.3)
    
    # 局部放大显示
    mid_idx = len(wavenumber) // 2
    start_idx = max(0, mid_idx - 200)
    end_idx = min(len(wavenumber), mid_idx + 200)
    
    plt.subplot(3, 3, 7)
    plt.plot(wavenumber[start_idx:end_idx], reflectance[start_idx:end_idx], 'b-', linewidth=2)
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('反射率')
    plt.title('局部放大视图')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(3, 3, 8)
    # FFT分析寻找主要频率成分
    fft_reflectance = np.fft.fft(reflectance)
    fft_freq = np.fft.fftfreq(len(reflectance), d=wavenumber[1]-wavenumber[0])
    
    # 只显示正频率部分
    pos_mask = fft_freq > 0
    plt.plot(fft_freq[pos_mask], np.abs(fft_reflectance[pos_mask]), 'b-', linewidth=1)
    plt.xlabel('频率 (1/cm⁻¹)')
    plt.ylabel('FFT幅值')
    plt.title('反射率谱FFT分析')
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 0.1)  # 限制显示范围
    
    plt.subplot(3, 3, 9)
    # 显示Fabry-Perot参数
    F = 4 * np.abs(r01 * r12) / (1 - np.abs(r01 * r12))**2  # 精细度参数
    plt.plot(wavenumber, F, 'purple', linewidth=2)
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('Fabry-Perot精细度参数')
    plt.title('干涉对比度')
    plt.grid(True, alpha=0.3)
    
    print(f"Fabry-Perot精细度参数范围: {F.min():.6f} - {F.max():.6f}")
    print(f"平均精细度: {np.mean(F):.6f}")
    
    plt.tight_layout()
    plt.savefig('Airy公式验证分析.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return reflectance, beta, r_complex

def compare_with_experimental_data():
    """与实验数据对比分析"""
    print(f"\n=== 4. 与实验数据对比分析 ===")
    
    # 加载实验数据
    try:
        df = pd.read_excel('附件1.xlsx', header=None, names=['wavenumber', 'reflectance'])
        df['wavenumber'] = pd.to_numeric(df['wavenumber'], errors='coerce')
        df['reflectance'] = pd.to_numeric(df['reflectance'], errors='coerce')
        df = df.dropna()
        
        exp_wavenumber = df['wavenumber'].values
        exp_reflectance = df['reflectance'].values / 100.0  # 转换为分数
        
        print(f"实验数据加载成功:")
        print(f"  数据点数: {len(exp_wavenumber)}")
        print(f"  波数范围: {exp_wavenumber.min():.1f} - {exp_wavenumber.max():.1f} cm⁻¹")
        print(f"  反射率范围: {exp_reflectance.min():.6f} - {exp_reflectance.max():.6f}")
        print(f"  反射率统计: 均值={np.mean(exp_reflectance):.6f}, 标准差={np.std(exp_reflectance):.6f}")
        
        # 使用子采样减少计算量
        step = max(1, len(exp_wavenumber) // 2000)
        exp_wavenumber_sub = exp_wavenumber[::step]
        exp_reflectance_sub = exp_reflectance[::step]
        
        print(f"  子采样后数据点数: {len(exp_wavenumber_sub)}")
        
        # 计算理论模型 (使用传统方法的厚度结果)
        thickness_um = 13.0232  # p型, 10°
        theta_i_deg = 10.0
        doping_concentration = 1e17
        doping_type = 'p'
        
        # 计算理论反射率
        n1_values = calculate_sic_refractive_index(exp_wavenumber_sub, doping_concentration, doping_type)
        
        # 角度计算
        theta_i = np.radians(theta_i_deg)
        n0, n2 = 1.0, 2.65
        
        sin_theta_1 = n0 * np.sin(theta_i) / n1_values
        sin_theta_1 = np.clip(sin_theta_1, -0.99, 0.99)
        cos_theta_1 = np.sqrt(1 - sin_theta_1**2)
        
        sin_theta_2 = n1_values * sin_theta_1 / n2
        sin_theta_2 = np.clip(sin_theta_2, -0.99, 0.99)
        cos_theta_2 = np.sqrt(1 - sin_theta_2**2)
        
        # Fresnel系数
        r01 = (n0 * np.cos(theta_i) - n1_values * cos_theta_1) / (n0 * np.cos(theta_i) + n1_values * cos_theta_1)
        r12 = (n1_values * cos_theta_1 - n2 * cos_theta_2) / (n1_values * cos_theta_1 + n2 * cos_theta_2)
        
        # 相位因子
        wavelength_um = wavenumber_to_wavelength(exp_wavenumber_sub)
        beta = 2 * np.pi * n1_values * thickness_um * cos_theta_1 / wavelength_um
        
        # Airy公式
        numerator = r01 + r12 * np.exp(2j * beta)
        denominator = 1 + r01 * r12 * np.exp(2j * beta)
        r_complex = numerator / denominator
        theory_reflectance = np.abs(r_complex)**2
        
        # 对比分析
        print(f"\n理论vs实验对比:")
        print(f"  理论反射率范围: {theory_reflectance.min():.6f} - {theory_reflectance.max():.6f}")
        print(f"  理论反射率均值: {np.mean(theory_reflectance):.6f}")
        print(f"  理论反射率标准差: {np.std(theory_reflectance):.6f}")
        
        # 计算拟合质量
        # 需要插值到相同的波数点
        from scipy.interpolate import interp1d
        
        # 插值理论结果到实验波数点
        theory_interp = interp1d(exp_wavenumber_sub, theory_reflectance, 
                               kind='linear', bounds_error=False, fill_value='extrapolate')
        theory_at_exp = theory_interp(exp_wavenumber)
        
        # 计算R²和RMSE
        ss_res = np.sum((exp_reflectance - theory_at_exp) ** 2)
        ss_tot = np.sum((exp_reflectance - np.mean(exp_reflectance)) ** 2)
        r_squared = 1 - (ss_res / ss_tot)
        rmse = np.sqrt(np.mean((exp_reflectance - theory_at_exp) ** 2))
        
        print(f"  直接对比结果: R² = {r_squared:.6f}, RMSE = {rmse:.6f}")
        
        # 绘制对比图
        plt.figure(figsize=(15, 10))
        
        plt.subplot(2, 3, 1)
        plt.plot(exp_wavenumber, exp_reflectance, 'b-', linewidth=1, alpha=0.7, label='实验数据')
        plt.plot(exp_wavenumber_sub, theory_reflectance, 'r-', linewidth=2, label=f'理论模型 (d={thickness_um:.2f}μm)')
        plt.xlabel('波数 (cm⁻¹)')
        plt.ylabel('反射率')
        plt.title(f'理论vs实验对比 (R²={r_squared:.4f})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 3, 2)
        residual = exp_reflectance - theory_at_exp
        plt.plot(exp_wavenumber, residual, 'g-', linewidth=1)
        plt.xlabel('波数 (cm⁻¹)')
        plt.ylabel('残差 (实验 - 理论)')
        plt.title(f'拟合残差 (RMSE={rmse:.6f})')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 3, 3)
        plt.scatter(theory_at_exp, exp_reflectance, alpha=0.5, s=1)
        min_val = min(theory_at_exp.min(), exp_reflectance.min())
        max_val = max(theory_at_exp.max(), exp_reflectance.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        plt.xlabel('理论反射率')
        plt.ylabel('实验反射率')
        plt.title('理论vs实验散点图')
        plt.axis('equal')
        plt.grid(True, alpha=0.3)
        
        # 局部放大对比
        plt.subplot(2, 3, 4)
        mid_idx = len(exp_wavenumber) // 2
        start_idx = max(0, mid_idx - 500)
        end_idx = min(len(exp_wavenumber), mid_idx + 500)
        
        plt.plot(exp_wavenumber[start_idx:end_idx], exp_reflectance[start_idx:end_idx], 
                'b-', linewidth=1, label='实验数据')
        
        # 找到对应的理论数据范围
        theory_mask = (exp_wavenumber_sub >= exp_wavenumber[start_idx]) & \
                     (exp_wavenumber_sub <= exp_wavenumber[end_idx])
        plt.plot(exp_wavenumber_sub[theory_mask], theory_reflectance[theory_mask], 
                'r-', linewidth=2, label='理论模型')
        
        plt.xlabel('波数 (cm⁻¹)')
        plt.ylabel('反射率')
        plt.title('局部放大对比')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 显示频谱分析
        plt.subplot(2, 3, 5)
        from scipy.signal import find_peaks
        
        exp_peaks, _ = find_peaks(exp_reflectance, prominence=0.01, distance=20)
        theory_peaks, _ = find_peaks(theory_reflectance, prominence=0.01, distance=10)
        
        if len(exp_peaks) > 1:
            exp_intervals = np.diff(exp_wavenumber[exp_peaks])
            plt.hist(exp_intervals, bins=20, alpha=0.7, label=f'实验峰间隔 (均值:{np.mean(exp_intervals):.1f})', 
                    color='blue')
        
        if len(theory_peaks) > 1:
            theory_intervals = np.diff(exp_wavenumber_sub[theory_peaks])
            plt.hist(theory_intervals, bins=20, alpha=0.7, label=f'理论峰间隔 (均值:{np.mean(theory_intervals):.1f})', 
                    color='red')
        
        plt.xlabel('峰值间隔 (cm⁻¹)')
        plt.ylabel('频次')
        plt.title('干涉周期分析')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 显示相位分析
        plt.subplot(2, 3, 6)
        plt.plot(exp_wavenumber_sub, beta / (2*np.pi), 'purple', linewidth=2)
        plt.xlabel('波数 (cm⁻¹)')
        plt.ylabel('光程差 (个波长)')
        plt.title('光程差变化')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('理论实验对比分析.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    except Exception as e:
        print(f"实验数据加载或分析失败: {e}")

def main():
    """主函数：执行完整的理论模型验证分析"""
    print("=" * 80)
    print("         SiC薄膜理论反射率模型验证分析")
    print("=" * 80)
    
    # 1. 分析折射率模型
    wavenumber, n_p, n_n, n_undoped = analyze_refractive_index_model()
    
    # 2. 分析Fresnel系数 (使用p型为例)
    theta_i_deg = 10.0
    r01, r12, sin_theta_1, cos_theta_1 = analyze_fresnel_coefficients(
        wavenumber, n_p, theta_i_deg
    )
    
    # 3. 分析Airy公式
    thickness_um = 13.0232  # 传统方法得到的厚度
    reflectance, beta, r_complex = analyze_airy_formula(
        wavenumber, n_p, thickness_um, r01, r12, cos_theta_1
    )
    
    # 4. 与实验数据对比
    compare_with_experimental_data()
    
    print("\n" + "=" * 80)
    print("理论模型验证分析完成！")
    print("=" * 80)

if __name__ == "__main__":
    main()


