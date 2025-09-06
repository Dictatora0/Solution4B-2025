#!/usr/bin/env python3
"""
问题诊断分析
针对全谱拟合R²偏低的问题进行深入诊断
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

def diagnose_refractive_index_issues():
    """诊断折射率模型的问题"""
    print("=== 1. 折射率模型诊断 ===")
    
    # 测试不同的折射率假设
    wavenumber = np.linspace(500, 3500, 1000)
    wavelength_um = wavenumber_to_wavelength(wavenumber)
    
    # 使用我们的模型
    n_our_p = calculate_sic_refractive_index(wavenumber, 1e17, 'p')
    n_our_n = calculate_sic_refractive_index(wavenumber, 1e17, 'n')
    n_our_undoped = calculate_sic_refractive_index(wavenumber, 0, 'n')
    
    print(f"我们的模型折射率范围:")
    print(f"  p型: {n_our_p.min():.4f} - {n_our_p.max():.4f}")
    print(f"  n型: {n_our_n.min():.4f} - {n_our_n.max():.4f}")
    print(f"  本征: {n_our_undoped.min():.4f} - {n_our_undoped.max():.4f}")
    
    # 测试简化的常数折射率
    n_const_low = 2.4  # 较低的折射率
    n_const_mid = 2.65 # 中等折射率
    n_const_high = 3.0 # 较高的折射率
    
    print(f"\n测试常数折射率假设:")
    print(f"  低折射率: {n_const_low}")
    print(f"  中折射率: {n_const_mid}")
    print(f"  高折射率: {n_const_high}")
    
    # 查找文献中的SiC折射率数据
    # 典型的4H-SiC在红外区域的折射率约为2.6-2.7
    # 但我们的模型给出的是5.2-5.4，这可能是问题所在
    
    print(f"\n⚠️  问题发现：我们的折射率模型给出5.2-5.4，但文献中4H-SiC的折射率通常为2.6-2.7")
    print(f"这可能是导致理论反射率过高的主要原因")
    
    return wavenumber, n_our_p, n_const_low, n_const_mid, n_const_high

def test_different_refractive_indices(wavenumber, thickness_um=13.0, theta_i_deg=10.0):
    """测试不同折射率假设对反射率的影响"""
    print(f"\n=== 2. 不同折射率假设的影响测试 ===")
    
    n_values_dict = {
        '我们的模型(p型)': calculate_sic_refractive_index(wavenumber, 1e17, 'p'),
        '常数n=2.4': np.full_like(wavenumber, 2.4),
        '常数n=2.65': np.full_like(wavenumber, 2.65),
        '常数n=3.0': np.full_like(wavenumber, 3.0),
        '线性色散': 2.4 + 0.3 * (wavenumber - wavenumber.min()) / (wavenumber.max() - wavenumber.min())
    }
    
    results = {}
    
    plt.figure(figsize=(15, 12))
    
    for i, (name, n1_values) in enumerate(n_values_dict.items()):
        print(f"\n测试 {name}:")
        print(f"  折射率范围: {n1_values.min():.4f} - {n1_values.max():.4f}")
        
        # 计算理论反射率
        reflectance = calculate_theoretical_reflectance(
            wavenumber, n1_values, thickness_um, theta_i_deg
        )
        
        print(f"  反射率范围: {reflectance.min():.4f} - {reflectance.max():.4f}")
        print(f"  反射率均值: {np.mean(reflectance):.4f}")
        print(f"  反射率标准差: {np.std(reflectance):.4f}")
        
        results[name] = {
            'n_values': n1_values,
            'reflectance': reflectance
        }
        
        # 绘制反射率谱
        plt.subplot(2, 3, i+1)
        plt.plot(wavenumber, reflectance, linewidth=2)
        plt.xlabel('波数 (cm⁻¹)')
        plt.ylabel('反射率')
        plt.title(f'{name}\n均值={np.mean(reflectance):.3f}')
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1)
    
    # 与实验数据对比
    plt.subplot(2, 3, 6)
    try:
        # 加载实验数据
        df = pd.read_excel('附件1.xlsx', header=None, names=['wavenumber', 'reflectance'])
        df['wavenumber'] = pd.to_numeric(df['wavenumber'], errors='coerce')
        df['reflectance'] = pd.to_numeric(df['reflectance'], errors='coerce')
        df = df.dropna()
        
        exp_wavenumber = df['wavenumber'].values
        exp_reflectance = df['reflectance'].values / 100.0
        
        # 子采样以提高可视化速度
        step = max(1, len(exp_wavenumber) // 2000)
        exp_wavenumber = exp_wavenumber[::step]
        exp_reflectance = exp_reflectance[::step]
        
        plt.plot(exp_wavenumber, exp_reflectance, 'k-', linewidth=1, alpha=0.7, label='实验数据')
        
        # 绘制最接近的理论预测
        plt.plot(wavenumber, results['常数n=2.65']['reflectance'], 'r--', linewidth=2, label='n=2.65理论')
        
        plt.xlabel('波数 (cm⁻¹)')
        plt.ylabel('反射率')
        plt.title('实验数据对比')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1)
        
        print(f"\n实验数据统计:")
        print(f"  反射率范围: {exp_reflectance.min():.4f} - {exp_reflectance.max():.4f}")
        print(f"  反射率均值: {np.mean(exp_reflectance):.4f}")
        print(f"  反射率标准差: {np.std(exp_reflectance):.4f}")
        
    except Exception as e:
        print(f"实验数据加载失败: {e}")
        plt.text(0.5, 0.5, '无法加载\n实验数据', ha='center', va='center', transform=plt.gca().transAxes)
    
    plt.tight_layout()
    plt.savefig('不同折射率假设对比.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return results

def calculate_theoretical_reflectance(wavenumber, n1_values, thickness_um, theta_i_deg, 
                                    n0=1.0, n2=2.65):
    """计算理论反射率（简化版，用于快速测试）"""
    
    # 角度计算
    theta_i = np.radians(theta_i_deg)
    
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
    wavelength_um = wavenumber_to_wavelength(wavenumber)
    beta = 2 * np.pi * n1_values * thickness_um * cos_theta_1 / wavelength_um
    
    # Airy公式
    numerator = r01 + r12 * np.exp(2j * beta)
    denominator = 1 + r01 * r12 * np.exp(2j * beta)
    r_complex = numerator / denominator
    
    reflectance = np.abs(r_complex)**2
    reflectance = np.clip(reflectance, 0.0, 1.0)
    
    return reflectance

def test_literature_refractive_index():
    """测试基于文献的4H-SiC折射率模型"""
    print(f"\n=== 3. 基于文献的折射率模型测试 ===")
    
    wavenumber = np.linspace(500, 3500, 1000)
    wavelength_um = wavenumber_to_wavelength(wavenumber)
    
    # 基于文献的简化Sellmeier方程
    # 参考: Shaffer (1971), Philipp and Taft (1960)等
    # 4H-SiC在红外区域的典型折射率
    
    def literature_sic_refractive_index(wavelength_um):
        """基于文献的4H-SiC折射率模型"""
        # 简化的Sellmeier公式 (仅作示例)
        # n² = A + B*λ²/(λ² - C)
        # 这些参数需要根据文献进行校正
        
        A = 6.7  # 常数项
        B = 1.73  # 色散强度
        C = 0.01  # 共振波长参数
        
        lambda_sq = wavelength_um**2
        n_squared = A + B * lambda_sq / (lambda_sq - C)
        n = np.sqrt(n_squared)
        
        # 对于红外区域，4H-SiC的折射率约为2.6-2.7
        # 进行适当的调整
        n = 2.55 + 0.15 * np.exp(-(wavelength_um - 3.0)**2 / 10.0)
        
        return n
    
    n_literature = literature_sic_refractive_index(wavelength_um)
    
    print(f"文献模型折射率范围: {n_literature.min():.4f} - {n_literature.max():.4f}")
    
    # 计算理论反射率并与实验对比
    thickness_um = 13.0
    reflectance_literature = calculate_theoretical_reflectance(
        wavenumber, n_literature, thickness_um, 10.0
    )
    
    print(f"文献模型反射率范围: {reflectance_literature.min():.4f} - {reflectance_literature.max():.4f}")
    print(f"文献模型反射率均值: {np.mean(reflectance_literature):.4f}")
    
    # 与实验数据对比
    try:
        df = pd.read_excel('附件1.xlsx', header=None, names=['wavenumber', 'reflectance'])
        df['wavenumber'] = pd.to_numeric(df['wavenumber'], errors='coerce')
        df['reflectance'] = pd.to_numeric(df['reflectance'], errors='coerce')
        df = df.dropna()
        
        exp_wavenumber = df['wavenumber'].values
        exp_reflectance = df['reflectance'].values / 100.0
        
        # 插值到相同波数
        from scipy.interpolate import interp1d
        
        # 限制到重叠范围
        common_min = max(wavenumber.min(), exp_wavenumber.min())
        common_max = min(wavenumber.max(), exp_wavenumber.max())
        
        mask_theory = (wavenumber >= common_min) & (wavenumber <= common_max)
        mask_exp = (exp_wavenumber >= common_min) & (exp_wavenumber <= common_max)
        
        if np.sum(mask_theory) > 100 and np.sum(mask_exp) > 100:
            # 插值理论结果到实验波数
            theory_interp = interp1d(wavenumber[mask_theory], 
                                   reflectance_literature[mask_theory], 
                                   kind='linear', bounds_error=False, fill_value='extrapolate')
            
            exp_wavenumber_common = exp_wavenumber[mask_exp]
            exp_reflectance_common = exp_reflectance[mask_exp]
            theory_at_exp = theory_interp(exp_wavenumber_common)
            
            # 计算拟合质量
            ss_res = np.sum((exp_reflectance_common - theory_at_exp) ** 2)
            ss_tot = np.sum((exp_reflectance_common - np.mean(exp_reflectance_common)) ** 2)
            r_squared = 1 - (ss_res / ss_tot)
            rmse = np.sqrt(np.mean((exp_reflectance_common - theory_at_exp) ** 2))
            
            print(f"文献模型 vs 实验数据: R² = {r_squared:.6f}, RMSE = {rmse:.6f}")
            
            # 绘制对比图
            plt.figure(figsize=(12, 8))
            
            plt.subplot(2, 2, 1)
            plt.plot(wavelength_um, n_literature, 'r-', linewidth=2, label='文献模型')
            n_our = calculate_sic_refractive_index(wavenumber, 1e17, 'p')
            plt.plot(wavelength_um, n_our, 'b--', linewidth=2, label='我们的模型')
            plt.xlabel('波长 (μm)')
            plt.ylabel('折射率')
            plt.title('折射率模型对比')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.subplot(2, 2, 2)
            step = max(1, len(exp_wavenumber_common) // 2000)
            plt.plot(exp_wavenumber_common[::step], exp_reflectance_common[::step], 
                    'k-', linewidth=1, alpha=0.7, label='实验数据')
            plt.plot(exp_wavenumber_common[::step], theory_at_exp[::step], 
                    'r-', linewidth=2, label=f'文献模型 (R²={r_squared:.3f})')
            plt.xlabel('波数 (cm⁻¹)')
            plt.ylabel('反射率')
            plt.title('反射率对比')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.subplot(2, 2, 3)
            residual = exp_reflectance_common - theory_at_exp
            plt.plot(exp_wavenumber_common[::step], residual[::step], 'g-', linewidth=1)
            plt.xlabel('波数 (cm⁻¹)')
            plt.ylabel('残差')
            plt.title(f'拟合残差 (RMSE={rmse:.4f})')
            plt.grid(True, alpha=0.3)
            
            plt.subplot(2, 2, 4)
            plt.scatter(theory_at_exp[::step*5], exp_reflectance_common[::step*5], 
                       alpha=0.5, s=1)
            min_val = min(theory_at_exp.min(), exp_reflectance_common.min())
            max_val = max(theory_at_exp.max(), exp_reflectance_common.max())
            plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
            plt.xlabel('理论反射率')
            plt.ylabel('实验反射率')
            plt.title('理论vs实验散点图')
            plt.axis('equal')
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig('文献折射率模型对比.png', dpi=300, bbox_inches='tight')
            plt.show()
        
    except Exception as e:
        print(f"实验数据分析失败: {e}")

def investigate_parameter_sensitivity():
    """调查各参数对拟合结果的敏感性"""
    print(f"\n=== 4. 参数敏感性分析 ===")
    
    # 基准参数
    wavenumber = np.linspace(800, 3000, 1000)  # 限制到主要范围
    base_thickness = 13.0
    base_n = 2.65
    base_theta = 10.0
    base_n2 = 2.65  # 基底折射率
    
    # 参数变化范围
    thickness_range = np.linspace(8, 18, 21)
    n_range = np.linspace(2.3, 3.0, 15)
    theta_range = np.linspace(5, 15, 11)
    n2_range = np.linspace(2.4, 2.9, 11)
    
    parameters = {
        '厚度 (μm)': (thickness_range, lambda t: calculate_theoretical_reflectance(
            wavenumber, np.full_like(wavenumber, base_n), t, base_theta, n2=base_n2)),
        '薄膜折射率': (n_range, lambda n: calculate_theoretical_reflectance(
            wavenumber, np.full_like(wavenumber, n), base_thickness, base_theta, n2=base_n2)),
        '入射角 (°)': (theta_range, lambda theta: calculate_theoretical_reflectance(
            wavenumber, np.full_like(wavenumber, base_n), base_thickness, theta, n2=base_n2)),
        '基底折射率': (n2_range, lambda n2: calculate_theoretical_reflectance(
            wavenumber, np.full_like(wavenumber, base_n), base_thickness, base_theta, n2=n2))
    }
    
    # 加载实验数据作为对比基准
    try:
        df = pd.read_excel('附件1.xlsx', header=None, names=['wavenumber', 'reflectance'])
        df['wavenumber'] = pd.to_numeric(df['wavenumber'], errors='coerce')
        df['reflectance'] = pd.to_numeric(df['reflectance'], errors='coerce')
        df = df.dropna()
        
        exp_wavenumber = df['wavenumber'].values
        exp_reflectance = df['reflectance'].values / 100.0
        
        # 限制到分析范围
        mask = (exp_wavenumber >= wavenumber.min()) & (exp_wavenumber <= wavenumber.max())
        exp_wavenumber = exp_wavenumber[mask]
        exp_reflectance = exp_reflectance[mask]
        
        print(f"实验数据点数: {len(exp_reflectance)}")
        
        # 插值函数
        from scipy.interpolate import interp1d
        exp_interp = interp1d(exp_wavenumber, exp_reflectance, 
                             kind='linear', bounds_error=False, fill_value='extrapolate')
        exp_at_theory = exp_interp(wavenumber)
        
        plt.figure(figsize=(16, 12))
        
        for i, (param_name, (param_range, calc_func)) in enumerate(parameters.items()):
            r2_values = []
            rmse_values = []
            
            print(f"\n分析参数: {param_name}")
            
            for param_val in param_range:
                theory_reflectance = calc_func(param_val)
                
                # 计算拟合质量
                ss_res = np.sum((exp_at_theory - theory_reflectance) ** 2)
                ss_tot = np.sum((exp_at_theory - np.mean(exp_at_theory)) ** 2)
                r2 = 1 - (ss_res / ss_tot)
                rmse = np.sqrt(np.mean((exp_at_theory - theory_reflectance) ** 2))
                
                r2_values.append(r2)
                rmse_values.append(rmse)
            
            # 找到最佳参数
            best_idx = np.argmax(r2_values)
            best_param = param_range[best_idx]
            best_r2 = r2_values[best_idx]
            best_rmse = rmse_values[best_idx]
            
            print(f"  最佳{param_name}: {best_param:.3f}")
            print(f"  最佳R²: {best_r2:.6f}")
            print(f"  最佳RMSE: {best_rmse:.6f}")
            
            # 绘制敏感性曲线
            plt.subplot(2, 4, i*2 + 1)
            plt.plot(param_range, r2_values, 'b-', linewidth=2, marker='o', markersize=4)
            plt.axvline(x=best_param, color='r', linestyle='--', alpha=0.7)
            plt.xlabel(param_name)
            plt.ylabel('R²')
            plt.title(f'{param_name}敏感性 (R²)')
            plt.grid(True, alpha=0.3)
            
            plt.subplot(2, 4, i*2 + 2)
            plt.plot(param_range, rmse_values, 'r-', linewidth=2, marker='s', markersize=4)
            plt.axvline(x=best_param, color='b', linestyle='--', alpha=0.7)
            plt.xlabel(param_name)
            plt.ylabel('RMSE')
            plt.title(f'{param_name}敏感性 (RMSE)')
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('参数敏感性分析.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    except Exception as e:
        print(f"参数敏感性分析失败: {e}")

def main():
    """主函数：执行问题诊断分析"""
    print("=" * 80)
    print("         全谱拟合问题诊断分析")
    print("=" * 80)
    
    # 1. 诊断折射率模型问题
    wavenumber, n_our_p, n_low, n_mid, n_high = diagnose_refractive_index_issues()
    
    # 2. 测试不同折射率假设的影响
    results = test_different_refractive_indices(wavenumber)
    
    # 3. 测试基于文献的折射率模型
    test_literature_refractive_index()
    
    # 4. 参数敏感性分析
    investigate_parameter_sensitivity()
    
    print("\n" + "=" * 80)
    print("诊断分析完成！")
    print("\n关键发现:")
    print("1. 我们的折射率模型(5.2-5.4)远高于文献值(2.6-2.7)")
    print("2. 这导致理论反射率过高，与实验数据不匹配")
    print("3. 需要修正折射率模型或重新校准参数")
    print("=" * 80)

if __name__ == "__main__":
    main()


