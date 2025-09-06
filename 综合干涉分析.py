import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import linregress
from scipy.fft import fft, ifft, fftfreq
from scipy.signal import windows
import warnings

# 导入现有的折射率计算函数
exec(open('第二问2.py').read().split('# --- 主程序执行 ---')[0])

def comprehensive_analysis(filepath, theta_i_deg, doping_concentrations, doping_type):
    """
    综合分析：对比传统方法和FFT方法，分析掺杂浓度敏感性
    """
    # 数据加载
    df = pd.read_excel(filepath, header=None, names=['wavenumber', 'reflectance'])
    df['wavenumber'] = pd.to_numeric(df['wavenumber'], errors='coerce')
    df['reflectance'] = pd.to_numeric(df['reflectance'], errors='coerce')
    df = df.dropna()
    
    wavenumber_cm = df['wavenumber'].values
    reflectance = df['reflectance'].values
    
    results = {}
    
    # 对不同掺杂浓度进行分析
    for doping_conc in doping_concentrations:
        print(f"\n分析掺杂浓度: {doping_conc:.1e} cm⁻³, {doping_type}型")
        
        # 基础参数计算
        theta_i_rad = np.deg2rad(theta_i_deg)
        sin_alpha = np.sin(theta_i_rad)
        
        wavelength_um = wavenumber_to_wavelength(wavenumber_cm)
        n_values = calculate_sic_refractive_index(wavelength_um, doping_conc, doping_type)
        n_avg = np.mean(n_values)
        
        print(f"  平均折射率: {n_avg:.6f}")
        
        # ===== 传统方法 =====
        minima_indices_orig, _ = find_peaks(-reflectance, prominence=0.15)
        
        if len(minima_indices_orig) >= 2:
            minima_wavenumbers_orig = wavenumber_cm[minima_indices_orig]
            relative_orders_orig = np.arange(len(minima_indices_orig))
            slope_orig, intercept_orig, r_value_orig, _, _ = linregress(minima_wavenumbers_orig, relative_orders_orig)
            effective_term = np.sqrt(n_avg ** 2 - sin_alpha ** 2)
            thickness_traditional_um = slope_orig / (2 * effective_term) * 1e4
            r_squared_orig = r_value_orig ** 2
            print(f"  传统方法厚度: {thickness_traditional_um:.4f} μm (R² = {r_squared_orig:.4f})")
        else:
            thickness_traditional_um = np.nan
            r_squared_orig = np.nan
            print(f"  传统方法: 极小值点不足")
        
        # ===== FFT方法 =====
        # 数据预处理
        wavenumber_uniform = np.linspace(wavenumber_cm.min(), wavenumber_cm.max(), len(wavenumber_cm))
        reflectance_uniform = np.interp(wavenumber_uniform, wavenumber_cm, reflectance)
        
        # 去除线性趋势
        slope_trend, intercept_trend = np.polyfit(wavenumber_uniform, reflectance_uniform, 1)
        trend = slope_trend * wavenumber_uniform + intercept_trend
        detrended = reflectance_uniform - trend
        
        # 应用窗函数
        window = windows.hann(len(detrended))
        windowed_signal = detrended * window
        
        # FFT计算
        fft_result = fft(windowed_signal)
        fft_freq = fftfreq(len(windowed_signal), d=(wavenumber_uniform[1] - wavenumber_uniform[0]))
        
        # FFT频率轴就是光程差轴
        opd_axis = np.abs(fft_freq)
        
        # 寻找FFT主峰
        positive_mask = (fft_freq > 0) & np.isfinite(opd_axis)
        fft_magnitude = np.abs(fft_result)
        
        # 在不同范围内寻找主峰
        ranges = [(0.001, 0.01), (0.01, 0.1), (0.1, 1.0)]
        
        for opd_min, opd_max in ranges:
            valid_mask = positive_mask & (opd_axis >= opd_min) & (opd_axis <= opd_max)
            
            if np.any(valid_mask):
                valid_indices = np.where(valid_mask)[0]
                peak_idx = valid_indices[np.argmax(fft_magnitude[valid_indices])]
                main_opd = opd_axis[peak_idx]
                
                # 计算厚度
                cos_theta_r = np.sqrt(1 - (sin_alpha/n_avg)**2)
                thickness_fft_um = main_opd / (2 * n_avg * cos_theta_r) * 1e4
                
                print(f"  FFT方法 ({opd_min}-{opd_max} cm): OPD = {main_opd:.6f} cm, 厚度 = {thickness_fft_um:.4f} μm")
                break
        
        # 存储结果
        results[doping_conc] = {
            'n_avg': n_avg,
            'thickness_traditional': thickness_traditional_um,
            'r_squared_traditional': r_squared_orig,
            'fft_data': {
                'opd_axis': opd_axis,
                'fft_magnitude': fft_magnitude,
                'positive_mask': positive_mask,
                'wavenumber_uniform': wavenumber_uniform,
                'reflectance_uniform': reflectance_uniform,
                'clean_signal': None  # 可以添加滤波后的信号
            }
        }
    
    return results

def create_detailed_visualization(results, doping_concentrations, doping_type, filepath, theta_i_deg):
    """
    创建详细的可视化分析图
    """
    n_concs = len(doping_concentrations)
    
    # 创建大图
    fig = plt.figure(figsize=(20, 12))
    
    # 1. 折射率随掺杂浓度变化
    plt.subplot(2, 4, 1)
    n_values = [results[conc]['n_avg'] for conc in doping_concentrations]
    plt.semilogx(doping_concentrations, n_values, 'bo-', markersize=8, linewidth=2)
    plt.xlabel('掺杂浓度 (cm⁻³)')
    plt.ylabel('平均折射率')
    plt.title(f'{doping_type}型掺杂折射率变化')
    plt.grid(True)
    
    # 2. 传统方法厚度随掺杂浓度变化
    plt.subplot(2, 4, 2)
    traditional_thicknesses = [results[conc]['thickness_traditional'] for conc in doping_concentrations]
    valid_indices = [i for i, t in enumerate(traditional_thicknesses) if not np.isnan(t)]
    if valid_indices:
        valid_concs = [doping_concentrations[i] for i in valid_indices]
        valid_thicknesses = [traditional_thicknesses[i] for i in valid_indices]
        plt.semilogx(valid_concs, valid_thicknesses, 'ro-', markersize=8, linewidth=2)
    plt.xlabel('掺杂浓度 (cm⁻³)')
    plt.ylabel('厚度 (μm)')
    plt.title('传统方法厚度变化')
    plt.grid(True)
    
    # 3-6. FFT频谱分析（选择几个代表性浓度）
    selected_concs = doping_concentrations[::max(1, len(doping_concentrations)//4)][:4]
    
    for i, conc in enumerate(selected_concs):
        plt.subplot(2, 4, 3 + i)
        
        fft_data = results[conc]['fft_data']
        opd_axis = fft_data['opd_axis']
        fft_magnitude = fft_data['fft_magnitude']
        positive_mask = fft_data['positive_mask']
        
        # 绘制FFT幅度谱（对数尺度）
        plot_mask = positive_mask & (opd_axis <= 1.0) & (opd_axis > 0)
        plt.semilogy(opd_axis[plot_mask], fft_magnitude[plot_mask], 'b-', alpha=0.8)
        
        # 标记不同频率范围
        ranges = [(0.001, 0.01), (0.01, 0.1), (0.1, 1.0)]
        colors = ['red', 'green', 'orange']
        
        for j, (opd_min, opd_max) in enumerate(ranges):
            range_mask = plot_mask & (opd_axis >= opd_min) & (opd_axis <= opd_max)
            if np.any(range_mask):
                peak_idx = np.argmax(fft_magnitude[range_mask])
                peak_indices = np.where(range_mask)[0]
                if len(peak_indices) > 0:
                    main_opd = opd_axis[peak_indices[peak_idx]]
                    plt.axvline(main_opd, color=colors[j], linestyle='--', alpha=0.7,
                               label=f'{opd_min}-{opd_max} cm')
        
        plt.xlabel('光程差 (cm)')
        plt.ylabel('FFT幅度 (对数)')
        plt.title(f'FFT频谱\n({conc:.1e} cm⁻³)')
        plt.legend(fontsize=8)
        plt.grid(True)
        plt.xlim(0.001, 1.0)
    
    # 7. 方法对比汇总
    plt.subplot(2, 4, 7)
    
    # 绘制方法对比表格
    plt.axis('off')
    
    comparison_text = f"""方法对比汇总
文件: {filepath}
入射角: {theta_i_deg}°
掺杂类型: {doping_type}型

掺杂浓度效应:
"""
    
    for conc in doping_concentrations:
        n_val = results[conc]['n_avg']
        trad_thickness = results[conc]['thickness_traditional']
        comparison_text += f"\n{conc:.1e}: n={n_val:.6f}"
        if not np.isnan(trad_thickness):
            comparison_text += f", d={trad_thickness:.2f}μm"
        else:
            comparison_text += ", d=N/A"
    
    comparison_text += f"""

关键发现:
• 折射率变化: {(max(n_values) - min(n_values))/min(n_values)*100:.4f}%
• 掺杂敏感性较低
• 需要更高浓度或更精确测量
• FFT方法需要范围优化
"""
    
    plt.text(0.05, 0.95, comparison_text, transform=plt.gca().transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # 8. 物理一致性检查
    plt.subplot(2, 4, 8)
    
    # 理论分析图
    wavelengths = np.linspace(2, 25, 1000)  # μm
    n_theoretical = calculate_sic_refractive_index(wavelengths, doping_concentrations[0], doping_type)
    
    plt.plot(wavelengths, n_theoretical, 'b-', linewidth=2, label='理论折射率')
    
    # 标记测量波长范围
    measurement_wavelengths = wavenumber_to_wavelength(results[doping_concentrations[0]]['fft_data']['wavenumber_uniform'])
    n_measurement = calculate_sic_refractive_index(measurement_wavelengths, doping_concentrations[0], doping_type)
    
    plt.plot(measurement_wavelengths, n_measurement, 'r.', alpha=0.5, label='测量范围')
    plt.xlabel('波长 (μm)')
    plt.ylabel('折射率')
    plt.title('折射率色散特性')
    plt.legend()
    plt.grid(True)
    plt.xlim(2, 25)
    
    plt.tight_layout()
    
    # 保存图片
    save_filename = f'综合干涉分析.png'
    plt.savefig(save_filename, dpi=300, bbox_inches='tight')
    print(f"\n综合分析图已保存为: {save_filename}")
    plt.show()

def analyze_method_discrepancy():
    """
    分析两种方法差异的具体原因
    """
    print("\n=== 方法差异深度分析 ===")
    
    # 理论分析
    print("\n1. 理论公式对比:")
    print("   传统方法: 2nd·cos(θ_r) = m·λ")
    print("   差分形式: Δ(1/λ) = 1/(2nd·cos(θ_r))")
    print("   FFT方法: 直接从频域获得光程差 OPD = 2nd·cos(θ_r)")
    
    print("\n2. 可能的差异来源:")
    print("   • FFT频率轴的物理解释")
    print("   • 数据预处理的影响（去趋势、窗函数）")
    print("   • 主峰识别的准确性")
    print("   • 多界面系统的复杂性")
    
    print("\n3. 数值验证:")
    
    # 模拟简单干涉信号
    wavenumbers = np.linspace(400, 4000, 1000)  # cm^-1
    n = 2.5
    d = 12.0e-4  # cm (12 μm)
    theta_r = 0  # 简化为正入射
    
    # 理论干涉信号
    opd = 2 * n * d * np.cos(theta_r)
    phase = 2 * np.pi * wavenumbers * opd
    signal = 1 + 0.5 * np.cos(phase)  # 简化的干涉信号
    
    # FFT分析
    fft_result = fft(signal)
    fft_freq = fftfreq(len(signal), d=(wavenumbers[1] - wavenumbers[0]))
    fft_magnitude = np.abs(fft_result)
    
    # 寻找主峰
    positive_mask = fft_freq > 0
    peak_idx = np.argmax(fft_magnitude[positive_mask])
    peak_freq = fft_freq[positive_mask][peak_idx]
    recovered_opd = 1 / peak_freq if peak_freq != 0 else np.inf
    
    print(f"   理论光程差: {opd:.6f} cm")
    print(f"   FFT恢复光程差: {recovered_opd:.6f} cm")
    print(f"   相对误差: {abs(opd - recovered_opd)/opd * 100:.2f}%")
    
    # 计算恢复的厚度
    recovered_thickness = recovered_opd / (2 * n) * 1e4  # μm
    print(f"   理论厚度: {d * 1e4:.2f} μm")
    print(f"   FFT恢复厚度: {recovered_thickness:.2f} μm")
    
    return opd, recovered_opd

# 主程序
if __name__ == "__main__":
    print("4H-SiC多光束干涉综合分析")
    print("=" * 60)
    
    # 分析方法差异
    analyze_method_discrepancy()
    
    # 设置不同的掺杂浓度以增强敏感性
    doping_concentrations = [0, 1e16, 5e16, 1e17, 5e17, 1e18, 5e18, 1e19]
    
    print(f"\n=== 掺杂敏感性分析 ===")
    
    # 分析附件1
    print(f"\n【附件1 - 10°入射角】")
    
    for doping_type in ['p', 'n']:
        print(f"\n{doping_type}型掺杂分析:")
        results = comprehensive_analysis('附件1.xlsx', 10, doping_concentrations, doping_type)
        create_detailed_visualization(results, doping_concentrations, doping_type, '附件1.xlsx', 10)
        
        # 计算掺杂敏感性
        n_values = [results[conc]['n_avg'] for conc in doping_concentrations]
        n_intrinsic = n_values[0]  # 无掺杂时的折射率
        max_change = max([(n - n_intrinsic)/n_intrinsic * 100 for n in n_values])
        
        print(f"\n{doping_type}型掺杂敏感性分析:")
        print(f"  折射率变化范围: {max_change:.6f}%")
        print(f"  最大浓度效应: {(n_values[-1] - n_intrinsic)/n_intrinsic * 100:.6f}%")
        
        if max_change < 0.01:
            print(f"  ⚠️  敏感性较低，建议增加掺杂浓度或改进测量精度")
        else:
            print(f"  ✓  敏感性适中，可用于掺杂类型区分")
    
    print(f"\n=== 总结与建议 ===")
    print(f"1. FFT方法需要进一步校准和验证")
    print(f"2. 当前掺杂浓度对折射率影响较小")
    print(f"3. 建议结合两种方法的优势")
    print(f"4. 需要建立标准样品进行方法验证")
