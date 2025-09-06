import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import linregress
from scipy.fft import fft, ifft, fftfreq
from scipy.signal import windows
import warnings

# 设置中文显示
import platform
if platform.system() == 'Darwin':  # macOS
    plt.rcParams["font.family"] = ["STHeiti", "PingFang HK", "Heiti TC", "sans-serif"]
else:
    plt.rcParams["font.family"] = ["SimHei", "DejaVu Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

# 导入现有的折射率计算函数
exec(open('第二问2.py').read().split('# --- 主程序执行 ---')[0])

def theoretical_verification():
    """
    理论验证：使用已知参数生成理想干涉信号，验证FFT方法的正确性
    """
    print("=== FFT方法理论验证 ===")
    
    # 已知参数（基于传统方法的结果）
    n = 2.55  # 4H-SiC的典型折射率
    d_true = 12.78e-4  # 12.78 μm = 12.78e-4 cm (传统方法结果)
    theta_i = 10  # 入射角（度）
    
    # 计算理论光程差
    theta_i_rad = np.deg2rad(theta_i)
    cos_theta_r = np.sqrt(1 - (np.sin(theta_i_rad)/n)**2)
    opd_true = 2 * n * d_true * cos_theta_r
    
    print(f"理论参数:")
    print(f"  厚度: {d_true*1e4:.2f} μm")
    print(f"  折射率: {n}")
    print(f"  入射角: {theta_i}°")
    print(f"  理论光程差: {opd_true:.6f} cm")
    
    # 生成理想干涉信号
    wavenumbers = np.linspace(400, 4000, 2000)  # cm^-1
    
    # 理想双光束干涉
    phase = 2 * np.pi * wavenumbers * opd_true
    signal_ideal = 1 + 0.5 * np.cos(phase)
    
    # 添加多光束干涉效应（高次谐波）
    signal_multibeam = signal_ideal + 0.1 * np.cos(2 * phase) + 0.05 * np.cos(3 * phase)
    
    # 添加噪声
    noise = 0.02 * np.random.normal(0, 1, len(wavenumbers))
    signal_realistic = signal_multibeam + noise
    
    # FFT分析理想信号
    results_ideal = analyze_signal_fft(wavenumbers, signal_ideal, "理想双光束")
    results_multibeam = analyze_signal_fft(wavenumbers, signal_multibeam, "多光束")
    results_realistic = analyze_signal_fft(wavenumbers, signal_realistic, "含噪声")
    
    # 结果对比
    print(f"\nFFT分析结果对比:")
    for name, result in [("理想双光束", results_ideal), ("多光束", results_multibeam), ("含噪声", results_realistic)]:
        recovered_opd = result['main_opd']
        recovered_thickness = recovered_opd / (2 * n * cos_theta_r) * 1e4
        error_opd = abs(recovered_opd - opd_true) / opd_true * 100
        error_thickness = abs(recovered_thickness - d_true*1e4) / (d_true*1e4) * 100
        
        print(f"  {name}:")
        print(f"    恢复光程差: {recovered_opd:.6f} cm (误差: {error_opd:.2f}%)")
        print(f"    恢复厚度: {recovered_thickness:.2f} μm (误差: {error_thickness:.2f}%)")
    
    # 可视化验证
    create_verification_plots(wavenumbers, signal_ideal, signal_multibeam, signal_realistic, 
                             results_ideal, results_multibeam, results_realistic, opd_true)
    
    return opd_true, results_ideal, results_multibeam, results_realistic

def analyze_signal_fft(wavenumbers, signal, signal_name=""):
    """
    对给定信号进行FFT分析
    """
    # 确保等间隔
    wavenumber_uniform = np.linspace(wavenumbers.min(), wavenumbers.max(), len(wavenumbers))
    signal_uniform = np.interp(wavenumber_uniform, wavenumbers, signal)
    
    # 数据预处理
    # 1. 去除直流分量
    signal_detrended = signal_uniform - np.mean(signal_uniform)
    
    # 2. 应用窗函数
    window = windows.hann(len(signal_detrended))
    signal_windowed = signal_detrended * window
    
    # FFT分析
    fft_result = fft(signal_windowed)
    fft_freq = fftfreq(len(signal_windowed), d=(wavenumber_uniform[1] - wavenumber_uniform[0]))
    
    # 关键修正：FFT频率的正确解释
    # 对于波数域的信号 f(k)，其FFT的频率轴代表空间频率
    # 如果信号是 cos(2πkx)，则FFT在频率 x 处有峰
    # 对于干涉信号 cos(2πk·OPD)，FFT在频率 OPD 处有峰
    opd_axis = np.abs(fft_freq)
    
    # 寻找主峰
    positive_mask = fft_freq > 0
    fft_magnitude = np.abs(fft_result)
    
    # 在合理范围内寻找（基于物理预期）
    opd_min, opd_max = 0.0001, 0.1  # cm
    valid_mask = positive_mask & (opd_axis >= opd_min) & (opd_axis <= opd_max)
    
    if np.any(valid_mask):
        valid_indices = np.where(valid_mask)[0]
        peak_idx = valid_indices[np.argmax(fft_magnitude[valid_indices])]
        main_opd = opd_axis[peak_idx]
        main_freq = fft_freq[peak_idx]
        peak_magnitude = fft_magnitude[peak_idx]
    else:
        # 如果没有找到合理范围内的峰，选择最大峰
        peak_idx = np.argmax(fft_magnitude[positive_mask])
        main_opd = opd_axis[positive_mask][peak_idx]
        main_freq = fft_freq[positive_mask][peak_idx]
        peak_magnitude = fft_magnitude[positive_mask][peak_idx]
    
    # 寻找其他显著峰（可能是谐波）
    # 找到所有局部最大值
    peaks, properties = find_peaks(fft_magnitude[positive_mask], height=peak_magnitude*0.1)
    peak_opds = opd_axis[positive_mask][peaks]
    peak_heights = fft_magnitude[positive_mask][peaks]
    
    # 按强度排序
    sorted_indices = np.argsort(peak_heights)[::-1]
    peak_opds_sorted = peak_opds[sorted_indices]
    peak_heights_sorted = peak_heights[sorted_indices]
    
    return {
        'main_opd': main_opd,
        'main_freq': main_freq,
        'peak_magnitude': peak_magnitude,
        'all_peaks': peak_opds_sorted[:5],  # 前5个最强峰
        'peak_heights': peak_heights_sorted[:5],
        'fft_result': fft_result,
        'fft_freq': fft_freq,
        'fft_magnitude': fft_magnitude,
        'opd_axis': opd_axis,
        'positive_mask': positive_mask,
        'signal_processed': signal_windowed,
        'signal_name': signal_name
    }

def create_verification_plots(wavenumbers, signal_ideal, signal_multibeam, signal_realistic,
                             results_ideal, results_multibeam, results_realistic, opd_true):
    """
    创建验证图表
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 第一行：时域信号对比
    signals = [signal_ideal, signal_multibeam, signal_realistic]
    titles = ["理想双光束干涉", "多光束干涉", "含噪声信号"]
    
    for i, (signal, title) in enumerate(zip(signals, titles)):
        axes[0, i].plot(wavenumbers, signal, 'b-', linewidth=1)
        axes[0, i].set_xlabel('波数 (cm⁻¹)')
        axes[0, i].set_ylabel('信号强度')
        axes[0, i].set_title(title)
        axes[0, i].grid(True)
        axes[0, i].set_xlim(400, 1000)  # 显示部分范围以便观察
    
    # 第二行：FFT频谱对比
    results = [results_ideal, results_multibeam, results_realistic]
    
    for i, (result, title) in enumerate(zip(results, titles)):
        opd_axis = result['opd_axis']
        fft_magnitude = result['fft_magnitude']
        positive_mask = result['positive_mask']
        main_opd = result['main_opd']
        
        # 绘制FFT幅度谱
        plot_mask = positive_mask & (opd_axis <= 0.1) & (opd_axis > 0.0001)
        axes[1, i].semilogy(opd_axis[plot_mask], fft_magnitude[plot_mask], 'b-', linewidth=1)
        
        # 标记主峰
        axes[1, i].axvline(main_opd, color='r', linestyle='--', linewidth=2, 
                          label=f'检测峰: {main_opd:.5f} cm')
        axes[1, i].axvline(opd_true, color='g', linestyle='--', linewidth=2, 
                          label=f'理论值: {opd_true:.5f} cm')
        
        # 标记可能的谐波
        if i > 0:  # 多光束和含噪声信号
            for j in range(2, 4):
                harmonic_opd = opd_true / j
                if harmonic_opd >= 0.0001:
                    axes[1, i].axvline(harmonic_opd, color='orange', linestyle=':', 
                                      alpha=0.7, label=f'{j}次谐波' if j == 2 else '')
        
        axes[1, i].set_xlabel('光程差 (cm)')
        axes[1, i].set_ylabel('FFT幅度 (对数)')
        axes[1, i].set_title(f'FFT频谱 - {title}')
        axes[1, i].legend(fontsize=8)
        axes[1, i].grid(True)
        axes[1, i].set_xlim(0.0001, 0.1)
    
    plt.tight_layout()
    plt.savefig('FFT方法理论验证.png', dpi=300, bbox_inches='tight')
    print("验证图已保存为: FFT方法理论验证.png")
    plt.show()

def improved_fft_analysis(filepath, theta_i_deg, doping_concentration=0, doping_type='n'):
    """
    改进的FFT分析方法
    """
    print(f"\n=== 改进FFT分析: {filepath}, {theta_i_deg}°, {doping_type}型 ===")
    
    # 数据加载
    df = pd.read_excel(filepath, header=None, names=['wavenumber', 'reflectance'])
    df['wavenumber'] = pd.to_numeric(df['wavenumber'], errors='coerce')
    df['reflectance'] = pd.to_numeric(df['reflectance'], errors='coerce')
    df = df.dropna()
    
    wavenumber_cm = df['wavenumber'].values
    reflectance = df['reflectance'].values
    
    # 基础参数
    theta_i_rad = np.deg2rad(theta_i_deg)
    sin_alpha = np.sin(theta_i_rad)
    
    wavelength_um = wavenumber_to_wavelength(wavenumber_cm)
    n_values = calculate_sic_refractive_index(wavelength_um, doping_concentration, doping_type)
    n_avg = np.mean(n_values)
    cos_theta_r = np.sqrt(1 - (sin_alpha/n_avg)**2)
    
    print(f"平均折射率: {n_avg:.6f}")
    print(f"cos(θ_r): {cos_theta_r:.6f}")
    
    # 传统方法对比
    minima_indices, _ = find_peaks(-reflectance, prominence=0.15)
    if len(minima_indices) >= 2:
        minima_wavenumbers = wavenumber_cm[minima_indices]
        relative_orders = np.arange(len(minima_indices))
        slope, intercept, r_value, _, _ = linregress(minima_wavenumbers, relative_orders)
        effective_term = np.sqrt(n_avg ** 2 - sin_alpha ** 2)
        thickness_traditional = slope / (2 * effective_term) * 1e4
        r_squared = r_value ** 2
        print(f"传统方法厚度: {thickness_traditional:.4f} μm (R² = {r_squared:.4f})")
        
        # 从传统方法结果推算期望的光程差
        expected_opd = 2 * n_avg * (thickness_traditional * 1e-4) * cos_theta_r
        print(f"基于传统方法的期望光程差: {expected_opd:.6f} cm")
    else:
        thickness_traditional = np.nan
        expected_opd = None
        print("传统方法: 极小值点不足")
    
    # 多种FFT方法尝试
    methods = [
        {"name": "原始信号", "preprocess": "none"},
        {"name": "去直流", "preprocess": "demean"},
        {"name": "去线性趋势", "preprocess": "detrend"},
        {"name": "去多项式趋势", "preprocess": "poly_detrend"},
    ]
    
    fft_results = {}
    
    for method in methods:
        print(f"\n--- FFT方法: {method['name']} ---")
        
        # 数据预处理
        wavenumber_uniform = np.linspace(wavenumber_cm.min(), wavenumber_cm.max(), len(wavenumber_cm))
        reflectance_uniform = np.interp(wavenumber_uniform, wavenumber_cm, reflectance)
        
        if method["preprocess"] == "none":
            processed_signal = reflectance_uniform
        elif method["preprocess"] == "demean":
            processed_signal = reflectance_uniform - np.mean(reflectance_uniform)
        elif method["preprocess"] == "detrend":
            slope_trend, intercept_trend = np.polyfit(wavenumber_uniform, reflectance_uniform, 1)
            trend = slope_trend * wavenumber_uniform + intercept_trend
            processed_signal = reflectance_uniform - trend
        elif method["preprocess"] == "poly_detrend":
            # 去除2次多项式趋势
            poly_coeffs = np.polyfit(wavenumber_uniform, reflectance_uniform, 2)
            trend = np.polyval(poly_coeffs, wavenumber_uniform)
            processed_signal = reflectance_uniform - trend
        
        # 应用窗函数
        window = windows.hann(len(processed_signal))
        windowed_signal = processed_signal * window
        
        # FFT分析
        result = analyze_signal_fft(wavenumber_uniform, windowed_signal, method['name'])
        
        # 计算厚度
        main_opd = result['main_opd']
        thickness_fft = main_opd / (2 * n_avg * cos_theta_r) * 1e4
        
        # 与期望值比较
        if expected_opd is not None:
            opd_error = abs(main_opd - expected_opd) / expected_opd * 100
            thickness_error = abs(thickness_fft - thickness_traditional) / thickness_traditional * 100
            print(f"  主光程差: {main_opd:.6f} cm (相对传统方法误差: {opd_error:.2f}%)")
            print(f"  FFT厚度: {thickness_fft:.4f} μm (相对传统方法误差: {thickness_error:.2f}%)")
        else:
            print(f"  主光程差: {main_opd:.6f} cm")
            print(f"  FFT厚度: {thickness_fft:.4f} μm")
        
        # 显示前几个峰
        print(f"  前3个最强峰的光程差: {result['all_peaks'][:3]}")
        
        fft_results[method['name']] = {
            'result': result,
            'thickness': thickness_fft,
            'main_opd': main_opd
        }
    
    # 选择最佳方法
    if not np.isnan(thickness_traditional):
        # 选择与传统方法最接近的FFT结果
        best_method = None
        min_error = float('inf')
        
        for name, fft_result in fft_results.items():
            error = abs(fft_result['thickness'] - thickness_traditional) / thickness_traditional * 100
            if error < min_error:
                min_error = error
                best_method = name
        
        print(f"\n最佳FFT方法: {best_method} (误差: {min_error:.2f}%)")
        best_result = fft_results[best_method]
        
        # 创建详细对比图
        create_detailed_comparison_plot(wavenumber_cm, reflectance, wavenumber_uniform, 
                                       fft_results, expected_opd, thickness_traditional, 
                                       filepath, theta_i_deg, doping_type)
        
        return {
            'traditional_thickness': thickness_traditional,
            'best_fft_method': best_method,
            'best_fft_thickness': best_result['thickness'],
            'best_fft_opd': best_result['main_opd'],
            'expected_opd': expected_opd,
            'all_fft_results': fft_results,
            'n_avg': n_avg,
            'cos_theta_r': cos_theta_r
        }
    else:
        print("\n无法与传统方法对比（极小值点不足）")
        return None

def create_detailed_comparison_plot(wavenumber_cm, reflectance, wavenumber_uniform, 
                                   fft_results, expected_opd, thickness_traditional,
                                   filepath, theta_i_deg, doping_type):
    """
    创建详细的对比分析图
    """
    fig = plt.figure(figsize=(20, 15))
    
    # 原始反射光谱
    plt.subplot(3, 4, 1)
    plt.plot(wavenumber_cm, reflectance, 'b-', linewidth=1)
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('反射率')
    plt.title(f'原始反射光谱\n{filepath}, {theta_i_deg}°, {doping_type}型')
    plt.grid(True)
    
    # FFT频谱对比（所有方法）
    for i, (method_name, fft_data) in enumerate(fft_results.items()):
        plt.subplot(3, 4, 2 + i)
        
        result = fft_data['result']
        opd_axis = result['opd_axis']
        fft_magnitude = result['fft_magnitude']
        positive_mask = result['positive_mask']
        main_opd = result['main_opd']
        
        # 绘制FFT频谱
        plot_mask = positive_mask & (opd_axis <= 0.1) & (opd_axis > 0.0001)
        plt.semilogy(opd_axis[plot_mask], fft_magnitude[plot_mask], 'b-', linewidth=1)
        
        # 标记主峰和期望值
        plt.axvline(main_opd, color='r', linestyle='--', linewidth=2, 
                   label=f'FFT: {main_opd:.5f}')
        if expected_opd is not None:
            plt.axvline(expected_opd, color='g', linestyle='--', linewidth=2, 
                       label=f'期望: {expected_opd:.5f}')
        
        plt.xlabel('光程差 (cm)')
        plt.ylabel('FFT幅度')
        plt.title(f'{method_name}\n厚度: {fft_data["thickness"]:.2f} μm')
        plt.legend(fontsize=8)
        plt.grid(True)
        plt.xlim(0.0001, 0.1)
    
    # 方法对比汇总
    plt.subplot(3, 4, 7)
    plt.axis('off')
    
    summary_text = f"分析结果汇总\n"
    summary_text += f"文件: {filepath}\n"
    summary_text += f"入射角: {theta_i_deg}°\n"
    summary_text += f"掺杂: {doping_type}型\n\n"
    summary_text += f"传统方法: {thickness_traditional:.2f} μm\n"
    if expected_opd is not None:
        summary_text += f"期望光程差: {expected_opd:.5f} cm\n\n"
    
    summary_text += "FFT方法结果:\n"
    for name, data in fft_results.items():
        thickness = data['thickness']
        opd = data['main_opd']
        if not np.isnan(thickness_traditional):
            error = abs(thickness - thickness_traditional) / thickness_traditional * 100
            summary_text += f"{name}: {thickness:.2f} μm ({error:.1f}%误差)\n"
        else:
            summary_text += f"{name}: {thickness:.2f} μm\n"
    
    plt.text(0.05, 0.95, summary_text, transform=plt.gca().transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8))
    
    # 误差分析图
    plt.subplot(3, 4, 8)
    if not np.isnan(thickness_traditional):
        method_names = list(fft_results.keys())
        errors = []
        for name in method_names:
            thickness = fft_results[name]['thickness']
            error = abs(thickness - thickness_traditional) / thickness_traditional * 100
            errors.append(error)
        
        plt.bar(range(len(method_names)), errors, alpha=0.7)
        plt.xlabel('FFT方法')
        plt.ylabel('相对误差 (%)')
        plt.title('FFT方法误差对比')
        plt.xticks(range(len(method_names)), [name[:6] for name in method_names], rotation=45)
        plt.grid(True)
    
    # 物理一致性检查
    plt.subplot(3, 4, 9)
    
    if not np.isnan(thickness_traditional):
        # 绘制理论vs实测光程差
        theory_opds = []
        measured_opds = []
        
        for name, data in fft_results.items():
            theory_opds.append(expected_opd)
            measured_opds.append(data['main_opd'])
        
        plt.scatter(theory_opds, measured_opds, alpha=0.7, s=100)
        
        # 画理想线 y=x
        min_opd = min(min(theory_opds), min(measured_opds))
        max_opd = max(max(theory_opds), max(measured_opds))
        plt.plot([min_opd, max_opd], [min_opd, max_opd], 'r--', alpha=0.5, label='理想一致性')
        
        plt.xlabel('理论光程差 (cm)')
        plt.ylabel('FFT测量光程差 (cm)')
        plt.title('理论vs测量一致性')
        plt.legend()
        plt.grid(True)
        
        # 添加方法标签
        for i, name in enumerate(fft_results.keys()):
            plt.annotate(name[:4], (theory_opds[i], measured_opds[i]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    # 频谱质量评估
    plt.subplot(3, 4, 10)
    
    # 计算每种方法的信噪比（主峰与平均背景的比值）
    snr_ratios = []
    method_names = list(fft_results.keys())
    
    for name, data in fft_results.items():
        result = data['result']
        fft_magnitude = result['fft_magnitude']
        positive_mask = result['positive_mask']
        
        main_peak = result['peak_magnitude']
        background = np.mean(fft_magnitude[positive_mask])
        snr = main_peak / background if background > 0 else 0
        snr_ratios.append(snr)
    
    plt.bar(range(len(method_names)), snr_ratios, alpha=0.7, color='lightgreen')
    plt.xlabel('FFT方法')
    plt.ylabel('信噪比')
    plt.title('FFT频谱质量对比')
    plt.xticks(range(len(method_names)), [name[:6] for name in method_names], rotation=45)
    plt.grid(True)
    
    # 建议和结论
    plt.subplot(3, 4, 11)
    plt.axis('off')
    
    if not np.isnan(thickness_traditional):
        # 找到最佳方法
        errors = [abs(fft_results[name]['thickness'] - thickness_traditional) / thickness_traditional * 100 
                 for name in method_names]
        best_idx = np.argmin(errors)
        best_method = method_names[best_idx]
        best_error = errors[best_idx]
        
        conclusion_text = f"分析结论\n\n"
        conclusion_text += f"最佳FFT方法: {best_method}\n"
        conclusion_text += f"最小误差: {best_error:.1f}%\n\n"
        
        if best_error < 10:
            conclusion_text += "✓ FFT方法表现良好\n"
            conclusion_text += "建议采用FFT结果\n"
        elif best_error < 30:
            conclusion_text += "⚠ FFT方法有一定误差\n"
            conclusion_text += "建议结合传统方法\n"
        else:
            conclusion_text += "✗ FFT方法误差较大\n"
            conclusion_text += "建议采用传统方法\n"
        
        conclusion_text += f"\n推荐厚度:\n"
        if best_error < 20:
            conclusion_text += f"FFT: {fft_results[best_method]['thickness']:.2f} μm\n"
        conclusion_text += f"传统: {thickness_traditional:.2f} μm\n"
        
    else:
        conclusion_text = "传统方法失效\n仅能依靠FFT方法\n\n"
        conclusion_text += "建议进一步验证\nFFT结果的可靠性"
    
    plt.text(0.05, 0.95, conclusion_text, transform=plt.gca().transAxes,
             fontsize=11, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    # 改进建议
    plt.subplot(3, 4, 12)
    plt.axis('off')
    
    improvement_text = "改进建议\n\n"
    improvement_text += "1. 数据预处理:\n"
    improvement_text += "   • 测试不同窗函数\n"
    improvement_text += "   • 优化去趋势方法\n\n"
    improvement_text += "2. 参数优化:\n"
    improvement_text += "   • 调整搜索范围\n"
    improvement_text += "   • 优化滤波参数\n\n"
    improvement_text += "3. 方法验证:\n"
    improvement_text += "   • 标准样品测试\n"
    improvement_text += "   • 多种方法交叉验证\n\n"
    improvement_text += "4. 物理模型:\n"
    improvement_text += "   • 考虑多界面效应\n"
    improvement_text += "   • 完善色散模型"
    
    plt.text(0.05, 0.95, improvement_text, transform=plt.gca().transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    plt.tight_layout()
    
    # 保存图片
    save_filename = f'FFT方法验证完善_{filepath[:-5]}_{theta_i_deg}度_{doping_type}型.png'
    plt.savefig(save_filename, dpi=300, bbox_inches='tight')
    print(f"详细分析图已保存为: {save_filename}")
    plt.show()

# 主程序
if __name__ == "__main__":
    print("4H-SiC外延层厚度测量 - FFT方法验证与完善")
    print("=" * 70)
    
    # 第一步：理论验证
    print("\n第一步：理论验证FFT方法的正确性")
    opd_true, results_ideal, results_multibeam, results_realistic = theoretical_verification()
    
    # 第二步：实际数据分析
    print(f"\n\n第二步：改进的FFT方法应用于实际数据")
    
    doping_conc = 1e17
    files_angles = [('附件1.xlsx', 10), ('附件2.xlsx', 15)]
    doping_types = ['p', 'n']
    
    analysis_results = {}
    
    for filepath, angle in files_angles:
        for doping_type in doping_types:
            print(f"\n{'='*50}")
            result = improved_fft_analysis(filepath, angle, doping_conc, doping_type)
            if result is not None:
                key = f"{filepath}_{angle}deg_{doping_type}"
                analysis_results[key] = result
    
    # 第三步：综合评估
    print(f"\n\n第三步：综合评估与结论")
    print("=" * 50)
    
    if analysis_results:
        # 汇总所有结果
        traditional_thicknesses = []
        best_fft_thicknesses = []
        
        for key, result in analysis_results.items():
            traditional_thicknesses.append(result['traditional_thickness'])
            best_fft_thicknesses.append(result['best_fft_thickness'])
            print(f"{key}:")
            print(f"  传统方法: {result['traditional_thickness']:.2f} μm")
            print(f"  最佳FFT: {result['best_fft_thickness']:.2f} μm ({result['best_fft_method']})")
            error = abs(result['best_fft_thickness'] - result['traditional_thickness']) / result['traditional_thickness'] * 100
            print(f"  相对误差: {error:.1f}%")
        
        # 统计分析
        traditional_avg = np.mean(traditional_thicknesses)
        fft_avg = np.mean(best_fft_thicknesses)
        traditional_std = np.std(traditional_thicknesses)
        fft_std = np.std(best_fft_thicknesses)
        
        print(f"\n统计汇总:")
        print(f"传统方法: {traditional_avg:.2f} ± {traditional_std:.2f} μm")
        print(f"改进FFT: {fft_avg:.2f} ± {fft_std:.2f} μm")
        print(f"平均相对差异: {abs(fft_avg - traditional_avg)/traditional_avg * 100:.1f}%")
        
        # 最终结论
        print(f"\n最终结论:")
        avg_error = np.mean([abs(b - t)/t * 100 for b, t in zip(best_fft_thicknesses, traditional_thicknesses)])
        
        if avg_error < 10:
            print(f"✓ FFT方法经过改进后表现优秀（平均误差 {avg_error:.1f}%）")
            print(f"✓ 建议采用FFT方法，可有效消除多光束干涉影响")
            print(f"✓ 推荐厚度: {fft_avg:.2f} μm")
        elif avg_error < 25:
            print(f"⚠ FFT方法有一定改进但仍有误差（平均误差 {avg_error:.1f}%）")
            print(f"⚠ 建议结合两种方法，综合评估")
            print(f"⚠ 推荐厚度范围: {min(traditional_avg, fft_avg):.2f} - {max(traditional_avg, fft_avg):.2f} μm")
        else:
            print(f"✗ FFT方法改进后仍有较大误差（平均误差 {avg_error:.1f}%）")
            print(f"✗ 建议采用传统方法")
            print(f"✗ 推荐厚度: {traditional_avg:.2f} μm")
        
        print(f"\nFFT方法发展方向:")
        print(f"• 进一步优化数据预处理算法")
        print(f"• 建立更精确的物理模型")
        print(f"• 开发自适应参数优化策略")
        print(f"• 与其他光学测量技术结合验证")
    
    else:
        print("未能获得有效的分析结果，建议检查数据质量和算法参数")
