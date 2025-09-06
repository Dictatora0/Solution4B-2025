import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import linregress
from scipy.fft import fft, ifft, fftfreq
from scipy.signal import windows

# 导入现有的折射率计算函数
exec(open('第二问2.py').read().split('# --- 主程序执行 ---')[0])

def fft_thickness_analysis(filepath, theta_i_deg, doping_concentration=0, doping_type='n'):
    """
    使用FFT方法分析厚度，消除多光束干涉影响
    """
    # 数据加载
    df = pd.read_excel(filepath, header=None, names=['wavenumber', 'reflectance'])
    df['wavenumber'] = pd.to_numeric(df['wavenumber'], errors='coerce')
    df['reflectance'] = pd.to_numeric(df['reflectance'], errors='coerce')
    df = df.dropna()
    
    wavenumber_cm = df['wavenumber'].values
    reflectance = df['reflectance'].values
    
    # 角度和折射率计算
    theta_i_rad = np.deg2rad(theta_i_deg)
    sin_alpha = np.sin(theta_i_rad)
    
    wavelength_um = wavenumber_to_wavelength(wavenumber_cm)
    n_values = calculate_sic_refractive_index(wavelength_um, doping_concentration, doping_type)
    n_avg = np.mean(n_values)
    
    # 数据预处理：插值到等间隔
    wavenumber_uniform = np.linspace(wavenumber_cm.min(), wavenumber_cm.max(), len(wavenumber_cm))
    reflectance_uniform = np.interp(wavenumber_uniform, wavenumber_cm, reflectance)
    
    # 去除线性趋势
    slope, intercept = np.polyfit(wavenumber_uniform, reflectance_uniform, 1)
    trend = slope * wavenumber_uniform + intercept
    detrended = reflectance_uniform - trend
    
    # 应用汉宁窗
    window = windows.hann(len(detrended))
    windowed_signal = detrended * window
    
    # FFT分析
    fft_result = fft(windowed_signal)
    fft_freq = fftfreq(len(windowed_signal), d=(wavenumber_uniform[1] - wavenumber_uniform[0]))
    
    # FFT频率轴就是光程差轴（单位：cm）
    # 因为输入是波数（cm^-1），FFT频率的单位是cm
    opd_axis = np.abs(fft_freq)
    
    # 寻找主峰
    positive_mask = (fft_freq > 0) & np.isfinite(opd_axis)
    fft_magnitude = np.abs(fft_result)
    
    # 在合理的光程差范围内寻找
    # 对于几微米到几十微米的薄膜，光程差应该在0.001-0.1 cm范围
    opd_min, opd_max = 0.001, 0.1
    valid_mask = positive_mask & (opd_axis >= opd_min) & (opd_axis <= opd_max)
    
    if np.any(valid_mask):
        valid_indices = np.where(valid_mask)[0]
        peak_idx = valid_indices[np.argmax(fft_magnitude[valid_indices])]
        main_opd = opd_axis[peak_idx]
        main_freq = fft_freq[peak_idx]
    else:
        # 备用方案
        pos_indices = np.where(positive_mask)[0]
        peak_idx = pos_indices[np.argmax(fft_magnitude[pos_indices])]
        main_opd = opd_axis[peak_idx]
        main_freq = fft_freq[peak_idx]
    
    # 带通滤波
    filter_width = 0.3 * np.abs(main_freq)
    filtered_fft = np.zeros_like(fft_result)
    
    filter_mask = (np.abs(fft_freq - main_freq) <= filter_width) | \
                  (np.abs(fft_freq + main_freq) <= filter_width)
    filtered_fft[filter_mask] = fft_result[filter_mask]
    
    # 逆FFT得到滤波后信号
    filtered_signal = ifft(filtered_fft).real
    clean_reflectance = filtered_signal + trend
    
    # 方法A：直接从FFT主峰计算厚度
    # 光程差 OPD = 2*d*n*cos(θ_r)，其中cos(θ_r) = sqrt(1 - (sin(θ_i)/n)²)
    cos_theta_r = np.sqrt(1 - (sin_alpha/n_avg)**2)
    thickness_a_cm = main_opd / (2 * n_avg * cos_theta_r)
    thickness_a_um = thickness_a_cm * 1e4
    
    # 方法B：对滤波后信号寻谷
    minima_indices, _ = find_peaks(-clean_reflectance, prominence=0.05)
    
    if len(minima_indices) >= 2:
        minima_wavenumbers = wavenumber_uniform[minima_indices]
        relative_orders = np.arange(len(minima_indices))
        slope_b, intercept_b, r_value_b, _, _ = linregress(minima_wavenumbers, relative_orders)
        effective_term = np.sqrt(n_avg ** 2 - sin_alpha ** 2)
        thickness_b_um = slope_b / (2 * effective_term) * 1e4
        r_squared = r_value_b ** 2
    else:
        thickness_b_um = np.nan
        r_squared = np.nan
    
    return {
        'main_opd_cm': main_opd,
        'thickness_method_a_um': thickness_a_um,
        'thickness_method_b_um': thickness_b_um,
        'r_squared_method_b': r_squared,
        'n_avg': n_avg,
        'cos_theta_r': cos_theta_r,
        'minima_count': len(minima_indices),
        'clean_reflectance': clean_reflectance,
        'wavenumber_uniform': wavenumber_uniform,
        'original_reflectance': reflectance_uniform,
        'fft_magnitude': fft_magnitude,
        'opd_axis': opd_axis,
        'positive_mask': positive_mask
    }

# 主程序
if __name__ == "__main__":
    print("FFT多光束干涉影响消除分析")
    print("=" * 50)
    
    doping_conc = 1e17
    results = {}
    
    # 分析所有情况
    files = [('附件1.xlsx', 10), ('附件2.xlsx', 15)]
    types = ['p', 'n']
    
    for filepath, angle in files:
        for doping_type in types:
            print(f"\n分析 {filepath} - {angle}°入射角 - {doping_type}型")
            result = fft_thickness_analysis(filepath, angle, doping_conc, doping_type)
            key = f"{filepath}_{angle}deg_{doping_type}"
            results[key] = result
            
            print(f"  主光程差: {result['main_opd_cm']:.4f} cm")
            print(f"  方法A厚度: {result['thickness_method_a_um']:.4f} μm")
            if not np.isnan(result['thickness_method_b_um']):
                print(f"  方法B厚度: {result['thickness_method_b_um']:.4f} μm")
                print(f"  方法B R²: {result['r_squared_method_b']:.4f}")
            else:
                print("  方法B: 极小值点不足")
    
    # 汇总分析
    print(f"\n结果汇总:")
    print("-" * 30)
    
    # 方法A结果
    p_results_a = [results[k]['thickness_method_a_um'] for k in results if '_p' in k]
    n_results_a = [results[k]['thickness_method_a_um'] for k in results if '_n' in k]
    
    p_avg_a = np.mean(p_results_a)
    n_avg_a = np.mean(n_results_a)
    p_std_a = np.std(p_results_a) / p_avg_a * 100
    n_std_a = np.std(n_results_a) / n_avg_a * 100
    
    print(f"方法A (FFT主峰):")
    print(f"  p型: {p_results_a} → 平均 {p_avg_a:.4f} μm, 变异 {p_std_a:.2f}%")
    print(f"  n型: {n_results_a} → 平均 {n_avg_a:.4f} μm, 变异 {n_std_a:.2f}%")
    
    # 推荐结果
    if p_std_a < n_std_a:
        print(f"\n✓ 推荐: p型掺杂, 厚度 = {p_avg_a:.4f} μm")
        print(f"  (p型变异系数 {p_std_a:.2f}% < n型 {n_std_a:.2f}%)")
    else:
        print(f"\n✓ 推荐: n型掺杂, 厚度 = {n_avg_a:.4f} μm")
        print(f"  (n型变异系数 {n_std_a:.2f}% < p型 {p_std_a:.2f}%)")
