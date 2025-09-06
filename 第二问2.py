import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import linregress
from scipy.fft import fft, ifft, fftfreq
from scipy.signal import windows
import warnings

# 设置中文显示
# 尝试使用macOS系统中的中文字体
import platform
if platform.system() == 'Darwin':  # macOS
    plt.rcParams["font.family"] = ["STHeiti", "PingFang HK", "Heiti TC", "sans-serif"]
else:
    plt.rcParams["font.family"] = ["SimHei", "DejaVu Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

# --- 物理常数 ---
n0 = 1.0  # 空气折射率
e = 1.602e-19  # 电子电荷 (C)
c = 2.998e8  # 光速 (m/s)
epsilon_0 = 8.854e-12  # 真空介电常数 (F/m)
m0 = 9.109e-31  # 自由电子质量 (kg)

# --- 4H-SiC Drude模型参数 ---
epsilon_inf = 6.52  # 高频介电常数
gamma = 1.0e14  # 阻尼率 (s^-1)，可根据实验拟合调整

m_e_star = 0.42 * m0  # n型电子有效质量
m_h_star = 1.0 * m0  # p型空穴有效质量（近似）

# --- 4H-SiC Sellmeier方程参数 ---
SIC_SELLMEIER_COEFFS = {
    'B1': 2.3396,
    'B2': 3.1998,
    'B3': 20.941,
    'C1': 0.024765,
    'C2': 0.052183,
    'C3': 631.58
}


def calculate_sic_refractive_index(wavelength_um, doping_concentration=0, doping_type='n'):
    """
    使用 Sellmeier + Drude 模型计算4H-SiC折射率
    参数:
        wavelength_um : 波长 (μm)
        doping_concentration : 掺杂浓度 (cm^-3)
        doping_type : 掺杂类型 'n' 或 'p'
    """
    if not isinstance(wavelength_um, np.ndarray):
        wavelength_um = np.array(wavelength_um)

    wavelength_um = np.maximum(wavelength_um, 1e-6)
    wavelength_m = wavelength_um * 1e-6

    # --- 1. Sellmeier本征折射率 ---
    n_intrinsic_squared = (1 +
                           SIC_SELLMEIER_COEFFS['B1'] * wavelength_um ** 2 / (
                                   wavelength_um ** 2 - SIC_SELLMEIER_COEFFS['C1']) +
                           SIC_SELLMEIER_COEFFS['B2'] * wavelength_um ** 2 / (
                                   wavelength_um ** 2 - SIC_SELLMEIER_COEFFS['C2']) +
                           SIC_SELLMEIER_COEFFS['B3'] * wavelength_um ** 2 / (
                                   wavelength_um ** 2 - SIC_SELLMEIER_COEFFS['C3'])
                           )
    n_intrinsic = np.sqrt(np.maximum(n_intrinsic_squared, 1.0))

    # --- 2. 如果没有掺杂，直接返回本征折射率 ---
    if doping_concentration <= 0:
        return n_intrinsic

    # --- 3. Drude自由载流子修正 ---
    if doping_type.lower() == 'n':
        m_star = m_e_star
    elif doping_type.lower() == 'p':
        m_star = m_h_star
    else:
        raise ValueError("doping_type must be 'n' or 'p'")

    # 掺杂浓度 cm^-3 → m^-3
    N_m3 = doping_concentration * 1e6

    # 光角频率
    omega = 2 * np.pi * c / wavelength_m

    # 等离子体频率平方
    omega_p2 = N_m3 * e ** 2 / (epsilon_0 * m_star)

    # Drude介电函数
    eps_drude = epsilon_inf - omega_p2 / (omega ** 2 + 1j * gamma * omega)

    # 总介电函数 = Sellmeier实部 + Drude修正
    eps_total = n_intrinsic ** 2 + (eps_drude - epsilon_inf)

    # 计算复折射率 N = n + ik = sqrt(eps_total)
    # 物理上正确的做法：n = Re(sqrt(eps_total))，而不是 n = sqrt(Re(eps_total))
    complex_refractive_index = np.sqrt(eps_total.astype(np.complex128))
    
    # 折射率 n 是复折射率的实部
    n_total = complex_refractive_index.real
    
    # (可选) 吸收系数 k 是复折射率的虚部
    # k_total = complex_refractive_index.imag
    
    # 确保物理上有意义（非负值）
    return np.maximum(n_total, 0.0)


def wavenumber_to_wavelength(wavenumber_cm):
    """ 将波数 (cm^-1) 转换为波长 (μm) """
    return 1e4 / wavenumber_cm


# 移除了三次样条插值函数，因为find_peaks函数不需要等间隔数据
# 原cubic_spline_interpolation函数已不再需要


def calculate_thickness_minima_fitting(filepath, theta_i_deg, doping_concentration=0, doping_type='n'):
    """
    使用极小值点检测和线性拟合方法计算外延层厚度，使用色散折射率模型，考虑掺杂浓度影响
    """
    # --- 1. 数据加载 ---
    df = pd.read_excel(filepath, header=None, names=['wavenumber', 'reflectance'])
    df['wavenumber'] = pd.to_numeric(df['wavenumber'], errors='coerce')
    df['reflectance'] = pd.to_numeric(df['reflectance'], errors='coerce')
    df = df.dropna(subset=['wavenumber', 'reflectance'])

    theta_i_rad = np.deg2rad(theta_i_deg)
    sin_alpha = np.sin(theta_i_rad)

    wavenumber_cm = df['wavenumber'].values
    reflectance = df['reflectance'].values

    wavelength_um = wavenumber_to_wavelength(wavenumber_cm)

    # --- 2. 计算色散折射率 ---
    n1_values = calculate_sic_refractive_index(wavelength_um, doping_concentration, doping_type)
    n1_avg = np.mean(n1_values)

    # --- 3. 数据预处理 ---
    # find_peaks函数不需要等间隔数据，直接使用原始数据
    wavenumber_uniform = wavenumber_cm
    reflectance_uniform = reflectance

    # --- 4. 检测极小值点 ---
    # 使用find_peaks查找极小值（通过反转信号）
    minima_indices, _ = find_peaks(-reflectance_uniform, prominence=0.15)
    minima_wavenumbers = wavenumber_uniform[minima_indices]
    minima_reflectance = reflectance_uniform[minima_indices]

    # --- 5. 确定干涉级次 ---
    # 分配相对干涉级次 j = 0, 1, 2, ...
    # 物理意义：我们只知道相对级次，绝对级次m需要从拟合中确定
    relative_orders = np.arange(len(minima_indices))  # j = 0, 1, 2, ...

    # --- 6. 线性回归拟合 ---
    # 拟合关系：j = A*k - m₀，其中A = 2d√(n² - sin²α)，m₀为初始级次
    slope, intercept, r_value, _, _ = linregress(minima_wavenumbers, relative_orders)

    # --- 7. 厚度计算 ---
    # 根据干涉条件公式: j = A*k - m₀，其中 A = 2d√(n² - sin²α)
    # 斜率 slope = A = 2d√(n² - sin²α)
    # 所以 d = slope / (2√(n² - sin²α))

    # 计算有效折射率项
    effective_refractive_term = np.sqrt(n1_avg ** 2 - sin_alpha ** 2)
    print(n1_avg)
    thickness_cm = slope / (2 * effective_refractive_term)
    thickness_um = thickness_cm * 1e4

    # --- 8. 绘制结果 ---
    plt.figure(figsize=(12, 8))

    # 原始数据和极小值点
    plt.subplot(2, 1, 1)
    plt.plot(wavenumber_uniform, reflectance_uniform, 'b-', label='插值反射率')
    plt.plot(minima_wavenumbers, minima_reflectance, 'ro', label='检测到的极小值点')
    plt.xlabel('波数 (cm^-1)')
    plt.ylabel('反射率')
    plt.title('反射率谱与极小值点检测')
    plt.legend()
    plt.grid(True)

    # 相对干涉级次与波数的线性拟合
    plt.subplot(2, 1, 2)
    plt.plot(minima_wavenumbers, relative_orders, 'bo', label='相对干涉级次数据点')

    # 绘制拟合直线
    fit_line = slope * minima_wavenumbers + intercept
    plt.plot(minima_wavenumbers, fit_line, 'r-',
             label=f'线性拟合: y = {slope:.6f}x + {intercept:.3f}\nR^2 = {r_value ** 2:.6f}')

    # 计算初始绝对级次 m₀
    m0_estimate = -intercept
    plt.text(0.05, 0.95, f'估计初始绝对级次 m₀ ≈ {m0_estimate:.1f}', 
             transform=plt.gca().transAxes, bbox={'boxstyle': 'round', 'facecolor': 'wheat', 'alpha': 0.8})

    plt.xlabel('波数 (cm^-1)')
    plt.ylabel('相对干涉级次 j')
    plt.title('相对干涉级次与波数的线性关系')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    
    # 保存图片
    if doping_type.lower() == 'p':
        save_filename = f'干涉光谱及极小值_p型_{theta_i_deg}度.png'
    else:
        save_filename = f'干涉光谱及极小值_n型_{theta_i_deg}度.png'
    plt.savefig(save_filename, dpi=300, bbox_inches='tight')
    print(f"图片已保存为: {save_filename}")
    plt.show()

    refractive_info = {
        'use_dispersion': True,
        'n1_values': n1_values,
        'n1_avg': n1_avg,
        'sin_alpha': sin_alpha,
        'effective_refractive_term': effective_refractive_term,
        'wavelength_um': wavelength_um,
        'doping_concentration': doping_concentration,
        'doping_type': doping_type,
        'wavenumber_original': wavenumber_cm,
        'reflectance_original': reflectance,
        'minima_wavenumbers': minima_wavenumbers,
        'minima_reflectance': minima_reflectance,
        'relative_orders': relative_orders,
        'm0_estimate': -intercept,
        'slope': slope,
        'intercept': intercept,
        'r_squared': r_value ** 2
    }

    return thickness_um, refractive_info


def fft_interference_analysis(wavenumber_cm, reflectance, theta_i_deg, 
                             doping_concentration=0, doping_type='n', 
                             filter_width_factor=0.3, show_plots=True):
    """
    使用傅里叶变换法分析干涉光谱，消除多光束干涉影响
    
    参数:
        wavenumber_cm: 波数数组 (cm^-1)
        reflectance: 反射率数组
        theta_i_deg: 入射角 (度)
        doping_concentration: 掺杂浓度 (cm^-3)
        doping_type: 掺杂类型 'n' 或 'p'
        filter_width_factor: 滤波器宽度因子
        show_plots: 是否显示图像
    
    返回:
        result_dict: 包含分析结果的字典
    """
    
    # 1. 数据预处理
    theta_i_rad = np.deg2rad(theta_i_deg)
    sin_alpha = np.sin(theta_i_rad)
    
    wavelength_um = wavenumber_to_wavelength(wavenumber_cm)
    n_values = calculate_sic_refractive_index(wavelength_um, doping_concentration, doping_type)
    n_avg = np.mean(n_values)
    
    # 确保数据是等间隔的（FFT要求）
    wavenumber_uniform = np.linspace(wavenumber_cm.min(), wavenumber_cm.max(), len(wavenumber_cm))
    reflectance_uniform = np.interp(wavenumber_uniform, wavenumber_cm, reflectance)
    
    # 2. 去除趋势（可选：去除缓慢变化的基线）
    slope, intercept = np.polyfit(wavenumber_uniform, reflectance_uniform, 1)
    trend = slope * wavenumber_uniform + intercept
    detrended_reflectance = reflectance_uniform - trend
    
    # 3. 应用窗函数减少泄露
    window = windows.hann(len(detrended_reflectance))
    windowed_reflectance = detrended_reflectance * window
    
    # 4. 傅里叶变换
    fft_result = fft(windowed_reflectance)
    fft_freq = fftfreq(len(windowed_reflectance), d=(wavenumber_uniform[1] - wavenumber_uniform[0]))
    
    # FFT频率轴就是光程差轴（单位：cm）
    # 因为输入是波数（cm^-1），FFT频率的单位是cm
    opd_axis = np.abs(fft_freq)
    
    # 5. 寻找主峰（代表2nd的峰）
    positive_mask = fft_freq > 0
    fft_magnitude = np.abs(fft_result)
    
    # 在合理的光程差范围内寻找主峰
    # 对于几微米到几十微米的薄膜，光程差应该在0.001-0.1 cm范围
    expected_opd_min = 0.001  # 最小期望光程差 (cm)
    expected_opd_max = 0.1    # 最大期望光程差 (cm) 
    
    valid_opd_mask = (opd_axis >= expected_opd_min) & (opd_axis <= expected_opd_max) & positive_mask
    
    if np.any(valid_opd_mask):
        valid_indices = np.where(valid_opd_mask)[0]
        peak_idx_local = np.argmax(fft_magnitude[valid_indices])
        peak_idx = valid_indices[peak_idx_local]
        main_opd = opd_axis[peak_idx]
        main_freq = fft_freq[peak_idx]
    else:
        # 备用方案：在所有正频率中寻找最大峰
        positive_indices = np.where(positive_mask)[0]
        peak_idx_local = np.argmax(fft_magnitude[positive_indices])
        peak_idx = positive_indices[peak_idx_local]
        main_opd = opd_axis[peak_idx]
        main_freq = fft_freq[peak_idx]
    
    # 6. 设计带通滤波器
    filter_width = filter_width_factor * np.abs(main_freq)
    filtered_fft = np.zeros_like(fft_result)
    
    # 创建带通滤波器掩码
    filter_mask = np.abs(fft_freq - main_freq) <= filter_width
    filter_mask |= np.abs(fft_freq + main_freq) <= filter_width  # 对称的负频率部分
    
    filtered_fft[filter_mask] = fft_result[filter_mask]
    
    # 7. 逆傅里叶变换
    filtered_signal = ifft(filtered_fft).real
    
    # 加回趋势
    clean_reflectance = filtered_signal + trend
    
    # 8. 方法A：直接从主峰位置计算厚度
    # 光程差 OPD = 2*d*n*cos(θ_r)，其中cos(θ_r) = sqrt(1 - (sin(θ_i)/n)²)
    cos_theta_r = np.sqrt(1 - (sin_alpha/n_avg)**2)
    thickness_method_a_cm = main_opd / (2 * n_avg * cos_theta_r)
    thickness_method_a_um = thickness_method_a_cm * 1e4
    
    # 9. 方法B：对滤波后的信号再次使用寻谷算法
    minima_indices, _ = find_peaks(-clean_reflectance, prominence=0.05)
    
    if len(minima_indices) >= 2:
        minima_wavenumbers = wavenumber_uniform[minima_indices]
        relative_orders = np.arange(len(minima_indices))
        
        # 线性回归拟合
        slope_b, intercept_b, r_value_b, _, _ = linregress(minima_wavenumbers, relative_orders)
        
        # 计算厚度
        effective_refractive_term = np.sqrt(n_avg ** 2 - sin_alpha ** 2)
        thickness_method_b_cm = slope_b / (2 * effective_refractive_term)
        thickness_method_b_um = thickness_method_b_cm * 1e4
        r_squared = r_value_b ** 2
    else:
        thickness_method_b_um = np.nan
        r_squared = np.nan
        minima_wavenumbers = np.array([])
        relative_orders = np.array([])
        slope_b = np.nan
        intercept_b = np.nan
    
    # 返回结果
    result = {
        'main_opd_cm': main_opd,
        'thickness_method_a_um': thickness_method_a_um,
        'thickness_method_b_um': thickness_method_b_um,
        'clean_reflectance': clean_reflectance,
        'wavenumber_uniform': wavenumber_uniform,
        'r_squared_method_b': r_squared,
        'n_avg': n_avg,
        'effective_n': effective_n,
        'minima_count': len(minima_indices),
        'fft_peak_position': main_opd,
        'filter_applied': True,
        'doping_type': doping_type,
        'doping_concentration': doping_concentration,
        'theta_i_deg': theta_i_deg,
        'fft_magnitude': fft_magnitude,
        'fft_freq': fft_freq,
        'opd_axis': opd_axis,
        'filtered_fft': filtered_fft,
        'original_reflectance': reflectance_uniform,
        'minima_indices': minima_indices
    }
    
    return result


def calculate_thickness_fft_improved(filepath, theta_i_deg, doping_concentration=0, doping_type='n'):
    """
    使用改进的FFT方法计算外延层厚度，消除多光束干涉影响
    """
    # 数据加载
    df = pd.read_excel(filepath, header=None, names=['wavenumber', 'reflectance'])
    df['wavenumber'] = pd.to_numeric(df['wavenumber'], errors='coerce')
    df['reflectance'] = pd.to_numeric(df['reflectance'], errors='coerce')
    df = df.dropna(subset=['wavenumber', 'reflectance'])
    
    wavenumber_cm = df['wavenumber'].values
    reflectance = df['reflectance'].values
    
    # 使用FFT分析
    result = fft_interference_analysis(
        wavenumber_cm, reflectance, theta_i_deg,
        doping_concentration, doping_type, show_plots=False
    )
    
    return result


# --- 主程序执行 ---
print("4H-SiC外延层厚度测量 - 极小值点检测与线性拟合方法")

# 设置掺杂参数
doping_conc = 1e17  # 掺杂浓度 (cm^-3)

# 处理附件1 - p型
print(f"\n【附件1分析 - 入射角10°，掺杂浓度{doping_conc:.1e} cm⁻³，p型】")
filepath1 = r'附件1.xlsx'
theta1 = 10
thickness1_p, ref_info1_p = calculate_thickness_minima_fitting(filepath1, theta1, doping_conc, 'p')
print(f"厚度结果: {thickness1_p:.4f} μm")
print(f"拟合斜率: {ref_info1_p['slope']:.6f}")
print(f"有效折射率项 √(n²-sin²α): {ref_info1_p['effective_refractive_term']:.6f}")
print(f"拟合R²: {ref_info1_p['r_squared']:.6f}")

# 处理附件1 - n型
print(f"\n【附件1分析 - 入射角10°，掺杂浓度{doping_conc:.1e} cm⁻³，n型】")
thickness1_n, ref_info1_n = calculate_thickness_minima_fitting(filepath1, theta1, doping_conc, 'n')
print(f"厚度结果: {thickness1_n:.4f} μm")
print(f"拟合斜率: {ref_info1_n['slope']:.6f}")
print(f"有效折射率项 √(n²-sin²α): {ref_info1_n['effective_refractive_term']:.6f}")
print(f"拟合R²: {ref_info1_n['r_squared']:.6f}")

# 处理附件2 - p型
print(f"\n【附件2分析 - 入射角15°，掺杂浓度{doping_conc:.1e} cm⁻³，p型】")
filepath2 = r'附件2.xlsx'
theta2 = 15
thickness2_p, ref_info2_p = calculate_thickness_minima_fitting(filepath2, theta2, doping_conc, 'p')
print(f"厚度结果: {thickness2_p:.4f} μm")
print(f"拟合斜率: {ref_info2_p['slope']:.6f}")
print(f"有效折射率项 √(n²-sin²α): {ref_info2_p['effective_refractive_term']:.6f}")
print(f"拟合R²: {ref_info2_p['r_squared']:.6f}")

# 处理附件2 - n型
print(f"\n【附件2分析 - 入射角15°，掺杂浓度{doping_conc:.1e} cm⁻³，n型】")
thickness2_n, ref_info2_n = calculate_thickness_minima_fitting(filepath2, theta2, doping_conc, 'n')
print(f"厚度结果: {thickness2_n:.4f} μm")
print(f"拟合斜率: {ref_info2_n['slope']:.6f}")
print(f"有效折射率项 √(n²-sin²α): {ref_info2_n['effective_refractive_term']:.6f}")
print(f"拟合R²: {ref_info2_n['r_squared']:.6f}")

# --- 结果分析 ---
avg_thickness_p = (thickness1_p + thickness2_p) / 2
avg_thickness_n = (thickness1_n + thickness2_n) / 2
difference_percentage_p = abs(thickness1_p - thickness2_p) / avg_thickness_p * 100
difference_percentage_n = abs(thickness1_n - thickness2_n) / avg_thickness_n * 100

print("\n【p型结果汇总与分析】")
print(f"10°入射角厚度: {thickness1_p:.4f} μm")
print(f"15°入射角厚度: {thickness2_p:.4f} μm")
print(f"平均厚度: {avg_thickness_p:.4f} μm")
print(f"两次测量结果的相对差异: {difference_percentage_p:.4f} %")

print("\n【n型结果汇总与分析】")
print(f"10°入射角厚度: {thickness1_n:.4f} μm")
print(f"15°入射角厚度: {thickness2_n:.4f} μm")
print(f"平均厚度: {avg_thickness_n:.4f} μm")
print(f"两次测量结果的相对差异: {difference_percentage_n:.4f} %")

# --- 自动化科学结论 ---
if difference_percentage_p < difference_percentage_n:
    print("结论: p型揺杂假设下，两次测量的一致性更高。")
    print(f"  (p型差异: {difference_percentage_p:.4f}% vs n型差异: {difference_percentage_n:.4f}%)")
    print(f"  因此，该4H-SiC外延层更可能为p型，推荐厚度为: {avg_thickness_p:.4f} μm")
elif difference_percentage_n < difference_percentage_p:
    print("结论: n型揺杂假设下，两次测量的一致性更高。")
    print(f"  (n型差异: {difference_percentage_n:.4f}% vs p型差异: {difference_percentage_p:.4f}%)")
    print(f"  因此，该4H-SiC外延层更可能为n型，推荐厚度为: {avg_thickness_n:.4f} μm")
else:
    print("○ 结论: p型和n型假设下的一致性相当，无法明确判断揺杂类型。")
    print(f"  (两者差异相等: {difference_percentage_p:.4f}% = {difference_percentage_n:.4f}%)")
    print(f"  建议进一步实验验证，平均厚度为: {(avg_thickness_p + avg_thickness_n)/2:.4f} μm")

# --- 掺杂影响分析 ---
wavelengths_test = np.linspace(0.5, 10, 100)

# p型掺杂分析
n_p_low = calculate_sic_refractive_index(wavelengths_test, 1e17, 'p')
n_p_mid = calculate_sic_refractive_index(wavelengths_test, 1e18, 'p')
n_p_high = calculate_sic_refractive_index(wavelengths_test, 1e19, 'p')

# n型掺杂分析
n_n_low = calculate_sic_refractive_index(wavelengths_test, 1e17, 'n')
n_n_mid = calculate_sic_refractive_index(wavelengths_test, 1e18, 'n')
n_n_high = calculate_sic_refractive_index(wavelengths_test, 1e19, 'n')

# 本征材料
n_intrinsic = calculate_sic_refractive_index(wavelengths_test, 0)

# 绘制p型和n型掺杂对比图
plt.figure(figsize=(12, 8))

# p型掺杂
plt.subplot(2, 1, 1)
plt.plot(wavelengths_test, n_intrinsic, 'k--', label='本征4H-SiC', linewidth=2)
plt.plot(wavelengths_test, n_p_low, 'b-', label='p型掺杂 1e17 cm^-3')
plt.plot(wavelengths_test, n_p_mid, 'g-', label='p型掺杂 1e18 cm^-3')
plt.plot(wavelengths_test, n_p_high, 'r-', label='p型掺杂 1e19 cm^-3')
plt.xlabel('波长 (μm)')
plt.ylabel('折射率')
plt.title('4H-SiC折射率随波长和p型掺杂浓度的变化')
plt.legend()
plt.grid(True)

# n型掺杂
plt.subplot(2, 1, 2)
plt.plot(wavelengths_test, n_intrinsic, 'k--', label='本征4H-SiC', linewidth=2)
plt.plot(wavelengths_test, n_n_low, 'b-', label='n型掺杂 1e17 cm^-3')
plt.plot(wavelengths_test, n_n_mid, 'g-', label='n型掺杂 1e18 cm^-3')
plt.plot(wavelengths_test, n_n_high, 'r-', label='n型掺杂 1e19 cm^-3')
plt.xlabel('波长 (μm)')
plt.ylabel('折射率')
plt.title('4H-SiC折射率随波长和n型掺杂浓度的变化')
plt.legend()
plt.grid(True)

plt.tight_layout()

# 保存图片
plt.savefig('掺杂对比分析_p型n型折射率.png', dpi=300, bbox_inches='tight')
print("图片已保存为: 掺杂对比分析_p型n型折射率.png")
plt.show()

# 计算并显示p型和n型折射率差异
diff_low = n_p_low - n_n_low
diff_mid = n_p_mid - n_n_mid
diff_high = n_p_high - n_n_high

plt.figure(figsize=(10, 6))
plt.plot(wavelengths_test, diff_low, 'b-', label='1e17 cm^-3 (p型 - n型)')
plt.plot(wavelengths_test, diff_mid, 'g-', label='1e18 cm^-3 (p型 - n型)')
plt.plot(wavelengths_test, diff_high, 'r-', label='1e19 cm^-3 (p型 - n型)')
plt.xlabel('波长 (μm)')
plt.ylabel('折射率差异 (p型 - n型)')
plt.title('p型和n型4H-SiC折射率差异')
plt.legend()
plt.grid(True)

# 保存图片
plt.savefig('折射率差异分析_p型减n型.png', dpi=300, bbox_inches='tight')
print("图片已保存为: 折射率差异分析_p型减n型.png")
plt.show()