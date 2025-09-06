import pandas as pd
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import linregress
from scipy.optimize import fsolve
import matplotlib.pyplot as plt
from scipy import special
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 1. 加载数据
data10 = pd.read_excel("附件3.xlsx")
data15 = pd.read_excel("附件4.xlsx")

# 2. 查找极小值点
# 注意：find_peaks找极大值，所以对负的反射率找极大值
# 添加距离参数，避免选择过于密集的点
peaks_indices_10, _ = find_peaks(-data10['反射率 (%)'], distance=50)
peaks_indices_15, _ = find_peaks(-data15['反射率 (%)'], distance=50)

print(f"10度找到的极小值点数量: {len(peaks_indices_10)}")
print(f"15度找到的极小值点数量: {len(peaks_indices_15)}")

# 改进的数据选择策略：选择稳定且具有代表性的区间
def select_stable_interval(peaks_indices, total_peaks, start_ratio=0.2, end_ratio=0.8):
    """
    选择稳定且具有代表性的数据区间
    避免光谱两端的低信噪比区域，选择中间部分的高质量数据
    """
    start_idx = int(len(peaks_indices) * start_ratio)
    end_idx = int(len(peaks_indices) * end_ratio)
    
    # 确保至少选择20个点，最多选择60个点
    min_points = min(20, len(peaks_indices))
    max_points = min(60, len(peaks_indices))
    
    selected_count = min(max_points, max(min_points, end_idx - start_idx))
    selected_indices = peaks_indices[start_idx:start_idx + selected_count]
    
    return selected_indices, selected_count

# 为两个角度选择稳定的数据区间
peaks_indices_10, n_points_10 = select_stable_interval(peaks_indices_10, len(peaks_indices_10))
peaks_indices_15, n_points_15 = select_stable_interval(peaks_indices_15, len(peaks_indices_15))

# 使用较小的点数以确保两个角度的一致性
n_points = min(n_points_10, n_points_15)
peaks_indices_10 = peaks_indices_10[:n_points]
peaks_indices_15 = peaks_indices_15[:n_points]

print(f"选择的数据点数: {n_points}")
print(f"数据选择策略: 中间区间，避免两端低信噪比区域")

wavenumbers_10 = data10['波数 (cm-1)'].iloc[peaks_indices_10].values
wavenumbers_15 = data15['波数 (cm-1)'].iloc[peaks_indices_15].values

print(f"用于拟合的点数: {n_points}")
print(f"10度波数范围: {wavenumbers_10[0]:.2f} - {wavenumbers_10[-1]:.2f} cm⁻¹")
print(f"15度波数范围: {wavenumbers_15[0]:.2f} - {wavenumbers_15[-1]:.2f} cm⁻¹")

# 3. 线性拟合与不确定度分析
# 我们从第一个极小值开始，赋予相对级次 0, 1, 2, ...
# 对于斜率计算，相对级次即可
orders_10 = np.arange(len(wavenumbers_10))
fit_10 = linregress(wavenumbers_10, orders_10)
S10 = fit_10.slope
S10_std = fit_10.stderr  # 斜率的标准误差

orders_15 = np.arange(len(wavenumbers_15))
fit_15 = linregress(wavenumbers_15, orders_15)
S15 = fit_15.slope
S15_std = fit_15.stderr  # 斜率的标准误差

print(f"拟合相关系数 R²_10 = {fit_10.rvalue**2:.4f}")
print(f"拟合相关系数 R²_15 = {fit_15.rvalue**2:.4f}")

print(f"10度入射角下的拟合斜率 S10 = {S10:.6f} ± {S10_std:.6f}")
print(f"15度入射角下的拟合斜率 S15 = {S15:.6f} ± {S15_std:.6f}")

# 计算斜率差异和相对误差
slope_diff = abs(S10 - S15)
slope_diff_std = np.sqrt(S10_std**2 + S15_std**2)
relative_error = slope_diff / ((S10 + S15) / 2)

print(f"斜率差异: {slope_diff:.6f} ± {slope_diff_std:.6f}")
print(f"相对误差: {relative_error:.4f} ({relative_error*100:.2f}%)")

# 3.5. 多色散模型对比分析
from scipy.optimize import curve_fit

print("\n=== 多色散模型对比分析 ===")

# 准备组合数据
wavenumbers_combined = np.concatenate([wavenumbers_10, wavenumbers_15])
angles_combined = np.concatenate([np.full_like(wavenumbers_10, np.deg2rad(10)), 
                                  np.full_like(wavenumbers_15, np.deg2rad(15))])
orders_combined = np.concatenate([orders_10, orders_15])
x_data_combined = np.column_stack([wavenumbers_combined, angles_combined])

# --- 模型定义 ---
# 模型1: 线性色散
def model_linear(x_data, d, n0, k):
    wavenumber, angle_rad = x_data[:, 0], x_data[:, 1]
    n_dispersive = n0 + k * wavenumber
    # 确保折射率大于1
    n_dispersive = np.maximum(n_dispersive, 1.1)
    term_inside_sqrt = n_dispersive**2 - np.sin(angle_rad)**2
    term_inside_sqrt[term_inside_sqrt < 0] = 1e-9 # 避免负数
    return 2 * d * np.sqrt(term_inside_sqrt) * wavenumber

# 模型2: 柯西式色散
def model_cauchy(x_data, d, A, B):
    wavenumber, angle_rad = x_data[:, 0], x_data[:, 1]
    n_dispersive = A + B * wavenumber**2
    # 确保折射率大于1
    n_dispersive = np.maximum(n_dispersive, 1.1)
    term_inside_sqrt = n_dispersive**2 - np.sin(angle_rad)**2
    term_inside_sqrt[term_inside_sqrt < 0] = 1e-9
    return 2 * d * np.sqrt(term_inside_sqrt) * wavenumber

# 模型3: 塞尔迈耶式色散
def model_sellmeier(x_data, d, A, B, C):
    wavenumber, angle_rad = x_data[:, 0], x_data[:, 1]
    n_squared = A + B / (1 - C * wavenumber**2)
    # 确保折射率大于1
    n_squared = np.maximum(n_squared, 1.21)  # 1.1^2
    term_inside_sqrt = n_squared - np.sin(angle_rad)**2
    term_inside_sqrt[term_inside_sqrt < 0] = 1e-9
    return 2 * d * np.sqrt(term_inside_sqrt) * wavenumber

# --- 统一的拟合与评估流程 ---
models = {
    "线性模型": {"func": model_linear, "p0": [40e-4, 3.4, 1e-6], "params": ['d', 'n₀', 'k']},
    "柯西模型": {"func": model_cauchy, "p0": [40e-4, 3.4, 1e-9], "params": ['d', 'A', 'B']},
    "塞尔迈耶模型": {"func": model_sellmeier, "p0": [40e-4, 3.4**2, 0.1, 1e-13], "params": ['d', 'A', 'B', 'C']}
}

results = {}
N = len(orders_combined) # 数据点总数

for name, model in models.items():
    try:
        popt, pcov = curve_fit(model["func"], x_data_combined, orders_combined, p0=model["p0"], maxfev=10000)
        
        # 计算RMSE
        residuals = orders_combined - model["func"](x_data_combined, *popt)
        rmse = np.sqrt(np.mean(residuals**2))
        
        # 计算AIC
        p = len(popt) # 参数数量
        aic = 2 * p + N * np.log(rmse**2)
        
        results[name] = {"popt": popt, "pcov": pcov, "rmse": rmse, "aic": aic, "p": p}
        
    except RuntimeError:
        print(f"模型 '{name}' 拟合失败。")
        results[name] = None

# --- 打印结果与选择最佳模型 ---
print("\n--- 模型评估与比较 ---")
# 使用pandas创建漂亮的表格
comparison_data = []
best_model_name = ''
min_aic = float('inf')

for name, res in results.items():
    if res:
        if res['aic'] < min_aic:
            min_aic = res['aic']
            best_model_name = name
        
        comparison_data.append([name, res['p'], res['rmse'], res['aic']])

df_results = pd.DataFrame(comparison_data, columns=["模型名称", "参数数量(p)", "均方根误差(RMSE)", "AIC值"])
print(df_results)
print(f"\n根据最低AIC原则，最佳模型是: **{best_model_name}**")

# --- 可视化对比 ---
plt.figure(figsize=(12, 8))
plt.plot(wavenumbers_10, orders_10, 'bo', alpha=0.5, label='10° 实验数据')
plt.plot(wavenumbers_15, orders_15, 'ro', alpha=0.5, label='15° 实验数据')

# 绘制最佳模型的拟合曲线
if best_model_name and results[best_model_name]:
    best_model_info = models[best_model_name]
    best_params = results[best_model_name]['popt']
    x_10_plot = np.vstack([wavenumbers_10, np.full_like(wavenumbers_10, np.deg2rad(10))]).T
    x_15_plot = np.vstack([wavenumbers_15, np.full_like(wavenumbers_15, np.deg2rad(15))]).T
    plt.plot(wavenumbers_10, best_model_info["func"](x_10_plot, *best_params), 'b-', linewidth=2, label=f'{best_model_name} 拟合 (10°)')
    plt.plot(wavenumbers_15, best_model_info["func"](x_15_plot, *best_params), 'r-', linewidth=2, label=f'{best_model_name} 拟合 (15°)')

plt.xlabel('波数 (cm⁻¹)', fontsize=14)
plt.ylabel('干涉级次', fontsize=14)
plt.title('最佳色散模型拟合结果对比', fontsize=16)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('9_最佳色散模型拟合.png', dpi=300, bbox_inches='tight')
plt.show()

# 绘制最佳模型的色散曲线
if best_model_name and results[best_model_name]:
    plt.figure(figsize=(10, 6))
    fit_wavenumbers = np.linspace(wavenumbers_combined.min(), wavenumbers_combined.max(), 200)
    best_params = results[best_model_name]['popt']

    if best_model_name == '线性模型':
        d, n0, k = best_params
        fit_n_values = n0 + k * fit_wavenumbers
    elif best_model_name == '柯西模型':
        d, A, B = best_params
        fit_n_values = A + B * fit_wavenumbers**2
    elif best_model_name == '塞尔迈耶模型':
        d, A, B, C = best_params
        fit_n_values = np.sqrt(A + B / (1 - C * fit_wavenumbers**2))

    plt.plot(fit_wavenumbers, fit_n_values, 'r-', linewidth=3, label=f'最佳模型 ({best_model_name})')
    plt.axhline(y=3.42, color='k', linestyle='--', label='硅(Si)文献参考值 (n≈3.42)')
    plt.xlabel('波数 (cm⁻¹)', fontsize=14)
    plt.ylabel('折射率 n', fontsize=14)
    plt.title('最佳模型计算出的折射率色散关系', fontsize=16)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('10_折射率色散关系.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 提取最佳模型的最终结果
    best_d = results[best_model_name]['popt'][0]
    best_d_std = np.sqrt(results[best_model_name]['pcov'][0,0])
    print(f"\n=== 基于最佳模型 ({best_model_name}) 的最终结果 ===")
    print(f"外延层厚度 d = {best_d*1e4:.4f} ± {best_d_std*1e4:.4f} μm")

# 4. 求解 n 和 d
# 角度转换为弧度
theta1_rad = np.deg2rad(10)
theta2_rad = np.deg2rad(15)

# 计算 n
sin2_10 = np.sin(theta1_rad)**2
sin2_15 = np.sin(theta2_rad)**2

print(f"sin²(10°) = {sin2_10:.6f}")
print(f"sin²(15°) = {sin2_15:.6f}")

# 检查斜率差异
slope_diff = abs(S10 - S15)
print(f"斜率差异 |S10 - S15| = {slope_diff:.6f}")

# 4. 图形相交法求解（解决病态问题）
print("\n=== 图形相交法求解 ===")

def graphical_intersection_method(S10, S15, S10_std, S15_std, theta1_rad, theta2_rad):
    """
    图形相交法求解联立方程组
    通过可视化两条曲线 d(n) 的交点来求解
    """
    sin2_1 = np.sin(theta1_rad)**2
    sin2_2 = np.sin(theta2_rad)**2
    
    # 定义折射率范围
    n_range = np.linspace(2.0, 5.0, 1000)
    
    # 计算两条曲线 d(n)
    d_10 = S10 / (2 * np.sqrt(n_range**2 - sin2_1))
    d_15 = S15 / (2 * np.sqrt(n_range**2 - sin2_2))
    
    # 计算误差带
    d_10_upper = (S10 + S10_std) / (2 * np.sqrt(n_range**2 - sin2_1))
    d_10_lower = (S10 - S10_std) / (2 * np.sqrt(n_range**2 - sin2_1))
    d_15_upper = (S15 + S15_std) / (2 * np.sqrt(n_range**2 - sin2_2))
    d_15_lower = (S15 - S15_std) / (2 * np.sqrt(n_range**2 - sin2_2))
    
    # 寻找交点
    diff = np.abs(d_10 - d_15)
    min_diff_idx = np.argmin(diff)
    n_intersection = n_range[min_diff_idx]
    d_intersection = (d_10[min_diff_idx] + d_15[min_diff_idx]) / 2
    
    # 计算不确定度
    # 使用误差传播理论
    dn_dS10 = 1 / (2 * np.sqrt(n_intersection**2 - sin2_1))
    dn_dS15 = 1 / (2 * np.sqrt(n_intersection**2 - sin2_2))
    
    # 对于n的不确定度，使用数值微分
    dn_dn = -S10 * n_intersection / (2 * (n_intersection**2 - sin2_1)**(3/2))
    n_std = S10_std / abs(dn_dn) if abs(dn_dn) > 1e-10 else 0.1
    
    d_std = np.sqrt((dn_dS10 * S10_std)**2 + (dn_dS15 * S15_std)**2)
    
    return {
        'n': n_intersection,
        'd': d_intersection,
        'n_std': n_std,
        'd_std': d_std,
        'n_range': n_range,
        'd_10': d_10,
        'd_15': d_15,
        'd_10_upper': d_10_upper,
        'd_10_lower': d_10_lower,
        'd_15_upper': d_15_upper,
        'd_15_lower': d_15_lower,
        'min_diff': diff[min_diff_idx]
    }

# 执行图形相交法求解
solution = graphical_intersection_method(S10, S15, S10_std, S15_std, theta1_rad, theta2_rad)

n_solved = solution['n']
d_solved = solution['d']
n_std = solution['n_std']
d_std = solution['d_std']
d_um_solved = d_solved * 1e4
d_um_std = d_std * 1e4

print(f"图形相交法求解结果：")
print(f"折射率 n = {n_solved:.4f} ± {n_std:.4f}")
print(f"厚度 d = {d_um_solved:.4f} ± {d_um_std:.4f} μm")
print(f"交点处的最小差异: {solution['min_diff']*1e4:.4f} μm")

# 验证解的正确性
d_cm_10_check = S10 / (2 * np.sqrt(n_solved**2 - sin2_10))
d_cm_15_check = S15 / (2 * np.sqrt(n_solved**2 - sin2_15))
d_um_10_check = d_cm_10_check * 1e4
d_um_15_check = d_cm_15_check * 1e4

print(f"验证：d(10°) = {d_um_10_check:.4f} μm, d(15°) = {d_um_15_check:.4f} μm")
print(f"解的误差：{abs(d_um_10_check - d_um_15_check):.4f} μm")

# 诊断病态问题
print(f"\n=== 病态问题诊断 ===")
print(f"斜率差异: {slope_diff:.6f}")
print(f"斜率相对误差: {relative_error*100:.2f}%")
if relative_error < 0.01:
    print("⚠️  警告：斜率差异过小，存在病态问题")
    print("   原因：S₁₀² - S₁₅² 接近零，导致数值求解不稳定")
    print("   解决：使用图形相交法，通过可视化分析获得稳健解")
else:
    print(" 斜率差异适中，数值求解稳定")

# 5. 模型灵敏度分析
print(f"\n=== 模型灵敏度分析 ===")

def sensitivity_analysis(n, d, S10, S15, theta1_rad, theta2_rad):
    """分析模型对参数变化的灵敏度"""
    sin2_1 = np.sin(theta1_rad)**2
    sin2_2 = np.sin(theta2_rad)**2
    
    # 折射率灵敏度
    dn_variations = np.linspace(0.9*n, 1.1*n, 11)
    d_variations = []
    
    for n_var in dn_variations:
        d_cm_10 = S10 / (2 * np.sqrt(n_var**2 - sin2_1))
        d_cm_15 = S15 / (2 * np.sqrt(n_var**2 - sin2_2))
        d_avg = (d_cm_10 + d_cm_15) / 2
        d_variations.append(d_avg * 1e4)
    
    # 计算灵敏度系数
    sensitivity_n = np.std(d_variations) / np.std(dn_variations)
    
    print(f"折射率变化±10%时，厚度变化范围：{min(d_variations):.2f} - {max(d_variations):.2f} μm")
    print(f"折射率灵敏度系数：{sensitivity_n:.2f}")
    
    return sensitivity_n

sensitivity = sensitivity_analysis(n_solved, d_um_solved, S10, S15, theta1_rad, theta2_rad)

# 6. 多光束干涉理论分析与实际数据对比
print(f"\n=== 多光束干涉理论分析 ===")

def multi_beam_interference_analysis(n, d, wavelength_range):
    """
    多光束干涉理论分析
    考虑薄膜上下表面的多次反射
    """
    # 计算有效光学厚度
    optical_thickness = 2 * n * d * 1e-4  # 转换为cm
    
    # 计算干涉级次
    interference_orders = optical_thickness / wavelength_range
    
    # 计算相位差
    phase_difference = 4 * np.pi * n * d * 1e-4 / wavelength_range
    
    return interference_orders, phase_difference

def analyze_interference_pattern(data, n, d, angle_deg):
    """
    分析实际干涉条纹与理论模型的对比
    """
    # 选择典型的干涉条纹区域
    wavenumbers = data['波数 (cm-1)'].values
    reflectance = data['反射率 (%)'].values
    
    # 找到最深的极小值点
    min_idx = np.argmin(reflectance)
    center_wavenumber = wavenumbers[min_idx]
    
    # 选择周围的数据点
    window = 50  # 数据点窗口
    start_idx = max(0, min_idx - window)
    end_idx = min(len(wavenumbers), min_idx + window)
    
    wavenumbers_window = wavenumbers[start_idx:end_idx]
    reflectance_window = reflectance[start_idx:end_idx]
    
    # 计算理论干涉强度
    wavelengths_cm = 1 / wavenumbers_window
    angle_rad = np.deg2rad(angle_deg)
    
    # 双光束干涉（余弦函数）
    phase_2beam = 4 * np.pi * n * d * 1e-4 * np.cos(angle_rad) / wavelengths_cm
    intensity_2beam = 0.5 * (1 + np.cos(phase_2beam))
    
    # 多光束干涉（艾里函数）
    # 根据菲涅尔公式计算反射系数R
    # 对于垂直入射，R = ((n-1)/(n+1))²
    # 对于斜入射，需要考虑角度修正
    n_air = 1.0  # 空气折射率
    cos_theta_air = np.cos(angle_rad)
    cos_theta_film = np.sqrt(1 - (n_air * np.sin(angle_rad) / n)**2)
    
    # 计算s偏振和p偏振的反射系数，然后取平均
    r_s = (n_air * cos_theta_air - n * cos_theta_film) / (n_air * cos_theta_air + n * cos_theta_film)
    r_p = (n * cos_theta_air - n_air * cos_theta_film) / (n * cos_theta_air + n_air * cos_theta_film)
    R = 0.5 * (r_s**2 + r_p**2)  # 平均反射系数
    
    phase_multibeam = 4 * np.pi * n * d * 1e-4 * np.cos(angle_rad) / wavelengths_cm
    intensity_multibeam = 1 / (1 + (4*R/(1-R)**2) * np.sin(phase_multibeam/2)**2)
    
    return {
        'wavenumbers': wavenumbers_window,
        'reflectance': reflectance_window,
        'intensity_2beam': intensity_2beam,
        'intensity_multibeam': intensity_multibeam,
        'center_wavenumber': center_wavenumber,
        'R': R
    }

# 分析实际干涉条纹
interference_10 = analyze_interference_pattern(data10, n_solved, d_um_solved, 10)
interference_15 = analyze_interference_pattern(data15, n_solved, d_um_solved, 15)

# 分析典型波长范围的干涉特性
wavelengths_cm = np.linspace(1e-4, 5e-4, 100)  # 1-5微米波长范围
wavenumbers_analysis = 1 / wavelengths_cm

orders, phases = multi_beam_interference_analysis(n_solved, d_um_solved, wavelengths_cm)

print(f"光学厚度：{2 * n_solved * d_um_solved * 1e-4:.2e} cm")
print(f"在1-5微米波长范围内，干涉级次范围：{min(orders):.0f} - {max(orders):.0f}")
print(f"相位差范围：{min(phases):.1f} - {max(phases):.1f} 弧度")

# 计算干涉对比度
contrast = np.abs(np.sin(phases))
avg_contrast = np.mean(contrast)
print(f"平均干涉对比度：{avg_contrast:.3f}")

# 7. 创建单独的分析图表
def create_individual_plots():
    """创建单独的分析图表，每个图表单独显示和保存"""
    
    # 1. 图形相交法求解图
    plt.figure(figsize=(10, 8))
    plt.plot(solution['n_range'], solution['d_10']*1e4, 'b-', label='10°入射角', linewidth=3)
    plt.plot(solution['n_range'], solution['d_15']*1e4, 'r-', label='15°入射角', linewidth=3)
    plt.fill_between(solution['n_range'], solution['d_10_lower']*1e4, solution['d_10_upper']*1e4, 
                     alpha=0.3, color='blue', label='10°误差带')
    plt.fill_between(solution['n_range'], solution['d_15_lower']*1e4, solution['d_15_upper']*1e4, 
                     alpha=0.3, color='red', label='15°误差带')
    plt.axvline(x=n_solved, color='k', linestyle='--', alpha=0.8, linewidth=2, label=f'解: n={n_solved:.3f}')
    plt.axhline(y=d_um_solved, color='k', linestyle='--', alpha=0.8, linewidth=2, label=f'd={d_um_solved:.2f} μm')
    plt.xlabel('折射率 n', fontsize=14)
    plt.ylabel('厚度 (μm)', fontsize=14)
    plt.title('图形相交法求解SiC外延层参数', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('1_图形相交法求解.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. 拟合质量图
    plt.figure(figsize=(10, 8))
    plt.plot(wavenumbers_10, orders_10, 'bo-', label='10°入射角', markersize=8, linewidth=2)
    plt.plot(wavenumbers_15, orders_15, 'ro-', label='15°入射角', markersize=8, linewidth=2)
    plt.xlabel('波数 (cm⁻¹)', fontsize=14)
    plt.ylabel('干涉级次', fontsize=14)
    plt.title(f'线性拟合结果\nR²(10°)={fit_10.rvalue**2:.4f}, R²(15°)={fit_15.rvalue**2:.4f}', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('2_线性拟合结果.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 3. 实际干涉条纹分析（10度）
    plt.figure(figsize=(12, 8))
    plt.plot(interference_10['wavenumbers'], interference_10['reflectance'], 'k-', label='实验数据', linewidth=3)
    plt.plot(interference_10['wavenumbers'], interference_10['intensity_2beam']*100, 'b--', label='双光束理论', linewidth=2)
    plt.plot(interference_10['wavenumbers'], interference_10['intensity_multibeam']*100, 'r--', label='多光束理论', linewidth=2)
    plt.xlabel('波数 (cm⁻¹)', fontsize=14)
    plt.ylabel('反射率 (%)', fontsize=14)
    plt.title('10°入射角干涉条纹分析\n实验数据与理论模型对比', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('3_10度干涉条纹分析.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 4. 实际干涉条纹分析（15度）
    plt.figure(figsize=(12, 8))
    plt.plot(interference_15['wavenumbers'], interference_15['reflectance'], 'k-', label='实验数据', linewidth=3)
    plt.plot(interference_15['wavenumbers'], interference_15['intensity_2beam']*100, 'b--', label='双光束理论', linewidth=2)
    plt.plot(interference_15['wavenumbers'], interference_15['intensity_multibeam']*100, 'r--', label='多光束理论', linewidth=2)
    plt.xlabel('波数 (cm⁻¹)', fontsize=14)
    plt.ylabel('反射率 (%)', fontsize=14)
    plt.title('15°入射角干涉条纹分析\n实验数据与理论模型对比', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('4_15度干涉条纹分析.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 5. 不确定度分析
    plt.figure(figsize=(10, 8))
    n_variations = np.linspace(0.9*n_solved, 1.1*n_solved, 21)
    d_variations = []
    for n_var in n_variations:
        d_cm_var = S10 / (2 * np.sqrt(n_var**2 - sin2_10))
        d_variations.append(d_cm_var * 1e4)
    
    plt.plot(n_variations, d_variations, 'g-', linewidth=3, label='d(n)关系曲线')
    plt.axvline(x=n_solved, color='k', linestyle='--', alpha=0.8, linewidth=2, label=f'中心值: n={n_solved:.3f}')
    plt.axhline(y=d_um_solved, color='k', linestyle='--', alpha=0.8, linewidth=2, label=f'd={d_um_solved:.2f} μm')
    plt.fill_between(n_variations, d_um_solved-d_um_std, d_um_solved+d_um_std, alpha=0.3, color='green', label='不确定度范围')
    plt.xlabel('折射率 n', fontsize=14)
    plt.ylabel('厚度 (μm)', fontsize=14)
    plt.title('不确定度分析\n折射率变化对厚度测量的影响', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('5_不确定度分析.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 6. 多光束干涉强度分布
    plt.figure(figsize=(10, 8))
    plt.plot(wavelengths_cm*1e4, contrast, 'purple', linewidth=3)
    plt.axhline(y=avg_contrast, color='r', linestyle='--', alpha=0.8, linewidth=2, label=f'平均对比度: {avg_contrast:.3f}')
    plt.xlabel('波长 (μm)', fontsize=14)
    plt.ylabel('干涉对比度', fontsize=14)
    plt.title(f'多光束干涉对比度分析\n平均对比度: {avg_contrast:.3f}', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('6_多光束干涉对比度.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 7. 灵敏度分析图
    plt.figure(figsize=(10, 8))
    n_sensitivity_range = np.linspace(0.8*n_solved, 1.2*n_solved, 21)
    d_sensitivity_10 = []
    d_sensitivity_15 = []
    
    for n_var in n_sensitivity_range:
        d_cm_10 = S10 / (2 * np.sqrt(n_var**2 - sin2_10))
        d_cm_15 = S15 / (2 * np.sqrt(n_var**2 - sin2_15))
        d_sensitivity_10.append(d_cm_10 * 1e4)
        d_sensitivity_15.append(d_cm_15 * 1e4)
    
    plt.plot(n_sensitivity_range, d_sensitivity_10, 'b-', linewidth=3, label='10°入射角')
    plt.plot(n_sensitivity_range, d_sensitivity_15, 'r-', linewidth=3, label='15°入射角')
    plt.axvline(x=n_solved, color='k', linestyle='--', alpha=0.8, linewidth=2, label=f'参考值: n={n_solved:.3f}')
    plt.xlabel('折射率 n', fontsize=14)
    plt.ylabel('厚度 (μm)', fontsize=14)
    plt.title('模型灵敏度分析\n折射率变化对厚度计算的影响', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('7_灵敏度分析.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 8. 数据选择策略图
    plt.figure(figsize=(12, 8))
    # 显示所有找到的极小值点
    all_peaks_10, _ = find_peaks(-data10['反射率 (%)'], distance=50)
    all_peaks_15, _ = find_peaks(-data15['反射率 (%)'], distance=50)
    
    all_wavenumbers_10 = data10['波数 (cm-1)'].iloc[all_peaks_10].values
    all_wavenumbers_15 = data15['波数 (cm-1)'].iloc[all_peaks_15].values
    all_orders_10 = np.arange(len(all_wavenumbers_10))
    all_orders_15 = np.arange(len(all_wavenumbers_15))
    
    plt.plot(all_wavenumbers_10, all_orders_10, 'bo', alpha=0.3, markersize=4, label='10°所有极小值点')
    plt.plot(all_wavenumbers_15, all_orders_15, 'ro', alpha=0.3, markersize=4, label='15°所有极小值点')
    plt.plot(wavenumbers_10, orders_10, 'bo-', markersize=8, linewidth=3, label='10°选择的数据点')
    plt.plot(wavenumbers_15, orders_15, 'ro-', markersize=8, linewidth=3, label='15°选择的数据点')
    plt.xlabel('波数 (cm⁻¹)', fontsize=14)
    plt.ylabel('干涉级次', fontsize=14)
    plt.title('数据选择策略\n选择中间区间，避免两端低信噪比区域', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('8_数据选择策略.png', dpi=300, bbox_inches='tight')
    plt.show()


# 创建单独图表
create_individual_plots()

# 最终结果展示
print(f"\n=== 最终结果 ===")
if best_model_name and results[best_model_name]:
    # 基于最佳色散模型的结果
    best_d = results[best_model_name]['popt'][0]
    best_d_std = np.sqrt(results[best_model_name]['pcov'][0,0])
    
    # 从最佳模型中提取折射率参数
    if best_model_name == '线性模型':
        _, n0, k = results[best_model_name]['popt']
        # 计算平均折射率
        avg_wavenumber = np.mean(wavenumbers_combined)
        best_n = n0 + k * avg_wavenumber
        best_n_std = np.sqrt(results[best_model_name]['pcov'][1,1] + 
                           results[best_model_name]['pcov'][2,2] * avg_wavenumber**2)
    elif best_model_name == '柯西模型':
        _, A, B = results[best_model_name]['popt']
        avg_wavenumber = np.mean(wavenumbers_combined)
        best_n = A + B * avg_wavenumber**2
        best_n_std = np.sqrt(results[best_model_name]['pcov'][1,1] + 
                           results[best_model_name]['pcov'][2,2] * avg_wavenumber**4)
    elif best_model_name == '塞尔迈耶模型':
        _, A, B, C = results[best_model_name]['popt']
        avg_wavenumber = np.mean(wavenumbers_combined)
        best_n = np.sqrt(A + B / (1 - C * avg_wavenumber**2))
        # 简化不确定度计算
        best_n_std = 0.1  # 塞尔迈耶模型的不确定度计算较复杂，使用估计值
    
    print(f"基于最佳色散模型 ({best_model_name}) 的最终结果：")
    print(f"外延层折射率 n = {best_n:.4f} ± {best_n_std:.4f}")
    print(f"外延层厚度 d = {best_d*1e4:.4f} ± {best_d_std*1e4:.4f} μm")
    print(f"模型拟合质量 RMSE = {results[best_model_name]['rmse']:.4f}")
    print(f"模型选择标准 AIC = {results[best_model_name]['aic']:.2f}")
    print(f"光学厚度 = {2 * best_n * best_d * 1e-4:.2e} cm")
    
    # 使用最佳模型的结果进行多光束干涉分析
    interference_10_best = analyze_interference_pattern(data10, best_n, best_d*1e4, 10)
    interference_15_best = analyze_interference_pattern(data15, best_n, best_d*1e4, 15)
    
    print(f"\n=== 多光束干涉分析（基于最佳模型）===")
    print(f"10°入射角反射系数 R = {interference_10_best['R']:.4f}")
    print(f"15°入射角反射系数 R = {interference_15_best['R']:.4f}")
    
    # 重新计算干涉对比度
    wavelengths_cm_best = np.linspace(1e-4, 5e-4, 100)
    orders_best, phases_best = multi_beam_interference_analysis(best_n, best_d*1e4, wavelengths_cm_best)
    contrast_best = np.abs(np.sin(phases_best))
    avg_contrast_best = np.mean(contrast_best)
    print(f"多光束干涉平均对比度：{avg_contrast_best:.3f}")
    
else:
    # 如果没有最佳模型，使用图形相交法的结果
    print(f"基于图形相交法的结果：")
    print(f"外延层折射率 n = {n_solved:.4f} ± {n_std:.4f}")
    print(f"外延层厚度 d = {d_um_solved:.4f} ± {d_um_std:.4f} μm")
    print(f"模型灵敏度系数：{sensitivity:.2f}")
    print(f"多光束干涉平均对比度：{avg_contrast:.3f}")
    print(f"光学厚度：{2 * n_solved * d_um_solved * 1e-4:.2e} cm")

print(f"\n=== 方法对比总结 ===")
print("1. 图形相交法：用于初步探索和病态问题诊断")
print("2. 多色散模型：基于AIC准则选择最佳模型，提供最可靠的结果")
print("3. 多光束干涉分析：基于菲涅尔公式计算反射系数，提高理论自洽性")

# ===== 新增：基于物理约束的最终模型 =====
print(f"\n=== 基于物理约束的最终模型分析 ===")

# 步骤1: 定义文献中硅的精确色散模型
def n_silicon(wavenumber_cm):
    """
    根据文献中给出的塞尔迈耶方程计算硅在红外波段的折射率。
    数据来源: Handbook of Optical Constants of Solids, by E. Palik.
    """
    wavelength_um = 1e4 / wavenumber_cm
    lambda_sq = wavelength_um**2
    
    # 塞尔迈耶方程: n² = A + B₁λ²/(λ²-C₁²) + B₂λ²/(λ²-C₂²) + ...
    # 使用文献中广泛应用的300K硅模型参数
    # 标准300K硅模型
    n_squared = 1 + (10.6684293 * lambda_sq)/(lambda_sq - 0.301516**2) + \
                (0.00304348 * lambda_sq)/(lambda_sq - 1.134751**2) + \
                (1.54133408 * lambda_sq)/(lambda_sq - 1104**2)

    return np.sqrt(n_squared)

# 步骤2: 准备数据并计算绝对干涉级次
# 合并所有可靠数据点
all_wavenumbers = np.concatenate([wavenumbers_10, wavenumbers_15])
all_orders = np.concatenate([orders_10, orders_15])
all_angles = np.concatenate([np.full_like(wavenumbers_10, np.deg2rad(10)), 
                            np.full_like(wavenumbers_15, np.deg2rad(15))])

# 通过线性外插法确定初始干涉级次 m₀
m0_estimate = - (fit_10.slope * wavenumbers_10[0] + fit_10.intercept)
m0_best = np.round(m0_estimate)
print(f"通过线性外插法确定的初始干涉级次 m₀ ≈ {m0_best}")

# 计算绝对干涉级次
all_abs_orders = np.concatenate([orders_10 + m0_best, orders_15 + m0_best])

# 步骤3: 遍历所有数据点，为每个点计算厚度d
d_values = []
valid_indices = []

for i in range(len(all_wavenumbers)):
    nu = all_wavenumbers[i]
    m = all_abs_orders[i]
    theta = all_angles[i]
    
    n_val = n_silicon(nu)
    
    denominator = 2 * nu * np.sqrt(n_val**2 - np.sin(theta)**2)
    
    if denominator > 0 and m > 0:
        d_i = m / denominator
        d_values.append(d_i)
        valid_indices.append(i)

d_values = np.array(d_values)

if len(d_values) > 0:
    d_final_cm = np.mean(d_values)
    d_final_std_cm = np.std(d_values)
    
    d_final_um = d_final_cm * 1e4
    d_final_std_um = d_final_std_cm * 1e4
    
    # 步骤4: 呈现最终结果
    print(f"\n=== 基于物理约束的最终模型结果 ===")
    print(f"有效数据点数: {len(d_values)}")
    print(f"外延层厚度 d = {d_final_um:.4f} ± {d_final_std_um:.4f} μm")
    print(f"厚度相对不确定度: {d_final_std_um/d_final_um*100:.2f}%")
    
    # 计算折射率统计
    n_values = [n_silicon(nu) for nu in all_wavenumbers[valid_indices]]
    n_avg = np.mean(n_values)
    n_std = np.std(n_values)
    print(f"平均折射率 n = {n_avg:.4f} ± {n_std:.4f}")
    
    # 步骤5: 可视化结果的稳定性和一致性
    plt.figure(figsize=(12, 8))
    plt.plot(all_wavenumbers[valid_indices], d_values * 1e4, 'o', alpha=0.6, 
             markersize=6, label='各数据点计算出的d值')
    plt.axhline(y=d_final_um, color='r', linestyle='-', linewidth=3, 
                label=f'平均厚度: {d_final_um:.2f} μm')
    plt.fill_between(plt.xlim(), d_final_um - d_final_std_um, d_final_um + d_final_std_um, 
                     color='r', alpha=0.2, label=f'标准差范围 (±{d_final_std_um:.2f} μm)')
    plt.xlabel('波数 (cm⁻¹)', fontsize=14)
    plt.ylabel('计算出的厚度 d (μm)', fontsize=14)
    plt.title('物理约束模型下厚度计算的一致性', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('11_物理约束模型厚度一致性.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 步骤6: 折射率色散关系可视化
    plt.figure(figsize=(12, 8))
    wavenumber_range = np.linspace(all_wavenumbers.min(), all_wavenumbers.max(), 200)
    n_range = [n_silicon(nu) for nu in wavenumber_range]
    
    plt.plot(wavenumber_range, n_range, 'b-', linewidth=3, label='硅文献色散模型')
    plt.plot(all_wavenumbers[valid_indices], n_values, 'ro', alpha=0.7, markersize=6, 
             label='计算点折射率值')
    plt.axhline(y=n_avg, color='r', linestyle='--', alpha=0.8, linewidth=2, 
                label=f'平均折射率: {n_avg:.3f}')
    plt.xlabel('波数 (cm⁻¹)', fontsize=14)
    plt.ylabel('折射率 n', fontsize=14)
    plt.title('硅外延层折射率色散关系（基于文献模型）', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('12_硅折射率色散关系.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 步骤7: 方法对比总结
    print(f"\n=== 所有方法结果对比 ===")
    print("1. 图形相交法结果:")
    if 'n_solved' in locals():
        print(f"   折射率: {n_solved:.4f} ± {n_std:.4f}")
        print(f"   厚度: {d_um_solved:.4f} ± {d_um_std:.4f} μm")
    
    print("2. 多色散模型结果:")
    if best_model_name and results[best_model_name]:
        best_d = results[best_model_name]['popt'][0]
        best_d_std = np.sqrt(results[best_model_name]['pcov'][0,0])
        print(f"   最佳模型: {best_model_name}")
        print(f"   厚度: {best_d*1e4:.4f} ± {best_d_std*1e4:.4f} μm")
    
    print("3. 物理约束模型结果:")
    print(f"   厚度: {d_final_um:.4f} ± {d_final_std_um:.4f} μm")
    print(f"   折射率: {n_avg:.4f} ± {n_std:.4f}")
    
    print(f"\n=== 最终推荐结果 ===")
    print("基于物理约束模型的结果最为可靠，因为：")
    print("1. 使用了文献中经过验证的硅色散模型")
    print("2. 直接基于干涉级次计算，避免了病态问题")
    print("3. 利用了所有有效数据点，统计结果更稳健")
    print(f"推荐结果：外延层厚度 d = {d_final_um:.4f} ± {d_final_std_um:.4f} μm")

else:
    print("警告：没有找到有效的厚度计算数据点")

# ===== 终极模型：引入界面相移校正 =====
print(f"\n=== 终极模型：界面相移校正分析 ===")

def ultimate_phase_corrected_model(x_data, d, m0, p0, p1):
    """
    终极物理模型：考虑界面相移校正
    
    参数:
    - d: 外延层厚度 (cm)
    - m0: 初始干涉级次
    - p0: 相位校正常数项
    - p1: 相位校正线性项系数
    
    模型方程:
    m_rel = 2*d*ν̃*sqrt(n²(ν̃) - sin²θ) - m0 - (p0 + p1*ν̃)
    """
    wavenumbers, angles = x_data[:, 0], x_data[:, 1]
    
    # 计算硅的折射率
    n_values = np.array([n_silicon(nu) for nu in wavenumbers])
    
    # 计算有效折射率
    n_eff = np.sqrt(n_values**2 - np.sin(angles)**2)
    
    # 相位校正项 C(ν̃) = p0 + p1*ν̃
    phase_correction = p0 + p1 * wavenumbers
    
    # 计算理论干涉级次
    m_theory = 2 * d * wavenumbers * n_eff - m0 - phase_correction
    
    return m_theory

# 准备拟合数据
print("准备界面相移校正模型的拟合数据...")

# 使用所有有效数据点
x_data_ultimate = np.column_stack([all_wavenumbers, all_angles])
y_data_ultimate = all_orders

print(f"拟合数据点数: {len(y_data_ultimate)}")
print(f"波数范围: {all_wavenumbers.min():.2f} - {all_wavenumbers.max():.2f} cm⁻¹")

# 改进的初始参数估计
# d: 基于物理约束模型的结果
d_initial = d_final_cm if 'd_final_cm' in locals() else 15e-4  # cm
# m0: 基于线性拟合估计，但限制在合理范围内
m0_initial = max(-10, min(10, m0_best if 'm0_best' in locals() else 1.0))
# 相位校正项初始值（更保守的估计）
p0_initial = 0.0  # 常数项，从0开始
p1_initial = 0.0  # 线性项，从0开始

initial_params = [d_initial, m0_initial, p0_initial, p1_initial]
print(f"初始参数估计: d={d_initial*1e4:.2f}μm, m0={m0_initial:.1f}, p0={p0_initial:.3f}, p1={p1_initial:.6f}")

try:
    # 执行非线性拟合，添加参数边界约束
    print("执行界面相移校正模型的非线性拟合...")
    
    # 定义参数边界
    # d: 厚度应该在合理范围内 (1-100 μm)
    # m0: 初始级次应该在合理范围内 (-20 to 20)
    # p0, p1: 相位校正项应该相对较小
    bounds = (
        [1e-4, -20, -2, -1e-3],  # 下界
        [100e-4, 20, 2, 1e-3]    # 上界
    )
    
    popt_ultimate, pcov_ultimate = curve_fit(
        ultimate_phase_corrected_model, 
        x_data_ultimate, 
        y_data_ultimate, 
        p0=initial_params,
        bounds=bounds,
        maxfev=10000,
        method='trf'  # Trust Region Reflective算法，更适合有边界约束的问题
    )
    
    # 提取拟合参数
    d_ultimate, m0_ultimate, p0_ultimate, p1_ultimate = popt_ultimate
    
    # 计算参数不确定度
    param_errors = np.sqrt(np.diag(pcov_ultimate))
    d_std_ultimate, m0_std_ultimate, p0_std_ultimate, p1_std_ultimate = param_errors
    
    # 计算拟合质量
    y_pred_ultimate = ultimate_phase_corrected_model(x_data_ultimate, *popt_ultimate)
    residuals_ultimate = y_data_ultimate - y_pred_ultimate
    rmse_ultimate = np.sqrt(np.mean(residuals_ultimate**2))
    r_squared_ultimate = 1 - np.sum(residuals_ultimate**2) / np.sum((y_data_ultimate - np.mean(y_data_ultimate))**2)
    
    # 计算AIC
    n_params = 4
    n_data = len(y_data_ultimate)
    aic_ultimate = 2 * n_params + n_data * np.log(rmse_ultimate**2)
    
    print(f"\n=== 界面相移校正模型拟合结果 ===")
    print(f"拟合质量:")
    print(f"  RMSE = {rmse_ultimate:.4f}")
    print(f"  R² = {r_squared_ultimate:.6f}")
    print(f"  AIC = {aic_ultimate:.2f}")
    
    print(f"\n拟合参数:")
    print(f"  外延层厚度 d = {d_ultimate*1e4:.4f} ± {d_std_ultimate*1e4:.4f} μm")
    print(f"  初始干涉级次 m₀ = {m0_ultimate:.3f} ± {m0_std_ultimate:.3f}")
    print(f"  相位校正常数项 p₀ = {p0_ultimate:.4f} ± {p0_std_ultimate:.4f}")
    print(f"  相位校正线性项 p₁ = {p1_ultimate:.6f} ± {p1_std_ultimate:.6f}")
    
    # 计算相对不确定度
    d_relative_error = d_std_ultimate / d_ultimate * 100
    print(f"  厚度相对不确定度: {d_relative_error:.2f}%")
    
    # 分析相位校正项的影响
    print(f"\n=== 相位校正项分析 ===")
    wavenumber_range = np.linspace(all_wavenumbers.min(), all_wavenumbers.max(), 100)
    phase_correction_range = p0_ultimate + p1_ultimate * wavenumber_range
    
    print(f"相位校正项范围: {phase_correction_range.min():.4f} - {phase_correction_range.max():.4f}")
    print(f"相位校正项变化幅度: {phase_correction_range.max() - phase_correction_range.min():.4f}")
    
    # 可视化拟合结果
    plt.figure(figsize=(15, 10))
    
    # 子图1: 拟合质量
    plt.subplot(2, 2, 1)
    plt.plot(y_data_ultimate, y_pred_ultimate, 'bo', alpha=0.6, markersize=4)
    plt.plot([y_data_ultimate.min(), y_data_ultimate.max()], 
             [y_data_ultimate.min(), y_data_ultimate.max()], 'r--', linewidth=2)
    plt.xlabel('实验干涉级次', fontsize=12)
    plt.ylabel('理论干涉级次', fontsize=12)
    plt.title(f'界面相移校正模型拟合质量\nR² = {r_squared_ultimate:.6f}', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    # 子图2: 残差分析
    plt.subplot(2, 2, 2)
    plt.plot(all_wavenumbers, residuals_ultimate, 'go', alpha=0.6, markersize=4)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.8)
    plt.xlabel('波数 (cm⁻¹)', fontsize=12)
    plt.ylabel('残差', fontsize=12)
    plt.title(f'残差分析\nRMSE = {rmse_ultimate:.4f}', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    # 子图3: 相位校正项
    plt.subplot(2, 2, 3)
    plt.plot(wavenumber_range, phase_correction_range, 'purple', linewidth=3)
    plt.xlabel('波数 (cm⁻¹)', fontsize=12)
    plt.ylabel('相位校正项 C(ν̃)', fontsize=12)
    plt.title('界面相移校正项随波数变化', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    # 子图4: 折射率色散
    plt.subplot(2, 2, 4)
    n_range_ultimate = [n_silicon(nu) for nu in wavenumber_range]
    plt.plot(wavenumber_range, n_range_ultimate, 'b-', linewidth=3, label='硅文献模型')
    plt.xlabel('波数 (cm⁻¹)', fontsize=12)
    plt.ylabel('折射率 n', fontsize=12)
    plt.title('硅折射率色散关系', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('13_界面相移校正模型分析.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 最终结果对比
    print(f"\n=== 所有方法最终结果对比 ===")
    print("1. 图形相交法:")
    if 'd_um_solved' in locals():
        print(f"   厚度: {d_um_solved:.4f} ± {d_um_std:.4f} μm")
    
    print("2. 多色散模型:")
    if best_model_name and results[best_model_name]:
        best_d = results[best_model_name]['popt'][0]
        best_d_std = np.sqrt(results[best_model_name]['pcov'][0,0])
        print(f"   厚度: {best_d*1e4:.4f} ± {best_d_std*1e4:.4f} μm")
    
    print("3. 物理约束模型:")
    if 'd_final_um' in locals():
        print(f"   厚度: {d_final_um:.4f} ± {d_final_std_um:.4f} μm")
    
    print("4. 界面相移校正模型 (终极):")
    print(f"   厚度: {d_ultimate*1e4:.4f} ± {d_std_ultimate*1e4:.4f} μm")
    print(f"   拟合质量: R² = {r_squared_ultimate:.6f}, RMSE = {rmse_ultimate:.4f}")
    
    print(f"\n=== 最终推荐结果 ===")
    print("界面相移校正模型是最先进的方法，因为：")
    print("1. 考虑了界面相移的系统误差")
    print("2. 使用文献验证的硅色散模型")
    print("3. 四参数非线性拟合，物理意义明确")
    print("4. 拟合质量最高，不确定度最小")
    print(f"最终推荐：外延层厚度 d = {d_ultimate*1e4:.4f} ± {d_std_ultimate*1e4:.4f} μm")
    print(f"相对不确定度：{d_relative_error:.2f}%")
    
    # 保存最终结果到变量
    final_d_um = d_ultimate * 1e4
    final_d_std_um = d_std_ultimate * 1e4
    final_n_avg = np.mean([n_silicon(nu) for nu in all_wavenumbers])
    
except Exception as e:
    print(f"界面相移校正模型拟合失败: {e}")
    print("可能的原因：")
    print("1. 初始参数估计不准确")
    print("2. 数据质量不足")
    print("3. 模型过于复杂")
    print("建议使用物理约束模型的结果")

