import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.optimize import curve_fit
from scipy.stats import linregress
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=== 碳化硅外延层厚度测量分析 ===")
print("问题3：多光束干涉分析与硅外延层厚度计算")

# 1. 读取数据
try:
    data10 = pd.read_excel("附件3.xlsx")
    data15 = pd.read_excel("附件4.xlsx")
    print(f" 成功读取数据文件")
    print(f"  附件3 (10°): {data10.shape[0]} 个数据点")
    print(f"  附件4 (15°): {data15.shape[0]} 个数据点")
except Exception as e:
    print(f"✗ 读取数据失败: {e}")
    exit()

# 2. 数据预览
print(f"\n=== 数据预览 ===")
print("10°入射角数据前5行：")
print(data10.head())
print("\n15°入射角数据前5行：")
print(data15.head())

# 3. 多光束干涉理论分析
print(f"\n=== 多光束干涉理论分析 ===")

def multi_beam_theory():
    """多光束干涉理论推导"""
    print("1. 多光束干涉必要条件：")
    print("   - 外延层上下表面平行")
    print("   - 相干光源照射")
    print("   - 外延层与衬底折射率差异显著")
    print("   - 薄膜厚度与光波长可比拟")
    
    print("\n2. 干涉条件公式：")
    print("   2nd·cos(θ₂) = mλ  (建设性干涉)")
    print("   2nd·cos(θ₂) = (m+1/2)λ  (破坏性干涉)")
    print("   其中：n为外延层折射率，d为厚度，θ₂为折射角，m为干涉级次")
    
    print("\n3. 多光束干涉对厚度计算精度的影响：")
    print("   - 增强干涉条纹对比度")
    print("   - 提高极值点位置精度")
    print("   - 但增加了理论模型的复杂性")

multi_beam_theory()

# 4. 寻找干涉极小值点
print(f"\n=== 干涉极小值点检测 ===")

def find_interference_minima(data, angle, min_distance=50):
    """寻找干涉条纹的极小值点"""
    wavenumbers = data['波数 (cm-1)'].values
    reflectance = data['反射率 (%)'].values
    
    # 寻找极小值点（反射率最低的点）
    peaks_indices, properties = find_peaks(-reflectance, distance=min_distance, prominence=1)
    
    return wavenumbers[peaks_indices], reflectance[peaks_indices], peaks_indices

# 检测两个角度的极小值点
wn_10, ref_10, idx_10 = find_interference_minima(data10, 10)
wn_15, ref_15, idx_15 = find_interference_minima(data15, 15)

print(f"10°入射角找到 {len(wn_10)} 个干涉极小值点")
print(f"15°入射角找到 {len(wn_15)} 个干涉极小值点")

# 5. 选择稳定的数据区间
print(f"\n=== 数据选择策略 ===")

def select_stable_data(wavenumbers, start_ratio=0.2, end_ratio=0.8, max_points=40):
    """选择稳定的数据区间，避免边界效应"""
    total_points = len(wavenumbers)
    start_idx = int(total_points * start_ratio)
    end_idx = int(total_points * end_ratio)
    
    # 限制最大点数
    if end_idx - start_idx > max_points:
        end_idx = start_idx + max_points
    
    return wavenumbers[start_idx:end_idx], start_idx, end_idx

# 为两个角度选择稳定数据
wn_10_stable, s1, e1 = select_stable_data(wn_10)
wn_15_stable, s2, e2 = select_stable_data(wn_15)

# 确保两个角度使用相同数量的点
n_points = min(len(wn_10_stable), len(wn_15_stable))
wn_10_final = wn_10_stable[:n_points]
wn_15_final = wn_15_stable[:n_points]

print(f"选择的数据点数: {n_points}")
print(f"10°波数范围: {wn_10_final[0]:.1f} - {wn_10_final[-1]:.1f} cm⁻¹")
print(f"15°波数范围: {wn_15_final[0]:.1f} - {wn_15_final[-1]:.1f} cm⁻¹")

# 6. 线性拟合分析
print(f"\n=== 线性拟合分析 ===")

# 干涉级次（相对）
orders_10 = np.arange(len(wn_10_final))
orders_15 = np.arange(len(wn_15_final))

# 线性拟合
fit_10 = linregress(wn_10_final, orders_10)
fit_15 = linregress(wn_15_final, orders_15)

print(f"10°入射角拟合:")
print(f"  斜率 S₁₀ = {fit_10.slope:.6f} ± {fit_10.stderr:.6f}")
print(f"  R² = {fit_10.rvalue**2:.6f}")

print(f"15°入射角拟合:")
print(f"  斜率 S₁₅ = {fit_15.slope:.6f} ± {fit_15.stderr:.6f}")
print(f"  R² = {fit_15.rvalue**2:.6f}")

# 斜率差异分析
slope_diff = abs(fit_10.slope - fit_15.slope)
slope_avg = (fit_10.slope + fit_15.slope) / 2
relative_error = slope_diff / slope_avg

print(f"\n斜率差异分析:")
print(f"  |S₁₀ - S₁₅| = {slope_diff:.6f}")
print(f"  相对误差 = {relative_error:.4f} ({relative_error*100:.2f}%)")

# 7. 多光束干涉判断
print(f"\n=== 多光束干涉判断 ===")

def analyze_multi_beam_interference(data, wavenumbers, angle_deg):
    """分析是否存在多光束干涉"""
    # 计算干涉条纹的对比度
    reflectance = data['反射率 (%)'].values
    
    # 寻找极大值和极小值
    max_peaks, _ = find_peaks(reflectance, distance=30, prominence=1)
    min_peaks, _ = find_peaks(-reflectance, distance=30, prominence=1)
    
    if len(max_peaks) > 0 and len(min_peaks) > 0:
        max_values = reflectance[max_peaks]
        min_values = reflectance[min_peaks]
        
        # 计算对比度 V = (Imax - Imin)/(Imax + Imin)
        avg_max = np.mean(max_values)
        avg_min = np.mean(min_values)
        contrast = (avg_max - avg_min) / (avg_max + avg_min)
        
        return contrast, len(max_peaks), len(min_peaks), avg_max, avg_min
    else:
        return 0, 0, 0, 0, 0

# 分析两个角度的干涉特性
contrast_10, n_max_10, n_min_10, max_10, min_10 = analyze_multi_beam_interference(data10, wn_10_final, 10)
contrast_15, n_max_15, n_min_15, max_15, min_15 = analyze_multi_beam_interference(data15, wn_15_final, 15)

print(f"10°入射角干涉分析:")
print(f"  干涉对比度 V = {contrast_10:.3f}")
print(f"  极大值点数: {n_max_10}, 平均值: {max_10:.1f}%")
print(f"  极小值点数: {n_min_10}, 平均值: {min_10:.1f}%")

print(f"15°入射角干涉分析:")
print(f"  干涉对比度 V = {contrast_15:.3f}")
print(f"  极大值点数: {n_max_15}, 平均值: {max_15:.1f}%")
print(f"  极小值点数: {n_min_15}, 平均值: {min_15:.1f}%")

# 多光束干涉判断标准
print(f"\n多光束干涉判断:")
if contrast_10 > 0.3 and contrast_15 > 0.3:
    print(" 存在明显的多光束干涉现象")
    print("  - 干涉对比度较高 (>0.3)")
    print("  - 条纹清晰，极值点明显")
else:
    print("? 多光束干涉不明显或数据质量有限")

# 8. 建立数学模型
print(f"\n=== 硅外延层厚度计算模型 ===")

def thickness_calculation_model():
    """建立厚度计算的数学模型"""
    
    print("数学模型推导:")
    print("1. 基本干涉条件:")
    print("   2nd·cos(θ₂) = mλ")
    print("   其中 cos(θ₂) = √(n² - sin²θ₁)")
    
    print("\n2. 波数表示:")
    print("   ν̃ = 1/λ, 则 2nd·√(n² - sin²θ) = m/ν̃")
    
    print("\n3. 线性关系:")
    print("   m = 2nd·ν̃·√(n² - sin²θ)")
    print("   对于连续的极小值点，Δm = 1")
    
    print("\n4. 斜率关系:")
    print("   S = dm/dν̃ = 2d·√(n² - sin²θ)")
    
    print("\n5. 联立方程求解:")
    print("   S₁₀ = 2d·√(n² - sin²10°)")
    print("   S₁₅ = 2d·√(n² - sin²15°)")

thickness_calculation_model()

# 9. 求解折射率和厚度
print(f"\n=== 求解折射率和厚度 ===")

def solve_n_and_d(S10, S15, theta1_deg, theta2_deg):
    """求解折射率n和厚度d"""
    
    # 角度转换为弧度
    theta1_rad = np.deg2rad(theta1_deg)
    theta2_rad = np.deg2rad(theta2_deg)
    
    sin2_theta1 = np.sin(theta1_rad)**2
    sin2_theta2 = np.sin(theta2_rad)**2
    
    print(f"sin²({theta1_deg}°) = {sin2_theta1:.6f}")
    print(f"sin²({theta2_deg}°) = {sin2_theta2:.6f}")
    
    # 求解折射率n
    # 从方程组: S₁² - S₂² = 4d²(sin²θ₂ - sin²θ₁)
    numerator = S10**2 - S15**2
    denominator = 4 * (sin2_theta2 - sin2_theta1)
    
    if abs(denominator) < 1e-10:
        print("⚠️ 警告: 分母接近零，存在数值不稳定问题")
        return None, None, None, None
    
    d_squared = numerator / denominator
    
    if d_squared <= 0:
        print("⚠️ 警告: d²计算结果为负值，检查数据或方法")
        return None, None, None, None
    
    d = np.sqrt(d_squared)
    
    # 求解折射率n
    n_squared = (S10 / (2 * d))**2 + sin2_theta1
    
    if n_squared <= 1:
        print("⚠️ 警告: n²计算结果≤1，不符合物理意义")
        return None, None, None, None
    
    n = np.sqrt(n_squared)
    
    # 验证解的一致性
    d_check_1 = S10 / (2 * np.sqrt(n**2 - sin2_theta1))
    d_check_2 = S15 / (2 * np.sqrt(n**2 - sin2_theta2))
    
    consistency_error = abs(d_check_1 - d_check_2) / d
    
    return n, d, consistency_error, (d_check_1, d_check_2)

# 执行求解
n_solution, d_solution, error, d_checks = solve_n_and_d(fit_10.slope, fit_15.slope, 10, 15)

if n_solution is not None:
    print(f"求解结果:")
    print(f"  折射率 n = {n_solution:.4f}")
    print(f"  厚度 d = {d_solution:.6f} cm = {d_solution*1e4:.4f} μm")
    print(f"  解的一致性误差: {error:.4f} ({error*100:.2f}%)")
    print(f"  验证: d₁₀ = {d_checks[0]*1e4:.4f} μm, d₁₅ = {d_checks[1]*1e4:.4f} μm")
else:
    print("❌ 求解失败，可能原因:")
    print("  1. 数据质量不足")
    print("  2. 角度差异太小导致数值不稳定")
    print("  3. 模型假设不适用")

# 10. 图形可视化
print(f"\n=== 生成分析图表 ===")

def create_analysis_plots():
    """创建分析图表"""
    
    # 图1: 原始光谱数据
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 2, 1)
    plt.plot(data10['波数 (cm-1)'], data10['反射率 (%)'], 'b-', alpha=0.7, label='10°入射角')
    plt.plot(data15['波数 (cm-1)'], data15['反射率 (%)'], 'r-', alpha=0.7, label='15°入射角')
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('反射率 (%)')
    plt.title('红外干涉光谱原始数据')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 图2: 极小值点检测
    plt.subplot(2, 2, 2)
    plt.plot(wn_10, ref_10, 'bo', markersize=6, alpha=0.7, label='10°极小值点')
    plt.plot(wn_15, ref_15, 'ro', markersize=6, alpha=0.7, label='15°极小值点')
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('反射率 (%)')
    plt.title('干涉极小值点检测')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 图3: 线性拟合
    plt.subplot(2, 2, 3)
    plt.plot(wn_10_final, orders_10, 'bo-', markersize=6, linewidth=2, label=f'10°数据 (R²={fit_10.rvalue**2:.4f})')
    plt.plot(wn_15_final, orders_15, 'ro-', markersize=6, linewidth=2, label=f'15°数据 (R²={fit_15.rvalue**2:.4f})')
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('相对干涉级次')
    plt.title('线性拟合结果')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 图4: 结果总结
    plt.subplot(2, 2, 4)
    plt.text(0.1, 0.8, '计算结果总结:', fontsize=14, fontweight='bold', transform=plt.gca().transAxes)
    
    if n_solution is not None:
        result_text = f"""
斜率分析:
  S₁₀ = {fit_10.slope:.6f}
  S₁₅ = {fit_15.slope:.6f}
  差异 = {slope_diff:.6f}

求解结果:
  折射率 n = {n_solution:.4f}
  厚度 d = {d_solution*1e4:.4f} μm
  
多光束干涉:
  10°对比度 = {contrast_10:.3f}
  15°对比度 = {contrast_15:.3f}
"""
    else:
        result_text = """
求解失败
可能原因:
- 数值不稳定
- 数据质量问题
- 模型假设不适用
"""
    
    plt.text(0.1, 0.1, result_text, fontsize=10, transform=plt.gca().transAxes, 
             verticalalignment='bottom', fontfamily='monospace')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('硅外延层厚度分析结果.png', dpi=300, bbox_inches='tight')
    plt.show()

create_analysis_plots()

# 11. 误差分析和不确定度评估
print(f"\n=== 误差分析和不确定度评估 ===")

def uncertainty_analysis():
    """不确定度分析"""
    
    if n_solution is None:
        print("无法进行不确定度分析（求解失败）")
        return
    
    # 基于拟合标准误差的不确定度传播
    S10_std = fit_10.stderr
    S15_std = fit_15.stderr
    
    print(f"拟合斜率的标准误差:")
    print(f"  σ(S₁₀) = {S10_std:.6f}")
    print(f"  σ(S₁₅) = {S15_std:.6f}")
    
    # 简化的不确定度估算
    # 基于相对误差传播
    relative_error_S10 = S10_std / fit_10.slope
    relative_error_S15 = S15_std / fit_15.slope
    
    # 厚度的相对不确定度（近似）
    relative_error_d = np.sqrt(relative_error_S10**2 + relative_error_S15**2)
    d_uncertainty = d_solution * relative_error_d
    
    print(f"\n不确定度估算:")
    print(f"  厚度相对不确定度: {relative_error_d:.4f} ({relative_error_d*100:.2f}%)")
    print(f"  厚度绝对不确定度: ±{d_uncertainty*1e4:.4f} μm")
    print(f"  最终结果: d = {d_solution*1e4:.4f} ± {d_uncertainty*1e4:.4f} μm")

uncertainty_analysis()

# 12. 物理意义验证
print(f"\n=== 物理意义验证 ===")

def physical_validation():
    """验证结果的物理合理性"""
    
    if n_solution is None:
        print("无法进行物理验证（求解失败）")
        return
    
    print("物理合理性检查:")
    
    # 折射率合理性
    if 1.5 < n_solution < 5.0:
        print(f" 折射率 n = {n_solution:.4f} 在合理范围内 (硅的典型值约3.4)")
    else:
        print(f"⚠️ 折射率 n = {n_solution:.4f} 可能不合理")
    
    # 厚度合理性
    thickness_um = d_solution * 1e4
    if 1 < thickness_um < 100:
        print(f" 厚度 d = {thickness_um:.4f} μm 在合理范围内")
    else:
        print(f"⚠️ 厚度 d = {thickness_um:.4f} μm 可能不合理")
    
    # 光学厚度
    optical_thickness = 2 * n_solution * d_solution
    print(f"光学厚度 2nd = {optical_thickness:.2e} cm")
    
    # 干涉级次估算
    wavelength_range = 1 / np.array([wn_10_final[0], wn_10_final[-1]])  # cm
    order_range = optical_thickness / wavelength_range
    print(f"预期干涉级次范围: {order_range[1]:.0f} - {order_range[0]:.0f}")
    print(f"实际使用级次数: {len(orders_10)}")

physical_validation()

print(f"\n=== 分析完成 ===")
print("已生成分析图表: '硅外延层厚度分析结果.png'")
print("分析报告已输出到控制台")
