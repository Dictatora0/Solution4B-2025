import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings

# --- 1. 物理模型与辅助函数 (与全谱拟合方案相同) ---

def sellmeier_4H_SiC_accurate(wavenumber_cm):
    """根据精确的Sellmeier方程计算4H-SiC的折射率。"""
    B1 = 5.5394
    C1_sq = 0.026945
    wavelength_um = 1e4 / wavenumber_cm
    n_squared = 1 + (B1 * wavelength_um**2) / (wavelength_um**2 - C1_sq)
    return np.sqrt(n_squared)

def thin_film_reflectance_model(wavenumber_cm, d_um, theta0_deg):
    """基于菲涅尔方程和多光束干涉的精确薄膜反射率模型。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        n0 = 1.0
        d = d_um * 1e-6
        theta0 = np.deg2rad(theta0_deg)
        wavelength_m = 1e-2 / wavenumber_cm
        n1 = sellmeier_4H_SiC_accurate(wavenumber_cm)
        n2 = sellmeier_4H_SiC_accurate(wavenumber_cm)
        sin_theta1 = n0 * np.sin(theta0) / n1
        sin_theta1[sin_theta1 > 1] = 1
        theta1 = np.arcsin(sin_theta1)
        sin_theta2 = n1 * np.sin(theta1) / n2
        sin_theta2[sin_theta2 > 1] = 1
        theta2 = np.arcsin(sin_theta2)
        r01_s = (n0*np.cos(theta0) - n1*np.cos(theta1)) / (n0*np.cos(theta0) + n1*np.cos(theta1))
        r01_p = (n1*np.cos(theta0) - n0*np.cos(theta1)) / (n1*np.cos(theta0) + n0*np.cos(theta1))
        r12_s = (n1*np.cos(theta1) - n2*np.cos(theta2)) / (n1*np.cos(theta1) + n2*np.cos(theta2))
        r12_p = (n2*np.cos(theta1) - n1*np.cos(theta2)) / (n2*np.cos(theta1) + n1*np.cos(theta2))
        delta = (4 * np.pi * n1 * d * np.cos(theta1)) / wavelength_m
        r_total_s = (r01_s + r12_s * np.exp(-1j * delta)) / (1 + r01_s * r12_s * np.exp(-1j * delta))
        r_total_p = (r01_p + r12_p * np.exp(-1j * delta)) / (1 + r01_p * r12_p * np.exp(-1j * delta))
        R_s = np.abs(r_total_s)**2
        R_p = np.abs(r_total_p)**2
    return (R_s + R_p) / 2

def get_initial_thickness_guess(wavenumber, reflectance):
    """通过条纹间距估算初始厚度。"""
    from scipy.signal import find_peaks
    # 寻找谷值点
    valleys, _ = find_peaks(-reflectance, prominence=(np.max(reflectance) - np.min(reflectance)) * 0.1)
    if len(valleys) < 5:
        return 12.5 # 如果找不到足够的点，返回一个默认值
    
    # 计算平均间距
    delta_nu = np.mean(np.diff(wavenumber[valleys]))
    n_avg = np.mean(sellmeier_4H_SiC_accurate(wavenumber))
    
    # 估算厚度
    d_initial_cm = 1 / (2 * n_avg * delta_nu)
    d_initial_um = d_initial_cm * 1e4
    return d_initial_um

# --- 2. 梯度下降迭代算法实现 ---

def gradient_descent_fitter(wavenumber, reflectance, theta_deg,
                            learning_rate=0.01, max_iterations=200, epsilon=1e-6):
    """
    使用梯度下降法迭代求解薄膜厚度。

    参数:
        wavenumber (array): 波数数据
        reflectance (array): 反射率数据
        theta_deg (float): 入射角
        learning_rate (float): 学习率 alpha
        max_iterations (int): 最大迭代次数
        epsilon (float): 收敛精度
    返回:
        float: 最终拟合的厚度值 (μm)
        list: 每次迭代的厚度历史记录
    """
    
    # 步骤 1: 获得可靠的初始厚度估计
    d_k = get_initial_thickness_guess(wavenumber, reflectance)
    print(f"  初始厚度估计 d(0) = {d_k:.4f} μm")

    # 梯度下降迭代过程
    history = [d_k]
    h = 1e-4  # 用于数值微分的小步长

    for i in range(max_iterations):
        # 步骤 3 & 4: 计算当前厚度下的理论光谱和目标函数 χ²
        R_theory_k = thin_film_reflectance_model(wavenumber, d_k, theta_deg)
        chi_squared_k = np.sum((reflectance - R_theory_k)**2)

        # 使用数值微分计算梯度 ∂χ²/∂d
        # 计算 d_k + h 时的 χ²
        R_theory_h = thin_film_reflectance_model(wavenumber, d_k + h, theta_deg)
        chi_squared_h = np.sum((reflectance - R_theory_h)**2)
        
        # 梯度 = (χ²(d+h) - χ²(d)) / h
        gradient = (chi_squared_h - chi_squared_k) / h
        
        # 步骤 5: 更新厚度
        d_k_plus_1 = d_k - learning_rate * gradient
        history.append(d_k_plus_1)

        # 步骤 6: 收敛判断
        if abs(d_k_plus_1 - d_k) < epsilon:
            print(f"  算法在第 {i+1} 次迭代后收敛。")
            return d_k_plus_1, history
        
        d_k = d_k_plus_1

    print(f"  达到最大迭代次数 {max_iterations}，算法停止。")
    return d_k, history

# --- 3. 主程序执行 ---

def analyze_file_with_gradient_descent(filepath, theta_deg):
    """加载文件，执行梯度下降拟合，并可视化结果。"""
    print(f"\n{'='*60}")
    print(f"开始分析: {filepath} @ {theta_deg}° (梯度下降法)")
    print(f"{'='*60}")

    # 加载数据
    try:
        df = pd.read_excel(filepath, header=None, names=['wavenumber', 'reflectance'])
        df = df.dropna().sort_values('wavenumber')
        df['reflectance'] /= 100.0
        df = df[(df['wavenumber'] > 500) & (df['wavenumber'] < 4000)]
        wavenumber = df['wavenumber'].values
        reflectance = df['reflectance'].values
    except FileNotFoundError:
        print(f"  错误: 未找到文件 '{filepath}'。")
        return None
    except Exception as e:
        print(f"  文件读取失败: {e}")
        return None

    # 执行梯度下降拟合
    final_thickness, history = gradient_descent_fitter(wavenumber, reflectance, theta_deg)

    print("\n  --- 拟合结果 ---")
    print(f"  最终外延层厚度 (d) = {final_thickness:.4f} μm")

    # 可视化收敛过程
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(10, 6))
    plt.plot(history, 'o-', label='厚度迭代值')
    plt.axhline(final_thickness, color='r', linestyle='--', label=f'最终收敛值: {final_thickness:.4f} μm')
    plt.xlabel("迭代次数")
    plt.ylabel("厚度 (μm)")
    plt.title(f"梯度下降法收敛过程 - {filepath} ({theta_deg}°)")
    plt.legend()
    plt.grid(True)
    save_filename = f'梯度下降收敛_{filepath.split(".")[0]}_{theta_deg}度.png'
    plt.savefig(save_filename, dpi=300)
    print(f"  收敛过程图已保存为: {save_filename}")
    plt.show()

    return final_thickness

if __name__ == "__main__":
    files_to_analyze = [
        {'path': '附件1.xlsx', 'angle': 10},
        {'path': '附件2.xlsx', 'angle': 15}
    ]
    
    results = {}
    for item in files_to_analyze:
        thickness = analyze_file_with_gradient_descent(item['path'], item['angle'])
        if thickness is not None:
            results[item['path']] = thickness

    print(f"\n{'='*60}")
    print("最终结果汇总 (梯度下降法)")
    print(f"{'='*60}")
    
    thicknesses = list(results.values())
    if len(thicknesses) == 2:
        d1, d2 = thicknesses
        avg_d = np.mean(thicknesses)
        rel_diff = abs(d1 - d2) / avg_d * 100
        print(f"  附件1 (10°) 拟合厚度 = {d1:.4f} μm")
        print(f"  附件2 (15°) 拟合厚度 = {d2:.4f} μm")
        print(f"  -------------------------------------")
        print(f"  平均厚度 = {avg_d:.4f} μm")
        print(f"  两次测量相对差异 = {rel_diff:.4f} %")
    else:
        print("  部分或全部文件分析失败。")