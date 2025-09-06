# -*- coding: utf-8 -*-
"""
完整可运行的 Python 脚本，用于处理红外反射光谱数据，自动去除多光束干涉效应，
并基于干涉条纹计算碳化硅（SiC）外延层厚度。
该脚本还包括使用两个角度的数据进行联合非线性拟合，以同时优化厚度和折射率模型参数。
"""

# =============================================================================
# 依赖项安装说明 (Installation Instructions)
# =============================================================================
# 请在运行此脚本前，通过 pip 安装以下必要的库：
# pip install numpy pandas scipy matplotlib openpyxl
# =============================================================================

import os
import pandas as pd
import numpy as np
from scipy import signal, optimize, interpolate
from scipy.fft import fft, fftfreq, ifft
import matplotlib.pyplot as plt
from pathlib import Path
import warnings

# 忽略运行时可能出现的 OptimizeWarning，例如在拟合过程中
warnings.filterwarnings("ignore", category=optimize.OptimizeWarning)


# =============================================================================
# 1. 可配置参数 (Configurable Parameters)
# =============================================================================
# --- 输入/输出文件设置 ---
# 提示：请将 '附件1.xlsx' 和 '附件2.xlsx' 文件放在与此脚本相同的目录下，
# 或者在此处提供它们的完整路径。
INPUT_FILES_CONFIG = {
    'angle_10': {
        'path': '附件1.xlsx',
        'angle_deg': 10.0,
    },
    'angle_15': {
        'path': '附件2.xlsx',
        'angle_deg': 15.0,
    }
}
OUTPUT_DIR = "Infrared_Analysis_Results"  # 结果文件将被保存在此目录中

# --- 预处理参数 ---
SAVGOL_WINDOW = 51      # Savitzky-Golay 滤波器窗口大小 (必须为奇数)
SAVGOL_POLYORDER = 3    # Savitzky-Golay 滤波器多项式阶数

# --- 多光束干涉消除方法选择 ---
# 'A' for Frequency Domain Filtering (频域滤波)
# 'B' for Envelope Normalization (包络归一化)
INTERFERENCE_REMOVAL_METHOD = 'A'

# --- 方法 A: 频域滤波参数 ---
FFT_FILTER_CUTOFF_FREQ = 0.05  # 低通滤波器的截止频率 (归一化频率，0到1之间)

# --- 折射率模型 ---
# 'fixed': 使用固定的文献 Cauchy 模型
# 'fit': 通过联合拟合两个角度的数据来优化 Cauchy 参数和厚度
REFRACTIVE_INDEX_MODE = 'fit'

# --- Cauchy 模型 n(λ) = A + B/λ^2 (λ in μm) ---
# 参考值 (例如 4H-SiC) - 作为 'fixed' 模式的参数或 'fit' 模式的初始猜测
# 注意：简化的 Cauchy 模型 n = A + B/λ² 更稳定。如果需要更复杂的模型，可增加 C 项。
# n(λ) = A + B/λ² + C/λ⁴
CAUCHY_PARAMS_INITIAL = {
    'A': 2.55,
    'B': 0.03,
    'C': 0.0,  # 默认不使用 C 项以增加拟合稳定性
}


# =============================================================================
# 2. 核心功能函数 (Core Functions)
# =============================================================================

def setup_environment(output_dir: str):
    """创建输出目录并配置 Matplotlib 显示中文。"""
    Path(output_dir).mkdir(exist_ok=True)
    
    # 尝试多种中文字体，确保在不同系统上都能正常显示
    chinese_fonts = ['PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    
    # 设置matplotlib参数
    plt.rcParams['font.sans-serif'] = chinese_fonts
    plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题
    plt.rcParams['figure.dpi'] = 100
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['figure.figsize'] = [12, 8]
    
    # 如果系统不支持中文字体，使用英文标签
    try:
        # 测试中文字体是否可用
        fig, ax = plt.subplots(figsize=(1, 1))
        ax.text(0.5, 0.5, '测试', fontsize=12, ha='center', va='center')
        plt.close(fig)
        print("中文字体配置成功")
    except Exception:
        print("警告：中文字体不可用，将使用英文标签")
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    
    print(f"结果将保存在目录: '{output_dir}'")

def read_and_clean_data(filepath: str) -> pd.DataFrame:
    """
    从 Excel 文件读取数据，进行清洗和排序。
    列名应为 'Wavenumber' 和 'Reflectance'。
    """
    if not Path(filepath).exists():
        raise FileNotFoundError(f"输入文件未找到: {filepath}")
    
    df = pd.read_excel(filepath, header=None, names=['wavenumber', 'reflectance'])
    # 确保所有数据都是数值类型
    df['wavenumber'] = pd.to_numeric(df['wavenumber'], errors='coerce')
    df['reflectance'] = pd.to_numeric(df['reflectance'], errors='coerce')
    df.dropna(inplace=True)  # 删除任何无法转换为数值的行
    df = df.sort_values(by='wavenumber', ascending=True).reset_index(drop=True)
    df['reflectance'] = df['reflectance'].astype(float) / 100.0  # 将反射率从 % 转换为 0-1 的小数
    return df

def preprocess_spectrum(df: pd.DataFrame, sg_window: int, sg_polyorder: int):
    """
    对光谱数据进行预处理：单位转换、重采样和平滑。
    """
    # 转换为等间距波数网格，以便进行 FFT
    wavenumber_uniform = np.linspace(df['wavenumber'].min(), df['wavenumber'].max(), len(df))
    interp_func = interpolate.interp1d(df['wavenumber'], df['reflectance'], kind='linear', fill_value="extrapolate")
    reflectance_uniform = interp_func(wavenumber_uniform)

    # Savitzky-Golay 平滑
    reflectance_smoothed = signal.savgol_filter(reflectance_uniform, sg_window, sg_polyorder)
    
    preprocessed_df = pd.DataFrame({
        'wavenumber': wavenumber_uniform,
        'reflectance_raw': reflectance_uniform,
        'reflectance_smoothed': reflectance_smoothed
    })
    return preprocessed_df

def remove_interference_effects(df: pd.DataFrame, method: str, fft_cutoff: float):
    """
    使用指定方法消除高频（多光束）干涉。
    """
    y = df['reflectance_smoothed'].values
    x = df['wavenumber'].values
    
    if method == 'A':
        # 方法 A: 频域低通滤波
        N = len(y)
        yf = fft(y)
        xf = fftfreq(N, d=x[1]-x[0])
        
        # 创建低通滤波器 (Butterworth 滤波器更平滑，但矩形窗简单有效)
        # 使用零相位滤波 filtfilt
        b, a = signal.butter(4, fft_cutoff, btype='low')
        y_filtered = signal.filtfilt(b, a, y)

        df['reflectance_filtered'] = y_filtered
        
        # 保存频谱图以供诊断
        spectrum_data = pd.DataFrame({'frequency': xf[:N//2], 'amplitude': np.abs(yf[:N//2])})
        return df, spectrum_data

    elif method == 'B':
        # 方法 B: 包络归一化 (使用 Hilbert 变换)
        analytic_signal = signal.hilbert(y - np.mean(y))
        amplitude_envelope = np.abs(analytic_signal)
        
        # 避免除以零或非常小的值
        envelope = amplitude_envelope + np.mean(amplitude_envelope) * 0.1
        y_filtered = (y - np.mean(y)) / envelope
        y_filtered = y_filtered - np.min(y_filtered) # 移回正值范围
        y_filtered /= np.max(y_filtered) # 归一化到 [0, 1]

        df['reflectance_filtered'] = y_filtered
        return df, None # 方法B不生成频谱图
    else:
        raise ValueError("无效的方法选择。请选择 'A' 或 'B'。")

def estimate_thickness_from_fft(df: pd.DataFrame, angle_deg: float, n_func):
    """
    从滤波后的光谱的 FFT 中提取主频，并估算厚度。
    这是一个初步估算，用于为联合拟合提供初始值。
    """
    y = df['reflectance_filtered'].values - np.mean(df['reflectance_filtered'].values)
    x = df['wavenumber'].values
    
    N = len(y)
    T = x[1] - x[0]  # 采样间隔 (cm-1)
    
    yf = fft(y)
    xf = fftfreq(N, T)[:N//2]
    
    # 找到主频峰 (忽略直流分量)
    peak_idx = np.argmax(np.abs(yf[1:N//2])) + 1
    dominant_freq = xf[peak_idx] # 单位: cm
    
    delta_sigma = 1 / dominant_freq # 波数间隔 Δσ (cm-1)
    
    # 使用中心波数计算折射率和厚度
    center_wavenumber = np.mean(x)
    center_wavelength_um = 1e4 / center_wavenumber
    n_val = n_func(center_wavelength_um)

    theta_rad_in = np.arcsin(np.sin(np.deg2rad(angle_deg)) / n_val)
    
    thickness_um = 1e4 / (2 * n_val * np.cos(theta_rad_in) * delta_sigma)
    
    return thickness_um, delta_sigma, (xf, np.abs(yf[0:N//2]))

def plot_and_save_preliminary(df: pd.DataFrame, angle_deg: float, fft_data, delta_sigma, thickness, output_dir: str):
    """
    为初步分析（滤波和FFT）生成并保存图像，使用英文标签。
    """
    angle_str = f"angle{int(angle_deg)}"
    
    # 图1: 反射光谱处理过程
    plt.figure(figsize=(14, 8))
    plt.plot(df['wavenumber'], df['reflectance_raw'], label='Raw Data (Resampled)', alpha=0.6, linewidth=1)
    plt.plot(df['wavenumber'], df['reflectance_smoothed'], label=f'Smoothed (Savitzky-Golay, w={SAVGOL_WINDOW})', color='orange', linewidth=2)
    plt.plot(df['wavenumber'], df['reflectance_filtered'], label=f'Filtered (Method {INTERFERENCE_REMOVAL_METHOD})', color='red', linestyle='--', linewidth=2)
    plt.title(f'Infrared Reflectance Spectrum Preprocessing (Incident Angle: {angle_deg}°)', fontsize=14, fontweight='bold')
    plt.xlabel('Wavenumber (cm⁻¹)', fontsize=12)
    plt.ylabel('Reflectance (Normalized)', fontsize=12)
    plt.legend(fontsize=11, framealpha=0.9)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / f'plot_preprocessing_{angle_str}.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 图2: 频谱分析
    if fft_data:
        xf, yf = fft_data
        plt.figure(figsize=(14, 8))
        plt.plot(xf, yf, linewidth=1.5, color='blue')
        # 在峰值处添加标记
        peak_freq = 1 / delta_sigma
        plt.axvline(peak_freq, color='r', linestyle='--', linewidth=2, label=f'Dominant Peak ≈ {peak_freq:.4f} cm')
        plt.title(f'FFT Analysis of Filtered Spectrum (Incident Angle: {angle_deg}°)', fontsize=14, fontweight='bold')
        plt.xlabel('Frequency (cm)', fontsize=12)
        plt.ylabel('Amplitude', fontsize=12)
        plt.xlim(0, max(xf)/4) # 通常只关心低频部分
        plt.legend(fontsize=11, framealpha=0.9)
        plt.grid(True, linestyle=':', alpha=0.7)
        
        # 添加信息文本框
        info_text = f'Δσ = 1/f ≈ {delta_sigma:.2f} cm⁻¹\nPreliminary Thickness ≈ {thickness:.2f} μm'
        plt.annotate(info_text,
                     xy=(peak_freq, np.max(yf)/2),
                     xytext=(peak_freq + max(xf)/20, np.max(yf)/2),
                     arrowprops=dict(facecolor='black', shrink=0.05, width=1),
                     fontsize=10,
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
        
        plt.tight_layout()
        plt.savefig(Path(output_dir) / f'plot_fft_analysis_{angle_str}.png', dpi=300, bbox_inches='tight')
        plt.close()

# =============================================================================
# 3. 联合拟合功能函数 (Joint Fitting Functions)
# =============================================================================

def cauchy_refractive_index(wavelength_um: np.ndarray, A: float, B: float, C: float) -> np.ndarray:
    """Cauchy 色散模型: n(λ) = A + B/λ² + C/λ⁴"""
    return A + B / (wavelength_um**2) + C / (wavelength_um**4)

def reflectance_model(params: list, data_dict: dict):
    """
    构建薄膜干涉的理论反射率模型，采用简化的物理模型。
    模型: R(σ) = Baseline + Amp * cos(δ(σ))
    params: [d, A, B, baseline, amplitude]
    """
    d, A, B, baseline, amplitude = params
    
    # 物理约束检查
    if d <= 0 or A <= 1.0:
        return np.full(sum(len(data['wavenumber']) for data in data_dict.values()), 1e6)
    
    all_residuals = []
    
    for key, data in data_dict.items():
        wavenumber = data['wavenumber']
        angle_deg = data['angle_deg']
        experimental_R = data['reflectance']
        
        try:
            # 计算与波数相关的物理量
            wavelength_um = 1e4 / wavenumber
            n = A + B / (wavelength_um**2)  # 简化的Cauchy模型
            
            # 物理约束：折射率必须大于1
            if np.any(n <= 1.0):
                return np.full(sum(len(data['wavenumber']) for data in data_dict.values()), 1e6)
            
            # Snell's Law - 添加数值稳定性检查
            sin_theta_in = np.sin(np.deg2rad(angle_deg)) / n
            sin_theta_in = np.clip(sin_theta_in, -1, 1)  # 防止数值误差
            theta_rad_in = np.arcsin(sin_theta_in)
            
            # 相位差 δ - 添加数值稳定性
            cos_theta_in = np.cos(theta_rad_in)
            cos_theta_in = np.clip(cos_theta_in, 1e-6, 1)  # 防止除零
            delta = (4 * np.pi * n * d * cos_theta_in * wavenumber) / 1e4
            
            # 简化的理论反射率模型
            cos_delta = np.cos(delta)
            theoretical_R = baseline + amplitude * cos_delta
            
            # 确保反射率在合理范围内
            theoretical_R = np.clip(theoretical_R, 0, 1)
            
            # 残差
            residuals = theoretical_R - experimental_R
            all_residuals.extend(residuals)
            
        except (ValueError, ZeroDivisionError, OverflowError):
            # 如果计算过程中出现数值问题，返回大残差
            all_residuals.extend(np.full(len(wavenumber), 1e6))
        
    return np.array(all_residuals)

def perform_joint_fit(datasets: dict, initial_thickness: float):
    """
    使用两个角度的数据执行联合非线性最小二乘拟合，采用改进的拟合策略。
    """
    fit_data = {}
    for key, data_tuple in datasets.items():
        df, angle_deg = data_tuple
        fit_data[key] = {
            'wavenumber': df['wavenumber'].values,
            'reflectance': df['reflectance_smoothed'].values, # 使用平滑后的数据进行拟合
            'angle_deg': angle_deg
        }
    
    # 简化的参数模型：只拟合关键参数
    # 基于物理约束的合理初始值
    initial_params = [
        max(initial_thickness, 0.5),             # d (μm) - 厚度
        CAUCHY_PARAMS_INITIAL['A'],              # A - 折射率常数项
        CAUCHY_PARAMS_INITIAL['B'],              # B - 色散项
        0.4,                                     # baseline - 基线反射率
        0.1                                      # amplitude - 干涉振幅
    ]
    
    # 参数边界约束 [d, A, B, baseline, amplitude]
    bounds = (
        [0.1, 2.0, 0.0, 0.0, 0.0],              # 下界
        [50.0, 4.0, 1.0, 1.0, 0.5]              # 上界
    )

    print("\n开始联合拟合...")
    print(f"初始参数猜测: d={initial_params[0]:.2f} μm, A={initial_params[1]}, B={initial_params[2]}")
    print(f"参数边界: 厚度[0.1, 50.0] μm, A[2.0, 4.0], B[0.0, 1.0], baseline[0.0, 1.0], amplitude[0.0, 0.5]")
    
    # 使用带约束的最小二乘拟合
    result = optimize.least_squares(
        reflectance_model,
        x0=initial_params,
        args=(fit_data,),
        method='trf',  # 使用Trust Region Reflective算法，支持边界约束
        bounds=bounds,
        verbose=1,
        max_nfev=2000,  # 增加最大函数评估次数
        ftol=1e-8,      # 更严格的收敛条件
        xtol=1e-8
    )

    if not result.success:
        print("警告：联合拟合未收敛！尝试使用不同的初始值...")
        
        # 尝试不同的初始值
        for attempt in range(3):
            # 随机扰动初始值
            perturbed_params = initial_params.copy()
            perturbed_params[0] = initial_thickness * (0.5 + np.random.random())  # 厚度
            perturbed_params[1] = 2.5 + 0.5 * np.random.random()  # A
            perturbed_params[2] = 0.01 + 0.1 * np.random.random()  # B
            perturbed_params[3] = 0.3 + 0.2 * np.random.random()  # baseline
            perturbed_params[4] = 0.05 + 0.1 * np.random.random()  # amplitude
            
            result = optimize.least_squares(
                reflectance_model,
                x0=perturbed_params,
                args=(fit_data,),
                method='trf',
                bounds=bounds,
                verbose=0,
                max_nfev=1000
            )
            
            if result.success:
                print(f"第{attempt+1}次尝试成功收敛")
                break
        
        if not result.success:
            print("所有尝试均失败，返回最后一次结果")
            return None, None

    # --- 计算不确定度 ---
    jac = result.jac
    try:
        # 使用更稳健的协方差矩阵计算方法
        residuals = result.fun
        s_sq = np.sum(residuals**2) / (len(residuals) - len(result.x))
        cov_matrix = s_sq * np.linalg.pinv(jac.T @ jac)
        param_uncertainties = np.sqrt(np.diag(cov_matrix))
    except np.linalg.LinAlgError:
        print("警告：无法计算协方差矩阵，不确定度将不可用。")
        param_uncertainties = np.full(len(result.x), np.nan)

    # 计算拟合质量指标
    all_data = np.concatenate([d['reflectance'] for d in fit_data.values()])
    ss_res = np.sum(result.fun**2)
    ss_tot = np.sum((all_data - np.mean(all_data))**2)
    r_squared = 1 - (ss_res / ss_tot)
    
    fit_results = {
        'params': result.x,
        'uncertainties': param_uncertainties,
        'rsquared': r_squared,
        'residual_std': np.std(result.fun),
        'n_iterations': result.nfev,
        'success': result.success
    }

    print("联合拟合完成。")
    print(f"拟合质量: R² = {r_squared:.4f}, 残差标准差 = {np.std(result.fun):.4f}")
    return fit_results, fit_data

def plot_and_save_joint_fit(fit_results: dict, fit_data: dict, output_dir: str):
    """
    为联合拟合结果生成并保存图像和摘要文件，使用英文标签。
    """
    if fit_results is None:
        return

    params = fit_results['params']
    uncertainties = fit_results['uncertainties']
    
    # 绘制拟合结果和残差
    num_plots = len(fit_data)
    fig, axes = plt.subplots(num_plots, 2, figsize=(16, 6 * num_plots), 
                             gridspec_kw={'width_ratios': [3, 1]})
    if num_plots == 1: axes = np.array([axes])

    # 使用英文摘要
    summary_text = f"Joint Fitting Results:\n"
    summary_text += f"  - Thickness d: {params[0]:.4f} ± {uncertainties[0]:.4f} μm\n"
    summary_text += f"  - Cauchy A: {params[1]:.4f} ± {uncertainties[1]:.4f}\n"
    summary_text += f"  - Cauchy B: {params[2]:.4f} ± {uncertainties[2]:.4f} (μm²)\n"
    summary_text += f"  - Baseline: {params[3]:.4f} ± {uncertainties[3]:.4f}\n"
    summary_text += f"  - Amplitude: {params[4]:.4f} ± {uncertainties[4]:.4f}\n"
    summary_text += f"  - R²: {fit_results['rsquared']:.5f}\n"
    summary_text += f"  - Residual Std: {fit_results['residual_std']:.5f}\n"
    summary_text += f"  - Iterations: {fit_results.get('n_iterations', 'N/A')}\n"
    summary_text += f"  - Convergence: {'Success' if fit_results.get('success', False) else 'Failed'}"
    
    print("\n" + summary_text)

    # 保存摘要到文件
    with open(Path(output_dir) / 'summary_joint_fit.txt', 'w', encoding='utf-8') as f:
        f.write(summary_text)

    # 为每个角度绘制拟合图
    for i, (key, data) in enumerate(fit_data.items()):
        # 重新计算理论模型以便绘图
        wavenumber = data['wavenumber']
        experimental_R = data['reflectance']
        
        single_data_dict = {key: data}
        residuals = reflectance_model(params, single_data_dict)
        theoretical_R = experimental_R + residuals
        
        # 绘制光谱和拟合曲线
        axes[i, 0].plot(wavenumber, experimental_R, label='Experimental Data (Smoothed)', color='blue', alpha=0.7, linewidth=1.5)
        axes[i, 0].plot(wavenumber, theoretical_R, label='Best Fit Model', color='red', linestyle='--', linewidth=2)
        axes[i, 0].set_title(f'Fitting Results for Incident Angle {data["angle_deg"]}°', fontsize=12, fontweight='bold')
        axes[i, 0].set_xlabel('Wavenumber (cm⁻¹)', fontsize=11)
        axes[i, 0].set_ylabel('Reflectance', fontsize=11)
        axes[i, 0].legend(fontsize=10, framealpha=0.9)
        axes[i, 0].grid(True, linestyle=':', alpha=0.7)
        
        # 添加拟合质量信息
        r_squared_single = 1 - np.var(residuals) / np.var(experimental_R)
        axes[i, 0].text(0.02, 0.98, f'R² = {r_squared_single:.4f}', transform=axes[i, 0].transAxes, 
                       verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))

        # 绘制残差
        axes[i, 1].plot(wavenumber, residuals, 'o', markersize=2, color='green', alpha=0.6)
        axes[i, 1].axhline(0, color='black', linestyle='--', linewidth=1)
        axes[i, 1].set_title('Residuals', fontsize=12, fontweight='bold')
        axes[i, 1].set_xlabel('Wavenumber (cm⁻¹)', fontsize=11)
        axes[i, 1].set_ylabel('Model - Data', fontsize=11)
        axes[i, 1].grid(True, linestyle=':', alpha=0.7)
        
        # 添加残差统计信息
        residual_std = np.std(residuals)
        axes[i, 1].text(0.02, 0.98, f'Std: {residual_std:.4f}', transform=axes[i, 1].transAxes, 
                       verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))

    fig.suptitle('Joint Fitting Results and Residual Analysis', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'plot_joint_fit_results.png', dpi=300, bbox_inches='tight')
    plt.close()

# =============================================================================
# 4. 模型诊断和验证功能 (Model Diagnostics and Validation)
# =============================================================================

def validate_fit_results(fit_results: dict, fit_data: dict) -> dict:
    """
    验证拟合结果的物理合理性和统计质量。
    """
    if fit_results is None:
        return {"valid": False, "issues": ["No fit results available"]}
    
    params = fit_results['params']
    uncertainties = fit_results['uncertainties']
    
    validation = {
        "valid": True,
        "issues": [],
        "warnings": [],
        "quality_score": 0.0
    }
    
    # 检查物理合理性
    d, A, B, baseline, amplitude = params[:5]
    
    # 厚度检查
    if d <= 0:
        validation["valid"] = False
        validation["issues"].append(f"Negative thickness: {d:.4f} μm")
    elif d > 100:
        validation["warnings"].append(f"Unusually large thickness: {d:.4f} μm")
    
    # 折射率检查
    if A <= 1.0:
        validation["valid"] = False
        validation["issues"].append(f"Invalid refractive index A: {A:.4f} (should be > 1.0)")
    elif A > 5.0:
        validation["warnings"].append(f"Unusually high refractive index A: {A:.4f}")
    
    if B < 0:
        validation["warnings"].append(f"Negative dispersion coefficient B: {B:.4f}")
    
    # 基线和振幅检查
    if baseline < 0 or baseline > 1:
        validation["warnings"].append(f"Unusual baseline value: {baseline:.4f} (should be 0-1)")
    
    if amplitude < 0 or amplitude > 0.5:
        validation["warnings"].append(f"Unusual amplitude value: {amplitude:.4f} (should be 0-0.5)")
    
    # 统计质量检查
    r_squared = fit_results['rsquared']
    if r_squared < 0.5:
        validation["warnings"].append(f"Low R²: {r_squared:.4f} (consider improving model)")
    elif r_squared < 0.8:
        validation["warnings"].append(f"Moderate R²: {r_squared:.4f}")
    
    # 参数不确定度检查
    for i, (param, uncert) in enumerate(zip(params, uncertainties)):
        if not np.isnan(uncert) and uncert > abs(param):
            param_names = ['d', 'A', 'B', 'baseline', 'amplitude']
            validation["warnings"].append(f"High uncertainty for {param_names[i]}: {uncert:.4f} > {abs(param):.4f}")
    
    # 计算质量评分 (0-1)
    quality_factors = []
    
    # R² 贡献
    quality_factors.append(min(r_squared, 1.0))
    
    # 物理合理性贡献
    if validation["valid"]:
        quality_factors.append(1.0)
    else:
        quality_factors.append(0.0)
    
    # 参数稳定性贡献
    if not np.any(np.isnan(uncertainties)):
        relative_uncertainties = uncertainties / np.abs(params)
        avg_relative_uncertainty = np.mean(relative_uncertainties)
        stability_score = max(0, 1 - avg_relative_uncertainty)
        quality_factors.append(stability_score)
    else:
        quality_factors.append(0.5)
    
    validation["quality_score"] = np.mean(quality_factors)
    
    return validation

def generate_diagnostic_plots(fit_results: dict, fit_data: dict, output_dir: str):
    """
    生成诊断图表，帮助评估拟合质量。
    """
    if fit_results is None:
        return
    
    params = fit_results['params']
    
    # 创建诊断图
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. 参数相关性分析
    all_residuals = []
    all_wavenumbers = []
    
    for key, data in fit_data.items():
        single_data_dict = {key: data}
        residuals = reflectance_model(params, single_data_dict)
        all_residuals.extend(residuals)
        all_wavenumbers.extend(data['wavenumber'])
    
    all_residuals = np.array(all_residuals)
    all_wavenumbers = np.array(all_wavenumbers)
    
    # 残差分布
    axes[0, 0].hist(all_residuals, bins=50, alpha=0.7, color='blue', edgecolor='black')
    axes[0, 0].set_title('Residual Distribution', fontweight='bold')
    axes[0, 0].set_xlabel('Residual Value')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 残差 vs 波数
    axes[0, 1].scatter(all_wavenumbers, all_residuals, alpha=0.5, s=1)
    axes[0, 1].axhline(0, color='red', linestyle='--')
    axes[0, 1].set_title('Residuals vs Wavenumber', fontweight='bold')
    axes[0, 1].set_xlabel('Wavenumber (cm⁻¹)')
    axes[0, 1].set_ylabel('Residual Value')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 残差 vs 拟合值
    all_fitted = []
    for key, data in fit_data.items():
        single_data_dict = {key: data}
        residuals = reflectance_model(params, single_data_dict)
        fitted_values = data['reflectance'] + residuals
        all_fitted.extend(fitted_values)
    
    all_fitted = np.array(all_fitted)
    axes[1, 0].scatter(all_fitted, all_residuals, alpha=0.5, s=1)
    axes[1, 0].axhline(0, color='red', linestyle='--')
    axes[1, 0].set_title('Residuals vs Fitted Values', fontweight='bold')
    axes[1, 0].set_xlabel('Fitted Values')
    axes[1, 0].set_ylabel('Residual Value')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Q-Q 图检查正态性
    from scipy import stats
    stats.probplot(all_residuals, dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title('Q-Q Plot (Normality Check)', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle('Model Diagnostic Plots', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'plot_diagnostics.png', dpi=300, bbox_inches='tight')
    plt.close()

# =============================================================================
# 5. 主执行流程 (Main Execution Flow)
# =============================================================================
def main():
    """主函数，协调整个分析流程。"""
    
    setup_environment(OUTPUT_DIR)
    
    processed_datasets = {}
    preliminary_thicknesses = []

    # --- 步骤 1: 对每个数据集进行初步分析 ---
    print("-" * 50)
    print("开始对每个数据集进行初步分析...")

    # 定义一个临时的固定折射率函数，用于初步厚度估算
    def fixed_n_func(wl_um):
        return cauchy_refractive_index(wl_um, **CAUCHY_PARAMS_INITIAL)

    for key, config in INPUT_FILES_CONFIG.items():
        angle_deg = config['angle_deg']
        print(f"\n处理文件: {config['path']} (入射角: {angle_deg}°)")

        try:
            # 读取和预处理
            raw_df = read_and_clean_data(config['path'])
            preprocessed_df = preprocess_spectrum(raw_df, SAVGOL_WINDOW, SAVGOL_POLYORDER)
            
            # 去除干涉
            filtered_df, fft_spectrum_data = remove_interference_effects(
                preprocessed_df, INTERFERENCE_REMOVAL_METHOD, FFT_FILTER_CUTOFF_FREQ
            )
            
            # 初步厚度估算
            thickness, delta_sigma, fft_data = estimate_thickness_from_fft(
                filtered_df, angle_deg, fixed_n_func
            )
            preliminary_thicknesses.append(thickness)
            print(f"  初步估算: Δσ ≈ {delta_sigma:.2f} cm⁻¹, 厚度 ≈ {thickness:.2f} μm")

            # 保存初步分析的 CSV 和图像
            output_prefix = f"preliminary_{key}"
            filtered_df.to_csv(Path(OUTPUT_DIR) / f"{output_prefix}_data.csv", index=False)
            plot_and_save_preliminary(filtered_df, angle_deg, fft_data, delta_sigma, thickness, OUTPUT_DIR)

            # 存储处理后的数据以供联合拟合使用
            processed_datasets[key] = (preprocessed_df, angle_deg)

        except Exception as e:
            print(f"处理文件 {config['path']} 时出错: {e}")
            continue

    print("\n初步分析完成。")
    print("-" * 50)
    
    # --- 步骤 2: 执行联合拟合 ---
    if REFRACTIVE_INDEX_MODE == 'fit' and len(processed_datasets) > 1:
        initial_d_guess = np.mean(preliminary_thicknesses) if preliminary_thicknesses else 20.0 # 使用初步估算的平均值
        
        fit_results, fit_data = perform_joint_fit(processed_datasets, initial_d_guess)
        
        if fit_results:
            # 验证拟合结果
            validation = validate_fit_results(fit_results, fit_data)
            
            print("\n" + "="*60)
            print("FIT VALIDATION RESULTS")
            print("="*60)
            print(f"Valid: {validation['valid']}")
            print(f"Quality Score: {validation['quality_score']:.3f} (0-1 scale)")
            
            if validation['issues']:
                print("\nISSUES:")
                for issue in validation['issues']:
                    print(f"  ❌ {issue}")
            
            if validation['warnings']:
                print("\nWARNINGS:")
                for warning in validation['warnings']:
                    print(f"  ⚠️  {warning}")
            
            if validation['valid'] and validation['quality_score'] > 0.7:
                print("\n✅ Good fit quality!")
            elif validation['valid']:
                print("\n⚠️  Fit converged but quality could be improved")
            else:
                print("\n❌ Fit quality is poor - consider adjusting parameters")
            
            print("="*60)
            
            # 生成图表和诊断
            plot_and_save_joint_fit(fit_results, fit_data, OUTPUT_DIR)
            generate_diagnostic_plots(fit_results, fit_data, OUTPUT_DIR)
            
            # 保存验证结果
            with open(Path(OUTPUT_DIR) / 'validation_results.txt', 'w', encoding='utf-8') as f:
                f.write("FIT VALIDATION RESULTS\n")
                f.write("="*60 + "\n")
                f.write(f"Valid: {validation['valid']}\n")
                f.write(f"Quality Score: {validation['quality_score']:.3f}\n\n")
                
                if validation['issues']:
                    f.write("ISSUES:\n")
                    for issue in validation['issues']:
                        f.write(f"  ❌ {issue}\n")
                    f.write("\n")
                
                if validation['warnings']:
                    f.write("WARNINGS:\n")
                    for warning in validation['warnings']:
                        f.write(f"  ⚠️  {warning}\n")
        else:
            print("Joint fitting failed, unable to generate final results.")
    
    elif REFRACTIVE_INDEX_MODE == 'fixed':
        print("模式设置为 'fixed'，跳过联合拟合。厚度由初步分析给出。")
    
    else:
        print("需要至少两个数据集才能执行联合拟合。")

    print(f"\n分析完成。所有结果文件已保存在 '{OUTPUT_DIR}' 目录中。")


if __name__ == "__main__":
    main()