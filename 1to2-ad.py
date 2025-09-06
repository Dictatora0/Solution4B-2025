import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.interpolate import interp1d
import warnings

import matplotlib
import matplotlib.pyplot as plt

# --- 中文字体设置 ---
import warnings
import matplotlib.font_manager as fm
import os

# 禁用所有matplotlib字体警告
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib.font_manager')
warnings.filterwarnings('ignore', message='.*missing from font.*')
warnings.filterwarnings('ignore', message='.*Glyph.*missing.*')

# 清除matplotlib字体缓存
try:
    fm._rebuild()
except Exception:
    pass

# 强制指定中文字体路径
chinese_font_paths = [
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",  # Arial Unicode MS
    "/System/Library/Fonts/ヒラギノ角ゴシック W2.ttc",  # Hiragino Sans
    "/System/Library/Fonts/STHeiti Light.ttc",  # STHeiti
    "/System/Library/Fonts/PingFang.ttc",  # PingFang
    "/System/Library/Fonts/Helvetica.ttc"  # Helvetica
]

# 找到第一个可用的中文字体
selected_font_path = None
selected_font_name = None

for font_path in chinese_font_paths:
    if os.path.exists(font_path):
        selected_font_path = font_path
        if "Arial Unicode" in font_path:
            selected_font_name = "Arial Unicode MS"
        elif "ヒラギノ" in font_path:
            selected_font_name = "Hiragino Sans"
        elif "STHeiti" in font_path:
            selected_font_name = "STHeiti"
        elif "PingFang" in font_path:
            selected_font_name = "PingFang SC"
        elif "Helvetica" in font_path:
            selected_font_name = "Helvetica"
        break

# 设置中文字体
if selected_font_path:
    # 使用FontProperties直接指定字体
    font_prop = fm.FontProperties(fname=selected_font_path)
    print(f"已设置中文字体: {selected_font_name}")
    print(f"字体路径: {selected_font_path}")
else:
    # 备用方案 - 使用系统默认字体
    font_prop = fm.FontProperties()
    selected_font_name = "Arial Unicode MS"
    print("使用系统默认字体")

# 设置matplotlib全局字体
matplotlib.rcParams['font.sans-serif'] = [selected_font_name, 'Arial Unicode MS', 'Hiragino Sans', 'STHeiti', 'SimHei']
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['axes.unicode_minus'] = False

# 强制设置字体
plt.rcParams.update({
    'font.sans-serif': [selected_font_name, 'Arial Unicode MS', 'Hiragino Sans', 'STHeiti', 'SimHei'],
    'font.family': 'sans-serif',
    'axes.unicode_minus': False,
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10
})

# 设置绘图参数
plt.rcParams.update({
    'figure.dpi': 300,  # 高分辨率
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'axes.linewidth': 1.2,
    'grid.linewidth': 0.8,
    'lines.linewidth': 2.5,
    'lines.markersize': 6,
    'xtick.major.width': 1.2,
    'ytick.major.width': 1.2,
    'xtick.minor.width': 0.8,
    'ytick.minor.width': 0.8,
})

# --- 物理参数和常数 ---
# 空气的折射率
n0 = 1.0

# --- 4H-SiC Sellmeier方程参数 ---
# 基于文献数据的4H-SiC Sellmeier系数 (适用于中红外波段)
# 方程形式: n²(λ) = 1 + B₁λ²/(λ²-C₁) + B₂λ²/(λ²-C₂) + B₃λ²/(λ²-C₃)
# 其中λ单位为μm
SIC_SELLMEIER_COEFFS = {
    'B1': 2.3396,   # 第一项系数
    'B2': 3.1998,   # 第二项系数  
    'B3': 20.941,   # 第三项系数
    'C1': 0.024765,   # 第一项共振波长平方
    'C2': 0.052183,   # 第二项共振波长平方
    'C3': 631.58    # 第三项共振波长平方
}

# 文献: "Carrier concentration and lattice absorption effects on the refractive index of 4H-SiC determined by infrared spectroscopic ellipsometry"

# 作者: T. E. Tiwald, J. A. Woollam, S. Zollner, J. Christiansen, R. B. Gregory, T. R. Wetteroth, S. R. Wilson, and A. R. Powell

# 期刊: Physical Review B

# 年份: 1999

# 卷号/页码: Volume 60, Issue 16, pp. 11464–11474

# DOI: 10.1103/PhysRevB.60.11464

def calculate_sic_refractive_index(wavelength_um):
    """
    使用Sellmeier方程计算4H-SiC在指定波长下的折射率
    
    参数:
    wavelength_um (float or array): 波长，单位为微米(μm)
    
    返回:
    float or array: 对应的折射率值
    """
    # 确保输入为numpy数组以便进行向量化计算
    if not isinstance(wavelength_um, np.ndarray):
        wavelength_um = np.array(wavelength_um)
    
    # 避免除零错误，设置最小波长值
    wavelength_um = np.maximum(wavelength_um, 1e-6)
    
    # Sellmeier方程计算
    # n²(λ) = 1 + B₁λ²/(λ²-C₁) + B₂λ²/(λ²-C₂) + B₃λ²/(λ²-C₃)
    n_squared = (1 + 
                SIC_SELLMEIER_COEFFS['B1'] * wavelength_um**2 / (wavelength_um**2 - SIC_SELLMEIER_COEFFS['C1']) +
                SIC_SELLMEIER_COEFFS['B2'] * wavelength_um**2 / (wavelength_um**2 - SIC_SELLMEIER_COEFFS['C2']) +
                SIC_SELLMEIER_COEFFS['B3'] * wavelength_um**2 / (wavelength_um**2 - SIC_SELLMEIER_COEFFS['C3']))
    
    # 确保折射率为正数
    n_squared = np.maximum(n_squared, 1.0)
    
    return np.sqrt(n_squared)

def wavenumber_to_wavelength(wavenumber_cm):
    """
    将波数转换为波长
    
    参数:
    wavenumber_cm (array): 波数，单位为cm⁻¹
    
    返回:
    array: 波长，单位为μm
    """
    return 1e4 / wavenumber_cm  # 1 cm⁻¹ = 10⁴ μm

def setup_chinese_font():
    """
    设置图表的中文字体显示
    """
    plt.rcParams['font.sans-serif'] = [selected_font_name, 'Arial Unicode MS', 'Hiragino Sans', 'STHeiti', 'SimHei']
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['axes.unicode_minus'] = False

def configure_plot_fonts():
    """
    配置图表的中文字体显示
    """
    setup_chinese_font()
    # 设置坐标轴标签字体
    plt.xticks(fontproperties=font_prop)
    plt.yticks(fontproperties=font_prop)



def calculate_thickness_fft_dispersive(filepath, theta_i_deg):
    """
    使用傅里叶变换法计算外延层厚度，使用色散折射率模型

    参数:
    filepath (str): 数据文件的路径 (.xlsx)
    theta_i_deg (float): 入射角 (度)

    返回:
    tuple: (厚度值(微米), 折射率信息字典)
    """
    # --- 1. 数据加载和预处理 ---
    df = pd.read_excel(filepath, header=None, names=['wavenumber', 'reflectance'])
    df['wavenumber'] = pd.to_numeric(df['wavenumber'], errors='coerce')
    df['reflectance'] = pd.to_numeric(df['reflectance'], errors='coerce')
    df = df.dropna(subset=['wavenumber', 'reflectance'])
    
    # 将入射角从度转换为弧度
    theta_i_rad = np.deg2rad(theta_i_deg)
    
    wavenumber_cm = df['wavenumber'].values
    reflectance = df['reflectance'].values
    
    # 计算对应的波长
    wavelength_um = wavenumber_to_wavelength(wavenumber_cm)
    
    # --- 2. 计算色散折射率 ---
    # 使用Sellmeier方程计算每个波长下的折射率
    n1_values = calculate_sic_refractive_index(wavelength_um)
    # 计算平均折射率用于后续计算
    n1_avg = np.mean(n1_values)
    print(f"使用色散模型 - 折射率范围: {n1_values.min():.4f} - {n1_values.max():.4f}")
    print(f"平均折射率: {n1_avg:.4f}")
    
    # 使用平均折射率计算折射角
    sin_theta_t = (n0 / n1_avg) * np.sin(theta_i_rad)
    theta_t_rad = np.arcsin(sin_theta_t)
    
    # --- 3. 基于平均折射率的FFT分析 ---
    # 使用平均折射率进行FFT分析
    # 为了进行FFT，需要将数据插值到等间距的波数点上
    wavenumber_uniform = np.linspace(wavenumber_cm.min(), wavenumber_cm.max(), len(wavenumber_cm))
    
    # 插值函数
    interp_func = interp1d(wavenumber_cm, reflectance, kind='cubic')
    reflectance_uniform = interp_func(wavenumber_uniform)
    
    # --- 4. 执行傅里叶变换 ---
    N = len(reflectance_uniform)
    delta_v = wavenumber_uniform[1] - wavenumber_uniform[0]
    
    # 执行FFT
    yf = np.fft.fft(reflectance_uniform)
    magnitude = 2.0/N * np.abs(yf[:N//2])
    
    # FFT频率轴
    freq_axis = np.fft.fftfreq(N, delta_v)[:N//2]
    
    # --- 5. 寻找峰值 ---
    peaks, properties = find_peaks(magnitude, height=np.mean(magnitude) + 2*np.std(magnitude))
    
    if len(peaks) == 0:
        raise ValueError("在FFT频谱中未找到显著峰值，请检查数据或参数。")

    # 最显著的峰值是幅度最大的那个
    dominant_peak_idx = peaks[np.argmax(properties['peak_heights'])]
    opd_cm = freq_axis[dominant_peak_idx]
    
    # --- 6. 计算厚度 ---
    # 使用平均折射率计算厚度
    thickness_cm = opd_cm / (2 * n1_avg * np.cos(theta_t_rad))
    
    # 将厚度从 cm 转换为微米 (μm)
    thickness_um = thickness_cm * 1e4
    
    # --- 7. 准备折射率信息 ---
    refractive_info = {
        'use_dispersion': True,
        'n1_values': n1_values,
        'n1_avg': n1_avg,
        'wavelength_um': wavelength_um
    }
    
    # --- 8. 论文级可视化 ---
    create_publication_plots_dispersive(wavenumber_cm, reflectance, freq_axis, magnitude, 
                                       dominant_peak_idx, opd_cm, theta_i_deg, thickness_um, 
                                       refractive_info)
    
    
    
    return thickness_um, refractive_info

def create_publication_plots_dispersive(wavenumber_cm, reflectance, freq_axis, magnitude, 
                                      dominant_peak_idx, opd_cm, theta_i_deg, thickness_um, 
                                      refractive_info):
    """
    生成色散折射率可视化图表
    
    参数:
    wavenumber_cm: 波数数组
    reflectance: 反射率数组
    freq_axis: FFT频率轴
    magnitude: FFT幅度谱
    dominant_peak_idx: 主导峰值索引
    opd_cm: 光程差
    theta_i_deg: 入射角
    thickness_um: 计算出的厚度
    refractive_info: 折射率信息字典
    """
    
    # 设置论文级样式
    plt.style.use('default')
    
    # 定义颜色和线型
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    line_styles = ['-', '--', '-.', ':', '-', '--']
    
    model_suffix = "_dispersive" if refractive_info['use_dispersion'] else "_constant"
    
    # 图表1: 原始干涉光谱
    plt.figure(figsize=(10, 6))
    configure_plot_fonts()  # 配置中文字体
    plt.plot(wavenumber_cm, reflectance, color=colors[0], linewidth=2.5, 
             linestyle=line_styles[0], label=f'入射角 = {theta_i_deg}°')
    plt.title(f'碳化硅外延层红外干涉光谱 (θ={theta_i_deg}°)', fontsize=16, fontweight='bold', fontproperties=font_prop)
    plt.xlabel('波数 (cm⁻¹)', fontsize=14, fontweight='bold', fontproperties=font_prop)
    plt.ylabel('反射率 (%)', fontsize=14, fontweight='bold', fontproperties=font_prop)
    plt.grid(True, alpha=0.3, linewidth=0.8)
    plt.legend(loc='upper right', fontsize=12, frameon=True, fancybox=True, shadow=True, prop=font_prop)
    plt.tight_layout()
    
    filename1 = f'SiC_interference_spectrum_theta{theta_i_deg}deg{model_suffix}.png'
    plt.savefig(filename1, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"干涉光谱图已保存为: {filename1}")
    plt.show()
    plt.close()
    
    # 图表2: FFT幅度谱
    plt.figure(figsize=(10, 6))
    configure_plot_fonts()  # 配置中文字体
    plt.plot(freq_axis * 1e4, magnitude, color=colors[1], linewidth=2.5, 
             linestyle=line_styles[0], label='FFT幅度谱')
    plt.plot(opd_cm * 1e4, magnitude[dominant_peak_idx], 'o', color=colors[2], 
             markersize=10, markeredgecolor='black', markeredgewidth=2,
             label=f'主导峰值\nOPD = {opd_cm*1e4:.1f} μm')
    plt.title(f'傅里叶变换幅度谱 (θ={theta_i_deg}°)', fontsize=16, fontweight='bold', fontproperties=font_prop)
    plt.xlabel('光程差 (μm)', fontsize=14, fontweight='bold', fontproperties=font_prop)
    plt.ylabel('幅度', fontsize=14, fontweight='bold', fontproperties=font_prop)
    plt.grid(True, alpha=0.3, linewidth=0.8)
    plt.legend(loc='upper right', fontsize=12, frameon=True, fancybox=True, shadow=True, prop=font_prop)
    plt.xlim(0, (freq_axis.max() * 1e4) / 5)
    plt.tight_layout()
    
    filename2 = f'SiC_fft_spectrum_theta{theta_i_deg}deg{model_suffix}.png'
    plt.savefig(filename2, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"FFT幅度谱图已保存为: {filename2}")
    plt.show()
    plt.close()
    
    # 图表3: 折射率色散曲线
    plt.figure(figsize=(10, 6))
    configure_plot_fonts()  # 配置中文字体
    if refractive_info['use_dispersion']:
        plt.plot(refractive_info['wavelength_um'], refractive_info['n1_values'], 
                color=colors[3], linewidth=2.5, linestyle=line_styles[0], 
                label='Sellmeier方程')
        plt.axhline(y=refractive_info['n1_avg'], color=colors[4], linewidth=2, 
                   linestyle=line_styles[1], label=f'平均折射率 = {refractive_info["n1_avg"]:.4f}')
        
        # 添加折射率变化范围信息
        n_min, n_max = refractive_info['n1_values'].min(), refractive_info['n1_values'].max()
        plt.text(0.02, 0.98, f'折射率范围: {n_min:.4f} - {n_max:.4f}\n变化幅度: {(n_max-n_min)*1000:.2f} ×10⁻³', 
                transform=plt.gca().transAxes, fontsize=12, fontweight='bold', 
                verticalalignment='top', bbox={'boxstyle': 'round', 'facecolor': 'wheat', 'alpha': 0.8},
                fontproperties=font_prop)
    else:
        plt.axhline(y=refractive_info['n1_avg'], color=colors[4], linewidth=3, 
                   linestyle=line_styles[0], label=f'常数折射率 = {refractive_info["n1_avg"]:.4f}')
    
    plt.title(f'4H-SiC折射率色散特性 (θ={theta_i_deg}°)', fontsize=16, fontweight='bold', fontproperties=font_prop)
    plt.xlabel('波长 (μm)', fontsize=14, fontweight='bold', fontproperties=font_prop)
    plt.ylabel('折射率', fontsize=14, fontweight='bold', fontproperties=font_prop)
    plt.grid(True, alpha=0.3, linewidth=0.8)
    plt.legend(loc='upper right', fontsize=12, frameon=True, fancybox=True, shadow=True, prop=font_prop)
    plt.tight_layout()
    
    filename3 = f'SiC_refractive_index_dispersion_theta{theta_i_deg}deg{model_suffix}.png'
    plt.savefig(filename3, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"折射率色散图已保存为: {filename3}")
    plt.show()
    plt.close()
    
    # 图表4: 厚度计算结果
    plt.figure(figsize=(8, 6))
    configure_plot_fonts()  # 配置中文字体
    categories = ['计算结果']
    thickness_values = [thickness_um]
    bars = plt.bar(categories, thickness_values, color=colors[3], alpha=0.8, 
                   edgecolor='black', linewidth=1.5)
    plt.title(f'外延层厚度计算结果 (θ={theta_i_deg}°)', fontsize=16, fontweight='bold', fontproperties=font_prop)
    plt.ylabel('厚度 (μm)', fontsize=14, fontweight='bold', fontproperties=font_prop)
    plt.grid(True, alpha=0.3, linewidth=0.8, axis='y')
    
    # 在条形图上添加数值标签
    for bar, value in zip(bars, thickness_values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                f'{value:.3f} μm', ha='center', va='bottom', 
                fontsize=14, fontweight='bold', fontproperties=font_prop)
    
    plt.tight_layout()
    filename4 = f'SiC_thickness_result_theta{theta_i_deg}deg{model_suffix}.png'
    plt.savefig(filename4, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"厚度结果图已保存为: {filename4}")
    plt.show()
    plt.close()
    
    
    # 图表6: 参数信息表格
    plt.figure(figsize=(10, 8))
    configure_plot_fonts()  # 配置中文字体
    plt.axis('off')
    
    # 参数信息表格
    model_type = "色散模型" if refractive_info['use_dispersion'] else "常数模型"
    param_data = [
        ['参数', '数值', '单位'],
        ['入射角', f'{theta_i_deg}', '°'],
        ['折射率模型', model_type, ''],
        ['平均折射率', f'{refractive_info["n1_avg"]:.4f}', ''],
        ['折射率 (空气)', f'{n0}', ''],
        ['光程差', f'{opd_cm*1e4:.3f}', 'μm'],
        ['计算厚度', f'{thickness_um:.3f}', 'μm']
    ]
    
    if refractive_info['use_dispersion']:
        param_data.insert(4, ['折射率变化', f'{(refractive_info["n1_values"].max()-refractive_info["n1_values"].min())*1000:.2f}', '×10⁻³'])
    
    # 表格
    table = plt.table(cellText=param_data[1:], colLabels=param_data[0],
                     cellLoc='center', loc='center',
                     colWidths=[0.4, 0.3, 0.3])
    
    # 设置表格样式
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 2.5)
    
    # 设置表头样式
    for i in range(len(param_data[0])):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white', fontproperties=font_prop)
    
    # 设置数据行样式
    for i in range(1, len(param_data)):
        for j in range(len(param_data[0])):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')
            else:
                table[(i, j)].set_facecolor('white')
            table[(i, j)].set_text_props(weight='bold', fontproperties=font_prop)
    
    plt.title(f'测量参数与结果 (θ={theta_i_deg}°)', fontsize=16, fontweight='bold', pad=20, fontproperties=font_prop)
    plt.tight_layout()
    
    filename6 = f'SiC_parameters_table_theta{theta_i_deg}deg{model_suffix}.png'
    plt.savefig(filename6, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"参数表格图已保存为: {filename6}")
    plt.show()
    plt.close()

def create_comparison_plot(thickness1, thickness2, theta1, theta2):
    """
    生成不同入射角测量结果比较图表
    
    参数:
    thickness1, thickness2: 两个厚度测量结果
    theta1, theta2: 对应的入射角
    """
    
    
    # 创建比较图表
    configure_plot_fonts()  # 配置中文字体
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # 子图1: 厚度比较条形图
    categories = [f'θ = {theta1}°', f'θ = {theta2}°']
    thickness_values = [thickness1, thickness2]
    colors = ['#1f77b4', '#ff7f0e']
    
    bars = ax1.bar(categories, thickness_values, color=colors, alpha=0.8, 
                   edgecolor='black', linewidth=1.5)
    ax1.set_title('不同入射角下的厚度测量结果', fontsize=16, fontweight='bold', pad=20, fontproperties=font_prop)
    ax1.set_ylabel('厚度 (μm)', fontsize=13, fontweight='bold', fontproperties=font_prop)
    ax1.grid(True, alpha=0.3, linewidth=0.8, axis='y')
    
    # 添加数值标签
    for bar, value in zip(bars, thickness_values):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                f'{value:.3f} μm', ha='center', va='bottom', 
                fontsize=13, fontweight='bold', fontproperties=font_prop)
    
    # 设置坐标轴样式
    ax1.tick_params(axis='both', which='major', labelsize=10, width=1.2)
    for spine in ax1.spines.values():
        spine.set_linewidth(1.2)
    
    # 子图2: 相对误差分析
    avg_thickness = (thickness1 + thickness2) / 2
    difference_percentage = abs(thickness1 - thickness2) / avg_thickness * 100
    
    # 误差分析饼图
    labels = ['测量一致性', '测量差异']
    sizes = [100 - difference_percentage, difference_percentage]
    colors_pie = ['#2ca02c', '#d62728']
    
    _, _, _ = ax2.pie(sizes, labels=labels, colors=colors_pie, 
                      autopct='%1.2f%%', startangle=90,
                      textprops={'fontsize': 11, 'fontweight': 'bold', 'fontproperties': font_prop})
    ax2.set_title('测量结果一致性分析', fontsize=16, fontweight='bold', pad=20, fontproperties=font_prop)
    
    # 添加统计信息文本框
    stats_text = f'平均厚度: {avg_thickness:.3f} μm\n'
    stats_text += f'相对差异: {difference_percentage:.2f}%\n'
    stats_text += f'绝对差异: {abs(thickness1-thickness2):.3f} μm'
    
    ax2.text(0.02, 0.02, stats_text, transform=ax2.transAxes, 
             fontsize=11, fontweight='bold', verticalalignment='bottom',
             bbox={'boxstyle': 'round', 'facecolor': 'wheat', 'alpha': 0.8},
             fontproperties=font_prop)
    
    plt.tight_layout(pad=3.0, h_pad=2.0, w_pad=3.0)
    
    # 保存比较图表
    filename = 'SiC_thickness_comparison_analysis.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    print(f"比较图表已保存为: {filename}")
    
    plt.show()
    plt.close()

def create_enhanced_comparison_plot(thickness1_disp, thickness2_disp, thickness1_const, thickness2_const, 
                                   theta1, theta2, ref_info1, ref_info2):
    """
    生成色散效应比较分析图表
    
    参数:
    thickness1_disp, thickness2_disp: 色散模型的厚度结果
    thickness1_const, thickness2_const: 常数模型的厚度结果
    theta1, theta2: 对应的入射角
    ref_info1, ref_info2: 折射率信息
    """
    
    # 创建2x2子图布局
    configure_plot_fonts()  # 配置中文字体
    _, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # 定义颜色
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    # 子图1: 厚度比较 - 色散vs常数模型
    categories = [f'θ={theta1}°\n色散', f'θ={theta1}°\n常数', f'θ={theta2}°\n色散', f'θ={theta2}°\n常数']
    thickness_values = [thickness1_disp, thickness1_const, thickness2_disp, thickness2_const]
    bar_colors = [colors[0], colors[1], colors[0], colors[1]]
    
    bars = ax1.bar(categories, thickness_values, color=bar_colors, alpha=0.8, 
                   edgecolor='black', linewidth=1.5)
    ax1.set_title('色散模型 vs 常数模型厚度比较', fontsize=14, fontweight='bold', pad=15, fontproperties=font_prop)
    ax1.set_ylabel('厚度 (μm)', fontsize=12, fontweight='bold', fontproperties=font_prop)
    ax1.grid(True, alpha=0.3, linewidth=0.8, axis='y')
    
    # 添加数值标签
    for bar, value in zip(bars, thickness_values):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{value:.3f}', ha='center', va='bottom', 
                fontsize=10, fontweight='bold', fontproperties=font_prop)
    
    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=colors[0], alpha=0.8, label='色散模型'),
                      Patch(facecolor=colors[1], alpha=0.8, label='常数模型')]
    ax1.legend(handles=legend_elements, loc='upper right', fontsize=10, prop=font_prop)
    
    # 子图2: 色散效应影响分析
    dispersion_effects = [
        abs(thickness1_disp - thickness1_const) / thickness1_const * 100,
        abs(thickness2_disp - thickness2_const) / thickness2_const * 100
    ]
    theta_labels = [f'θ = {theta1}°', f'θ = {theta2}°']
    
    bars2 = ax2.bar(theta_labels, dispersion_effects, color=[colors[2], colors[3]], alpha=0.8, 
                    edgecolor='black', linewidth=1.5)
    ax2.set_title('色散效应影响分析', fontsize=14, fontweight='bold', pad=15, fontproperties=font_prop)
    ax2.set_ylabel('相对误差 (%)', fontsize=12, fontweight='bold', fontproperties=font_prop)
    ax2.grid(True, alpha=0.3, linewidth=0.8, axis='y')
    
    # 添加数值标签
    for bar, value in zip(bars2, dispersion_effects):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                f'{value:.3f}%', ha='center', va='bottom', 
                fontsize=11, fontweight='bold', fontproperties=font_prop)
    
    # 子图3: 折射率色散曲线对比
    ax3.plot(ref_info1['wavelength_um'], ref_info1['n1_values'], 
             color=colors[0], linewidth=2.5, linestyle='-', 
             label=f'θ = {theta1}° (色散)')
    ax3.plot(ref_info2['wavelength_um'], ref_info2['n1_values'], 
             color=colors[1], linewidth=2.5, linestyle='--', 
             label=f'θ = {theta2}° (色散)')
    ax3.axhline(y=2.55, color=colors[4], linewidth=2, linestyle=':', 
               label='常数折射率 = 2.55')
    
    ax3.set_title('4H-SiC折射率色散特性', fontsize=14, fontweight='bold', pad=15, fontproperties=font_prop)
    ax3.set_xlabel('波长 (μm)', fontsize=12, fontweight='bold', fontproperties=font_prop)
    ax3.set_ylabel('折射率', fontsize=12, fontweight='bold', fontproperties=font_prop)
    ax3.grid(True, alpha=0.3, linewidth=0.8)
    ax3.legend(loc='upper right', fontsize=10, frameon=True, fancybox=True, shadow=True, prop=font_prop)
    
    # 子图4: 测量一致性分析
    # 计算两种模型下的一致性
    consistency_disp = 100 - abs(thickness1_disp - thickness2_disp) / ((thickness1_disp + thickness2_disp)/2) * 100
    consistency_const = 100 - abs(thickness1_const - thickness2_const) / ((thickness1_const + thickness2_const)/2) * 100
    
    models = ['色散模型', '常数模型']
    consistencies = [consistency_disp, consistency_const]
    colors_consistency = [colors[2], colors[3]]
    
    bars4 = ax4.bar(models, consistencies, color=colors_consistency, alpha=0.8, 
                    edgecolor='black', linewidth=1.5)
    ax4.set_title('测量一致性对比', fontsize=14, fontweight='bold', pad=15, fontproperties=font_prop)
    ax4.set_ylabel('一致性 (%)', fontsize=12, fontweight='bold', fontproperties=font_prop)
    ax4.grid(True, alpha=0.3, linewidth=0.8, axis='y')
    ax4.set_ylim(95, 100)  # 设置y轴范围以突出差异
    
    # 添加数值标签
    for bar, value in zip(bars4, consistencies):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.3f}%', ha='center', va='bottom', 
                fontsize=11, fontweight='bold', fontproperties=font_prop)
    
    # 一致性改进信息
    improvement = consistency_disp - consistency_const
    ax4.text(0.02, 0.98, f'一致性改进: {improvement:.3f}%', 
             transform=ax4.transAxes, fontsize=11, fontweight='bold', 
             verticalalignment='top', bbox={'boxstyle': 'round', 'facecolor': 'lightgreen', 'alpha': 0.8},
             fontproperties=font_prop)
    
    plt.tight_layout(pad=3.0, h_pad=3.0, w_pad=3.0)
    
    # 保存比较图表
    filename = 'SiC_enhanced_dispersion_comparison_analysis.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    print(f"比较图表已保存为: {filename}")
    
    plt.show()
    plt.close()


def create_simplified_comparison_plot(thickness1, thickness2, theta1, theta2, ref_info1, ref_info2):
    """
    生成简化比较分析图表
    
    参数:
    thickness1, thickness2: 两个厚度测量结果
    theta1, theta2: 对应的入射角
    ref_info1, ref_info2: 折射率信息
    """
    
    # 定义颜色
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    # 图表1: 厚度比较
    plt.figure(figsize=(10, 6))
    configure_plot_fonts()  # 配置中文字体
    categories = [f'θ = {theta1}°', f'θ = {theta2}°']
    thickness_values = [thickness1, thickness2]
    
    bars = plt.bar(categories, thickness_values, color=[colors[0], colors[1]], alpha=0.8, 
                   edgecolor='black', linewidth=1.5)
    plt.title('不同入射角下的厚度测量结果', fontsize=16, fontweight='bold', fontproperties=font_prop)
    plt.ylabel('厚度 (μm)', fontsize=14, fontweight='bold', fontproperties=font_prop)
    plt.grid(True, alpha=0.3, linewidth=0.8, axis='y')
    
    # 添加数值标签
    for bar, value in zip(bars, thickness_values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                f'{value:.3f} μm', ha='center', va='bottom', 
                fontsize=14, fontweight='bold', fontproperties=font_prop)
    
    plt.tight_layout()
    filename1 = 'SiC_thickness_comparison.png'
    plt.savefig(filename1, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"厚度比较图已保存为: {filename1}")
    plt.show()
    plt.close()
    
    # 图表2: 折射率色散曲线对比
    plt.figure(figsize=(10, 6))
    configure_plot_fonts()  # 配置中文字体
    plt.plot(ref_info1['wavelength_um'], ref_info1['n1_values'], 
             color=colors[0], linewidth=2.5, linestyle='-', 
             label=f'θ = {theta1}°')
    plt.plot(ref_info2['wavelength_um'], ref_info2['n1_values'], 
             color=colors[1], linewidth=2.5, linestyle='--', 
             label=f'θ = {theta2}°')
    
    plt.title('4H-SiC折射率色散特性对比', fontsize=16, fontweight='bold', fontproperties=font_prop)
    plt.xlabel('波长 (μm)', fontsize=14, fontweight='bold', fontproperties=font_prop)
    plt.ylabel('折射率', fontsize=14, fontweight='bold', fontproperties=font_prop)
    plt.grid(True, alpha=0.3, linewidth=0.8)
    plt.legend(loc='upper right', fontsize=12, frameon=True, fancybox=True, shadow=True, prop=font_prop)
    plt.tight_layout()
    
    filename2 = 'SiC_refractive_index_comparison.png'
    plt.savefig(filename2, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"折射率对比图已保存为: {filename2}")
    plt.show()
    plt.close()
    
    # 图表3: 测量一致性分析
    plt.figure(figsize=(8, 8))
    configure_plot_fonts()  # 配置中文字体
    avg_thickness = (thickness1 + thickness2) / 2
    consistency = 100 - abs(thickness1 - thickness2) / avg_thickness * 100
    
    # 一致性分析饼图
    labels = ['测量一致性', '测量差异']
    sizes = [consistency, 100 - consistency]
    colors_pie = [colors[2], colors[3]]
    
    plt.pie(sizes, labels=labels, colors=colors_pie, 
            autopct='%1.2f%%', startangle=90,
            textprops={'fontsize': 14, 'fontweight': 'bold', 'fontproperties': font_prop})
    plt.title('测量结果一致性分析', fontsize=16, fontweight='bold', fontproperties=font_prop)
    plt.tight_layout()
    
    filename3 = 'SiC_consistency_analysis.png'
    plt.savefig(filename3, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"一致性分析图已保存为: {filename3}")
    plt.show()
    plt.close()
    
    # 图表4: 参数信息表格
    plt.figure(figsize=(10, 8))
    configure_plot_fonts()  # 配置中文字体
    plt.axis('off')
    
    # 参数信息表格
    param_data = [
        ['参数', '数值', '单位'],
        ['入射角1', f'{theta1}', '°'],
        ['入射角2', f'{theta2}', '°'],
        ['厚度1', f'{thickness1:.3f}', 'μm'],
        ['厚度2', f'{thickness2:.3f}', 'μm'],
        ['平均厚度', f'{avg_thickness:.3f}', 'μm'],
        ['相对差异', f'{abs(thickness1-thickness2)/avg_thickness*100:.2f}', '%'],
        ['平均折射率', f'{ref_info1["n1_avg"]:.4f}', ''],
        ['折射率变化', f'{(ref_info1["n1_values"].max()-ref_info1["n1_values"].min())*1000:.2f}', '×10⁻³']
    ]
    
    # 表格
    table = plt.table(cellText=param_data[1:], colLabels=param_data[0],
                     cellLoc='center', loc='center',
                     colWidths=[0.4, 0.3, 0.3])
    
    # 设置表格样式
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 2.5)
    
    # 设置表头样式
    for i in range(len(param_data[0])):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white', fontproperties=font_prop)
    
    # 设置数据行样式
    for i in range(1, len(param_data)):
        for j in range(len(param_data[0])):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')
            else:
                table[(i, j)].set_facecolor('white')
            table[(i, j)].set_text_props(weight='bold', fontproperties=font_prop)
    
    plt.title('测量参数与结果汇总', fontsize=16, fontweight='bold', pad=20, fontproperties=font_prop)
    plt.tight_layout()
    
    filename4 = 'SiC_parameters_summary.png'
    plt.savefig(filename4, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"参数汇总图已保存为: {filename4}")
    plt.show()
    plt.close()


# --- 主程序执行 ---
try:
    print("=" * 80)
    print("4H-SiC外延层厚度测量")
    print("=" * 80)
    
    # 处理附件1 - 使用色散模型
    print("\n【附件1分析 - 入射角10°】")
    print("-" * 50)
    filepath1 = '附件1.xlsx'
    theta1 = 10
    
    # 色散模型分析
    thickness1, ref_info1 = calculate_thickness_fft_dispersive(filepath1, theta1)
    print(f"厚度结果: {thickness1:.4f} μm")

    # 处理附件2 - 使用色散模型
    print("\n【附件2分析 - 入射角15°】")
    print("-" * 50)
    filepath2 = '附件2.xlsx'
    theta2 = 15
    
    # 色散模型分析
    thickness2, ref_info2 = calculate_thickness_fft_dispersive(filepath2, theta2)
    print(f"厚度结果: {thickness2:.4f} μm")

    # --- 结果分析 ---
    print("\n" + "=" * 80)
    print("【结果汇总与分析】")
    print("=" * 80)
    
    # 计算平均厚度和差异
    avg_thickness = (thickness1 + thickness2) / 2
    difference_percentage = abs(thickness1 - thickness2) / avg_thickness * 100
    
    print(f"\n【测量结果】")
    print(f"10°入射角厚度: {thickness1:.4f} μm")
    print(f"15°入射角厚度: {thickness2:.4f} μm")
    print(f"平均厚度: {avg_thickness:.4f} μm")
    print(f"两次测量结果的相对差异: {difference_percentage:.4f} %")
    
    # 折射率分析
    print(f"\n【折射率分析】")
    print(f"折射率范围: {ref_info1['n1_values'].min():.4f} - {ref_info1['n1_values'].max():.4f}")
    print(f"平均折射率: {ref_info1['n1_avg']:.4f}")
    print(f"折射率变化幅度: {(ref_info1['n1_values'].max()-ref_info1['n1_values'].min())*1000:.2f} ×10⁻³")
    
    # 创建简化的比较分析图表
    print("\n正在生成比较分析图表...")
    create_simplified_comparison_plot(thickness1, thickness2, theta1, theta2, ref_info1, ref_info2)
    

except FileNotFoundError:
    print("错误：找不到数据文件 '附件1.xlsx' 或 '附件2.xlsx'。请确保文件与脚本在同一目录下。")
except Exception as e:
    print(f"发生错误: {e}")
    import traceback
    traceback.print_exc()