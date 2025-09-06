import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.interpolate import interp1d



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
except:
    pass

# 强制指定中文字体路径
chinese_font_paths = [
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",  # Arial Unicode MS
    "/System/Library/AssetsV2/com_apple_MobileAsset_Font7/3419f2a427639ad8c8e139149a287865a90fa17e.asset/AssetData/PingFang.ttc",  # PingFang HK
    "/System/Library/Fonts/ヒラギノ角ゴシック W2.ttc",  # Hiragino Sans
    "/System/Library/Fonts/STHeiti Light.ttc"  # STHeiti
]

# 找到第一个可用的中文字体
selected_font_path = None
selected_font_name = None

for font_path in chinese_font_paths:
    if os.path.exists(font_path):
        selected_font_path = font_path
        if "Arial Unicode" in font_path:
            selected_font_name = "Arial Unicode MS"
        elif "PingFang" in font_path:
            selected_font_name = "PingFang HK"
        elif "ヒラギノ" in font_path:
            selected_font_name = "Hiragino Sans"
        elif "STHeiti" in font_path:
            selected_font_name = "STHeiti"
        break

if selected_font_path:
    # 使用FontProperties直接指定字体
    font_prop = fm.FontProperties(fname=selected_font_path)
    matplotlib.rcParams['font.sans-serif'] = [selected_font_name]
    matplotlib.rcParams['font.family'] = 'sans-serif'
    matplotlib.rcParams['axes.unicode_minus'] = False
    
    # 强制设置字体
    plt.rcParams.update({
        'font.sans-serif': [selected_font_name],
        'font.family': 'sans-serif',
        'axes.unicode_minus': False
    })
    
    print(f"已强制设置中文字体: {selected_font_name}")
    print(f"字体路径: {selected_font_path}")
else:
    # 备用方案
    matplotlib.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Hiragino Sans', 'STHeiti', 'SimHei']
    matplotlib.rcParams['font.family'] = 'sans-serif'
    matplotlib.rcParams['axes.unicode_minus'] = False
    print("警告: 未找到指定字体文件，使用备用字体设置")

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
# 碳化硅 (4H-SiC) 在中红外波段的折射率近似值
n1 = 2.55
# 空气的折射率
n0 = 1.0

def create_publication_plots(wavenumber_cm, reflectance, freq_axis, magnitude, 
                           dominant_peak_idx, opd_cm, theta_i_deg, thickness_um):
    """
    创建适合论文发表的高质量图表
    
    参数:
    wavenumber_cm: 波数数组
    reflectance: 反射率数组
    freq_axis: FFT频率轴
    magnitude: FFT幅度谱
    dominant_peak_idx: 主导峰值索引
    opd_cm: 光程差
    theta_i_deg: 入射角
    thickness_um: 计算出的厚度
    
    返回:
    thickness_um: 厚度值
    """
    
    # 设置论文级样式
    plt.style.use('default')  # 使用默认样式，然后自定义
    
    # 创建2x2的子图布局，增加图形尺寸以提供更多空间
    _ = plt.figure(figsize=(16, 12))
    
    # 定义颜色和线型
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    line_styles = ['-', '--', '-.', ':', '-']
    
    # 子图1: 原始干涉光谱
    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(wavenumber_cm, reflectance, color=colors[0], linewidth=2.5, 
             linestyle=line_styles[0], label=f'入射角 = {theta_i_deg}°')
    ax1.set_title('(a) 碳化硅外延层红外干涉光谱', fontsize=16, fontweight='bold', pad=20, fontproperties=font_prop)
    ax1.set_xlabel('波数 (cm⁻¹)', fontsize=13, fontweight='bold', fontproperties=font_prop)
    ax1.set_ylabel('反射率 (%)', fontsize=13, fontweight='bold', fontproperties=font_prop)
    ax1.grid(True, alpha=0.3, linewidth=0.8)
    ax1.legend(loc='upper right', fontsize=11, frameon=True, fancybox=True, shadow=True, prop=font_prop, bbox_to_anchor=(0.98, 0.98))
    
    # 设置坐标轴样式
    ax1.tick_params(axis='both', which='major', labelsize=10, width=1.2)
    ax1.spines['top'].set_linewidth(1.2)
    ax1.spines['right'].set_linewidth(1.2)
    ax1.spines['bottom'].set_linewidth(1.2)
    ax1.spines['left'].set_linewidth(1.2)
    
    # 子图2: FFT幅度谱
    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(freq_axis * 1e4, magnitude, color=colors[1], linewidth=2.5, 
             linestyle=line_styles[0], label='FFT幅度谱')
    ax2.plot(opd_cm * 1e4, magnitude[dominant_peak_idx], 'o', color=colors[2], 
             markersize=8, markeredgecolor='black', markeredgewidth=1.5,
             label=f'主导峰值\nOPD = {opd_cm*1e4:.1f} μm')
    ax2.set_title('(b) 傅里叶变换幅度谱', fontsize=16, fontweight='bold', pad=20, fontproperties=font_prop)
    ax2.set_xlabel('光程差 (μm)', fontsize=13, fontweight='bold', fontproperties=font_prop)
    ax2.set_ylabel('幅度', fontsize=13, fontweight='bold', fontproperties=font_prop)
    ax2.grid(True, alpha=0.3, linewidth=0.8)
    ax2.legend(loc='upper right', fontsize=11, frameon=True, fancybox=True, shadow=True, prop=font_prop, bbox_to_anchor=(0.98, 0.98))
    ax2.set_xlim(0, (freq_axis.max() * 1e4) / 5)
    
    # 设置坐标轴样式
    ax2.tick_params(axis='both', which='major', labelsize=10, width=1.2)
    ax2.spines['top'].set_linewidth(1.2)
    ax2.spines['right'].set_linewidth(1.2)
    ax2.spines['bottom'].set_linewidth(1.2)
    ax2.spines['left'].set_linewidth(1.2)
    
    # 子图3: 厚度计算结果展示
    ax3 = plt.subplot(2, 2, 3)
    # 创建厚度结果的条形图
    categories = ['计算结果']
    thickness_values = [thickness_um]
    bars = ax3.bar(categories, thickness_values, color=colors[3], alpha=0.8, 
                   edgecolor='black', linewidth=1.5)
    ax3.set_title('(c) 外延层厚度计算结果', fontsize=16, fontweight='bold', pad=20, fontproperties=font_prop)
    ax3.set_ylabel('厚度 (μm)', fontsize=13, fontweight='bold', fontproperties=font_prop)
    ax3.grid(True, alpha=0.3, linewidth=0.8, axis='y')
    
    # 在条形图上添加数值标签
    for bar, value in zip(bars, thickness_values):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                f'{value:.3f} μm', ha='center', va='bottom', 
                fontsize=13, fontweight='bold', fontproperties=font_prop)
    
    # 设置坐标轴样式
    ax3.tick_params(axis='both', which='major', labelsize=10, width=1.2)
    ax3.spines['top'].set_linewidth(1.2)
    ax3.spines['right'].set_linewidth(1.2)
    ax3.spines['bottom'].set_linewidth(1.2)
    ax3.spines['left'].set_linewidth(1.2)
    
    # 子图4: 参数信息表格
    ax4 = plt.subplot(2, 2, 4)
    ax4.axis('off')
    
    # 创建参数信息表格
    param_data = [
        ['参数', '数值', '单位'],
        ['入射角', f'{theta_i_deg}', '°'],
        ['折射率 (SiC)', f'{n1}', ''],
        ['折射率 (空气)', f'{n0}', ''],
        ['光程差', f'{opd_cm*1e4:.3f}', 'μm'],
        ['计算厚度', f'{thickness_um:.3f}', 'μm']
    ]
    
    # 创建表格
    table = ax4.table(cellText=param_data[1:], colLabels=param_data[0],
                     cellLoc='center', loc='center',
                     colWidths=[0.4, 0.3, 0.3])
    
    # 设置表格样式
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.2)
    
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
    
    ax4.set_title('(d) 测量参数与结果', fontsize=16, fontweight='bold', pad=20, fontproperties=font_prop)
    
    # 调整子图间距，增加更多空间
    plt.tight_layout(pad=3.0, h_pad=3.0, w_pad=3.0)
    
    # 保存高分辨率图片
    filename = f'SiC_epitaxial_thickness_analysis_theta{theta_i_deg}deg.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    print(f"图表已保存为: {filename}")
    
    # 显示图表
    plt.show()
    
    return thickness_um

def calculate_thickness_fft(filepath, theta_i_deg):
    """
    使用傅里叶变换法计算外延层厚度

    参数:
    filepath (str): 数据文件的路径 (.xlsx)
    theta_i_deg (float): 入射角 (度)

    返回:
    float: 计算出的厚度 (微米)
    """
    # --- 1. 数据加载和预处理 ---
    df = pd.read_excel(filepath, header=None, names=['wavenumber', 'reflectance'])
    df['wavenumber'] = pd.to_numeric(df['wavenumber'], errors='coerce')
    df['reflectance'] = pd.to_numeric(df['reflectance'], errors='coerce')
    df = df.dropna(subset=['wavenumber', 'reflectance'])
    
    # 将入射角从度转换为弧度
    theta_i_rad = np.deg2rad(theta_i_deg)
    
    # 使用斯涅尔定律计算折射角: n0 * sin(theta_i) = n1 * sin(theta_t)
    sin_theta_t = (n0 / n1) * np.sin(theta_i_rad)
    theta_t_rad = np.arcsin(sin_theta_t)
    
    wavenumber_cm = df['wavenumber'].values
    reflectance = df['reflectance'].values
    
    # 为了进行FFT，需要将数据插值到等间距的波数点上
    wavenumber_uniform = np.linspace(wavenumber_cm.min(), wavenumber_cm.max(), len(wavenumber_cm))
    
    # 然后，创建插值函数
    interp_func = interp1d(wavenumber_cm, reflectance, kind='cubic')
    
    # 得到等间距的反射率数据
    reflectance_uniform = interp_func(wavenumber_uniform)
    
    # --- 2. 执行傅里叶变换 ---
    # 傅里叶变换的点数
    N = len(reflectance_uniform)
    # 波数间隔 (单位: cm^-1)
    delta_v = wavenumber_uniform[1] - wavenumber_uniform[0]
    
    # 执行FFT
    yf = np.fft.fft(reflectance_uniform)
    # 计算FFT的幅度谱
    magnitude = 2.0/N * np.abs(yf[:N//2])
    
    # 创建FFT对应的频率轴（这里的"频率"单位是 cm，对应光程差）
    # 频率轴的单位是 1 / (cm^-1) = cm
    freq_axis = np.fft.fftfreq(N, delta_v)[:N//2]
    
    # --- 3. 寻找峰值 ---
    # 寻找幅度谱中的峰值，忽略直流分量 (第一个点)
    # 设置一个最小高度阈值，以避免噪声干扰
    peaks, properties = find_peaks(magnitude, height=np.mean(magnitude) + 2*np.std(magnitude))
    
    if len(peaks) == 0:
        raise ValueError("在FFT频谱中未找到显著峰值，请检查数据或参数。")

    # 最显著的峰值是幅度最大的那个
    dominant_peak_idx = peaks[np.argmax(properties['peak_heights'])]
    opd_cm = freq_axis[dominant_peak_idx]
    
    # --- 4. 计算厚度 ---
    # 公式: OPD = 2 * n1 * d * cos(theta_t)
    # 所以 d = OPD / (2 * n1 * cos(theta_t))
    # 注意单位换算：opd_cm 单位是 cm
    
    thickness_cm = opd_cm / (2 * n1 * np.cos(theta_t_rad))
    
    # 将厚度从 cm 转换为微米 (μm)
    thickness_um = thickness_cm * 1e4
    
    # --- 5. 论文级可视化 ---
    return create_publication_plots(wavenumber_cm, reflectance, freq_axis, magnitude, 
                                   dominant_peak_idx, opd_cm, theta_i_deg, thickness_um)

def create_comparison_plot(thickness1, thickness2, theta1, theta2):
    """
    创建两个不同入射角测量结果的比较图表
    
    参数:
    thickness1, thickness2: 两个厚度测量结果
    theta1, theta2: 对应的入射角
    """
    
    # 使用全局字体设置
    
    # 创建比较图表，增加图形尺寸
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
    
    # 创建误差分析饼图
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

# --- 主程序执行 ---
try:
    # 处理附件1
    filepath1 = '附件1.xlsx'
    theta1 = 10
    thickness1 = calculate_thickness_fft(filepath1, theta1)
    print(f"对于附件1 (入射角 = {theta1}°), 计算出的外延层厚度为: {thickness1:.4f} μm")

    # 处理附件2
    filepath2 = '附件2.xlsx'
    theta2 = 15
    thickness2 = calculate_thickness_fft(filepath2, theta2)
    print(f"对于附件2 (入射角 = {theta2}°), 计算出的外延层厚度为: {thickness2:.4f} μm")

    # --- 结果分析 ---
    avg_thickness = (thickness1 + thickness2) / 2
    difference_percentage = abs(thickness1 - thickness2) / avg_thickness * 100
    print("\n--- 结果汇总 ---")
    print(f"平均厚度: {avg_thickness:.4f} μm")
    print(f"两次测量结果的相对差异: {difference_percentage:.4f} %")
    
    # 创建比较分析图表
    print("\n正在生成比较分析图表...")
    create_comparison_plot(thickness1, thickness2, theta1, theta2)

except FileNotFoundError:
    print("错误：找不到数据文件 '附件 1.xlsx' 或 '附件 2.xlsx'。请确保文件与脚本在同一目录下。")
except Exception as e:
    print(f"发生错误: {e}")