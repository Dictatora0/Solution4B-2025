import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 设置中文显示
import platform
if platform.system() == 'Darwin':  # macOS
    plt.rcParams["font.family"] = ["STHeiti", "PingFang HK", "Heiti TC", "sans-serif"]
else:
    plt.rcParams["font.family"] = ["SimHei", "DejaVu Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

def compare_methods():
    """对比传统方法和FFT方法的结果"""
    
    print("4H-SiC厚度测量方法对比分析")
    print("=" * 50)
    
    # 传统方法结果（从第二问2.py的输出）
    traditional_results = {
        'p_type': {
            '10_deg': 13.0232,
            '15_deg': 12.5062,
            'average': 12.7647,
            'variation': 4.0508
        },
        'n_type': {
            '10_deg': 13.0348,
            '15_deg': 12.5173,
            'average': 12.7761,
            'variation': 4.0501
        }
    }
    
    # FFT方法结果（从fft_analysis.py的输出）
    fft_results = {
        'p_type': {
            '10_deg': 8300.0071,
            '15_deg': 6669.3171,
            'average': 7484.6621,
            'variation': 10.89
        },
        'n_type': {
            '10_deg': 8307.3655,
            '15_deg': 6675.2774,
            'average': 7491.3214,
            'variation': 10.89
        }
    }
    
    print("\n【传统方法 - 极小值检测与线性拟合】")
    print("-" * 40)
    print(f"p型掺杂:")
    print(f"  10°: {traditional_results['p_type']['10_deg']:.4f} μm")
    print(f"  15°: {traditional_results['p_type']['15_deg']:.4f} μm")
    print(f"  平均: {traditional_results['p_type']['average']:.4f} μm")
    print(f"  变异: {traditional_results['p_type']['variation']:.2f}%")
    
    print(f"\nn型掺杂:")
    print(f"  10°: {traditional_results['n_type']['10_deg']:.4f} μm")
    print(f"  15°: {traditional_results['n_type']['15_deg']:.4f} μm")
    print(f"  平均: {traditional_results['n_type']['average']:.4f} μm")
    print(f"  变异: {traditional_results['n_type']['variation']:.2f}%")
    
    print(f"\n【FFT方法 - 傅里叶变换主峰分析】")
    print("-" * 40)
    print(f"p型掺杂:")
    print(f"  10°: {fft_results['p_type']['10_deg']:.4f} μm")
    print(f"  15°: {fft_results['p_type']['15_deg']:.4f} μm")
    print(f"  平均: {fft_results['p_type']['average']:.4f} μm")
    print(f"  变异: {fft_results['p_type']['variation']:.2f}%")
    
    print(f"\nn型掺杂:")
    print(f"  10°: {fft_results['n_type']['10_deg']:.4f} μm")
    print(f"  15°: {fft_results['n_type']['15_deg']:.4f} μm")
    print(f"  平均: {fft_results['n_type']['average']:.4f} μm")
    print(f"  变异: {fft_results['n_type']['variation']:.2f}%")
    
    # 差异分析
    print(f"\n【方法对比分析】")
    print("-" * 40)
    
    p_ratio = fft_results['p_type']['average'] / traditional_results['p_type']['average']
    n_ratio = fft_results['n_type']['average'] / traditional_results['n_type']['average']
    
    print(f"厚度比值 (FFT/传统):")
    print(f"  p型: {p_ratio:.1f}倍")
    print(f"  n型: {n_ratio:.1f}倍")
    
    print(f"\n一致性对比:")
    print(f"  传统方法变异系数: p型 {traditional_results['p_type']['variation']:.2f}%, n型 {traditional_results['n_type']['variation']:.2f}%")
    print(f"  FFT方法变异系数: p型 {fft_results['p_type']['variation']:.2f}%, n型 {fft_results['n_type']['variation']:.2f}%")
    
    # 可视化对比
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # 厚度对比图
    methods = ['传统方法', 'FFT方法']
    p_values = [traditional_results['p_type']['average'], fft_results['p_type']['average']]
    n_values = [traditional_results['n_type']['average'], fft_results['n_type']['average']]
    
    x = np.arange(len(methods))
    width = 0.35
    
    ax1.bar(x - width/2, p_values, width, label='p型掺杂', alpha=0.8, color='lightblue')
    ax1.bar(x + width/2, n_values, width, label='n型掺杂', alpha=0.8, color='lightcoral')
    
    ax1.set_ylabel('厚度 (μm)')
    ax1.set_title('不同方法厚度测量结果对比')
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')  # 使用对数尺度显示巨大差异
    
    # 变异系数对比图
    p_variations = [traditional_results['p_type']['variation'], fft_results['p_type']['variation']]
    n_variations = [traditional_results['n_type']['variation'], fft_results['n_type']['variation']]
    
    ax2.bar(x - width/2, p_variations, width, label='p型掺杂', alpha=0.8, color='lightblue')
    ax2.bar(x + width/2, n_variations, width, label='n型掺杂', alpha=0.8, color='lightcoral')
    
    ax2.set_ylabel('变异系数 (%)')
    ax2.set_title('测量一致性对比（变异系数）')
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('厚度计算方法对比分析.png', dpi=300, bbox_inches='tight')
    print(f"\n对比图已保存为: 厚度计算方法对比分析.png")
    plt.show()
    
    # 问题分析
    print(f"\n【问题分析与改进建议】")
    print("-" * 40)
    print(f"1. 数量级差异原因:")
    print(f"   • FFT方法可能识别了错误的主频")
    print(f"   • 光程差到厚度的转换公式需要验证")
    print(f"   • 数据预处理（去趋势、窗函数）可能影响结果")
    
    print(f"\n2. FFT方法的理论优势:")
    print(f"   ✓ 能够分离不同频率成分")
    print(f"   ✓ 消除多光束干涉的高次谐波影响")
    print(f"   ✓ 提供频域分析视角")
    
    print(f"\n3. 当前FFT实现的问题:")
    print(f"   ✗ 主峰识别可能不准确")
    print(f"   ✗ 光程差范围设置可能不当")
    print(f"   ✗ 滤波参数需要优化")
    
    print(f"\n4. 改进建议:")
    print(f"   → 重新校验光程差计算公式")
    print(f"   → 调整主峰搜索范围")
    print(f"   → 优化数据预处理步骤")
    print(f"   → 与已知厚度样品进行验证")
    
    return traditional_results, fft_results

if __name__ == "__main__":
    traditional, fft = compare_methods()
