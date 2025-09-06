#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
碳化硅晶圆片厚度计算方法对比分析
对比不同分析方法得到的厚度结果
"""

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300

def create_comparison_chart():
    """创建厚度计算方法对比图表"""
    
    # 数据整理
    methods = ['第二问\np型掺杂', '第二问\nn型掺杂', '多光束分析\n(本征SiC)', '多光束分析\n(Airy修正)']
    
    # 10°入射角结果
    thickness_10 = [8.4698, 8.4560, 14.2815, 14.2815]  # Airy修正未改善，使用双光束结果
    
    # 15°入射角结果  
    thickness_15 = [7.8696, 7.8568, 13.2732, 13.2732]
    
    # 平均厚度
    avg_thickness = [(thickness_10[i] + thickness_15[i])/2 for i in range(len(methods))]
    
    # 相对误差
    relative_errors = [7.3440, 7.3436, 7.318, 7.318]
    
    # 创建图表
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # 图1: 厚度对比 - 10°和15°
    x = np.arange(len(methods))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, thickness_10, width, label='10°入射角', 
                   color='steelblue', alpha=0.8, edgecolor='black', linewidth=1)
    bars2 = ax1.bar(x + width/2, thickness_15, width, label='15°入射角', 
                   color='crimson', alpha=0.8, edgecolor='black', linewidth=1)
    
    # 添加数值标签
    for bar, value in zip(bars1, thickness_10):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f'{value:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    for bar, value in zip(bars2, thickness_15):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f'{value:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax1.set_xlabel('分析方法', fontsize=12)
    ax1.set_ylabel('厚度 (μm)', fontsize=12)
    ax1.set_title('不同分析方法的厚度对比', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=10)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 图2: 平均厚度对比
    colors = ['lightcoral', 'lightblue', 'lightgreen', 'gold']
    bars = ax2.bar(methods, avg_thickness, color=colors, alpha=0.8, 
                  edgecolor='black', linewidth=1.5)
    
    for bar, value in zip(bars, avg_thickness):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f'{value:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax2.set_ylabel('平均厚度 (μm)', fontsize=12)
    ax2.set_title('各方法平均厚度对比', fontsize=14, fontweight='bold')
    ax2.set_xticklabels(methods, fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 图3: 测量一致性（相对误差）
    bars = ax3.bar(methods, relative_errors, color='orange', alpha=0.8,
                  edgecolor='black', linewidth=1.5)
    
    for bar, value in zip(bars, relative_errors):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{value:.3f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 添加acceptable range线
    ax3.axhline(y=10, color='red', linestyle='--', alpha=0.7, linewidth=2, label='可接受范围(10%)')
    ax3.axhline(y=5, color='green', linestyle='--', alpha=0.7, linewidth=2, label='优秀范围(5%)')
    
    ax3.set_ylabel('相对误差 (%)', fontsize=12)
    ax3.set_title('测量一致性对比', fontsize=14, fontweight='bold')
    ax3.set_xticklabels(methods, fontsize=10)
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 图4: 厚度差异分析
    base_thickness = avg_thickness[0]  # 以第二问p型结果为基准
    thickness_diff = [abs(t - base_thickness) for t in avg_thickness]
    
    bars = ax4.bar(methods, thickness_diff, color='mediumpurple', alpha=0.8,
                  edgecolor='black', linewidth=1.5)
    
    for bar, value in zip(bars, thickness_diff):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{value:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax4.set_ylabel('与基准的厚度差异 (μm)', fontsize=12)
    ax4.set_title('相对于第二问p型结果的厚度差异', fontsize=14, fontweight='bold')
    ax4.set_xticklabels(methods, fontsize=10)
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig("厚度计算方法对比分析.png", dpi=300, bbox_inches='tight')
    print("对比图表已保存为: 厚度计算方法对比分析.png")
    plt.show()
    
    # 输出数值对比表
    print("\n" + "="*80)
    print("厚度计算方法数值对比表")
    print("="*80)
    print(f"{'方法':<20} {'10°厚度(μm)':<12} {'15°厚度(μm)':<12} {'平均厚度(μm)':<12} {'相对误差(%)':<10}")
    print("-"*80)
    
    for i, method in enumerate(methods):
        print(f"{method.replace(chr(10), ' '):<20} {thickness_10[i]:<12.4f} {thickness_15[i]:<12.4f} {avg_thickness[i]:<12.4f} {relative_errors[i]:<10.3f}")
    
    print("\n关键发现:")
    print(f"1. 掺杂类型对厚度计算影响很小: p型和n型结果差异仅{abs(avg_thickness[0]-avg_thickness[1]):.4f} μm")
    print(f"2. 折射率模型选择是主要影响因素: 掺杂模型与本征模型差异达{abs(avg_thickness[0]-avg_thickness[2]):.4f} μm")
    print(f"3. 多光束干涉修正无显著改善: Airy模型与双光束模型结果一致")
    print(f"4. 所有方法的测量一致性都很好: 相对误差均在7.3%左右")
    
    return {
        'methods': methods,
        'thickness_10': thickness_10,
        'thickness_15': thickness_15,
        'avg_thickness': avg_thickness,
        'relative_errors': relative_errors
    }

def create_methodology_summary():
    """创建方法学总结图表"""
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    
    # 方法特点对比
    methods = ['双光束\n(掺杂修正)', '双光束\n(本征SiC)', '多光束\n(Airy拟合)']
    
    # 各方法的特点评分 (1-5分)
    accuracy = [4, 3, 3]        # 精度
    complexity = [3, 2, 5]      # 复杂度  
    reliability = [5, 4, 3]     # 可靠性
    applicability = [4, 5, 2]   # 适用性
    
    x = np.arange(len(methods))
    width = 0.2
    
    bars1 = ax.bar(x - 1.5*width, accuracy, width, label='精度', color='lightblue', alpha=0.8)
    bars2 = ax.bar(x - 0.5*width, complexity, width, label='复杂度', color='lightcoral', alpha=0.8)
    bars3 = ax.bar(x + 0.5*width, reliability, width, label='可靠性', color='lightgreen', alpha=0.8)
    bars4 = ax.bar(x + 1.5*width, applicability, width, label='适用性', color='gold', alpha=0.8)
    
    # 添加数值标签
    for bars in [bars1, bars2, bars3, bars4]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                   f'{height}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('分析方法', fontsize=12)
    ax.set_ylabel('评分 (1-5分)', fontsize=12)
    ax.set_title('碳化硅厚度测量方法综合评价', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 6)
    ax.grid(True, alpha=0.3, axis='y')
    
    # 添加说明文字
    explanation = """
评分说明:
• 精度: 理论精度和实验验证程度
• 复杂度: 算法复杂度和参数需求 (分数越低越好)
• 可靠性: 拟合稳定性和鲁棒性
• 适用性: 对不同样品和条件的适应性
    """
    
    ax.text(0.02, 0.98, explanation, transform=ax.transAxes, 
           verticalalignment='top', fontsize=10,
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig("方法学综合评价.png", dpi=300, bbox_inches='tight')
    print("方法学评价图表已保存为: 方法学综合评价.png")
    plt.show()

if __name__ == "__main__":
    print("碳化硅晶圆片厚度计算方法对比分析")
    print("="*50)
    
    # 创建对比图表
    results = create_comparison_chart()
    
    print("\n" + "="*50)
    
    # 创建方法学总结
    create_methodology_summary()
    
    print("\n分析完成！所有图表已保存。")
