#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多光束干涉必要条件分析算法
基于物理原理判断硅晶圆片测试结果中是否出现多光束干涉
"""

import pandas as pd
import numpy as np
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class MultiBeamConditionAnalyzer:
    """多光束干涉必要条件分析器"""
    
    def __init__(self):
        """
        多光束干涉的必要条件：
        1. 相干条件：界面反射系数足够大，产生多次反射
        2. 振幅条件：多次反射光束有可观测强度
        3. 相位条件：界面相移稳定
        4. 几何条件：薄膜厚度与波长可比
        
        实验判断标准：
        - 峰值锐化：多光束干涉使峰更锐利
        - 高对比度：峰谷差异明显
        - 峰形一致：多个峰的形状和高度相似
        - 足够峰数：至少5个清晰的干涉峰
        """
        pass
    
    def load_data(self, file_path):
        """加载光谱数据"""
        try:
            data = pd.read_excel(file_path)
            wavenumbers = data.iloc[:, 0].values
            reflectance = data.iloc[:, 1].values
            return wavenumbers, reflectance
        except Exception as e:
            print(f"数据加载失败: {e}")
            return None, None
    
    def calculate_spectral_statistics(self, wavenumbers, reflectance):
        """计算光谱统计特征"""
        stats = {
            'wavenumber_range': (wavenumbers.min(), wavenumbers.max()),
            'reflectance_range': (reflectance.min(), reflectance.max()),
            'reflectance_std': np.std(reflectance),
            'reflectance_mean': np.mean(reflectance),
            'dynamic_range': reflectance.max() - reflectance.min(),
            'snr_estimate': np.mean(reflectance) / np.std(reflectance)
        }
        return stats
    
    def detect_interference_peaks(self, wavenumbers, reflectance):
        """检测干涉峰值和谷值"""
        # 自适应参数计算
        reflectance_std = np.std(reflectance)
        reflectance_range = reflectance.max() - reflectance.min()
        wavenumber_step = np.median(np.diff(wavenumbers))
        
        # 基于数据特征的自适应阈值
        adaptive_prominence = max(0.1 * reflectance_std, 0.02 * reflectance_range)
        typical_peak_width = 10.0  # cm^-1, 基于硅干涉物理预期
        adaptive_distance = max(5, int(typical_peak_width / wavenumber_step / 2))
        
        # 检测峰值和谷值
        peaks, peak_props = find_peaks(
            reflectance, 
            distance=adaptive_distance,
            prominence=adaptive_prominence,
            width=1,
            rel_height=0.5
        )
        
        valleys, _ = find_peaks(
            -reflectance,
            distance=adaptive_distance,
            prominence=adaptive_prominence,
            width=1
        )
        
        return peaks, valleys, peak_props, wavenumber_step
    
    def calculate_peak_sharpness_advanced(self, wavenumbers, reflectance, peaks, wavenumber_step):
        """
        改进的峰锐度计算方法
        方案一：二阶导数法（主要方法）- 直接测量峰顶曲率
        方案二：峰顶区域拟合法（备用方法）- 对峰顶进行二次多项式拟合
        """
        
        # 方案一：二阶导数法（推荐）
        try:
            # 对光谱数据进行轻微平滑，减少噪声对导数计算的影响
            from scipy.ndimage import gaussian_filter1d
            smoothed_reflectance = gaussian_filter1d(reflectance, sigma=1.0)
            
            # 计算二阶导数
            first_derivative = np.gradient(smoothed_reflectance, wavenumbers)
            second_derivative = np.gradient(first_derivative, wavenumbers)
            
            # 提取峰值位置的二阶导数（曲率）
            peak_curvatures = second_derivative[peaks]
            
            # 对于峰值，二阶导数应为负值，绝对值越大表示峰越锐利
            abs_curvatures = np.abs(peak_curvatures)
            mean_curvature = np.mean(abs_curvatures)
            
            # 建立基于数据特征的自适应阈值
            # 多光束干涉的峰应该显著比噪声的"假峰"更锐利
            noise_level = np.std(second_derivative)
            curvature_threshold = 3 * noise_level  # 3σ准则
            
            # 为了向后兼容，也计算传统的峰宽度作为备用
            backup_width = 0
            
            print(f"    二阶导数法: 平均曲率 = {mean_curvature:.4f}, 阈值 = {curvature_threshold:.4f}")
            
            return mean_curvature, curvature_threshold, backup_width
            
        except ImportError:
            print("    警告: scipy.ndimage不可用，使用简化的二阶导数计算")
            # 简化的二阶导数计算
            second_derivative = np.gradient(np.gradient(reflectance))
            peak_curvatures = second_derivative[peaks]
            abs_curvatures = np.abs(peak_curvatures)
            mean_curvature = np.mean(abs_curvatures)
            
            noise_level = np.std(second_derivative)
            curvature_threshold = 3 * noise_level
            
            print(f"    简化二阶导数法: 平均曲率 = {mean_curvature:.6f}, 阈值 = {curvature_threshold:.6f}")
            
            return mean_curvature, curvature_threshold, 0
            
        except Exception as e:
            print(f"    二阶导数法失败: {e}")
            # 方案二：峰顶区域拟合法（备用方案）
            return self.calculate_peak_sharpness_fitting(wavenumbers, reflectance, peaks, wavenumber_step)
    
    def calculate_peak_sharpness_fitting(self, wavenumbers, reflectance, peaks, wavenumber_step):
        """
        方案二：峰顶区域拟合法
        对每个峰的顶部区域进行二次多项式拟合，用二次项系数衡量锐度
        """
        peak_sharpness_values = []
        
        for peak_idx in peaks:
            # 取峰顶两侧各5个点进行拟合
            fitting_range = 5
            start_idx = max(0, peak_idx - fitting_range)
            end_idx = min(len(wavenumbers), peak_idx + fitting_range + 1)
            
            if end_idx - start_idx < 5:  # 确保有足够的点进行拟合
                continue
                
            # 提取峰顶区域数据
            x_region = wavenumbers[start_idx:end_idx]
            y_region = reflectance[start_idx:end_idx]
            
            try:
                # 二次多项式拟合: y = ax² + bx + c
                coeffs = np.polyfit(x_region, y_region, 2)
                a_coeff = coeffs[0]  # 二次项系数
                
                # 对于峰值，a应为负值，绝对值越大表示峰越锐利
                peak_sharpness_values.append(abs(a_coeff))
                
            except np.RankWarning:
                continue
            except Exception:
                continue
        
        if len(peak_sharpness_values) == 0:
            print("    峰顶拟合法: 无有效拟合结果")
            return 0, 1, 0  # 默认值，表示无法判断
        
        mean_sharpness = np.mean(peak_sharpness_values)
        
        # 建立阈值：基于数据特征的自适应阈值
        sharpness_std = np.std(peak_sharpness_values) if len(peak_sharpness_values) > 1 else mean_sharpness * 0.1
        sharpness_threshold = sharpness_std * 2  # 锐度应显著高于变异
        
        print(f"    峰顶拟合法: 平均锐度系数 = {mean_sharpness:.8f}, 阈值 = {sharpness_threshold:.8f}")
        
        return mean_sharpness, sharpness_threshold, 0
    
    def analyze_multibeam_criteria(self, wavenumbers, reflectance, peaks, valleys, peak_props, wavenumber_step):
        """分析多光束干涉的各项判断标准"""
        
        criteria_results = {
            'sufficient_peaks': False,
            'high_contrast': False,
            'sharp_peaks': False,
            'consistent_peaks': False,
            'overall_multibeam': False,
            'details': {}
        }
        
        if len(peaks) < 3 or len(valleys) < 1:
            criteria_results['details'] = {
                'peak_count': len(peaks),
                'valley_count': len(valleys),
                'reason': '峰值数量不足，无法进行多光束干涉分析'
            }
            return criteria_results
        
        # 1. 峰数量标准
        peak_count = len(peaks)
        criteria_results['sufficient_peaks'] = peak_count >= 5
        
        # 2. 对比度分析
        peak_heights = reflectance[peaks]
        min_valleys_needed = min(len(valleys), len(peaks))
        valley_depths = reflectance[valleys[:min_valleys_needed]]
        
        contrast = np.mean(peak_heights) - np.mean(valley_depths)
        reflectance_std = np.std(reflectance)
        contrast_threshold = 2 * reflectance_std  # 对比度应显著高于噪声
        criteria_results['high_contrast'] = contrast > contrast_threshold
        
        # 3. 峰锐度分析 - 改进的二阶导数法
        peak_sharpness_metric, sharpness_threshold, backup_width = self.calculate_peak_sharpness_advanced(
            wavenumbers, reflectance, peaks, wavenumber_step
        )
        
        # 使用二阶导数指标判断锐度
        criteria_results['sharp_peaks'] = peak_sharpness_metric > sharpness_threshold
        
        # 4. 峰一致性分析
        peak_quality = 0
        if len(peak_heights) > 1:
            peak_quality = 1 - (np.std(peak_heights) / np.mean(peak_heights))
        quality_threshold = 0.5
        criteria_results['consistent_peaks'] = peak_quality > quality_threshold
        
        # 5. 综合判断
        criteria_results['overall_multibeam'] = (
            criteria_results['sufficient_peaks'] and
            criteria_results['high_contrast'] and
            criteria_results['sharp_peaks']
        )
        
        # 详细信息
        criteria_results['details'] = {
            'peak_count': peak_count,
            'valley_count': len(valleys),
            'contrast': contrast,
            'contrast_threshold': contrast_threshold,
            'peak_sharpness': peak_sharpness_metric,
            'sharpness_threshold': sharpness_threshold,
            'backup_width': backup_width,
            'peak_quality': peak_quality,
            'quality_threshold': quality_threshold,
            'peak_heights_cv': np.std(peak_heights) / np.mean(peak_heights) if len(peak_heights) > 0 else 0,
            'reflectance_snr': np.mean(reflectance) / reflectance_std
        }
        
        return criteria_results
    
    def generate_analysis_report(self, angle_str, stats, criteria, wavenumbers, reflectance):
        """生成分析报告"""
        print(f"\n{'='*60}")
        print(f"{angle_str} 多光束干涉条件分析")
        print(f"{'='*60}")
        
        print(f"\n数据基本信息:")
        print(f"  波数范围: {stats['wavenumber_range'][0]:.1f} - {stats['wavenumber_range'][1]:.1f} cm⁻¹")
        print(f"  反射率范围: {stats['reflectance_range'][0]:.2f} - {stats['reflectance_range'][1]:.2f} %")
        print(f"  动态范围: {stats['dynamic_range']:.2f} %")
        print(f"  信噪比估计: {stats['snr_estimate']:.1f}")
        
        print(f"\n多光束干涉条件检查:")
        details = criteria['details']
        
        # 条件1：峰数量
        status1 = "✓" if criteria['sufficient_peaks'] else "✗"
        print(f"  {status1} 峰数量条件: {details['peak_count']}个峰，{details['valley_count']}个谷 (需要≥5个峰)")
        
        # 条件2：对比度
        status2 = "✓" if criteria['high_contrast'] else "✗"
        comparison2 = ">" if criteria['high_contrast'] else "≤"
        print(f"  {status2} 对比度条件: {details['contrast']:.2f}% {comparison2} {details['contrast_threshold']:.2f}% (阈值)")
        
        # 条件3：峰锐度（使用改进的二阶导数法）
        status3 = "✓" if criteria['sharp_peaks'] else "✗"
        comparison3 = ">" if criteria['sharp_peaks'] else "≤"
        sharpness_value = details['peak_sharpness']
        sharpness_threshold = details['sharpness_threshold']
        
        if sharpness_value > 0:
            print(f"  {status3} 峰锐度条件: 平均曲率 {sharpness_value:.6f} {comparison3} {sharpness_threshold:.6f} (阈值)")
            print(f"      方法：二阶导数法（直接测量峰顶曲率）")
        else:
            print(f"  {status3} 峰锐度条件: 无法计算曲率指标")
        
        # 条件4：峰一致性
        status4 = "✓" if criteria['consistent_peaks'] else "✗"
        comparison4 = ">" if criteria['consistent_peaks'] else "≤"
        print(f"  {status4} 峰一致性: 质量指数 {details['peak_quality']:.3f} {comparison4} {details['quality_threshold']:.3f} (阈值)")
        print(f"      峰高变异系数: {details['peak_heights_cv']:.3f}")
        
        # 最终判断
        print(f"\n最终判断:")
        if criteria['overall_multibeam']:
            print(f"  检测到多光束干涉特征")
            print(f"     主要证据：足够的峰数量、高对比度、锐利峰形")
        else:
            print(f"  ⚪ 未检测到明显的多光束干涉特征")
            failed_conditions = []
            if not criteria['sufficient_peaks']:
                failed_conditions.append("峰数量不足")
            if not criteria['high_contrast']:
                failed_conditions.append("对比度偏低")
            if not criteria['sharp_peaks']:
                failed_conditions.append("峰形不够锐利")
            if not criteria['consistent_peaks']:
                failed_conditions.append("峰高不一致")
            print(f"     主要原因：{', '.join(failed_conditions)}")
        
        return criteria['overall_multibeam']
    
    def plot_analysis_results(self, wavenumbers, reflectance, peaks, valleys, angle_str, save_path=None):
        """绘制分析结果图"""
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        
        # 绘制原始光谱
        ax.plot(wavenumbers, reflectance, 'b-', linewidth=1.5, alpha=0.8, label='原始光谱')
        
        # 标记峰值和谷值
        if len(peaks) > 0:
            ax.plot(wavenumbers[peaks], reflectance[peaks], 'ro', markersize=8, 
                   label=f'峰值 ({len(peaks)}个)', markerfacecolor='white', markeredgewidth=2)
        
        if len(valleys) > 0:
            ax.plot(wavenumbers[valleys], reflectance[valleys], 'go', markersize=8,
                   label=f'谷值 ({len(valleys)}个)', markerfacecolor='white', markeredgewidth=2)
        
        ax.set_xlabel('波数 (cm⁻¹)', fontsize=14)
        ax.set_ylabel('反射率 (%)', fontsize=14)
        ax.set_title(f'{angle_str} 干涉光谱峰谷识别', fontsize=16, fontweight='bold')
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  图表已保存: {save_path}")
        
        plt.show()
    
    def analyze_sample(self, file_path, angle_str, plot_results=True):
        """分析单个样本"""
        # 加载数据
        wavenumbers, reflectance = self.load_data(file_path)
        if wavenumbers is None:
            return False
        
        # 计算基本统计
        stats = self.calculate_spectral_statistics(wavenumbers, reflectance)
        
        # 检测峰值
        peaks, valleys, peak_props, wavenumber_step = self.detect_interference_peaks(wavenumbers, reflectance)
        
        # 分析多光束干涉条件
        criteria = self.analyze_multibeam_criteria(wavenumbers, reflectance, peaks, valleys, peak_props, wavenumber_step)
        
        # 生成报告
        is_multibeam = self.generate_analysis_report(angle_str, stats, criteria, wavenumbers, reflectance)
        
        # 可选：绘制结果图
        if plot_results:
            save_path = f"多光束干涉分析_{angle_str}.png"
            self.plot_analysis_results(wavenumbers, reflectance, peaks, valleys, angle_str, save_path)
        
        return is_multibeam, criteria
    
    def comprehensive_analysis(self):
        """综合分析两个入射角的数据"""
        print("=" * 80)
        print("硅晶圆片多光束干涉必要条件分析")
        print("=" * 80)
        
        # 分析10°数据
        result_10, criteria_10 = self.analyze_sample("附件3.xlsx", "10°入射角", plot_results=True)
        
        # 分析15°数据
        result_15, criteria_15 = self.analyze_sample("附件4.xlsx", "15°入射角", plot_results=True)
        
        # 综合判断
        print(f"\n{'='*80}")
        print("综合分析结果")
        print(f"{'='*80}")
        
        print(f"\n各角度分析结果:")
        print(f"  10°入射角: {'检测到多光束干涉' if result_10 else '未检测到多光束干涉'}")
        print(f"  15°入射角: {'检测到多光束干涉' if result_15 else '未检测到多光束干涉'}")
        
        # 最终结论
        if result_10 and result_15:
            final_conclusion = "两个入射角都显示多光束干涉特征"
            confidence = "高"
        elif result_10 or result_15:
            final_conclusion = "部分数据显示多光束干涉特征"
            confidence = "中等"
        else:
            final_conclusion = "数据未显示明显的多光束干涉特征，主要为双光束干涉"
            confidence = "高"
        
        print(f"\n 最终结论: {final_conclusion}")
        print(f"   置信度: {confidence}")
        
        # 基于具体失败条件的动态物理解释
        print(f"\n物理解释:")
        if result_10 or result_15:
            print("  多光束干涉的出现表明:")
            print("   硅外延层与衬底界面反射系数足够大")
            print("   界面质量良好，支持多次相干反射")
            print("   外延层厚度与红外波长匹配，满足干涉条件")
        else:
            # 分析具体失败原因，给出精确的物理解释
            failed_conditions = []
            
            if not criteria_10['sufficient_peaks'] and not criteria_15['sufficient_peaks']:
                failed_conditions.append("峰数量不足")
                print("  峰数量不足的物理原因:")
                print("   外延层可能太薄或太厚，不在最佳干涉条件范围内")
                print("   测量波长范围不够宽，无法观察到足够的干涉周期")
            
            if not criteria_10['high_contrast'] and not criteria_15['high_contrast']:
                failed_conditions.append("对比度不足")
                print("  对比度不足的物理原因:")
                print("   界面反射系数较小，反射光强度不够")
                print("   界面存在散射或粗糙度，降低了干涉对比度")
                print("   可能存在渐变折射率层，模糊了界面反射")
            
            if not criteria_10['sharp_peaks'] and not criteria_15['sharp_peaks']:
                failed_conditions.append("峰锐度不足")
                print("  峰锐度不足的物理原因:")
                print("   多次反射效应较弱，无法产生显著的峰锐化")
                print("   界面反射系数不够大，高次反射光可忽略")
                print("   双光束干涉已能很好描述观测现象")
            
            if not criteria_10['consistent_peaks'] and not criteria_15['consistent_peaks']:
                failed_conditions.append("峰高不一致")
                print("  峰高不一致的物理原因:")
                print("   界面质量在不同区域存在差异")
                print("   存在吸收或散射的波长依赖性")
            
            if not failed_conditions:
                print("  主要为双光束干涉，这表明:")
                print("   当前实验条件下，双光束模型已足够准确")
                print("   界面反射特性符合简单双光束干涉预期")
            
            print(f"\n  结论：在当前测量条件下，双光束干涉模型完全适用")
        
        return result_10, result_15, final_conclusion


def main():
    """主函数"""
    analyzer = MultiBeamConditionAnalyzer()
    
    try:
        # 执行综合分析
        result_10, result_15, conclusion = analyzer.comprehensive_analysis()
        
        print(f"\n程序执行完成！")
        print(f"分析结果已保存为图片文件。")
        
    except Exception as e:
        print(f"分析过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
