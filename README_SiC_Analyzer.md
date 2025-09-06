# SiC 外延层厚度分析器

## 概述

这是一个完整的Python脚本，用于分析红外反射光谱数据，自动去除多光束干涉影响，并计算碳化硅（SiC）外延层厚度。

## 功能特点

### 核心功能
- ✅ **数据读取**: 自动读取Excel文件（附件1.xlsx, 附件2.xlsx）
- ✅ **多光束干涉消除**: FFT低通滤波和包络线方法
- ✅ **条纹周期提取**: 峰值检测 + FFT频谱分析双重验证
- ✅ **厚度计算**: 基于薄膜干涉公式的精确计算
- ✅ **联合拟合**: 同时优化两个角度数据，提高精度
- ✅ **中文字体支持**: 完美支持中文图表显示

### 技术特性
- 🔧 **自适应算法**: 智能选择最佳条纹周期提取方法
- 📊 **多重验证**: 峰值检测和FFT分析相互验证
- 🎯 **高精度计算**: 考虑折射率色散的精确厚度计算
- 📈 **完整可视化**: 生成多种分析图表
- 🌐 **跨平台支持**: 自动检测并配置合适的中文字体

## 安装依赖

```bash
pip install numpy pandas scipy matplotlib openpyxl
```

## 使用方法

### 基本使用
```bash
python sic_thickness_analyzer.py
```

### 配置参数
脚本顶部的CONFIG字典可以调整各种参数：

```python
CONFIG = {
    'file_angle10': '附件1.xlsx',        # 10度数据文件
    'file_angle15': '附件2.xlsx',        # 15度数据文件
    'output_dir': 'SiC_Analysis_Results', # 输出目录
    'method': 'A',                        # 'A'=FFT滤波, 'B'=包络法
    'smooth_window': 11,                  # 平滑窗口大小
    'lowpass_cutoff': 0.3,               # 低通滤波截止频率
    'joint_fit': True,                    # 是否执行联合拟合
    'verbose': True                       # 详细输出
}
```

## 输出结果

### 数据文件
- `processed_spectra_angle10.csv` / `processed_spectra_angle15.csv` - 处理后的光谱数据
- `thickness_results_angle10.csv` / `thickness_results_angle15.csv` - 厚度计算结果
- `joint_fit_results.csv` - 联合拟合参数和结果

### 图像文件
- `spectral_processing.png` - 光谱处理过程（原始、平滑、滤波后）
- `fft_analysis.png` - FFT频谱分析结果
- `thickness_summary.png` - 厚度计算结果汇总
- `refractive_index_dispersion.png` - 折射率色散曲线

## 分析原理

### 物理基础
使用薄膜干涉理论，通过分析反射光谱中的干涉条纹来计算薄膜厚度：

```
d = 10000 / (2 * n * cos(θ) * Δσ)
```

其中：
- d: 厚度 (μm)
- n: 折射率
- θ: 入射角 (弧度)
- Δσ: 条纹周期 (cm⁻¹)

### 算法流程
1. **数据预处理**: Savitzky-Golay平滑滤波
2. **多光束干涉消除**: FFT低通滤波或包络线归一化
3. **条纹周期提取**: 峰值检测和FFT频谱分析
4. **厚度计算**: 应用干涉公式计算各角度厚度
5. **联合拟合**: 同时优化折射率模型和厚度参数

### 折射率模型
使用Cauchy色散公式：
```
n(λ) = A + B/λ² + C/λ⁴
```

## 典型结果

```
=== 分析结果摘要 ===
入射角 10°: 厚度 = 13.27 ± 0.002 μm
入射角 15°: 厚度 = 13.53 ± 0.002 μm
联合拟合结果: 厚度 = 15.45 μm (残差 = 2.053744)
```

## 中文字体支持

脚本自动检测系统并配置合适的中文字体：

- **macOS**: Arial Unicode MS, PingFang SC
- **Windows**: Microsoft YaHei, SimHei
- **Linux**: WenQuanYi Micro Hei, Noto Sans CJK SC

如果遇到中文显示问题，可以运行测试脚本：
```bash
python test_chinese_display.py
```

## 故障排除

### 常见问题
1. **文件读取错误**: 确保Excel文件在正确路径
2. **中文乱码**: 运行字体测试脚本检查字体配置
3. **计算结果异常**: 检查数据质量和参数设置

### 调试技巧
- 设置 `verbose=True` 获取详细输出
- 检查生成的中间数据文件
- 查看频谱分析图判断条纹质量

## 技术支持

脚本包含完整的错误处理和日志输出，如有问题请检查：
1. 依赖库版本
2. 输入数据格式
3. 系统字体配置
4. 输出日志信息

---

**版本**: 1.0  
**更新时间**: 2024年9月  
**兼容性**: Python 3.6+, 支持 Windows/macOS/Linux
