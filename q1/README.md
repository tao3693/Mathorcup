# 问题一代码项目说明

## 一、项目目的
基于附件1的历史理赔数据，分析"索赔差额"与"实际赔付金额"的关系，构建一套符合业务约束的风险标注规则（"合理诉求 / 诉求偏高 / 严重超额"），并输出附件1的风险标注结果及核心统计。

## 二、项目结构
```
q1/
├── README.md
├── requirements.txt
├── main.py                      # 主脚本（风险标注）
├── optimize.py                  # 自动调参工具
├── evaluate.py                  # 参数评估工具
├── src/
│   ├── __init__.py
│   ├── data_utils.py           # 数据加载与特征工程
│   ├── risk_labeler.py         # 风险标注核心逻辑
│   ├── reporting.py            # 报告生成
│   └── evaluator.py            # 参数评估器
└── output/
    ├── attachment1_risk_labels.xlsx
    ├── attachment1_risk_labels.csv
    ├── risk_label_summary.json
    ├── parameter_evaluation.json      # 参数评估报告
    ├── optimization_best.json         # 最优参数
    ├── optimization_comparison.json   # 参数对比
    └── optimization_report.md         # 优化报告
```

## 三、使用方法

### 3.1 基础风险标注
1. 安装项目依赖：
   ```bash
   pip install -r requirements.txt
   ```

2. 运行主脚本（默认参数）：
   ```bash
   python main.py
   ```

3. 指定自定义参数：
   ```bash
   python main.py --moderate-quantile 0.86 --serious-quantile 0.98
   ```

4. 启用评估模式：
   ```bash
   python main.py --evaluate
   ```

### 3.2 自动参数优化

**功能**：使用网格搜索自动找到最优的 `moderate_quantile` 和 `serious_quantile` 参数组合，确保满足业务约束（合理诉求≥85%，严重超额<3%）。

**基础用法**：
```bash
python optimize.py
```

**自定义搜索范围**：
```bash
python optimize.py --moderate-min 0.84 --moderate-max 0.88 --serious-min 0.96 --serious-max 0.99 --step 0.01
```

**输出文件**：
- `output/optimization_best.json`：最优参数配置及评分
- `output/optimization_comparison.json`：Top 10参数对比
- `output/optimization_report.md`：详细优化报告

**示例输出**：
```
Best Parameters:
  moderate_quantile: 0.860
  serious_quantile:  0.980

Total Score: 85.2/100 (Grade: B)
  - Business Constraints: 95.0/100
  - Statistical Properties: 72.0/100
  - Threshold Quality: 96.0/100
  - Application Effect: 78.0/100
```

### 3.3 参数评估工具

**功能**：评估指定参数配置的质量，生成详细的评估报告。

**评估单组参数**：
```bash
python evaluate.py --moderate-quantile 0.86 --serious-quantile 0.98
```

**对比多组参数**：
```bash
python evaluate.py --compare --param-sets "[[0.80,0.97], [0.85,0.97], [0.86,0.98]]"
```

**输出文件**：
- `output/evaluation_report.json`：详细评估结果
- `output/evaluation_report.md`：评估报告（Markdown格式）
- `output/parameter_comparison.json`：参数对比结果（对比模式）
- `output/parameter_comparison.md`：对比报告（对比模式）

## 四、模型思路概要

### 4.1 核心方法
本项目采用**基于分位数的动态阈值方法**：

1. **数据准备**：对原始数据进行清洗，计算"索赔差额"及相关特征。

2. **分位数阈值拟合**：
   - 将数据按"实际赔付金额"分为5个分位区间
   - 在每个区间内计算索赔差额绝对值的指定分位数（如80%、97%）
   - 对这些分位数点进行线性拟合，得到阈值曲线：
     ```
     moderate_threshold = slope_m × actual_payout + intercept_m
     serious_threshold  = slope_s × actual_payout + intercept_s
     ```

3. **风险标注**：
   - `差额绝对值 ≥ serious_threshold` → "严重超额"
   - `差额绝对值 ≥ moderate_threshold` → "诉求偏高"
   - 其他 → "合理诉求"

4. **参数评估**：从多个维度评估参数质量
   - 业务约束满足度（40%权重）
   - 统计特性（25%权重）
   - 阈值曲线质量（15%权重）
   - 应用效果（15%权重）
   - 稳定性（5%权重）

### 4.2 关键参数说明

| 参数 | 默认值 | 说明 | 影响 |
|------|--------|------|------|
| `moderate_quantile` | 0.80 | 中等阈值分位数 | 控制"合理诉求"的边界，值越大合理诉求占比越高 |
| `serious_quantile` | 0.97 | 严重阈值分位数 | 控制"严重超额"的边界，值越大严重超额占比越低 |
| `bin_count` | 5 | 分位区间数量 | 影响阈值曲线拟合的细粒度 |

**参数选择建议**：
- 根据业务约束（合理诉求≥85%，严重超额<3%），建议使用：
  - `moderate_quantile = 0.86`
  - `serious_quantile = 0.98`
- 使用 `optimize.py` 可自动找到最优参数

## 五、参数评估框架

### 5.1 评估维度

**1. 业务约束满足度（40%）**
- 合理诉求占比 ≥ 85%
- 严重超额占比 < 3%

**2. 统计特性（25%）**
- 类内一致性：同类运单的索赔差额应相对集中（低变异系数）
- 类间区分度：不同类别间的差异应明显（高均值比）

**3. 阈值曲线质量（15%）**
- 线性拟合优度（R²）
- 斜率和截距的合理性

**4. 应用效果（15%）**
- 人工审核工作量：诉求偏高+严重超额 ≤ 15%
- 快速理赔覆盖率：合理诉求 ≥ 85%
- 风险控制有效性：严重超额在2-3%范围内

**5. 稳定性（5%）**
- 跨数据集的表现一致性（预留）

### 5.2 评分标准

| 总分区间 | 等级 | 说明 |
|---------|------|------|
| 90-100 | A | 优秀 |
| 80-89 | B | 良好 |
| 70-79 | C | 合格 |
| 60-69 | D | 需改进 |
| <60 | F | 不合格 |


**推荐工作流程**：
1. 运行 `python optimize.py` 找到最优参数
2. 使用最优参数运行 `python main.py --moderate-quantile X --serious-quantile Y`
3. 生成风险标注结果供后续问题使用

详细分析过程与结论，请参考主脚本运行生成的 `output/` 目录下的各类报告文件。
