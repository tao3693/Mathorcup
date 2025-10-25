"""
Standalone evaluation tool for risk labeling parameters.
Evaluates specific parameter configurations and generates detailed reports.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.data_utils import add_gap_features, ensure_columns, load_attachment1
from src.evaluator import ParameterEvaluator
from src.risk_labeler import RiskLabeler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate risk labeling parameters."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="../attachment/attach1.xlsx",
        help="Path to Attachment 1 Excel file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/evalution",
        help="Directory to store evaluation results.",
    )
    parser.add_argument(
        "--moderate-quantile",
        type=float,
        default=0.85,
        help="moderate_quantile parameter to evaluate.",
    )
    parser.add_argument(
        "--serious-quantile",
        type=float,
        default=0.98,
        help="serious_quantile parameter to evaluate.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Enable comparison mode for multiple parameter sets.",
    )
    parser.add_argument(
        "--param-sets",
        type=str,
        default=None,
        help="JSON string of parameter sets to compare, e.g., "
             "'[[0.80,0.97], [0.85,0.97], [0.86,0.98]]'",
    )
    parser.add_argument(
        "--bin-count",
        type=int,
        default=5,
        help="Number of quantile bins for threshold fitting.",
    )
    parser.add_argument(
        "--target-reasonable",
        type=float,
        default=0.85,
        help="Target minimum ratio for reasonable claims.",
    )
    parser.add_argument(
        "--target-serious",
        type=float,
        default=0.03,
        help="Target maximum ratio for serious excess.",
    )
    return parser.parse_args()


def evaluate_single_params(
    df_features: pd.DataFrame,
    moderate_q: float,
    serious_q: float,
    bin_count: int,
    evaluator: ParameterEvaluator
) -> Dict:
    """
    Evaluate a single parameter configuration.
    
    Args:
        df_features: DataFrame with computed features
        moderate_q: moderate_quantile parameter
        serious_q: serious_quantile parameter
        bin_count: Number of bins for threshold fitting
        evaluator: ParameterEvaluator instance
        
    Returns:
        Evaluation result dictionary
    """
    # Create and fit labeler
    labeler = RiskLabeler(
        moderate_quantile=moderate_q,
        serious_quantile=serious_q,
        bin_count=bin_count,
    )
    labeler.fit(df_features)
    df_labeled = labeler.label(df_features)
    
    # Evaluate parameters
    params = {
        'moderate_quantile': float(moderate_q),
        'serious_quantile': float(serious_q),
        'bin_count': bin_count
    }
    
    eval_result = evaluator.evaluate(
        df_labeled=df_labeled,
        thresholds=labeler.export_thresholds(),
        bin_summary=labeler.bin_summary,
        params=params
    )
    
    # Convert to serializable dict
    result = {
        'params': eval_result.params,
        'scores': {
            'total': eval_result.total_score,
            'grade': eval_result.grade,
            'business': eval_result.business_score,
            'statistical': eval_result.statistical_score,
            'threshold': eval_result.threshold_score,
            'application': eval_result.application_score
        },
        'label_distribution': eval_result.label_distribution,
        'details': eval_result.details
    }
    
    return result


def compare_param_sets(
    df_features: pd.DataFrame,
    param_sets: List[List[float]],
    bin_count: int,
    evaluator: ParameterEvaluator
) -> Dict:
    """
    Compare multiple parameter configurations.
    
    Args:
        df_features: DataFrame with computed features
        param_sets: List of [moderate_q, serious_q] pairs
        bin_count: Number of bins for threshold fitting
        evaluator: ParameterEvaluator instance
        
    Returns:
        Comparison results dictionary
    """
    results = []
    
    print(f"Evaluating {len(param_sets)} parameter configurations...\n")
    
    for i, (moderate_q, serious_q) in enumerate(param_sets, 1):
        print(f"[{i}/{len(param_sets)}] Evaluating moderate={moderate_q:.3f}, serious={serious_q:.3f}")
        
        try:
            result = evaluate_single_params(
                df_features, moderate_q, serious_q, bin_count, evaluator
            )
            results.append(result)
            print(f"    Score: {result['scores']['total']:.2f}/100 ({result['scores']['grade']})\n")
        except Exception as e:
            print(f"    Error: {e}\n")
            continue
    
    # Sort by total score
    results.sort(key=lambda x: x['scores']['total'], reverse=True)
    
    comparison = {
        'configurations': results,
        'best_params': results[0]['params'] if results else None,
        'summary': {
            'total_evaluated': len(results),
            'best_score': results[0]['scores']['total'] if results else None,
            'score_range': [
                results[-1]['scores']['total'] if results else None,
                results[0]['scores']['total'] if results else None
            ]
        }
    }
    
    return comparison


def save_evaluation_report(result: Dict, output_dir: Path, filename_prefix: str = "evaluation") -> None:
    """Save evaluation report to files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save JSON report
    json_path = output_dir / f"{filename_prefix}_report.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"JSON report saved to: {json_path}")
    
    # Save Markdown report
    md_path = output_dir / f"{filename_prefix}_report.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("# 风险标注参数评估报告\n\n")
        
        # Parameters
        f.write("## 参数配置\n\n")
        f.write(f"- **moderate_quantile**: {result['params']['moderate_quantile']:.3f}\n")
        f.write(f"- **serious_quantile**: {result['params']['serious_quantile']:.3f}\n")
        f.write(f"- **bin_count**: {result['params']['bin_count']}\n\n")
        
        # Overall score
        f.write(f"## 综合评分: {result['scores']['total']:.2f}/100 ({result['scores']['grade']}级)\n\n")
        
        # Individual scores
        f.write("### 各维度评分\n\n")
        f.write(f"- **业务约束满足度**: {result['scores']['business']:.2f}/100\n")
        f.write(f"- **统计特性**: {result['scores']['statistical']:.2f}/100\n")
        f.write(f"- **阈值曲线质量**: {result['scores']['threshold']:.2f}/100\n")
        f.write(f"- **应用效果**: {result['scores']['application']:.2f}/100\n\n")
        
        # Label distribution
        f.write("## 标注分布\n\n")
        for label, data in result['label_distribution'].items():
            f.write(f"- **{label}**: {data['count']}条 ({data['share']*100:.2f}%)\n")
        f.write("\n")
        
        # Business constraints
        f.write("## 业务约束检查\n\n")
        bc = result['details']['business_constraint']
        for key, info in bc.items():
            status = "✓" if info['pass'] else "✗"
            f.write(f"- **{info['description']}**: {info['value']:.4f} "
                   f"(目标: {info['target']}) {status}\n")
        f.write("\n")
        
        # Statistical properties
        f.write("## 统计特性详情\n\n")
        stats = result['details']['statistical_properties']
        for label, stat in stats.items():
            f.write(f"### {label}\n\n")
            f.write(f"- 均值: {stat['mean']:.2f}\n")
            f.write(f"- 标准差: {stat['std']:.2f}\n")
            if stat['cv'] is not None:
                f.write(f"- 变异系数: {stat['cv']:.3f}\n")
            f.write(f"- 样本数: {stat['count']}\n\n")
        
        # Threshold quality
        f.write("## 阈值曲线详情\n\n")
        thresh = result['details']['threshold_quality']
        for name, info in thresh.items():
            f.write(f"### {name.title()} Threshold\n\n")
            f.write(f"- 分位数: {info['quantile']}\n")
            f.write(f"- 斜率: {info['slope']:.3f}\n")
            f.write(f"- 截距: {info['intercept']:.3f}\n")
            if info['r_squared'] is not None:
                f.write(f"- R²: {info['r_squared']:.4f}\n")
            f.write(f"- 公式: `{info['formula']}`\n\n")
        
        # Application effect
        f.write("## 应用效果详情\n\n")
        app = result['details']['application_effect']
        for key, info in app.items():
            f.write(f"- **{info['description']}**: {info['value']:.4f} (目标: {info['target']})\n")
    
    print(f"Markdown report saved to: {md_path}")


def save_comparison_report(comparison: Dict, output_dir: Path) -> None:
    """Save comparison report to files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save JSON
    json_path = output_dir / "parameter_comparison.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)
    print(f"Comparison JSON saved to: {json_path}")
    
    # Save Markdown
    md_path = output_dir / "parameter_comparison.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("# 参数配置对比报告\n\n")
        
        # Summary
        f.write("## 对比摘要\n\n")
        f.write(f"- 评估配置数: {comparison['summary']['total_evaluated']}\n")
        if comparison['summary']['best_score']:
            f.write(f"- 最高分: {comparison['summary']['best_score']:.2f}\n")
            f.write(f"- 分数区间: [{comparison['summary']['score_range'][0]:.2f}, "
                   f"{comparison['summary']['score_range'][1]:.2f}]\n\n")
        
        # Best params
        if comparison['best_params']:
            f.write("## 最优参数\n\n")
            f.write(f"- moderate_quantile: {comparison['best_params']['moderate_quantile']:.3f}\n")
            f.write(f"- serious_quantile: {comparison['best_params']['serious_quantile']:.3f}\n\n")
        
        # Comparison table
        f.write("## 详细对比\n\n")
        f.write("| 排名 | moderate_q | serious_q | 总分 | 等级 | 业务 | 统计 | 阈值 | 应用 |\n")
        f.write("|------|-----------|----------|------|------|------|------|------|------|\n")
        
        for i, config in enumerate(comparison['configurations'], 1):
            params = config['params']
            scores = config['scores']
            f.write(f"| {i} | {params['moderate_quantile']:.3f} | "
                   f"{params['serious_quantile']:.3f} | {scores['total']:.1f} | "
                   f"{scores['grade']} | {scores['business']:.1f} | "
                   f"{scores['statistical']:.1f} | {scores['threshold']:.1f} | "
                   f"{scores['application']:.1f} |\n")
        
        f.write("\n## 标注分布对比\n\n")
        for i, config in enumerate(comparison['configurations'], 1):
            f.write(f"### 配置 {i}: (moderate={config['params']['moderate_quantile']:.3f}, "
                   f"serious={config['params']['serious_quantile']:.3f})\n\n")
            for label, data in config['label_distribution'].items():
                f.write(f"- {label}: {data['count']}条 ({data['share']*100:.2f}%)\n")
            f.write("\n")
    
    print(f"Comparison Markdown saved to: {md_path}")


def main() -> None:
    args = parse_args()
    
    # Load and prepare data
    print("Loading data...")
    input_path = Path(args.input)
    df_raw = load_attachment1(input_path)
    df_features = add_gap_features(df_raw)
    ensure_columns(df_features, ["final_payout", "claim_amount", "claim_gap_abs"])
    print(f"Loaded {len(df_features)} records.\n")
    
    # Initialize evaluator
    evaluator = ParameterEvaluator(
        target_reasonable_ratio=args.target_reasonable,
        target_serious_ratio=args.target_serious
    )
    
    output_dir = Path(args.output_dir)
    
    if args.compare and args.param_sets:
        # Comparison mode
        try:
            param_sets = json.loads(args.param_sets)
            if not isinstance(param_sets, list) or not all(isinstance(p, list) and len(p) == 2 for p in param_sets):
                raise ValueError("param_sets must be a list of [moderate_q, serious_q] pairs")
        except json.JSONDecodeError as e:
            print(f"Error parsing param_sets: {e}")
            return
        
        comparison = compare_param_sets(df_features, param_sets, args.bin_count, evaluator)
        
        print("\n" + "="*60)
        print("COMPARISON COMPLETE")
        print("="*60)
        print(f"\nBest Configuration:")
        if comparison['best_params']:
            print(f"  moderate_quantile: {comparison['best_params']['moderate_quantile']:.3f}")
            print(f"  serious_quantile: {comparison['best_params']['serious_quantile']:.3f}")
            print(f"  Score: {comparison['summary']['best_score']:.2f}/100")
        
        save_comparison_report(comparison, output_dir)
        
    else:
        # Single evaluation mode
        print(f"Evaluating parameters: moderate={args.moderate_quantile:.3f}, "
              f"serious={args.serious_quantile:.3f}\n")
        
        result = evaluate_single_params(
            df_features,
            args.moderate_quantile,
            args.serious_quantile,
            args.bin_count,
            evaluator
        )
        
        print("\n" + "="*60)
        print("EVALUATION COMPLETE")
        print("="*60)
        print(f"\nTotal Score: {result['scores']['total']:.2f}/100 (Grade: {result['scores']['grade']})")
        print(f"  - Business Constraints: {result['scores']['business']:.2f}/100")
        print(f"  - Statistical Properties: {result['scores']['statistical']:.2f}/100")
        print(f"  - Threshold Quality: {result['scores']['threshold']:.2f}/100")
        print(f"  - Application Effect: {result['scores']['application']:.2f}/100")
        
        print(f"\nLabel Distribution:")
        for label, data in result['label_distribution'].items():
            print(f"  {label}: {data['count']} ({data['share']*100:.2f}%)")
        
        print(f"\nBusiness Constraints:")
        bc = result['details']['business_constraint']
        for key, info in bc.items():
            status = "✓ PASS" if info['pass'] else "✗ FAIL"
            print(f"  {info['description']}: {info['value']:.4f} (target: {info['target']}) {status}")
        
        save_evaluation_report(result, output_dir, "evaluation")
    
    print("\n" + "="*60)
    print("Reports saved to output directory.")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
