"""
Automatic parameter optimization for risk labeling.
Uses grid search to find optimal moderate_quantile and serious_quantile parameters.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.data_utils import add_gap_features, ensure_columns, load_attachment1
from src.evaluator import ParameterEvaluator
from src.risk_labeler import RiskLabeler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimize risk labeling parameters using grid search."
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
        default="output",
        help="Directory to store optimization results.",
    )
    parser.add_argument(
        "--moderate-min",
        type=float,
        default=0.82,
        help="Minimum value for moderate_quantile search range.",
    )
    parser.add_argument(
        "--moderate-max",
        type=float,
        default=0.90,
        help="Maximum value for moderate_quantile search range.",
    )
    parser.add_argument(
        "--serious-min",
        type=float,
        default=0.95,
        help="Minimum value for serious_quantile search range.",
    )
    parser.add_argument(
        "--serious-max",
        type=float,
        default=0.99,
        help="Maximum value for serious_quantile search range.",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=0.01,
        help="Step size for grid search.",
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
    parser.add_argument(
        "--bin-count",
        type=int,
        default=5,
        help="Number of quantile bins for threshold fitting.",
    )
    return parser.parse_args()


def grid_search(
    df_features: pd.DataFrame,
    moderate_range: Tuple[float, float],
    serious_range: Tuple[float, float],
    step: float,
    bin_count: int,
    evaluator: ParameterEvaluator,
) -> List[Dict]:
    """
    Perform grid search over parameter space.
    
    Args:
        df_features: DataFrame with computed features
        moderate_range: (min, max) for moderate_quantile
        serious_range: (min, max) for serious_quantile
        step: Step size for grid search
        bin_count: Number of bins for threshold fitting
        evaluator: ParameterEvaluator instance
        
    Returns:
        List of results for all parameter combinations
    """
    # Generate parameter grid
    moderate_values = np.arange(moderate_range[0], moderate_range[1] + step/2, step)
    serious_values = np.arange(serious_range[0], serious_range[1] + step/2, step)
    
    results = []
    total_combinations = len(moderate_values) * len(serious_values)
    current = 0
    
    print(f"Testing {total_combinations} parameter combinations...")
    print(f"moderate_quantile range: [{moderate_range[0]:.2f}, {moderate_range[1]:.2f}]")
    print(f"serious_quantile range: [{serious_range[0]:.2f}, {serious_range[1]:.2f}]")
    print(f"Step size: {step:.3f}\n")
    
    for moderate_q in moderate_values:
        for serious_q in serious_values:
            current += 1
            
            # Skip invalid combinations (serious must be > moderate)
            if serious_q <= moderate_q:
                continue
            
            try:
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
                
                # Store result
                result = {
                    'params': params,
                    'total_score': eval_result.total_score,
                    'grade': eval_result.grade,
                    'business_score': eval_result.business_score,
                    'statistical_score': eval_result.statistical_score,
                    'threshold_score': eval_result.threshold_score,
                    'application_score': eval_result.application_score,
                    'label_distribution': eval_result.label_distribution,
                    'business_constraints_met': (
                        eval_result.details['business_constraint']['reasonable_claims']['pass'] and
                        eval_result.details['business_constraint']['serious_excess']['pass']
                    )
                }
                
                results.append(result)
                
                # Progress update
                if current % 10 == 0 or current == total_combinations:
                    print(f"Progress: {current}/{total_combinations} "
                          f"({current/total_combinations*100:.1f}%) - "
                          f"Latest: moderate={moderate_q:.2f}, serious={serious_q:.2f}, "
                          f"score={eval_result.total_score:.1f}")
                
            except Exception as e:
                print(f"Error with params (moderate={moderate_q:.2f}, serious={serious_q:.2f}): {e}")
                continue
    
    print(f"\nCompleted testing {len(results)} valid parameter combinations.\n")
    return results


def find_best_params(results: List[Dict], prioritize_constraints: bool = True) -> Dict:
    """
    Find best parameter configuration from results.
    
    Args:
        results: List of evaluation results
        prioritize_constraints: If True, only consider params that meet business constraints
        
    Returns:
        Best parameter configuration
    """
    if not results:
        raise ValueError("No results to evaluate")
    
    # Filter by business constraints if requested
    if prioritize_constraints:
        valid_results = [r for r in results if r['business_constraints_met']]
        if valid_results:
            results = valid_results
            print(f"Found {len(results)} parameter combinations that meet business constraints.")
        else:
            print("Warning: No parameters meet all business constraints. "
                  "Selecting best overall score.")
    
    # Sort by total score
    sorted_results = sorted(results, key=lambda x: x['total_score'], reverse=True)
    
    return sorted_results[0]


def generate_comparison_report(results: List[Dict], top_n: int = 10) -> Dict:
    """
    Generate comparison report for top N parameter configurations.
    
    Args:
        results: List of evaluation results
        top_n: Number of top configurations to include
        
    Returns:
        Comparison report dictionary
    """
    # Sort by score
    sorted_results = sorted(results, key=lambda x: x['total_score'], reverse=True)
    top_results = sorted_results[:top_n]
    
    # Count how many meet constraints
    constraints_met = sum(1 for r in results if r['business_constraints_met'])
    
    comparison = {
        'summary': {
            'total_combinations_tested': len(results),
            'combinations_meeting_constraints': constraints_met,
            'percentage_meeting_constraints': constraints_met / len(results) * 100 if results else 0
        },
        'top_configurations': []
    }
    
    for i, result in enumerate(top_results, 1):
        config = {
            'rank': i,
            'params': result['params'],
            'scores': {
                'total': result['total_score'],
                'grade': result['grade'],
                'business': result['business_score'],
                'statistical': result['statistical_score'],
                'threshold': result['threshold_score'],
                'application': result['application_score']
            },
            'label_distribution': result['label_distribution'],
            'constraints_met': result['business_constraints_met']
        }
        comparison['top_configurations'].append(config)
    
    return comparison


def save_results(
    best_result: Dict,
    comparison: Dict,
    output_dir: Path
) -> None:
    """Save optimization results to files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save best result
    best_path = output_dir / "optimization_best.json"
    with open(best_path, 'w', encoding='utf-8') as f:
        json.dump(best_result, f, indent=2, ensure_ascii=False)
    print(f"Best result saved to: {best_path}")
    
    # Save comparison report
    comparison_path = output_dir / "optimization_comparison.json"
    with open(comparison_path, 'w', encoding='utf-8') as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)
    print(f"Comparison report saved to: {comparison_path}")
    
    # Save markdown report
    md_path = output_dir / "optimization_report.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("# 风险标注参数优化报告\n\n")
        f.write("## 最优参数配置\n\n")
        f.write(f"- **moderate_quantile**: {best_result['params']['moderate_quantile']:.3f}\n")
        f.write(f"- **serious_quantile**: {best_result['params']['serious_quantile']:.3f}\n")
        f.write(f"- **综合评分**: {best_result['total_score']:.2f}/100 ({best_result['grade']}级)\n\n")
        
        f.write("## 评分详情\n\n")
        f.write(f"- 业务约束满足度: {best_result['business_score']:.2f}/100\n")
        f.write(f"- 统计特性: {best_result['statistical_score']:.2f}/100\n")
        f.write(f"- 阈值质量: {best_result['threshold_score']:.2f}/100\n")
        f.write(f"- 应用效果: {best_result['application_score']:.2f}/100\n\n")
        
        f.write("## 标注分布\n\n")
        for label, data in best_result['label_distribution'].items():
            f.write(f"- **{label}**: {data['count']}条 ({data['share']*100:.2f}%)\n")
        
        f.write("\n## 优化摘要\n\n")
        f.write(f"- 测试组合总数: {comparison['summary']['total_combinations_tested']}\n")
        f.write(f"- 满足约束组合数: {comparison['summary']['combinations_meeting_constraints']}\n")
        f.write(f"- 满足约束比例: {comparison['summary']['percentage_meeting_constraints']:.1f}%\n\n")
        
        f.write("## Top 10 参数配置\n\n")
        f.write("| 排名 | moderate_q | serious_q | 总分 | 等级 | 约束满足 |\n")
        f.write("|------|-----------|----------|------|------|----------|\n")
        for config in comparison['top_configurations']:
            moderate_q = config['params']['moderate_quantile']
            serious_q = config['params']['serious_quantile']
            score = config['scores']['total']
            grade = config['scores']['grade']
            met = "✓" if config['constraints_met'] else "✗"
            f.write(f"| {config['rank']} | {moderate_q:.3f} | {serious_q:.3f} | "
                   f"{score:.1f} | {grade} | {met} |\n")
    
    print(f"Markdown report saved to: {md_path}")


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
    
    # Perform grid search
    results = grid_search(
        df_features=df_features,
        moderate_range=(args.moderate_min, args.moderate_max),
        serious_range=(args.serious_min, args.serious_max),
        step=args.step,
        bin_count=args.bin_count,
        evaluator=evaluator
    )
    
    if not results:
        print("No valid results found. Exiting.")
        return
    
    # Find best parameters
    print("Analyzing results...")
    best_result = find_best_params(results, prioritize_constraints=True)
    
    print("\n" + "="*60)
    print("OPTIMIZATION COMPLETE")
    print("="*60)
    print(f"\nBest Parameters:")
    print(f"  moderate_quantile: {best_result['params']['moderate_quantile']:.3f}")
    print(f"  serious_quantile:  {best_result['params']['serious_quantile']:.3f}")
    print(f"\nTotal Score: {best_result['total_score']:.2f}/100 (Grade: {best_result['grade']})")
    print(f"  - Business Constraints: {best_result['business_score']:.2f}/100")
    print(f"  - Statistical Properties: {best_result['statistical_score']:.2f}/100")
    print(f"  - Threshold Quality: {best_result['threshold_score']:.2f}/100")
    print(f"  - Application Effect: {best_result['application_score']:.2f}/100")
    
    print(f"\nLabel Distribution:")
    for label, data in best_result['label_distribution'].items():
        print(f"  {label}: {data['count']} ({data['share']*100:.2f}%)")
    
    # Generate comparison report
    comparison = generate_comparison_report(results, top_n=10)
    
    # Save results
    output_dir = Path(args.output_dir)
    save_results(best_result, comparison, output_dir)
    
    print("\n" + "="*60)
    print("Results saved to output directory.")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
