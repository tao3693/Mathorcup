from __future__ import annotations

import argparse
from pathlib import Path

from src.data_utils import add_gap_features, ensure_columns, load_attachment1
from src.evaluator import ParameterEvaluator
from src.risk_labeler import RiskLabeler
from src.reporting import build_overview, save_json, save_markdown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Risk labeling pipeline for Attachment 1 data.")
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
        help="Directory to store generated outputs.",
    )
    parser.add_argument(
        "--bin-count",
        type=int,
        default=5,
        help="Number of quantile bins for threshold fitting.",
    )
    parser.add_argument(
        "--moderate-quantile",
        type=float,
        default=0.85,
        help="Quantile used for the moderate threshold.",
    )
    parser.add_argument(
        "--serious-quantile",
        type=float,
        default=0.98,
        help="Quantile used for the serious threshold.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Enable evaluation mode to assess parameter quality.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df_raw = load_attachment1(input_path)
    df_features = add_gap_features(df_raw)
    ensure_columns(df_features, ["final_payout", "claim_amount", "claim_gap_abs"])

    labeler = RiskLabeler(
        moderate_quantile=args.moderate_quantile,
        serious_quantile=args.serious_quantile,
        bin_count=args.bin_count,
    )
    labeler.fit(df_features)
    df_labeled = labeler.label(df_features)

    export_columns = [
        "record_id",
        "final_payout",
        "claim_amount",
        "claim_gap",
        "claim_gap_abs",
        "over_claim_ratio_actual",
        "over_claim_ratio_claim",
        "threshold_moderate",
        "threshold_serious",
        "risk_label",
    ]
    df_export = df_labeled[export_columns]

    csv_path = output_dir / "attachment1_risk_labels.csv"
    excel_path = output_dir / "attachment1_risk_labels.xlsx"
    df_export.to_csv(csv_path, index=False, encoding="utf-8")
    df_export.to_excel(excel_path, index=False)

    summary = build_overview(df_labeled, labeler.export_thresholds(), labeler.bin_summary)
    json_path = output_dir / "risk_label_summary.json"
    md_path = output_dir / "risk_label_summary.md"
    save_json(summary, json_path)
    save_markdown(summary, md_path)
    
    # Optional evaluation
    if args.evaluate:
        print("\nRunning parameter evaluation...")
        evaluator = ParameterEvaluator(target_reasonable_ratio=0.85, target_serious_ratio=0.03)
        params = {
            'moderate_quantile': args.moderate_quantile,
            'serious_quantile': args.serious_quantile,
            'bin_count': args.bin_count
        }
        eval_result = evaluator.evaluate(
            df_labeled=df_labeled,
            thresholds=labeler.export_thresholds(),
            bin_summary=labeler.bin_summary,
            params=params
        )
        
        eval_summary = {
            'total_score': eval_result.total_score,
            'grade': eval_result.grade,
            'scores': {
                'business': eval_result.business_score,
                'statistical': eval_result.statistical_score,
                'threshold': eval_result.threshold_score,
                'application': eval_result.application_score
            },
            'details': eval_result.details
        }
        
        eval_json_path = output_dir / "parameter_evaluation.json"
        save_json(eval_summary, eval_json_path)
        print(f"\nParameter Evaluation Score: {eval_result.total_score:.2f}/100 ({eval_result.grade})")
        print(f"Evaluation report saved to: {eval_json_path}")


if __name__ == "__main__":
    main()
