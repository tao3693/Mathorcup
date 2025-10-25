"""
Utilities for summarising and exporting risk labeling results.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


HEADER_TITLE = "# \u98ce\u9669\u6807\u6ce8\u7ed3\u679c\u6458\u8981\n"
HEADER_TOTAL = "- \u603b\u6837\u672c\u91cf\uff1a{count}\n"
HEADER_CATEGORY = "## \u7c7b\u522b\u5360\u6bd4\n"
TABLE_CATEGORY_HEADER = "| \u98ce\u9669\u7c7b\u522b | \u6570\u91cf | \u5360\u6bd4 |\n"
TABLE_CATEGORY_DIVIDER = "| --- | ---: | ---: |\n"
HEADER_GAP = "\n## \u5dee\u989d\u4e0e\u8d54\u4ed8\u7edf\u8ba1\uff08\u6309\u98ce\u9669\u7c7b\u522b\uff09\n"
TABLE_GAP_HEADER = (
    "| \u98ce\u9669\u7c7b\u522b | \u6837\u672c\u91cf | \u5b9e\u9645\u8d54\u4ed8\u5747\u503c | \u5b9e\u9645\u8d54\u4ed8\u4e2d\u4f4d\u6570 | "
    "\u5dee\u989d\u7edd\u5bf9\u503c\u5747\u503c | \u5dee\u989d\u7edd\u5bf9\u503c\u4e2d\u4f4d\u6570 | \u5dee\u989d\u7edd\u5bf9\u503c\u6807\u51c6\u5dee | "
    "\u5dee\u989d\u5747\u503c | \u5dee\u989d\u4e2d\u4f4d\u6570 | \u7d22\u8d54\u5dee\u989d\u5360\u7d22\u914d\u7387\u5747\u503c | \u7d22\u8d54\u5dee\u989d\u5360\u7d22\u914d\u7387\u4e2d\u4f4d\u6570 |\n"
)
TABLE_GAP_DIVIDER = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
HEADER_THRESHOLD = "\n## \u9608\u503c\u66f2\u7ebf\u53c2\u6570\n"
TABLE_THRESHOLD_HEADER = "| \u7c7b\u578b | \u5206\u4f4d\u70b9 | \u659c\u7387 | \u622a\u8ddd |\n"
TABLE_THRESHOLD_DIVIDER = "| --- | ---: | ---: | ---: |\n"
HEADER_BIN = "\n## \u6309\u5b9e\u9645\u8d54\u4ed8\u5206\u5c42\u7684\u5dee\u989d\u5206\u4f4d\u70b9\n"


def build_label_distribution(df: pd.DataFrame, label_col: str = "risk_label") -> List[Dict[str, float]]:
    total = len(df)
    if total == 0:
        return []
    counts = df[label_col].value_counts(dropna=False)
    distribution = []
    for label, count in counts.items():
        distribution.append(
            {
                "label": str(label),
                "count": int(count),
                "share": float(count / total),
            }
        )
    return distribution


def build_gap_statistics(
    df: pd.DataFrame,
    label_col: str = "risk_label",
    actual_col: str = "final_payout",
    gap_abs_col: str = "claim_gap_abs",
    gap_col: str = "claim_gap",
    ratio_col: str = "over_claim_ratio_claim",
) -> List[Dict[str, float]]:
    agg = (
        df.groupby(label_col)
        .agg(
            count=("record_id", "count"),
            actual_mean=(actual_col, "mean"),
            actual_median=(actual_col, "median"),
            gap_abs_mean=(gap_abs_col, "mean"),
            gap_abs_median=(gap_abs_col, "median"),
            gap_abs_std=(gap_abs_col, "std"),
            gap_mean=(gap_col, "mean"),
            gap_median=(gap_col, "median"),
            ratio_mean=(ratio_col, "mean"),
            ratio_median=(ratio_col, "median"),
        )
        .reset_index()
    )
    agg = agg.rename(columns={label_col: "label"})
    agg = agg.replace({np.nan: None})
    return agg.to_dict(orient="records")


def build_overview(
    df: pd.DataFrame,
    labeler_thresholds: Dict[str, Dict[str, float]],
    bin_summary: pd.DataFrame | None,
) -> Dict[str, object]:
    summary: Dict[str, object] = {
        "total_records": int(len(df)),
        "label_distribution": build_label_distribution(df),
        "gap_statistics": build_gap_statistics(df),
        "thresholds": labeler_thresholds,
    }
    if bin_summary is not None:
        summary["bin_summary"] = bin_summary.to_dict(orient="records")
    return summary


def save_json(data: Dict[str, object], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_markdown(summary: Dict[str, object], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = []
    lines.append(HEADER_TITLE)
    lines.append(HEADER_TOTAL.format(count=summary.get("total_records", 0)))

    lines.append(HEADER_CATEGORY)
    lines.append(TABLE_CATEGORY_HEADER)
    lines.append(TABLE_CATEGORY_DIVIDER)
    for row in summary.get("label_distribution", []):
        lines.append(f"| {row['label']} | {row['count']} | {row['share']:.2%} |\n")

    lines.append(HEADER_GAP)
    lines.append(TABLE_GAP_HEADER)
    lines.append(TABLE_GAP_DIVIDER)
    for row in summary.get("gap_statistics", []):
        lines.append(
            "| {label} | {count} | {actual_mean} | {actual_median} | "
            "{gap_abs_mean} | {gap_abs_median} | {gap_abs_std} | "
            "{gap_mean} | {gap_median} | {ratio_mean} | {ratio_median} |\n".format(
                label=row["label"],
                count=row["count"],
                actual_mean=_fmt(row.get("actual_mean")),
                actual_median=_fmt(row.get("actual_median")),
                gap_abs_mean=_fmt(row.get("gap_abs_mean")),
                gap_abs_median=_fmt(row.get("gap_abs_median")),
                gap_abs_std=_fmt(row.get("gap_abs_std")),
                gap_mean=_fmt(row.get("gap_mean")),
                gap_median=_fmt(row.get("gap_median")),
                ratio_mean=_fmt(row.get("ratio_mean")),
                ratio_median=_fmt(row.get("ratio_median")),
            )
        )

    lines.append(HEADER_THRESHOLD)
    lines.append(TABLE_THRESHOLD_HEADER)
    lines.append(TABLE_THRESHOLD_DIVIDER)
    for name, params in summary.get("thresholds", {}).items():
        lines.append(
            f"| {name} | {params['quantile']:.2f} | {params['slope']:.4f} | {params['intercept']:.4f} |\n"
        )

    if "bin_summary" in summary:
        lines.append(HEADER_BIN)
        bin_columns = ["actual_bin", "actual_median", "count"]
        if summary["thresholds"]:
            for params in summary["thresholds"].values():
                q = int(params["quantile"] * 100)
                bin_columns.append(f"gap_q{q}")
        header = " | ".join(bin_columns)
        lines.append(f"| {header} |\n")
        lines.append(f"| {' | '.join(['---'] * len(bin_columns))} |\n")
        for row in summary["bin_summary"]:
            values = [row.get(col, "") for col in bin_columns]
            formatted = " | ".join(
                f"{value:.2f}" if isinstance(value, (int, float)) else str(value) for value in values
            )
            lines.append(f"| {formatted} |\n")

    content = "".join(lines)
    with path.open("w", encoding="utf-8") as f:
        f.write(content)


def _fmt(value: float | None) -> str:
    if value is None:
        return "0.00"
    return f"{value:.2f}"
