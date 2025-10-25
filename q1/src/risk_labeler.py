"""
Quantile-based risk labeling logic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

# Risk label constants (encoded as Unicode escapes to keep file ASCII-only).
LABEL_REASONABLE = "\u5408\u7406\u8BC9\u6C42"
LABEL_HIGH = "\u8BC9\u6C42\u504F\u9AD8"
LABEL_SERIOUS = "\u4E25\u91CD\u8D85\u989D"
LABEL_MISSING = "\u4FE1\u606F\u7F3A\u5931"


@dataclass
class ThresholdSpec:
    quantile: float
    slope: float
    intercept: float

    def value(self, actual: pd.Series | np.ndarray) -> pd.Series:
        return self.slope * actual + self.intercept

    def to_dict(self) -> Dict[str, float]:
        return {
            "quantile": self.quantile,
            "slope": self.slope,
            "intercept": self.intercept,
        }


class RiskLabeler:
    """
    Builds linear threshold curves (per quantile) to categorize claim gaps.
    """

    def __init__(
        self,
        moderate_quantile: float = 0.80,
        serious_quantile: float = 0.97,
        bin_count: int = 5,
    ) -> None:
        if not 0 < moderate_quantile < 1:
            raise ValueError("moderate_quantile must be between 0 and 1.")
        if not 0 < serious_quantile < 1:
            raise ValueError("serious_quantile must be between 0 and 1.")
        if serious_quantile <= moderate_quantile:
            raise ValueError("serious_quantile must be greater than moderate_quantile.")
        if bin_count < 2:
            raise ValueError("bin_count must be at least 2.")

        self.moderate_q = moderate_quantile
        self.serious_q = serious_quantile
        self.bin_count = bin_count

        self.thresholds: Dict[str, ThresholdSpec] = {}
        self.bin_summary: pd.DataFrame | None = None

    def fit(
        self,
        df: pd.DataFrame,
        actual_col: str = "final_payout",
        gap_col: str = "claim_gap_abs",
    ) -> "RiskLabeler":
        """
        Estimate linear thresholds for the specified quantiles as a function of actual payout.
        """
        subset = df[[actual_col, gap_col]].dropna().copy()
        subset = subset[subset[gap_col] >= 0]
        if subset.empty:
            raise ValueError("No valid rows to fit thresholds.")

        quantiles = [self.moderate_q, self.serious_q]
        bin_edges = np.linspace(0, 1, self.bin_count + 1)
        actual_bins = pd.qcut(subset[actual_col], q=bin_edges, duplicates="drop")
        grouped = subset.groupby(actual_bins, observed=False)

        summary_rows: List[Dict[str, float]] = []
        for interval, group in grouped:
            row = {
                "actual_bin": str(interval),
                "actual_median": group[actual_col].median(),
                "count": len(group),
            }
            for q in quantiles:
                row[f"gap_q{int(q*100)}"] = group[gap_col].quantile(q)
            summary_rows.append(row)
        self.bin_summary = pd.DataFrame(summary_rows)

        if self.bin_summary.empty:
            raise ValueError("Failed to compute bin summary for threshold fitting.")

        thresholds: Dict[str, ThresholdSpec] = {}
        for q in quantiles:
            q_values = self.bin_summary[f"gap_q{int(q*100)}"]
            valid_mask = q_values.notna() & self.bin_summary["actual_median"].notna()
            if valid_mask.sum() < 2:
                raise ValueError(f"Insufficient data to fit threshold for quantile {q}.")

            x = self.bin_summary.loc[valid_mask, "actual_median"].to_numpy()
            y = q_values.loc[valid_mask].to_numpy()
            slope, intercept = np.polyfit(x, y, deg=1)
            label = "moderate" if np.isclose(q, self.moderate_q) else "serious"
            thresholds[label] = ThresholdSpec(quantile=q, slope=slope, intercept=intercept)

        self.thresholds = thresholds
        return self

    def label(
        self,
        df: pd.DataFrame,
        actual_col: str = "final_payout",
        gap_col: str = "claim_gap_abs",
        label_col: str = "risk_label",
    ) -> pd.DataFrame:
        """
        Apply fitted thresholds to generate risk labels.
        """
        if not self.thresholds:
            raise RuntimeError("Thresholds not fitted. Call `fit` before labeling.")

        df = df.copy()
        actual = df[actual_col]
        gap_abs = df[gap_col]

        moderate_threshold = self.thresholds["moderate"].value(actual)
        serious_threshold = self.thresholds["serious"].value(actual)

        df["threshold_moderate"] = moderate_threshold
        df["threshold_serious"] = serious_threshold

        labels = np.full(len(df), LABEL_REASONABLE, dtype=object)
        missing_mask = gap_abs.isna() | actual.isna()
        labels[missing_mask] = LABEL_MISSING

        valid_mask = ~missing_mask
        labels[valid_mask & (gap_abs >= moderate_threshold)] = LABEL_HIGH
        labels[valid_mask & (gap_abs >= serious_threshold)] = LABEL_SERIOUS

        df[label_col] = labels
        return df

    def export_thresholds(self) -> Dict[str, Dict[str, float]]:
        if not self.thresholds:
            raise RuntimeError("Thresholds not fitted.")
        return {name: spec.to_dict() for name, spec in self.thresholds.items()}
