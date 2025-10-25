"""
Data loading and feature engineering helpers for risk labeling.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd

# Column names (encoded as Unicode escapes to keep the file ASCII-only).
COL_ROUTE_TYPE = "\u7EBF\u8DEF\u7C7B\u578B"
COL_IS_C2C = "\u662F\u5426c2c"
COL_IS_FRESH_ON_TIME = "\u662F\u5426\u751F\u9C9C\u59A5\u6295\u53CA\u65F6"
COL_INSURED_AMOUNT = "\u4FDD\u4EF7\u91D1\u989D"
COL_ORIGIN_CITY = "\u59CB\u53D1\u57CE\u5E02"
COL_DEST_CITY = "\u76EE\u7684\u57CE\u5E02"
COL_SENDER_ID = "\u5BC4\u4EF6\u4EBAid"
COL_RECEIVER_ID = "\u6536\u4EF6\u4EBAid"
COL_INTERNAL_SHIPMENT = "\u5BC4\u4EF6\u662F\u5426\u5185\u90E8"
COL_DELAY_TIME = "\u914D\u9001\u8D85\u65F6\u65F6\u957F"
COL_ABNORMAL_REASON = "\u5F02\u5E38\u539F\u56E0"
COL_CHANNEL = "\u8FDB\u7EBF\u6E20\u9053"
COL_WAIT_TIME = "\u59A5\u6295\u5230\u8FDB\u7EBF\u65F6\u957F"
COL_CLAIM_AMOUNT = "\u7D22\u8D54\u91D1\u989D"
COL_PRODUCT_TYPE = "\u5546\u54C1\u7C7B\u578B"
COL_PRODUCT_FRESHNESS = "\u65B0\u65E7\u7A0B\u5EA6"
COL_SENDER_TYPE = "\u5BC4\u4EF6B/C"
COL_CALLER_ROLE = "\u8FDB\u7EBF\u4EBA\u8EAB\u4EFD"
COL_ORIGIN_VOLUME = "\u59CB\u53D1\u7F51\u70B9\u53D1\u5355\u91CF"
COL_ORIGIN_CASE_RATIO = "\u59CB\u53D1\u7F51\u70B9\u4E07\u5355\u7406\u8D54\u7387"
COL_ORIGIN_PAY_RATIO = "\u59CB\u53D1\u7F51\u70B9\u8D54\u4ED8\u6BD4\u4F8B"
COL_DEST_VOLUME = "\u76EE\u7684\u7F51\u70B9\u53D1\u5355\u91CF"
COL_DEST_CASE_RATIO = "\u76EE\u7684\u7F51\u70B9\u4E07\u5355\u7406\u8D54\u7387"
COL_DEST_PAY_RATIO = "\u76EE\u7684\u7F51\u70B9\u8D54\u4ED8\u6BD4\u4F8B"
COL_FINAL_PAYOUT = "\u5B9E\u9645\u8D54\u4ED8\u91D1\u989D"

ESSENTIAL_COLUMNS: List[str] = [
    COL_CLAIM_AMOUNT,
    COL_FINAL_PAYOUT,
]


def load_attachment1(path: Path | str) -> pd.DataFrame:
    """
    Read the Excel file from Attachment 1 and perform basic cleaning.

    - Removes residual header rows (where claim amount is a string).
    - Converts key monetary columns to numeric dtype.
    - Adds a sequential `record_id` column preserving original ordering.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_excel(path)
    df = df.copy()

    # Remove any residual header row where the claim amount is non-numeric text.
    df[COL_CLAIM_AMOUNT] = pd.to_numeric(df[COL_CLAIM_AMOUNT], errors="coerce")
    df[COL_FINAL_PAYOUT] = pd.to_numeric(df[COL_FINAL_PAYOUT], errors="coerce")
    df = df.dropna(subset=ESSENTIAL_COLUMNS).reset_index(drop=True)

    df.insert(0, "record_id", df.index + 1)
    df["claim_amount"] = df[COL_CLAIM_AMOUNT]
    df["final_payout"] = df[COL_FINAL_PAYOUT]
    return df


def add_gap_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features capturing differences between claim and payout values.
    """
    df = df.copy()
    epsilon = 1e-9

    claim = df["claim_amount"]
    payout = df["final_payout"].replace(0, np.nan)

    df["claim_gap"] = df["final_payout"] - df["claim_amount"]
    df["claim_gap_abs"] = (df["claim_amount"] - df["final_payout"]).clip(lower=0)
    df["over_claim_ratio_actual"] = (df["claim_amount"] - df["final_payout"]) / (payout + epsilon)
    df["over_claim_ratio_claim"] = (df["claim_amount"] - df["final_payout"]) / (claim.replace(0, np.nan) + epsilon)

    # Replace potential inf/nan from division by zero with NaN for downstream handling.
    ratio_cols = ["over_claim_ratio_actual", "over_claim_ratio_claim"]
    df[ratio_cols] = df[ratio_cols].replace([np.inf, -np.inf], np.nan)

    return df


def ensure_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    """
    Validate that required columns exist in the dataframe.
    """
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
