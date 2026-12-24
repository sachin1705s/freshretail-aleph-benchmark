"""Leakage-safe lag features for the FreshRetailNet pilot.

This is a temporal feature layer, not a temporal neural backbone. It converts
each store/product daily series into a tabular next-day forecasting problem so
the current Aleph predictor can consume history through ordinary columns.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd


DEFAULT_LAGS = (1, 2, 3, 7, 14, 28)


def daily_frame(
    rows: Iterable[Mapping[str, Any]],
    *,
    target_column: str = "sale_amount",
    progress_label: str = "daily_frame",
) -> pd.DataFrame:
    """Normalize streaming dataset rows into one row per store/product/day."""
    print(f"[features] {progress_label}: converting source rows", flush=True)
    records: list[dict[str, Any]] = []
    for index, row in enumerate(rows, 1):
        hourly_sales = row.get("hours_sale")
        stock_status = row.get("hours_stock_status")
        if hourly_sales is None:
            hourly_sales = []
        if stock_status is None:
            stock_status = []
        records.append(
            {
                "city_id": int(row["city_id"]),
                "store_id": int(row["store_id"]),
                "management_group_id": int(row.get("management_group_id") or 0),
                "first_category_id": int(row.get("first_category_id") or 0),
                "second_category_id": int(row.get("second_category_id") or 0),
                "third_category_id": int(row.get("third_category_id") or 0),
                "product_id": int(row["product_id"]),
                "dt": pd.Timestamp(row["dt"]),
                # `sale_amount_pred` is used by the official latent-demand
                # recovery pipeline. Keeping the normalized field named
                # `sale_amount` lets the same lag builder work for raw and
                # recovered demand without changing the feature logic.
                "sale_amount": float(row.get(target_column, row.get("sale_amount")) or 0.0),
                "hourly_sales_total": float(sum(float(x or 0.0) for x in hourly_sales)),
                "stockout_hours": float(sum(1 for x in stock_status if int(x) == 0)),
                "stockout_6_22": float(row.get("stock_hour6_22_cnt") or 0.0),
                "discount": float(row.get("discount") or 0.0),
                "holiday_flag": int(row.get("holiday_flag") or 0),
                "activity_flag": int(row.get("activity_flag") or 0),
                "precpt": float(row.get("precpt") or 0.0),
                "avg_temperature": float(row.get("avg_temperature") or 0.0),
                "avg_humidity": float(row.get("avg_humidity") or 0.0),
                "avg_wind_level": float(row.get("avg_wind_level") or 0.0),
            }
        )
        if index == 1 or index % 500_000 == 0:
            print(f"[features] {progress_label}: converted {index:,} rows", flush=True)
    print(f"[features] {progress_label}: building DataFrame ({len(records):,} rows)", flush=True)
    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        return frame
    print(f"[features] {progress_label}: sorting by series/date", flush=True)
    return frame.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)


def add_next_day_lags(
    frame: pd.DataFrame,
    *,
    target: str = "sale_amount",
    lags: tuple[int, ...] = DEFAULT_LAGS,
    horizon_days: int = 1,
    target_name: str = "target_next_day",
) -> pd.DataFrame:
    """Create history features and a next-day target without future leakage.

    Each output row describes day t. Its target is day t+1 for the same
    store/product. Rows without enough history or a next-day target are removed.
    """
    if frame.empty:
        return frame.copy()
    print(f"[features] lags: sorting {len(frame):,} rows", flush=True)
    out = frame.copy().sort_values(["store_id", "product_id", "dt"])
    groups = out.groupby(["store_id", "product_id"], sort=False, group_keys=False)

    for lag in lags:
        print(f"[features] lags: computing sales/stockout lag {lag}d", flush=True)
        out[f"sales_lag_{lag}d"] = groups[target].shift(lag)
        out[f"stockout_lag_{lag}d"] = groups["stockout_hours"].shift(lag)

    print("[features] lags: computing 3-day rolling mean", flush=True)
    out["sales_roll_mean_3d"] = groups[target].transform(lambda s: s.shift(1).rolling(3).mean())
    print("[features] lags: computing 7-day rolling mean", flush=True)
    out["sales_roll_mean_7d"] = groups[target].transform(lambda s: s.shift(1).rolling(7).mean())
    print("[features] lags: computing 7-day rolling std", flush=True)
    out["sales_roll_std_7d"] = groups[target].transform(lambda s: s.shift(1).rolling(7).std())
    if horizon_days < 1:
        raise ValueError("horizon_days must be positive")
    print(f"[features] lags: computing {horizon_days}-day target", flush=True)
    out[target_name] = groups[target].transform(
        lambda s: s.shift(-1).rolling(horizon_days).sum().shift(-(horizon_days - 1))
    )
    out["target_date"] = groups["dt"].shift(-horizon_days)
    out["day_of_week"] = out["dt"].dt.dayofweek
    out["day_of_month"] = out["dt"].dt.day

    required = [f"sales_lag_{lag}d" for lag in lags] + [target_name]
    print("[features] lags: dropping incomplete history/target rows", flush=True)
    return out.dropna(subset=required).reset_index(drop=True)


def split_by_time(
    frame: pd.DataFrame,
    *,
    train_end: str,
    valid_end: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological split; no random splitting for forecasting experiments."""
    train_cut = pd.Timestamp(train_end)
    valid_cut = pd.Timestamp(valid_end)
    train = frame[frame["dt"] < train_cut]
    valid = frame[(frame["dt"] >= train_cut) & (frame["dt"] < valid_cut)]
    test = frame[frame["dt"] >= valid_cut]
    return train.copy(), valid.copy(), test.copy()


def add_direct_targets(
    frame: pd.DataFrame,
    *,
    target: str = "sale_amount",
    horizons: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7),
) -> pd.DataFrame:
    """Add direct daily targets for each forecast horizon."""
    print(f"[features] direct targets: sorting {len(frame):,} rows", flush=True)
    out = frame.copy().sort_values(["store_id", "product_id", "dt"])
    groups = out.groupby(["store_id", "product_id"], sort=False, group_keys=False)
    for horizon in horizons:
        print(f"[features] direct targets: computing horizon +{horizon}d", flush=True)
        out[f"target_day_{horizon}"] = groups[target].shift(-horizon)
    return out
