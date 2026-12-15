"""Monthly revenue aggregation, temporal backtest, and honest forecasting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_monthly_revenue_forecast(
    df: pd.DataFrame, horizon: int = 3
) -> dict[str, Any]:
    """Build monthly billing series, backtest Ridge trend vs. mean baseline, and project forward."""
    work = df.copy()
    work["bill_date"] = pd.to_datetime(work["bill_date"])
    work["month_period"] = work["bill_date"].dt.to_period("M")

    monthly = (
        work.groupby("month_period", as_index=False)
        .agg(
            total_revenue=("amount", "sum"),
            bill_count=("amount", "count"),
            avg_bill=("amount", "mean"),
        )
        .sort_values("month_period")
        .reset_index(drop=True)
    )
    monthly["month_str"] = monthly["month_period"].astype(str)
    monthly["time_idx"] = np.arange(len(monthly))

    n_months = len(monthly)
    if n_months < 6:
        return {
            "supported": False,
            "monthly": monthly,
            "reason": f"Only {n_months} monthly observations available; at least 6 are required for backtesting.",
        }

    # Temporal split: hold out last 3 months (or 25%) for honest evaluation
    test_size = min(3, max(1, n_months // 4))
    train_df = monthly.iloc[:-test_size].copy()
    test_df = monthly.iloc[-test_size:].copy()

    X_train = train_df[["time_idx"]].values
    y_train = train_df["total_revenue"].values
    X_test = test_df[["time_idx"]].values
    y_test = test_df["total_revenue"].values

    # Fit Ridge trend model on training window
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    y_pred_test = model.predict(X_test)

    # Naive mean baseline
    baseline_pred = np.full_like(y_test, fill_value=float(np.mean(y_train)), dtype=float)

    mae = float(mean_absolute_error(y_test, y_pred_test))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_test)))
    mape = float(np.mean(np.abs((y_test - y_pred_test) / np.maximum(y_test, 1e-6))) * 100)
    r2 = float(r2_score(y_test, y_pred_test)) if len(y_test) >= 2 else float("nan")

    base_mae = float(mean_absolute_error(y_test, baseline_pred))
    base_rmse = float(np.sqrt(mean_squared_error(y_test, baseline_pred)))

    test_df["predicted_revenue"] = y_pred_test
    test_df["baseline_revenue"] = baseline_pred

    # Refit on all available months for forward projection
    full_model = Ridge(alpha=1.0)
    full_model.fit(monthly[["time_idx"]].values, monthly["total_revenue"].values)
    in_sample_pred = full_model.predict(monthly[["time_idx"]].values)
    resid_std = float(np.std(monthly["total_revenue"].values - in_sample_pred, ddof=1))

    last_period = monthly["month_period"].iloc[-1]
    future_rows = []
    for step in range(1, horizon + 1):
        fut_period = last_period + step
        t_idx = n_months - 1 + step
        pred_val = float(full_model.predict([[t_idx]])[0])
        # Uncertainty widens modestly with horizon
        margin = 1.96 * resid_std * np.sqrt(1 + step / n_months)
        future_rows.append(
            {
                "month_str": str(fut_period),
                "time_idx": t_idx,
                "forecast_revenue": max(0.0, pred_val),
                "lower_95": max(0.0, pred_val - margin),
                "upper_95": max(0.0, pred_val + margin),
            }
        )
    forecast_df = pd.DataFrame(future_rows)

    is_reliable = bool(n_months >= 24 and r2 >= 0.50 and mae < base_mae)
    reliability_note = (
        f"Exploratory Forecast Only: The dataset covers only {n_months} monthly observations "
        f"(1 calendar year), which is insufficient to capture annual seasonality. "
        f"On the {test_size}-month holdout window, Ridge Trend MAE is \\${mae:,.2f} "
        f"(vs. Naive Mean Baseline MAE \\${base_mae:,.2f}; R² = {r2:.3f}). "
        f"Do not use these projections for binding financial budgeting."
    )

    return {
        "supported": True,
        "monthly": monthly,
        "train_df": train_df,
        "test_df": test_df,
        "forecast_df": forecast_df,
        "metrics": {
            "mae": mae,
            "rmse": rmse,
            "mape": mape,
            "r2": r2,
            "baseline_mae": base_mae,
            "baseline_rmse": base_rmse,
            "residual_std": resid_std,
            "train_months": len(train_df),
            "test_months": len(test_df),
        },
        "is_reliable": is_reliable,
        "reliability_note": reliability_note,
    }
