"""Data loading, relational merging, PII removal, and leakage-safe feature engineering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

TARGET_COLUMN = "payment_status"

PREDICTION_TIME_DEFINITION = (
    "Pre-Checkout / Bill Generation Time: prediction occurs after the appointment "
    "and treatment are recorded and the bill amount is generated, but BEFORE the "
    "patient selects a payment method or attempts payment."
)

# Excluded to prevent data leakage (post-prediction or redundant) and PII exposure.
PII_COLUMNS = [
    "first_name",
    "last_name",
    "contact_number",
    "phone_number",
    "address",
    "email",
    "insurance_number",
    "date_of_birth",
]

ID_COLUMNS = [
    "bill_id",
    "patient_id",
    "treatment_id",
    "appointment_id",
    "doctor_id",
]

EXCLUDED_FEATURES_NOTES = {
    "payment_method": "Excluded: chosen at checkout/payment time, not guaranteed prior to payment attempt.",
    "cost": "Excluded: identical to billing.amount across all records (redundant).",
    "treatment_date": "Excluded: identical to billing.bill_date across all records (redundant).",
    "appointment_date": "Excluded: identical to billing.bill_date across all records (redundant).",
}

NUMERICAL_FEATURES = [
    "amount",
    "years_experience",
    "patient_age_at_visit",
    "patient_tenure_days",
    "bill_month",
    "bill_dayofweek",
    "appointment_hour",
]

CATEGORICAL_FEATURES = [
    "treatment_type",
    "description",
    "reason_for_visit",
    "status",
    "specialization",
    "hospital_branch",
    "gender",
    "insurance_provider",
]

FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


def load_raw_tables(data_dir: str | Path = "data") -> dict[str, pd.DataFrame]:
    """Load the five hospital CSV datasets from `data_dir`."""
    base = Path(data_dir)
    required = ["patients.csv", "doctors.csv", "appointments.csv", "treatments.csv", "billing.csv"]
    tables: dict[str, pd.DataFrame] = {}
    for filename in required:
        file_path = base / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Required dataset not found: {file_path}")
        tables[filename.replace(".csv", "")] = pd.read_csv(file_path)
    return tables


def load_and_merge_datasets(data_dir: str | Path = "data") -> pd.DataFrame:
    """Merge all five hospital tables on their relational keys and engineer safe features."""
    tables = load_raw_tables(data_dir)
    patients = tables["patients"]
    doctors = tables["doctors"]
    appointments = tables["appointments"]
    treatments = tables["treatments"]
    billing = tables["billing"]

    # Merge billing -> treatments -> appointments -> doctors -> patients
    df = pd.merge(billing, treatments, on="treatment_id", how="inner")

    # Verify patient_id consistency before dropping duplicate patient_id from appointments
    appt_check = pd.merge(
        df[["appointment_id", "patient_id"]],
        appointments[["appointment_id", "patient_id"]],
        on="appointment_id",
        how="inner",
        suffixes=("_bill", "_appt"),
    )
    if not (appt_check["patient_id_bill"] == appt_check["patient_id_appt"]).all():
        raise ValueError("Inconsistent patient_id values found between billing and appointments.")

    df = pd.merge(df, appointments.drop(columns=["patient_id"]), on="appointment_id", how="inner")
    df = pd.merge(df, doctors, on="doctor_id", how="inner")
    df = pd.merge(df, patients, on="patient_id", how="inner", suffixes=("_doctor", "_patient"))

    # Parse dates safely
    bill_dt = pd.to_datetime(df["bill_date"])
    appt_dt = pd.to_datetime(df["appointment_date"])
    dob_dt = pd.to_datetime(df["date_of_birth"])
    reg_dt = pd.to_datetime(df["registration_date"])
    appt_time = pd.to_datetime(df["appointment_time"], format="%H:%M:%S")

    # Engineer pre-checkout features
    df["patient_age_at_visit"] = ((appt_dt - dob_dt).dt.days / 365.25).round(1)
    df["patient_tenure_days"] = (appt_dt - reg_dt).dt.days
    df["bill_month"] = bill_dt.dt.month
    df["bill_dayofweek"] = bill_dt.dt.dayofweek
    df["appointment_hour"] = appt_time.dt.hour

    return df


def get_anonymized_analytics_df(data_dir: str | Path = "data") -> pd.DataFrame:
    """Return merged hospital data with all PII columns removed for safe dashboard display."""
    df = load_and_merge_datasets(data_dir)
    cols_to_drop = [
        c
        for c in df.columns
        if any(c == pii or c.startswith(f"{pii}_") for pii in PII_COLUMNS)
    ]
    return df.drop(columns=cols_to_drop, errors="ignore")


def prepare_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Extract leakage-safe features X, target y, and metadata for Streamlit UI."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    numerical_meta: dict[str, dict[str, float]] = {}
    for col in NUMERICAL_FEATURES:
        series = pd.to_numeric(X[col], errors="coerce")
        numerical_meta[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "mean": float(round(series.mean(), 2)),
            "median": float(round(series.median(), 2)),
        }

    categorical_meta: dict[str, list[str]] = {}
    for col in CATEGORICAL_FEATURES:
        categorical_meta[col] = sorted(X[col].dropna().astype(str).unique().tolist())

    metadata: dict[str, Any] = {
        "target": TARGET_COLUMN,
        "target_classes": sorted(y.dropna().astype(str).unique().tolist()),
        "prediction_time_definition": PREDICTION_TIME_DEFINITION,
        "excluded_features_notes": EXCLUDED_FEATURES_NOTES,
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "all_features": FEATURE_COLUMNS,
        "numerical_bounds": numerical_meta,
        "categorical_options": categorical_meta,
    }
    return X, y, metadata


def get_anonymized_table_overviews(data_dir: str | Path = "data") -> dict[str, dict[str, Any]]:
    """Return safe, PII-free schema, quality checks, and previews for all five tables."""
    tables = load_raw_tables(data_dir)
    overviews: dict[str, dict[str, Any]] = {}
    for name, raw_df in tables.items():
        safe_cols = [c for c in raw_df.columns if c not in PII_COLUMNS]
        safe_df = raw_df[safe_cols].copy()

        schema_df = pd.DataFrame(
            {
                "Column": safe_df.columns,
                "Dtype": [str(t) for t in safe_df.dtypes],
                "Null Count": [int(safe_df[c].isnull().sum()) for c in safe_df.columns],
                "Unique Values": [int(safe_df[c].nunique()) for c in safe_df.columns],
            }
        )
        overviews[name] = {
            "rows": int(len(raw_df)),
            "total_columns": int(len(raw_df.columns)),
            "hidden_pii_columns": [c for c in raw_df.columns if c in PII_COLUMNS],
            "total_nulls": int(raw_df.isnull().sum().sum()),
            "duplicate_rows": int(raw_df.duplicated().sum()),
            "schema": schema_df,
            "preview": safe_df.head(10),
        }
    return overviews

