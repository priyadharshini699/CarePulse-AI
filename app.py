"""CarePulse Enterprise — Hospital Analytics & Payment Intelligence Platform."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import (
    get_anonymized_analytics_df,
    get_anonymized_table_overviews,
)
from utils.forecasting import compute_monthly_revenue_forecast
from utils.theme import (
    AMBER,
    CHART_PALETTE,
    EMERALD,
    PLOTLY_CONFIG,
    ROSE,
    SLATE_BLUE,
    TEAL,
    TEXT_PRIMARY,
    apply_dark_layout,
    inject_enterprise_css,
    render_kpi_card,
    render_page_header,
)

MODEL_PATH = Path("model/hospital_model.pkl")
FEATURE_META_PATH = Path("model/feature_names.json")
EVAL_RESULTS_PATH = Path("model/evaluation_results.json")

NAV_PAGES = [
    "Executive Overview",
    "Hospital Analytics",
    "Payment Intelligence",
    "Revenue Forecasting",
    "Patient Insights",
    "Model Performance",
    "Data Explorer",
]

STATUS_COLORS = {
    "Paid": EMERALD,
    "Pending": AMBER,
    "Failed": ROSE,
    "Completed": EMERALD,
    "Scheduled": SLATE_BLUE,
    "Cancelled": AMBER,
    "No-show": ROSE,
}


@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_json(path_str: str) -> dict[str, Any]:
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_analytics_df() -> pd.DataFrame:
    df = get_anonymized_analytics_df("data")
    df["bill_date_dt"] = pd.to_datetime(df["bill_date"])
    df["month_str"] = df["bill_date_dt"].dt.to_period("M").astype(str)
    df["age_group"] = pd.cut(
        df["patient_age_at_visit"],
        bins=[0, 18, 35, 50, 65, 120],
        labels=["0-18", "19-35", "36-50", "51-65", "66+"],
    ).astype(str)
    return df


@st.cache_data(show_spinner=False)
def load_table_overviews() -> dict[str, dict[str, Any]]:
    return get_anonymized_table_overviews("data")


# ---------------------------------------------------------------------------
# 1. EXECUTIVE OVERVIEW
# ---------------------------------------------------------------------------
def render_executive_overview(df: pd.DataFrame) -> None:
    render_page_header(
        "Executive Overview",
        "Operational, billing, and clinical utilization summary across all hospital branches.",
        badge="Live Dataset · 200 Visits",
    )

    total_appts = len(df)
    total_billing = df["amount"].sum()
    avg_billing = df["amount"].mean()
    paid_rate = (df["payment_status"] == "Paid").mean() * 100
    completed_rate = (df["status"] == "Completed").mean() * 100
    pending_amt = df.loc[df["payment_status"] == "Pending", "amount"].sum()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Appointments", f"{total_appts:,}", f"{completed_rate:.1f}% completed")
    with k2:
        render_kpi_card("Total Billing", f"${total_billing:,.0f}", "Across 5 treatment types")
    with k3:
        render_kpi_card("Average Bill", f"${avg_billing:,.2f}", f"Median ${df['amount'].median():,.2f}")
    with k4:
        render_kpi_card("Payment Completion", f"{paid_rate:.1f}%", f"${pending_amt:,.0f} pending")

    c1, c2 = st.columns(2)
    with c1:
        monthly = (
            df.groupby("month_str", as_index=False)
            .agg(revenue=("amount", "sum"), visits=("appointment_id", "count"))
            .sort_values("month_str")
        )
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=monthly["month_str"],
                y=monthly["revenue"],
                customdata=monthly["visits"],
                mode="lines+markers",
                name="Monthly Revenue",
                line=dict(color=EMERALD, width=2.5),
                marker=dict(size=7, color=TEAL),
                fill="tozeroy",
                fillcolor="rgba(16, 185, 129, 0.12)",
                hovertemplate="<b>%{x}</b><br>Revenue: $%{y:,.2f}<br>Visits: %{customdata}<extra></extra>",
            )
        )
        fig.update_yaxes(title_text="Revenue (USD)", tickprefix="$", tickformat=",.0f")
        fig.update_xaxes(title_text="Billing Month")
        st.plotly_chart(
            apply_dark_layout(fig, "Monthly Revenue Trend", height=350, show_legend=False),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

    with c2:
        treat_counts = (
            df.groupby("treatment_type", as_index=False)
            .agg(visits=("treatment_id", "count"), revenue=("amount", "sum"))
            .sort_values("revenue", ascending=True)
        )
        fig = px.bar(
            treat_counts,
            x="revenue",
            y="treatment_type",
            orientation="h",
            custom_data=["visits"],
            text=treat_counts["visits"].apply(lambda v: f"{v} visits"),
            color_discrete_sequence=[TEAL],
        )
        fig.update_traces(
            textposition="inside",
            textfont=dict(color="#0B1220", size=11),
            hovertemplate="<b>%{y}</b><br>Revenue: $%{x:,.2f}<br>Visits: %{customdata[0]}<extra></extra>",
        )
        fig.update_xaxes(title_text="Total Revenue (USD)", tickprefix="$", tickformat=",.0f")
        fig.update_yaxes(title_text="")
        st.plotly_chart(
            apply_dark_layout(fig, "Treatment Distribution & Revenue", height=350, show_legend=False),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

    c3, c4 = st.columns(2)
    with c3:
        appt_stats = df["status"].value_counts().reset_index()
        appt_stats.columns = ["status", "count"]
        fig = px.pie(
            appt_stats,
            names="status",
            values="count",
            hole=0.58,
            color="status",
            color_discrete_map=STATUS_COLORS,
        )
        fig.update_traces(
            textinfo="percent+label",
            textfont=dict(color=TEXT_PRIMARY, size=11),
            hovertemplate="<b>%{label}</b><br>Appointments: %{value} (%{percent})<extra></extra>",
        )
        st.plotly_chart(
            apply_dark_layout(fig, "Appointment Status Breakdown", height=340, show_legend=False),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

    with c4:
        top_branch = df.groupby("hospital_branch")["amount"].sum().idxmax()
        top_spec = df.groupby("specialization")["amount"].sum().idxmax()
        top_treat = df.groupby("treatment_type")["amount"].sum().idxmax()
        noshow_rate = (df["status"] == "No-show").mean() * 100
        failed_rate = (df["payment_status"] == "Failed").mean() * 100

        st.markdown(
            f"""
            <div class="surface-card">
                <h4 style="margin-top:0; margin-bottom:0.75rem; color:#F8FAFC;">Recent Operational Insights</h4>
                <ul style="margin:0; padding-left:1.2rem; color:#CBD5E1; line-height:1.7; font-size:0.9rem;">
                    <li><strong>Top-Revenue Branch:</strong> <code>{top_branch}</code> leads overall billing volume across all clinics.</li>
                    <li><strong>Leading Clinical Specialty:</strong> <code>{top_spec}</code> generates the highest cumulative treatment billing.</li>
                    <li><strong>Primary Treatment Driver:</strong> <code>{top_treat}</code> contributes the largest share of revenue.</li>
                    <li><strong>Appointment Attendance:</strong> <code>{noshow_rate:.1f}%</code> of visits were recorded as <code>No-show</code>.</li>
                    <li><strong>Billing Collection Risk:</strong> <code>{failed_rate:.1f}%</code> of bills ended in <code>Failed</code> status and <code>{100 - paid_rate - failed_rate:.1f}%</code> remain <code>Pending</code>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# 2. HOSPITAL ANALYTICS
# ---------------------------------------------------------------------------
def render_hospital_analytics(df: pd.DataFrame) -> None:
    render_page_header(
        "Hospital Analytics",
        "Interactive operational, clinical treatment, and billing analysis with live filters.",
        badge="Interactive Filters",
    )

    with st.expander("Filter Dataset", expanded=True):
        f1, f2, f3 = st.columns(3)
        min_d, max_d = df["bill_date_dt"].min().date(), df["bill_date_dt"].max().date()
        with f1:
            date_range = st.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
        with f2:
            all_treatments = sorted(df["treatment_type"].unique().tolist())
            selected_treatments = st.multiselect("Treatment Types", all_treatments, default=all_treatments)
        with f3:
            all_branches = sorted(df["hospital_branch"].unique().tolist())
            selected_branches = st.multiselect("Hospital Branches", all_branches, default=all_branches)

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        start_d, end_d = pd.Timestamp(date_range), pd.Timestamp(date_range)

    filtered = df[
        (df["bill_date_dt"] >= start_d)
        & (df["bill_date_dt"] <= end_d)
        & (df["treatment_type"].isin(selected_treatments))
        & (df["hospital_branch"].isin(selected_branches))
    ]

    if filtered.empty:
        st.warning("No records match the selected filters. Adjust the date range, treatments, or branches.")
        return

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Filtered Records", f"{len(filtered):,}")
    with m2:
        render_kpi_card("Filtered Billing", f"${filtered['amount'].sum():,.0f}")
    with m3:
        render_kpi_card("Mean Bill Amount", f"${filtered['amount'].mean():,.2f}")
    with m4:
        render_kpi_card("Paid Share", f"{(filtered['payment_status'] == 'Paid').mean() * 100:.1f}%")

    c1, c2 = st.columns(2)
    with c1:
        pay_counts = filtered["payment_status"].value_counts().reset_index()
        pay_counts.columns = ["payment_status", "count"]
        fig = px.bar(
            pay_counts,
            x="payment_status",
            y="count",
            color="payment_status",
            color_discrete_map=STATUS_COLORS,
            text="count",
        )
        fig.update_traces(
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>Bills: %{y}<extra></extra>",
        )
        fig.update_xaxes(title_text="Payment Status")
        fig.update_yaxes(title_text="Number of Bills", range=[0, float(pay_counts["count"].max()) * 1.18])
        st.plotly_chart(
            apply_dark_layout(fig, "Payment Status Distribution", height=350, show_legend=False),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

    with c2:
        fig = px.box(
            filtered,
            x="treatment_type",
            y="amount",
            color="treatment_type",
            color_discrete_sequence=CHART_PALETTE,
        )
        fig.update_xaxes(title_text="Treatment Type")
        fig.update_yaxes(title_text="Billing Amount (USD)", tickprefix="$", tickformat=",.0f")
        st.plotly_chart(
            apply_dark_layout(fig, "Billing Distribution by Treatment", height=350, show_legend=False),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

    c3, c4 = st.columns(2)
    with c3:
        ct = pd.crosstab(filtered["reason_for_visit"], filtered["status"])
        fig = px.imshow(
            ct,
            text_auto=True,
            color_continuous_scale=[[0, "#0F1829"], [0.5, "#0D9488"], [1, "#10B981"]],
            aspect="auto",
        )
        fig.update_traces(hovertemplate="Reason: %{y}<br>Status: %{x}<br>Visits: %{z}<extra></extra>")
        fig.update_xaxes(title_text="Appointment Status")
        fig.update_yaxes(title_text="Reason for Visit")
        st.plotly_chart(
            apply_dark_layout(fig, "Visit Reason vs. Appointment Status", height=350, show_legend=False),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

    with c4:
        spec_rev = filtered.groupby(["specialization", "payment_status"], as_index=False)["amount"].sum()
        fig = px.bar(
            spec_rev,
            x="specialization",
            y="amount",
            color="payment_status",
            barmode="stack",
            color_discrete_map=STATUS_COLORS,
        )
        fig.update_traces(hovertemplate="<b>%{x}</b><br>Status: %{fullData.name}<br>Billing: $%{y:,.2f}<extra></extra>")
        fig.update_xaxes(title_text="Doctor Specialization")
        fig.update_yaxes(title_text="Billing Amount (USD)", tickprefix="$", tickformat=",.0f")
        st.plotly_chart(
            apply_dark_layout(fig, "Billing by Specialization & Payment Status", height=350, show_legend=True),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )


# ---------------------------------------------------------------------------
# 3. PAYMENT INTELLIGENCE
# ---------------------------------------------------------------------------
def render_payment_intelligence(
    model, feature_meta: dict[str, Any], eval_results: dict[str, Any]
) -> None:
    render_page_header(
        "Payment Intelligence",
        "Pre-checkout payment status estimator using the serialized Scikit-learn Pipeline.",
        badge="Experimental Model",
        warn=not eval_results.get("is_reliable", False),
    )

    best_acc = eval_results["best_model_test_metrics"]["accuracy"]
    base_acc = eval_results["baseline_test_metrics"]["accuracy"]
    st.warning(
        f"**Experimental Status Notice:** {eval_results['reliability_note']} "
        f"(Best Model `{eval_results['best_model_name']}` Test Accuracy: **{best_acc:.3f}** vs. "
        f"`DummyClassifier` Baseline: **{base_acc:.3f}**)."
    )

    with st.expander("Prediction Timing & Leakage Controls", expanded=False):
        st.write(feature_meta["prediction_time_definition"])
        st.json(feature_meta["excluded_features_notes"])

    num_bounds = feature_meta["numerical_bounds"]
    cat_opts = feature_meta["categorical_options"]

    with st.form("payment_prediction_form"):
        c1, c2 = st.columns(2)
        inputs: dict[str, Any] = {}

        with c1:
            st.markdown("##### Billing & Clinical Context")
            inputs["amount"] = st.number_input(
                "Bill Amount ($)",
                min_value=1.0,
                max_value=50000.0,
                value=float(num_bounds["amount"]["median"]),
                step=50.0,
                help="Must be a positive dollar amount (> $0).",
            )
            inputs["treatment_type"] = st.selectbox("Treatment Type", cat_opts["treatment_type"])
            inputs["description"] = st.selectbox("Treatment Protocol", cat_opts["description"])
            inputs["reason_for_visit"] = st.selectbox("Reason for Visit", cat_opts["reason_for_visit"])
            inputs["status"] = st.selectbox("Appointment Status", cat_opts["status"])
            inputs["bill_month"] = st.slider("Billing Month", 1, 12, int(num_bounds["bill_month"]["median"]))
            inputs["bill_dayofweek"] = st.slider(
                "Day of Week (0=Mon, 6=Sun)", 0, 6, int(num_bounds["bill_dayofweek"]["median"])
            )

        with c2:
            st.markdown("##### Anonymous Patient & Provider Context")
            inputs["patient_age_at_visit"] = st.number_input(
                "Patient Age at Visit (years)",
                min_value=0.0,
                max_value=120.0,
                value=float(num_bounds["patient_age_at_visit"]["median"]),
                step=1.0,
            )
            inputs["patient_tenure_days"] = st.number_input(
                "Patient Tenure (days since registration)",
                min_value=0,
                max_value=10000,
                value=int(num_bounds["patient_tenure_days"]["median"]),
                step=30,
            )
            inputs["gender"] = st.selectbox("Patient Gender", cat_opts["gender"])
            inputs["insurance_provider"] = st.selectbox(
                "Insurance Provider", cat_opts["insurance_provider"]
            )
            inputs["specialization"] = st.selectbox("Doctor Specialization", cat_opts["specialization"])
            inputs["hospital_branch"] = st.selectbox("Hospital Branch", cat_opts["hospital_branch"])
            inputs["years_experience"] = st.slider(
                "Doctor Years of Experience",
                int(num_bounds["years_experience"]["min"]),
                int(num_bounds["years_experience"]["max"]),
                int(num_bounds["years_experience"]["median"]),
            )
            inputs["appointment_hour"] = st.slider(
                "Appointment Hour (24h)", 0, 23, int(num_bounds["appointment_hour"]["median"])
            )

        submitted = st.form_submit_button("Run Payment Status Prediction", use_container_width=True)

    if submitted:
        errors = []
        if inputs["amount"] <= 0:
            errors.append("Bill Amount must be greater than $0.")
        if not (0 <= inputs["patient_age_at_visit"] <= 120):
            errors.append("Patient age must be between 0 and 120.")
        if inputs["patient_tenure_days"] < 0:
            errors.append("Patient tenure cannot be negative.")

        if errors:
            for err in errors:
                st.error(err)
            return

        with st.spinner("Evaluating pre-checkout features..."):
            input_df = pd.DataFrame([inputs])[feature_meta["all_features"]]
            pred = model.predict(input_df)[0]
            probs = model.predict_proba(input_df)[0] if hasattr(model, "predict_proba") else None

        res_c1, res_c2 = st.columns(2)
        with res_c1:
            render_kpi_card(
                "Predicted Payment Status",
                str(pred),
                f"Model: {eval_results['best_model_name']} (Experimental)",
            )
            st.markdown(
                f"""
                <div class="surface-card">
                    <h5 style="margin-top:0; margin-bottom:0.65rem; color:#F8FAFC;">Prediction Explanation</h5>
                    <ul style="margin:0; padding-left:1.2rem; color:#CBD5E1; line-height:1.65; font-size:0.88rem;">
                        <li><strong>Bill Context:</strong> <code>${inputs['amount']:,.2f}</code> for <code>{inputs['treatment_type']}</code> (<code>{inputs['description']}</code>)</li>
                        <li><strong>Visit Context:</strong> <code>{inputs['reason_for_visit']}</code> · Status <code>{inputs['status']}</code> at <code>{inputs['hospital_branch']}</code></li>
                        <li><strong>Coverage &amp; Provider:</strong> <code>{inputs['insurance_provider']}</code> · <code>{inputs['specialization']}</code> ({inputs['years_experience']} yrs exp)</li>
                        <li><strong>Reliability Note:</strong> Probabilities reflect patterns in the 160-row training split, where feature-target separation is weak.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with res_c2:
            if probs is not None:
                prob_df = pd.DataFrame(
                    {"Class": model.classes_, "Probability": probs}
                ).sort_values("Probability", ascending=True)
                fig = px.bar(
                    prob_df,
                    x="Probability",
                    y="Class",
                    orientation="h",
                    color="Class",
                    color_discrete_map=STATUS_COLORS,
                    text=prob_df["Probability"].apply(lambda p: f"{p * 100:.1f}%"),
                )
                fig.update_traces(
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Probability: %{x:.1%}<extra></extra>",
                )
                fig.update_xaxes(range=[0, 1.12], title_text="Predicted Probability", tickformat=".0%")
                fig.update_yaxes(title_text="")
                st.plotly_chart(
                    apply_dark_layout(fig, "Class Probability Breakdown", height=320, show_legend=False),
                    use_container_width=True,
                    config=PLOTLY_CONFIG,
                )


# ---------------------------------------------------------------------------
# 4. REVENUE FORECASTING
# ---------------------------------------------------------------------------
def render_revenue_forecasting(df: pd.DataFrame) -> None:
    render_page_header(
        "Revenue Forecasting",
        "Historical monthly billing trajectory, temporal backtest, and uncertainty-bounded projection.",
        badge="Exploratory Forecast",
        warn=True,
    )

    horizon = st.slider("Projection Horizon (Months)", min_value=1, max_value=6, value=3)
    fc = compute_monthly_revenue_forecast(df, horizon=horizon)

    if not fc["supported"]:
        st.warning(fc["reason"])
        return

    st.warning(fc["reliability_note"])

    metrics = fc["metrics"]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Holdout MAE", f"${metrics['mae']:,.0f}", f"Baseline: ${metrics['baseline_mae']:,.0f}")
    with k2:
        render_kpi_card("Holdout RMSE", f"${metrics['rmse']:,.0f}", f"Baseline: ${metrics['baseline_rmse']:,.0f}")
    with k3:
        render_kpi_card("Holdout MAPE", f"{metrics['mape']:.1f}%", f"{metrics['test_months']}-month test window")
    with k4:
        render_kpi_card("Holdout R²", f"{metrics['r2']:.3f}", "Low/negative = noisy trend")

    monthly = fc["monthly"]
    test_df = fc["test_df"]
    forecast_df = fc["forecast_df"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly["month_str"],
            y=monthly["total_revenue"],
            mode="lines+markers",
            name="Actual Billing",
            line=dict(color=EMERALD, width=2.5),
            marker=dict(size=7),
            hovertemplate="<b>%{x}</b><br>Actual: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_df["month_str"],
            y=test_df["predicted_revenue"],
            mode="lines+markers",
            name="Backtest (Ridge)",
            line=dict(color=SLATE_BLUE, width=2, dash="dot"),
            marker=dict(size=7, symbol="diamond"),
            hovertemplate="<b>%{x}</b><br>Backtest Pred: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["month_str"],
            y=forecast_df["forecast_revenue"],
            mode="lines+markers",
            name="Exploratory Forecast",
            line=dict(color=AMBER, width=2.5, dash="dash"),
            marker=dict(size=7),
            hovertemplate="<b>%{x}</b><br>Projected: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pd.concat([forecast_df["month_str"], forecast_df["month_str"][::-1]]),
            y=pd.concat([forecast_df["upper_95"], forecast_df["lower_95"][::-1]]),
            fill="toself",
            fillcolor="rgba(245, 158, 11, 0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            name="95% Uncertainty",
            hoverinfo="skip",
        )
    )
    fig.update_xaxes(title_text="Month")
    fig.update_yaxes(title_text="Total Billing (USD)", tickprefix="$", tickformat=",.0f")
    st.plotly_chart(
        apply_dark_layout(fig, "Monthly Revenue: Actual, Backtest & Exploratory Forecast", height=390, show_legend=True),
        use_container_width=True,
        config=PLOTLY_CONFIG,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Backtest: Actual vs. Predicted")
        bt_display = test_df[["month_str", "total_revenue", "predicted_revenue", "baseline_revenue"]].copy()
        bt_display.columns = ["Month", "Actual ($)", "Ridge Predicted ($)", "Mean Baseline ($)"]
        st.dataframe(
            bt_display.style.format(
                {"Actual ($)": "${:,.2f}", "Ridge Predicted ($)": "${:,.2f}", "Mean Baseline ($)": "${:,.2f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )

    with c2:
        st.markdown("##### Forward Projection with 95% Interval")
        fc_display = forecast_df[["month_str", "forecast_revenue", "lower_95", "upper_95"]].copy()
        fc_display.columns = ["Month", "Projected ($)", "Lower 95% ($)", "Upper 95% ($)"]
        st.dataframe(
            fc_display.style.format(
                {"Projected ($)": "${:,.2f}", "Lower 95% ($)": "${:,.2f}", "Upper 95% ($)": "${:,.2f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# 5. PATIENT INSIGHTS
# ---------------------------------------------------------------------------
def render_patient_insights(df: pd.DataFrame) -> None:
    render_page_header(
        "Patient Insights",
        "Anonymous demographic distributions, appointment patterns, and treatment preferences.",
        badge="PII-Free View",
    )

    patients_anon = df[
        ["patient_id", "gender", "age_group", "patient_age_at_visit", "insurance_provider"]
    ].drop_duplicates(subset=["patient_id"])

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Unique Patients", f"{len(patients_anon):,}", "Anonymized IDs")
    with k2:
        render_kpi_card(
            "Mean Age at Visit",
            f"{df['patient_age_at_visit'].mean():.1f} yrs",
            f"Range {df['patient_age_at_visit'].min():.0f}–{df['patient_age_at_visit'].max():.0f}",
        )
    with k3:
        top_ins = patients_anon["insurance_provider"].value_counts().idxmax()
        render_kpi_card("Top Insurance", top_ins, "Most common provider")
    with k4:
        avg_visits = len(df) / max(len(patients_anon), 1)
        render_kpi_card("Avg Visits / Patient", f"{avg_visits:.2f}", "Across 2023")

    c1, c2 = st.columns(2)
    with c1:
        age_order = ["0-18", "19-35", "36-50", "51-65", "66+"]
        age_df = patients_anon["age_group"].value_counts().reindex(age_order, fill_value=0).reset_index()
        age_df.columns = ["age_group", "patients"]
        fig = px.bar(age_df, x="age_group", y="patients", color_discrete_sequence=[EMERALD], text="patients")
        fig.update_traces(
            textposition="outside",
            hovertemplate="<b>Age Group %{x}</b><br>Patients: %{y}<extra></extra>",
        )
        fig.update_xaxes(title_text="Age Group (Years)")
        fig.update_yaxes(title_text="Unique Patients")
        st.plotly_chart(
            apply_dark_layout(fig, "Patient Age-Group Distribution", height=350, show_legend=False),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

    with c2:
        gen_df = patients_anon.groupby(["gender", "insurance_provider"], as_index=False)["patient_id"].count()
        gen_df.columns = ["gender", "insurance_provider", "patients"]
        fig = px.bar(
            gen_df,
            x="insurance_provider",
            y="patients",
            color="gender",
            barmode="group",
            color_discrete_sequence=[EMERALD, SLATE_BLUE],
        )
        fig.update_traces(hovertemplate="<b>%{x}</b><br>Gender: %{fullData.name}<br>Patients: %{y}<extra></extra>")
        fig.update_xaxes(title_text="Insurance Provider")
        fig.update_yaxes(title_text="Unique Patients")
        st.plotly_chart(
            apply_dark_layout(fig, "Demographics by Gender & Insurance", height=350, show_legend=True),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

    c3, c4 = st.columns(2)
    with c3:
        hour_df = df.groupby("appointment_hour", as_index=False)["appointment_id"].count()
        hour_df.columns = ["hour", "appointments"]
        fig = px.bar(hour_df, x="hour", y="appointments", color_discrete_sequence=[TEAL])
        fig.update_traces(hovertemplate="<b>%{x}:00</b><br>Appointments: %{y}<extra></extra>")
        fig.update_xaxes(title_text="Appointment Hour (24h)", dtick=2)
        fig.update_yaxes(title_text="Appointments")
        st.plotly_chart(
            apply_dark_layout(fig, "Appointment Volume by Hour of Day", height=350, show_legend=False),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

    with c4:
        pref_df = df.groupby(["age_group", "treatment_type"], as_index=False)["treatment_id"].count()
        pref_df.columns = ["age_group", "treatment_type", "count"]
        fig = px.bar(
            pref_df,
            x="age_group",
            y="count",
            color="treatment_type",
            barmode="stack",
            color_discrete_sequence=CHART_PALETTE,
        )
        fig.update_traces(hovertemplate="<b>Age %{x}</b><br>Treatment: %{fullData.name}<br>Count: %{y}<extra></extra>")
        fig.update_xaxes(title_text="Age Group (Years)")
        fig.update_yaxes(title_text="Treatments")
        st.plotly_chart(
            apply_dark_layout(fig, "Treatment Preferences by Age Group", height=350, show_legend=True),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )


# ---------------------------------------------------------------------------
# 6. MODEL PERFORMANCE
# ---------------------------------------------------------------------------
def render_model_performance(eval_results: dict[str, Any]) -> None:
    render_page_header(
        "Model Performance",
        "5-fold stratified cross-validation, baseline comparison, and hold-out test diagnostics.",
        badge="Below Baseline" if not eval_results.get("is_reliable", False) else "Validated",
        warn=not eval_results.get("is_reliable", False),
    )

    if not eval_results.get("is_reliable", False):
        st.warning(eval_results["reliability_note"])

    best = eval_results["best_model_test_metrics"]
    base = eval_results["baseline_test_metrics"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Winning Model", eval_results["best_model_name"], "Selected via CV Macro F1")
    with k2:
        render_kpi_card("Test Accuracy", f"{best['accuracy']:.3f}", f"Baseline: {base['accuracy']:.3f}")
    with k3:
        render_kpi_card("Test Macro F1", f"{best['f1_macro']:.3f}", f"Baseline: {base['f1_macro']:.3f}")
    with k4:
        render_kpi_card(
            "Precision / Recall",
            f"{best['precision_macro']:.3f} / {best['recall_macro']:.3f}",
            "Macro-averaged",
        )

    cv_df = pd.DataFrame(eval_results["cv_comparison"]).sort_values("cv_f1_macro_mean", ascending=False)

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=cv_df["model_name"],
                y=cv_df["cv_accuracy_mean"],
                name="CV Accuracy",
                marker_color=EMERALD,
                hovertemplate="<b>%{x}</b><br>CV Accuracy: %{y:.4f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                x=cv_df["model_name"],
                y=cv_df["cv_f1_macro_mean"],
                name="CV Macro F1",
                marker_color=TEAL,
                hovertemplate="<b>%{x}</b><br>CV Macro F1: %{y:.4f}<extra></extra>",
            )
        )
        fig.update_layout(barmode="group")
        fig.update_xaxes(title_text="", tickangle=-20)
        fig.update_yaxes(range=[0, 0.50], title_text="Score")
        st.plotly_chart(
            apply_dark_layout(fig, "5-Fold Stratified CV Comparison", height=360, show_legend=True),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

    with c2:
        labels = eval_results["class_labels"]
        cm = best["confusion_matrix"]
        fig = px.imshow(
            cm,
            x=[f"Pred: {l}" for l in labels],
            y=[f"Actual: {l}" for l in labels],
            text_auto=True,
            color_continuous_scale=[[0, "#0F1829"], [0.5, "#0D9488"], [1, "#10B981"]],
            aspect="auto",
        )
        fig.update_traces(hovertemplate="%{y}<br>%{x}<br>Count: %{z}<extra></extra>")
        st.plotly_chart(
            apply_dark_layout(fig, "Hold-Out Test Confusion Matrix (n=40)", height=360, show_legend=False),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

    st.markdown("##### Cross-Validation Metrics Table")
    display_cv = cv_df[
        [
            "model_name",
            "cv_accuracy_mean",
            "cv_precision_macro_mean",
            "cv_recall_macro_mean",
            "cv_f1_macro_mean",
            "cv_f1_weighted_mean",
        ]
    ].copy()
    display_cv.columns = [
        "Model",
        "CV Accuracy",
        "CV Precision (Macro)",
        "CV Recall (Macro)",
        "CV F1 (Macro)",
        "CV F1 (Weighted)",
    ]
    st.dataframe(
        display_cv.style.format(
            {
                "CV Accuracy": "{:.4f}",
                "CV Precision (Macro)": "{:.4f}",
                "CV Recall (Macro)": "{:.4f}",
                "CV F1 (Macro)": "{:.4f}",
                "CV F1 (Weighted)": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# 7. DATA EXPLORER
# ---------------------------------------------------------------------------
def render_data_explorer() -> None:
    render_page_header(
        "Data Explorer",
        "Dataset schemas, data quality diagnostics, and PII-redacted table previews.",
        badge="PII Redacted",
    )

    overviews = load_table_overviews()

    summary_rows = [
        {
            "Dataset": f"{name}.csv",
            "Rows": info["rows"],
            "Total Columns": info["total_columns"],
            "Missing Values": info["total_nulls"],
            "Duplicate Rows": info["duplicate_rows"],
            "Redacted PII Columns": len(info["hidden_pii_columns"]),
        }
        for name, info in overviews.items()
    ]
    st.markdown("##### Dataset Health Summary")
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    selected_table = st.selectbox("Select Dataset to Inspect", list(overviews.keys()))
    info = overviews[selected_table]

    if info["hidden_pii_columns"]:
        st.info(
            f"Privacy Protection Active: `{', '.join(info['hidden_pii_columns'])}` "
            "hidden from preview and excluded from modeling."
        )

    c1, c2 = st.columns((1, 1.35))
    with c1:
        st.markdown("##### Column Information (Non-PII)")
        st.dataframe(info["schema"], use_container_width=True, hide_index=True)
    with c2:
        st.markdown("##### Safe Sample Preview (Top 10 Rows)")
        st.dataframe(info["preview"], use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# MAIN APP SHELL
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="CarePulse AI · Hospital Analytics & ML",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_enterprise_css()

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">CarePulse AI</div>
                <div class="sidebar-brand-sub">Hospital Revenue &amp; Ops Intelligence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio("Navigation", NAV_PAGES, label_visibility="collapsed")
        st.markdown(
            """
            <div class="sidebar-meta">
                <div><strong>Model:</strong> hospital_model.pkl (Exp.)</div>
                <div><strong>Privacy:</strong> PII Redacted</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    try:
        with st.spinner("Loading hospital datasets and model artifacts..."):
            df = load_analytics_df()
            if not MODEL_PATH.exists() or not FEATURE_META_PATH.exists() or not EVAL_RESULTS_PATH.exists():
                st.error("Missing model artifacts in `model/`. Please run `python train.py` first.")
                return
            model = load_model()
            feature_meta = load_json(str(FEATURE_META_PATH))
            eval_results = load_json(str(EVAL_RESULTS_PATH))
    except Exception as exc:
        st.error(f"Application initialization error: {exc}")
        return

    if page == "Executive Overview":
        render_executive_overview(df)
    elif page == "Hospital Analytics":
        render_hospital_analytics(df)
    elif page == "Payment Intelligence":
        render_payment_intelligence(model, feature_meta, eval_results)
    elif page == "Revenue Forecasting":
        render_revenue_forecasting(df)
    elif page == "Patient Insights":
        render_patient_insights(df)
    elif page == "Model Performance":
        render_model_performance(eval_results)
    elif page == "Data Explorer":
        render_data_explorer()


if __name__ == "__main__":
    main()
