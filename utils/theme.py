"""Enterprise dark theme styling and Plotly layout helpers."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

# Enterprise Healthcare SaaS Palette
BG_PRIMARY = "#0B1220"
BG_SURFACE = "#111B2E"
BG_ELEVATED = "#162238"
BORDER_SUBTLE = "rgba(148, 163, 184, 0.14)"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"
EMERALD = "#10B981"
TEAL = "#14B8A6"
TEAL_SOFT = "#2DD4BF"
SLATE_BLUE = "#38BDF8"
AMBER = "#F59E0B"
ROSE = "#F43F5E"

CHART_PALETTE = [EMERALD, TEAL, "#38BDF8", "#64748B", "#94A3B8", "#F59E0B"]
PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def inject_enterprise_css() -> None:
    """Inject clean, responsive enterprise CSS matching #0B1220 dark theme."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        *, *::before, *::after {
            box-sizing: border-box;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        .stApp {
            background-color: #0B1220;
            color: #F8FAFC;
            overflow-x: hidden;
        }

        /* Main container spacing */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.25rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 1360px;
            width: 100%;
        }

        /* Prevent horizontal overflow in columns and charts */
        div[data-testid="stHorizontalBlock"] {
            gap: 1rem;
            width: 100%;
            max-width: 100%;
        }
        div[data-testid="column"] {
            min-width: 0 !important;
        }
        div[data-testid="stPlotlyChart"] {
            width: 100%;
            max-width: 100%;
            overflow: hidden;
            background: linear-gradient(180deg, #111B2E 0%, #0F1829 100%);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 12px;
            padding: 0.5rem 0.65rem 0.25rem 0.65rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
        }

        /* Compact, elegant sidebar */
        section[data-testid="stSidebar"] {
            background-color: #0E1729;
            border-right: 1px solid rgba(148, 163, 184, 0.12);
            min-width: 220px !important;
            max-width: 260px !important;
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 1.1rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }
        section[data-testid="stSidebar"] .stRadio > div {
            gap: 0.15rem;
        }
        section[data-testid="stSidebar"] .stRadio label {
            padding: 0.42rem 0.65rem;
            border-radius: 8px;
            transition: background-color 0.15s ease, color 0.15s ease;
            font-size: 0.86rem;
            font-weight: 500;
            margin-bottom: 0;
        }
        section[data-testid="stSidebar"] .stRadio label:hover {
            background-color: rgba(16, 185, 129, 0.10);
        }
        .sidebar-brand {
            padding: 0.25rem 0.25rem 0.65rem 0.25rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.12);
            margin-bottom: 0.75rem;
        }
        .sidebar-brand-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: -0.01em;
            margin: 0;
        }
        .sidebar-brand-sub {
            font-size: 0.74rem;
            color: #14B8A6;
            margin-top: 0.15rem;
        }
        .sidebar-meta {
            margin-top: 0.85rem;
            padding-top: 0.65rem;
            border-top: 1px solid rgba(148, 163, 184, 0.12);
            font-size: 0.74rem;
            color: #94A3B8;
            line-height: 1.45;
        }

        /* Enterprise KPI card */
        .kpi-card {
            background: linear-gradient(180deg, #111B2E 0%, #0F1829 100%);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.22);
            margin-bottom: 0.9rem;
            width: 100%;
            min-width: 0;
            min-height: 136px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            overflow: hidden;
        }
        .kpi-label {
            font-size: 0.73rem;
            font-weight: 600;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.3rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .kpi-value {
            font-size: clamp(1.15rem, 1.8vw, 1.5rem);
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.2;
            overflow-wrap: anywhere;
        }
        .kpi-sub {
            font-size: 0.75rem;
            color: #14B8A6;
            margin-top: 0.28rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        /* Section surface card */
        .surface-card {
            background-color: #111B2E;
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 12px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.2);
            margin-bottom: 1rem;
            width: 100%;
        }

        /* Page header */
        .page-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.6rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.14);
            padding-bottom: 0.85rem;
            margin-bottom: 1.2rem;
        }
        .page-title {
            font-size: 1.4rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0;
            letter-spacing: -0.01em;
        }
        .page-subtitle {
            font-size: 0.86rem;
            color: #94A3B8;
            margin-top: 0.2rem;
        }
        .status-badge {
            display: inline-block;
            font-size: 0.73rem;
            font-weight: 600;
            color: #10B981;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.3);
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            white-space: nowrap;
        }
        .status-badge-warn {
            display: inline-block;
            font-size: 0.73rem;
            font-weight: 600;
            color: #F59E0B;
            background: rgba(245, 158, 11, 0.12);
            border: 1px solid rgba(245, 158, 11, 0.3);
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            white-space: nowrap;
        }

        /* Hide default Streamlit footer & menu clutter */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}

        /* Responsive tablet & mobile: stack multi-column rows cleanly */
        @media (max-width: 992px) {
            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
                padding-top: 1rem;
            }
            div[data-testid="stHorizontalBlock"] {
                flex-direction: column !important;
                gap: 0.5rem !important;
            }
            div[data-testid="column"] {
                width: 100% !important;
                flex: 1 1 100% !important;
                max-width: 100% !important;
            }
            .page-title {
                font-size: 1.2rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, badge: str = "", warn: bool = False) -> None:
    """Render a consistent enterprise page header."""
    badge_html = ""
    if badge:
        cls = "status-badge-warn" if warn else "status-badge"
        badge_html = f'<span class="{cls}">{badge}</span>'
    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <h1 class="page-title">{title}</h1>
                <div class="page-subtitle">{subtitle}</div>
            </div>
            <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    """Render a styled enterprise KPI card."""
    sub_html = f'<div class="kpi-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label" title="{label}">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_dark_layout(
    fig: go.Figure,
    title: str = "",
    height: int = 350,
    show_legend: bool = True,
) -> go.Figure:
    """Apply consistent dark-navy Plotly styling with responsive margins and clean tooltips."""
    top_margin = 70 if (title and show_legend) else (52 if title else 24)
    fig.update_layout(
        autosize=True,
        title=dict(
            text=title,
            font=dict(size=14, color=TEXT_PRIMARY, family="Inter, sans-serif"),
            x=0.01,
            y=0.96,
        ),
        height=height,
        margin=dict(l=16, r=16, t=top_margin, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_MUTED, size=11.5, family="Inter, sans-serif"),
        showlegend=show_legend,
        hoverlabel=dict(
            bgcolor="#162238",
            bordercolor="rgba(16, 185, 129, 0.45)",
            font=dict(color=TEXT_PRIMARY, size=12, family="Inter, sans-serif"),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            font=dict(color=TEXT_MUTED, size=11),
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
        ),
        xaxis=dict(
            automargin=True,
            gridcolor="rgba(148, 163, 184, 0.10)",
            zerolinecolor="rgba(148, 163, 184, 0.15)",
            tickfont=dict(color=TEXT_MUTED, size=11),
            title_font=dict(color=TEXT_MUTED, size=11.5),
        ),
        yaxis=dict(
            automargin=True,
            gridcolor="rgba(148, 163, 184, 0.10)",
            zerolinecolor="rgba(148, 163, 184, 0.15)",
            tickfont=dict(color=TEXT_MUTED, size=11),
            title_font=dict(color=TEXT_MUTED, size=11.5),
        ),
    )
    return fig
