"""
================================================================================
 theme.py  --  Design system & presentation styling for Earthquake Location
================================================================================

Scientific-instrument aesthetic: calm, high-density, high-legibility.
Scoped to Earthquake Location containers so it never pollutes other pages.
"""

from __future__ import annotations
import streamlit as st


SCOPED_CONTAINER_CLASS = "eqloc-v2-container"


def inject_theme_css() -> None:
    """Inject scoped CSS tokens and component styles for Earthquake Location."""
    st.markdown(
        f"""
        <style>
        /* ------------------------------------------------------------------
           Base Design Tokens (Scientific Instrument Palette)
           ------------------------------------------------------------------ */
        .{SCOPED_CONTAINER_CLASS} {{
            --eq-bg: #fafaf8;
            --eq-surface: #ffffff;
            --eq-surface-muted: #f8fafc;
            --eq-surface-card: #ffffff;
            --eq-border: #e2e8f0;
            --eq-border-subtle: #edf2f7;
            --eq-border-strong: #cbd5e1;
            --eq-accent: #0e7490;         /* Deep scientific teal */
            --eq-accent-hover: #0891b2;
            --eq-accent-subtle: #ecfeff;
            --eq-accent-border: #a5f3fc;
            --eq-danger: #dc2626;         /* Seismograph red */
            --eq-danger-subtle: #fef2f2;
            --eq-warning: #d97706;
            --eq-warning-subtle: #fffbeb;
            --eq-success: #16a34a;
            --eq-text-primary: #0f172a;
            --eq-text-secondary: #475569;
            --eq-text-muted: #94a3b8;
            --eq-font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
            --eq-radius: 8px;
            --eq-radius-sm: 4px;
            --eq-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05), 0 1px 2px -1px rgba(0, 0, 0, 0.03);
            --eq-shadow-md: 0 4px 6px -1px rgba(0, 0, 0, 0.06), 0 2px 4px -2px rgba(0, 0, 0, 0.03);
        }}

        @media (prefers-color-scheme: dark) {{
            .{SCOPED_CONTAINER_CLASS} {{
                --eq-bg: #0f172a;
                --eq-surface: #1e293b;
                --eq-surface-muted: #0f172a;
                --eq-surface-card: #1e293b;
                --eq-border: #334155;
                --eq-border-subtle: #1e293b;
                --eq-border-strong: #475569;
                --eq-accent: #38bdf8;
                --eq-accent-hover: #7dd3fc;
                --eq-accent-subtle: rgba(56, 189, 248, 0.12);
                --eq-accent-border: rgba(56, 189, 248, 0.35);
                --eq-danger: #f87171;
                --eq-danger-subtle: rgba(248, 113, 113, 0.12);
                --eq-warning: #fbbf24;
                --eq-text-primary: #f8fafc;
                --eq-text-secondary: #cbd5e1;
                --eq-text-muted: #64748b;
            }}
        }}

        /* Clean Tab styling */
        .{SCOPED_CONTAINER_CLASS} .stTabs [data-baseweb="tab-list"] {{
            gap: 0.5rem;
            border-bottom: 1px solid var(--eq-border);
            padding-bottom: 2px;
            margin-bottom: 1.25rem;
        }}

        .{SCOPED_CONTAINER_CLASS} .stTabs [data-baseweb="tab"] {{
            padding: 0.5rem 1rem;
            font-weight: 500;
            font-size: 0.92rem;
            color: var(--eq-text-secondary);
            border-radius: var(--eq-radius) var(--eq-radius) 0 0;
            transition: all 0.15s ease-in-out;
            border: 1px solid transparent;
            border-bottom: 2px solid transparent;
        }}

        .{SCOPED_CONTAINER_CLASS} .stTabs [data-baseweb="tab"]:hover {{
            color: var(--eq-accent);
            background-color: var(--eq-surface-muted);
        }}

        .{SCOPED_CONTAINER_CLASS} .stTabs [data-baseweb="tab"][aria-selected="true"] {{
            color: var(--eq-accent);
            border-bottom: 2px solid var(--eq-accent);
            background-color: transparent;
            font-weight: 600;
        }}

        /* Header & Metric Banner */
        .eq-header-card {{
            background: var(--eq-surface);
            border: 1px solid var(--eq-border);
            border-radius: var(--eq-radius);
            box-shadow: var(--eq-shadow);
            padding: 1rem 1.25rem;
            margin-bottom: 1.25rem;
        }}

        .eq-header-title-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1px solid var(--eq-border-subtle);
            padding-bottom: 0.75rem;
            margin-bottom: 0.85rem;
        }}

        .eq-header-title {{
            font-size: 1.35rem;
            font-weight: 700;
            color: var(--eq-text-primary);
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}

        .eq-pill-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-family: var(--eq-font-mono);
            font-size: 0.78rem;
            padding: 0.2rem 0.6rem;
            border-radius: 9999px;
            background: var(--eq-surface-muted);
            border: 1px solid var(--eq-border);
            color: var(--eq-text-secondary);
        }}

        .eq-pill-badge.active {{
            background: var(--eq-accent-subtle);
            border-color: var(--eq-accent-border);
            color: var(--eq-accent);
            font-weight: 600;
        }}

        .eq-metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
            gap: 0.75rem;
        }}

        .eq-metric-cell {{
            background: var(--eq-surface-muted);
            border: 1px solid var(--eq-border-subtle);
            border-radius: var(--eq-radius-sm);
            padding: 0.6rem 0.85rem;
            display: flex;
            flex-direction: column;
            gap: 0.2rem;
        }}

        .eq-metric-cell.highlight {{
            border-color: var(--eq-accent-border);
            background: var(--eq-accent-subtle);
        }}

        .eq-metric-cell.alert {{
            border-color: rgba(220, 38, 38, 0.3);
            background: var(--eq-danger-subtle);
        }}

        .eq-metric-label {{
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            font-weight: 600;
            color: var(--eq-text-secondary);
        }}

        .eq-metric-value {{
            font-family: var(--eq-font-mono);
            font-size: 1.3rem;
            font-weight: 700;
            color: var(--eq-text-primary);
            line-height: 1.2;
        }}

        .eq-metric-sub {{
            font-size: 0.72rem;
            color: var(--eq-text-muted);
            font-family: var(--eq-font-mono);
        }}

        /* Fieldset & Panel Headers */
        .eq-panel-header {{
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            font-weight: 700;
            color: var(--eq-text-secondary);
            margin-bottom: 0.65rem;
            display: flex;
            align-items: center;
            gap: 0.4rem;
        }}

        .eq-canvas-bar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.45rem 0.75rem;
            background: var(--eq-surface-muted);
            border: 1px solid var(--eq-border);
            border-radius: var(--eq-radius) var(--eq-radius) 0 0;
            font-size: 0.82rem;
        }}

        .eq-chip {{
            display: inline-flex;
            align-items: center;
            font-family: var(--eq-font-mono);
            font-size: 0.74rem;
            padding: 0.15rem 0.5rem;
            border-radius: 4px;
            background: var(--eq-surface);
            border: 1px solid var(--eq-border);
            color: var(--eq-text-secondary);
        }}

        /* Callout Box */
        .eq-callout {{
            border-left: 3px solid var(--eq-accent);
            background: var(--eq-accent-subtle);
            padding: 0.75rem 1rem;
            border-radius: 0 var(--eq-radius) var(--eq-radius) 0;
            margin: 0.85rem 0;
            font-size: 0.88rem;
            color: var(--eq-text-primary);
        }}

        .eq-callout.warning {{
            border-left-color: var(--eq-warning);
            background: var(--eq-warning-subtle);
        }}

        /* Sidebar Section Header */
        .eq-sidebar-section {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 700;
            color: var(--eq-text-muted);
            margin: 1.1rem 0 0.4rem 0;
            padding-left: 0.2rem;
        }}

        .eq-sidebar-active-item {{
            border-left: 3px solid var(--eq-accent) !important;
            padding-left: 0.5rem;
            background: var(--eq-accent-subtle);
            border-radius: 0 var(--eq-radius) var(--eq-radius) 0;
            font-weight: 600;
        }}

        /* Cut Waveform Checkbox aligned as in Figure 4 */
        .{SCOPED_CONTAINER_CLASS} div[data-testid="stCheckbox"]:has(input[aria-label*="Cut Waveform"]) label {{
            display: flex;
            align-items: center;
            gap: 0.55rem;
            font-weight: 600;
            font-size: 0.88rem;
            color: var(--eq-text-primary);
            cursor: pointer;
        }}

        .{SCOPED_CONTAINER_CLASS} div[data-testid="stNumberInput"] input {{
            font-family: var(--eq-font-mono);
            font-size: 0.85rem;
        }}

        /* Red primary buttons matching Figure 1 and Figure 3 */
        .{SCOPED_CONTAINER_CLASS} button[kind="primary"] {{
            background-color: #ff4b4b !important;
            border-color: #ff4b4b !important;
            color: #ffffff !important;
            font-weight: 600;
        }}
        .{SCOPED_CONTAINER_CLASS} button[kind="primary"]:hover {{
            background-color: #e03e3e !important;
            border-color: #e03e3e !important;
            color: #ffffff !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
