"""
================================================================================
Dubai AI Styling Platform -- Analytics Dashboard
Shared Visual Styling Module
================================================================================
This module centralises the colour palette, custom CSS, and Plotly chart
template used across every page of the dashboard. Keeping styling in one
place guarantees visual consistency with the Stage 1-3 analysis (same
palette, same persona/cluster colours) and means a single edit here updates
the look of the entire application.
================================================================================
"""

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ------------------------------------------------------------------------------
# COLOUR PALETTE (carried over from Stages 1-3 for full project continuity)
# ------------------------------------------------------------------------------
PALETTE = {
    "primary": "#1B4965",
    "secondary": "#5FA8D3",
    "accent": "#BEE9E8",
    "warning": "#E07A5F",
    "success": "#81B29A",
    "neutral": "#8D99AE",
    "highlight": "#F2CC8F",
}

PERSONA_COLORS = {
    "Budget Modest Dresser": "#5FA8D3",
    "Affluent Sustainable Stylist": "#81B29A",
    "Climate-Frustrated Pragmatist": "#E07A5F",
    "Trend-Driven Mixed Dresser": "#F2CC8F",
}

CLUSTER_BUSINESS_NAMES = {
    0: "Budget-Conscious Trend Seekers",
    1: "Value-Driven Modest Shoppers",
    2: "Climate-Stressed Pragmatists",
    3: "Premium Sustainability Champions",
}

CLUSTER_COLORS = {
    0: PALETTE["highlight"],
    1: PALETTE["secondary"],
    2: PALETTE["warning"],
    3: PALETTE["success"],
}

CATEGORICAL_SEQUENCE = [
    PALETTE["primary"], PALETTE["secondary"], PALETTE["success"],
    PALETTE["highlight"], PALETTE["warning"], PALETTE["neutral"], PALETTE["accent"],
]

# ------------------------------------------------------------------------------
# PLOTLY TEMPLATE
# ------------------------------------------------------------------------------

def register_plotly_template() -> None:
    """Register a custom Plotly template ('dubai_dashboard') matching the
    Stage 1-3 matplotlib visual style: clean white background, consistent
    font, muted gridlines, and the project colour sequence. Call once at
    app startup; all chart-building functions then set
    layout_template='dubai_dashboard'.
    """
    template = go.layout.Template()
    template.layout = go.Layout(
        font=dict(family="Helvetica, Arial, sans-serif", size=13, color="#2B2B2B"),
        title=dict(font=dict(size=18, color="#1B1B1B", family="Helvetica, Arial, sans-serif")),
        plot_bgcolor="white",
        paper_bgcolor="white",
        colorway=CATEGORICAL_SEQUENCE,
        xaxis=dict(gridcolor="#E8E8E8", zerolinecolor="#E8E8E8", linecolor="#CCCCCC"),
        yaxis=dict(gridcolor="#E8E8E8", zerolinecolor="#E8E8E8", linecolor="#CCCCCC"),
        legend=dict(bgcolor="rgba(255,255,255,0)", bordercolor="rgba(255,255,255,0)"),
        margin=dict(l=60, r=30, t=60, b=50),
    )
    pio.templates["dubai_dashboard"] = template


PLOTLY_TEMPLATE = "dubai_dashboard"


# ------------------------------------------------------------------------------
# CUSTOM CSS
# ------------------------------------------------------------------------------

def inject_custom_css() -> None:
    """Inject custom CSS to give the dashboard a polished, professional
    business-analytics look rather than the default Streamlit theme:
    branded KPI cards, refined tab styling, and tightened spacing.
    """
    st.markdown(
        """
        <style>
        /* Overall app background */
        .stApp {
            background-color: #F7F9FA;
        }

        /* Main content padding */
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2rem;
        }

        /* KPI card */
        .kpi-card {
            background: linear-gradient(135deg, #FFFFFF 0%, #F2F6F8 100%);
            border: 1px solid #E2E8EC;
            border-radius: 12px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 1px 3px rgba(20, 40, 60, 0.06);
            text-align: left;
            height: 100%;
        }
        .kpi-label {
            font-size: 0.80rem;
            color: #5B6B79;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.85rem;
            font-weight: 700;
            color: #1B4965;
            line-height: 1.1;
        }
        .kpi-delta {
            font-size: 0.82rem;
            color: #6B7B89;
            margin-top: 0.3rem;
        }

        /* Section header bar */
        .section-header {
            background: #1B4965;
            color: white;
            padding: 0.55rem 1rem;
            border-radius: 8px;
            font-size: 1.05rem;
            font-weight: 600;
            margin: 1.2rem 0 0.8rem 0;
        }

        /* Insight callout box */
        .insight-box {
            background: #EFF6F3;
            border-left: 4px solid #81B29A;
            padding: 0.85rem 1.1rem;
            border-radius: 6px;
            margin: 0.6rem 0 1rem 0;
            font-size: 0.95rem;
            color: #2B3A33;
        }
        .insight-box strong {
            color: #1B4965;
        }

        .recommendation-box {
            background: #FBF3E7;
            border-left: 4px solid #F2CC8F;
            padding: 0.85rem 1.1rem;
            border-radius: 6px;
            margin: 0.6rem 0 1rem 0;
            font-size: 0.95rem;
            color: #3A2F1B;
        }

        .proxy-note {
            background: #FBEFEC;
            border-left: 4px solid #E07A5F;
            padding: 0.7rem 1rem;
            border-radius: 6px;
            margin: 0.5rem 0 1rem 0;
            font-size: 0.85rem;
            color: #4A2E26;
        }

        /* Tabs */
        button[data-baseweb="tab"] {
            font-weight: 600;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background-color: #16242E;
        }
        section[data-testid="stSidebar"] * {
            color: #E8EDF0 !important;
        }
        section[data-testid="stSidebar"] hr {
            border-color: #2C3E4A;
        }

        /* Headers */
        h1, h2, h3 {
            color: #1B2733;
        }

        footer {visibility: hidden;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "") -> str:
    """Build the HTML for a single KPI metric card.

    Args:
        label: Short uppercase label describing the metric.
        value: The headline metric value (already formatted as a string).
        delta: Optional supporting context line shown below the value.

    Returns:
        An HTML string ready to be rendered with st.markdown(unsafe_allow_html=True).
    """
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    return f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
    """


def render_section_header(text: str) -> None:
    """Render a styled section header bar.

    Args:
        text: The header text to display.
    """
    st.markdown(f'<div class="section-header">{text}</div>', unsafe_allow_html=True)


def render_insight_box(text: str) -> None:
    """Render a green-accented 'business insight' callout box.

    Args:
        text: HTML-formatted insight text (can include <strong> tags).
    """
    st.markdown(f'<div class="insight-box">{text}</div>', unsafe_allow_html=True)


def render_recommendation_box(text: str) -> None:
    """Render a gold-accented 'managerial recommendation' callout box.

    Args:
        text: HTML-formatted recommendation text (can include <strong> tags).
    """
    st.markdown(f'<div class="recommendation-box">{text}</div>', unsafe_allow_html=True)


def render_proxy_note(text: str) -> None:
    """Render a red-accented note flagging a proxy variable substitution,
    consistent with the transparency standard established in Stage 1.

    Args:
        text: HTML-formatted proxy explanation text.
    """
    st.markdown(f'<div class="proxy-note">{text}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------------------
# EMOJI ICON MAP (used in sidebar nav, page titles, and section headers)
# ------------------------------------------------------------------------------
PAGE_EMOJIS = {
    "Business Overview": "\U0001F3E0",          # house
    "Dataset Overview": "\U0001F4CB",            # clipboard
    "Descriptive Analytics": "\U0001F4CA",       # bar chart
    "Diagnostic Analytics": "\U0001F50D",        # magnifying glass
    "Classification": "\U0001F3AF",              # target/dart
    "Regression": "\U0001F4C8",                  # chart increasing
    "Customer Segmentation": "\U0001F9E9",       # puzzle piece
    "Association Rule Mining": "\U0001F517",     # link
    "Insights & Recommendations": "\U0001F4A1",  # light bulb
}

NAV_LABELS = {k: f"{v}  {k}" for k, v in PAGE_EMOJIS.items()}


# ------------------------------------------------------------------------------
# DELTA KPI CARD (KPI value + emoji + colour-coded delta indicator)
# ------------------------------------------------------------------------------

def render_kpi_card_v2(label: str, value: str, delta: str = "", delta_positive: bool = True,
                        icon: str = "") -> str:
    """Build the HTML for a KPI card with an emoji icon and a colour-coded
    up/down delta indicator, for a more visually engaging at-a-glance strip.

    Args:
        label: Short uppercase label describing the metric.
        value: The headline metric value (already formatted as a string).
        delta: Optional delta text, e.g. "+18.0% vs. baseline".
        delta_positive: If True, renders the delta in green with an up arrow;
            if False, renders in coral with a down arrow.
        icon: Optional emoji character shown above the label.

    Returns:
        An HTML string ready to be rendered with st.markdown(unsafe_allow_html=True).
    """
    delta_color = "#2E8B57" if delta_positive else "#C9504C"
    arrow = "\u25B2" if delta_positive else "\u25BC"
    icon_html = f'<div style="font-size:1.5rem; margin-bottom:0.15rem;">{icon}</div>' if icon else ""
    delta_html = (
        f'<div class="kpi-delta" style="color:{delta_color}; font-weight:600;">{arrow} {delta}</div>'
        if delta else ""
    )
    return f"""
        <div class="kpi-card">
            {icon_html}
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
    """


def render_insight_card(emoji: str, title: str, text: str, accent: str = "primary") -> str:
    """Build the HTML for a colourful 'key insight' card with an emoji badge,
    styled as a bordered card (not a full-width callout box), suitable for
    multi-column footer layouts.

    Args:
        emoji: A single emoji character used as the card's visual badge.
        title: Short bold headline for the insight.
        text: Supporting detail text.
        accent: One of the PALETTE keys, used for the left border colour.

    Returns:
        An HTML string ready to be rendered with st.markdown(unsafe_allow_html=True).
    """
    color = PALETTE.get(accent, PALETTE["primary"])
    return f"""
        <div style="background:white; border-left:5px solid {color}; border-radius:10px;
                    padding:1rem 1.1rem; box-shadow:0 1px 4px rgba(20,40,60,0.07); height:100%;">
            <div style="font-size:1.8rem; margin-bottom:0.3rem;">{emoji}</div>
            <div style="font-weight:700; color:#1B2733; font-size:0.95rem; margin-bottom:0.25rem;">{title}</div>
            <div style="font-size:0.85rem; color:#5B6B79; line-height:1.4;">{text}</div>
        </div>
    """


def render_gauge_chart(value: float, title: str, max_value: float = 1.0,
                        color: str = None, height: int = 230):
    """Build a Plotly gauge/speedometer chart -- a visually engaging way to
    show a single score (e.g. model AUC, completeness %) at a glance.

    Args:
        value: The current value to display on the gauge.
        title: Title shown above the gauge.
        max_value: The maximum value on the gauge scale (e.g. 1.0 for AUC, 100 for %).
        color: Hex colour for the gauge bar. Defaults to PALETTE['primary'].
        height: Figure height in pixels.

    Returns:
        A Plotly Figure object.
    """
    import plotly.graph_objects as go

    bar_color = color or PALETTE["primary"]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": title, "font": {"size": 14}},
        number={"font": {"size": 28, "color": "#1B2733"}},
        gauge={
            "axis": {"range": [0, max_value], "tickwidth": 1, "tickcolor": "#CCCCCC"},
            "bar": {"color": bar_color, "thickness": 0.75},
            "bgcolor": "white",
            "borderwidth": 1,
            "bordercolor": "#E2E8EC",
            "steps": [
                {"range": [0, max_value * 0.5], "color": "#FBEFEC"},
                {"range": [max_value * 0.5, max_value * 0.8], "color": "#FBF3E7"},
                {"range": [max_value * 0.8, max_value], "color": "#EFF6F3"},
            ],
        },
    ))
    fig.update_layout(height=height, margin=dict(l=20, r=20, t=50, b=10),
                       font=dict(family="Helvetica, Arial, sans-serif"))
    return fig
