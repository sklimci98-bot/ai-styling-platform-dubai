"""
================================================================================
Page 3: Descriptive Analytics
================================================================================
Interactive rebuild of the Stage 1 chart suite (demographics, spending,
pain points, persona distribution) using Plotly so every chart responds to
the global sidebar filters and supports hover/zoom interactivity. Proxy
variable substitutions are flagged exactly as in the written Stage 1 report.
================================================================================
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import (
    AGE_ORDER,
    DRESS_STYLE_ORDER,
    INCOME_ORDER,
    PAIN_COLUMN_LABELS,
    SPEND_ORDER,
    WTP_ORDER,
    explode_multiselect,
)
from utils.styling import (
    CLUSTER_COLORS,
    PALETTE,
    PERSONA_COLORS,
    PLOTLY_TEMPLATE,
    render_insight_box,
    render_proxy_note,
    render_section_header,
)


def _bar_with_labels(series: pd.Series, title: str, x_title: str, color: str, order: list = None) -> go.Figure:
    """Build a styled vertical bar chart with percentage labels.

    Args:
        series: A value_counts(normalize=True)*100 Series to plot.
        title: Chart title.
        x_title: X-axis label.
        color: Hex colour for the bars.
        order: Optional explicit category ordering.

    Returns:
        A Plotly Figure object.
    """
    if order is not None:
        series = series.reindex(order).fillna(0)
    fig = px.bar(
        x=series.index, y=series.values, template=PLOTLY_TEMPLATE,
        labels={"x": x_title, "y": "Share of Respondents (%)"}, title=title,
        text=[f"{v:.1f}%" for v in series.values],
    )
    fig.update_traces(marker_color=color, textposition="outside")
    fig.update_layout(height=400, showlegend=False)
    return fig


def render(df_full: pd.DataFrame, df_filtered: pd.DataFrame, filters_active: bool) -> None:
    """Render the Descriptive Analytics page.

    Args:
        df_full: The complete, unfiltered survey DataFrame.
        df_filtered: The survey DataFrame after global sidebar filters are applied.
        filters_active: Whether any global filter is currently active.
    """
    df = df_filtered
    st.title("\U0001F4CA Descriptive Analytics")
    st.markdown("What does the surveyed market look like today? Explore demographics, spending behaviour, and stated preferences.")
    if filters_active:
        st.caption(f"Showing {len(df):,} of {len(df_full):,} respondents based on active sidebar filters.")

    if len(df) == 0:
        st.warning(
            "No respondents match the current filter combination. Please broaden your "
            "sidebar filters to see descriptive analytics.", icon="\u26A0\ufe0f",
        )
        return

    st.markdown("---")

    tabs = st.tabs([
        "\U0001F465 Demographics", "\U0001F4B0 Spending & Shopping", "\U0001F31F Sustainability & Climate",
        "\U0001F457 Modesty & AI Interest", "\U0001F3AF Features & Segments",
    ])

    # ============================ TAB 1: DEMOGRAPHICS ============================
    with tabs[0]:
        render_section_header("Who Are the Respondents?")
        col1, col2 = st.columns(2)
        with col1:
            age_pct = df["age_group"].value_counts(normalize=True) * 100
            st.plotly_chart(_bar_with_labels(age_pct, "Age Distribution", "Age Group", PALETTE["primary"], AGE_ORDER), width="stretch")
        with col2:
            gender_pct = df["gender"].value_counts(normalize=True) * 100
            fig = px.pie(
                values=gender_pct.values, names=gender_pct.index, template=PLOTLY_TEMPLATE,
                title="Gender Distribution", hole=0.45,
                color_discrete_sequence=[PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"], PALETTE["neutral"]],
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, width="stretch")

        occ_pct = (df["occupation"].value_counts(normalize=True) * 100).sort_values()
        fig = px.bar(
            x=occ_pct.values, y=occ_pct.index, orientation="h", template=PLOTLY_TEMPLATE,
            title="Occupation Profile", labels={"x": "Share of Respondents (%)", "y": ""},
            text=[f"{v:.1f}%" for v in occ_pct.values],
        )
        fig.update_traces(marker_color=PALETTE["secondary"], textposition="outside")
        fig.update_layout(height=380, showlegend=False)
        st.plotly_chart(fig, width="stretch")

        render_insight_box(
            "<strong>Business insight:</strong> 60% of respondents are aged 18-34 and "
            "52.5% are full-time employed -- the core market is young, digitally native, "
            "and time-constrained, favouring a mobile-first, speed-oriented product "
            "rather than a desktop or in-store experience."
        )

    # ===================== TAB 2: SPENDING & SHOPPING =====================
    with tabs[1]:
        render_section_header("Income, Spending, and Shopping Behaviour")
        col1, col2 = st.columns(2)
        with col1:
            income_pct = df["monthly_income_aed"].value_counts(normalize=True) * 100
            st.plotly_chart(_bar_with_labels(income_pct, "Monthly Income Distribution (AED)", "Income Bracket", PALETTE["primary"], INCOME_ORDER), width="stretch")
        with col2:
            spend_pct = df["monthly_spend_aed"].value_counts(normalize=True) * 100
            st.plotly_chart(_bar_with_labels(spend_pct, "Monthly Fashion Spending (AED)", "Spend Bracket", PALETTE["success"], SPEND_ORDER), width="stretch")

        freq_order = ["Weekly", "Monthly", "Every few months", "Seasonally", "Rarely"]
        freq_pct = df["shopping_frequency"].value_counts(normalize=True) * 100
        st.plotly_chart(_bar_with_labels(freq_pct, "Shopping Frequency", "Frequency", PALETTE["secondary"], freq_order), width="stretch")

        render_insight_box(
            "<strong>Business insight:</strong> Roughly half of respondents earn under "
            "AED 10,000/month, yet 66% spend AED 500-3,000/month on fashion -- there is "
            "real, redirectable wallet share even in the mass-market income segment, "
            "not just among the affluent minority."
        )

        st.markdown("")
        render_section_header("\U0001F3BB Spend Distribution Shape by Persona")
        fig = go.Figure()
        for persona, color in PERSONA_COLORS.items():
            subset = df[df["persona_latent"] == persona]
            if len(subset) > 0:
                fig.add_trace(go.Violin(
                    y=subset["spend_midpoint_aed"], name=persona, box_visible=True,
                    meanline_visible=True, line_color=color, fillcolor=color, opacity=0.6,
                ))
        fig.update_layout(template=PLOTLY_TEMPLATE, height=440, showlegend=False,
                           title="Monthly Spend Distribution by Persona (violin plot)",
                           yaxis_title="Monthly Spend (AED, bracket midpoint)")
        fig.update_xaxes(tickangle=-12)
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Unlike a bar chart of averages, a violin plot shows the full shape of spend "
            "within each persona -- where it's wide, many respondents share that spend level; "
            "where it's narrow, spend is rare at that point."
        )

    # =================== TAB 3: SUSTAINABILITY & CLIMATE ===================
    with tabs[2]:
        render_section_header("Sustainability and Climate Frustration")
        render_proxy_note(
            "<strong>Proxy variable notice:</strong> The questionnaire did not ask direct "
            "'sustainability preference' or 'climate concern' questions. The charts below use "
            "the closest valid proxies: agreement that sustainable fashion is hard to access, "
            "and agreement that it's hard to dress for Dubai's heat -- both measure unmet "
            "functional need rather than passive attitude, which is more decision-relevant."
        )
        col1, col2 = st.columns(2)
        with col1:
            sus_counts = df["pain_sustainability_access"].value_counts().reindex([1, 2, 3, 4, 5]).fillna(0)
            sus_pct = sus_counts / sus_counts.sum() * 100
            fig = px.bar(
                x=sus_pct.index.astype(str), y=sus_pct.values, template=PLOTLY_TEMPLATE,
                title="Sustainability Access Frustration (Proxy)",
                labels={"x": "Agreement (1=Low, 5=High)", "y": "Share of Respondents (%)"},
                text=[f"{v:.1f}%" for v in sus_pct.values],
            )
            fig.update_traces(marker_color=PALETTE["accent"], textposition="outside")
            fig.update_layout(height=380, showlegend=False)
            st.plotly_chart(fig, width="stretch")
        with col2:
            climate_counts = df["pain_climate_heat"].value_counts().reindex([1, 2, 3, 4, 5]).fillna(0)
            climate_pct = climate_counts / climate_counts.sum() * 100
            fig = px.bar(
                x=climate_pct.index.astype(str), y=climate_pct.values, template=PLOTLY_TEMPLATE,
                title="Climate-Fit Frustration (Proxy)",
                labels={"x": "Agreement (1=Low, 5=High)", "y": "Share of Respondents (%)"},
                text=[f"{v:.1f}%" for v in climate_pct.values],
            )
            fig.update_traces(marker_color=PALETTE["warning"], textposition="outside")
            fig.update_layout(height=380, showlegend=False)
            st.plotly_chart(fig, width="stretch")

        render_insight_box(
            "<strong>Business insight:</strong> Climate-fit frustration (35.6% high agreement) "
            "is a stronger, more universal pain point than sustainability access (22.9%) -- "
            "climate-appropriate styling should remain the headline pillar, with "
            "sustainability positioned as a premium differentiator, not the lead message."
        )

    # =================== TAB 4: MODESTY & AI INTEREST ===================
    with tabs[3]:
        render_section_header("Modest Fashion Preference and AI Platform Interest")
        col1, col2 = st.columns(2)
        with col1:
            dress_pct = df["dress_style"].value_counts(normalize=True) * 100
            st.plotly_chart(_bar_with_labels(dress_pct, "Modest Fashion Preference", "Dress Style", PALETTE["primary"], DRESS_STYLE_ORDER), width="stretch")
        with col2:
            interest_counts = df["ai_platform_interest_likert"].value_counts().reindex([1, 2, 3, 4, 5]).fillna(0)
            interest_pct = interest_counts / interest_counts.sum() * 100
            colors = [PALETTE["warning"], PALETTE["warning"], PALETTE["neutral"], PALETTE["success"], PALETTE["success"]]
            fig = go.Figure(go.Bar(
                x=interest_pct.index.astype(str), y=interest_pct.values,
                marker_color=colors, text=[f"{v:.1f}%" for v in interest_pct.values], textposition="outside",
            ))
            fig.update_layout(
                template=PLOTLY_TEMPLATE, height=400, title="Interest in AI Styling Platform",
                xaxis_title="Interest (1=Not at all, 5=Extremely)", yaxis_title="Share of Respondents (%)",
            )
            st.plotly_chart(fig, width="stretch")

        wtp_pct = df["willingness_to_pay"].value_counts(normalize=True) * 100
        st.plotly_chart(
            _bar_with_labels(wtp_pct, "Willingness to Pay (Proxy for Subscription Interest)", "Monthly Price Point", PALETTE["success"], WTP_ORDER),
            width="stretch",
        )
        render_proxy_note(
            "<strong>Proxy variable notice:</strong> No binary 'would you subscribe' question "
            "was asked. Willingness-to-pay brackets directly quantify monetisable demand, "
            "which is more useful for pricing strategy than a simple yes/no."
        )

        render_insight_box(
            "<strong>Business insight:</strong> 62.1% rate AI styling interest 4-5 out of 5 "
            "-- this is the single strongest demand-validation signal in the whole dataset. "
            "Combined with the fact that the most common price tolerance is AED 21-50/month, "
            "a freemium-to-entry-tier pricing model is well supported."
        )

    # =================== TAB 5: FEATURES & SEGMENTS ===================
    with tabs[4]:
        render_section_header("Desired Features and Persona Segments")
        col1, col2 = st.columns(2)
        with col1:
            feature_pct = explode_multiselect(df, "desired_features").sort_values()
            fig = px.bar(
                x=feature_pct.values, y=feature_pct.index, orientation="h", template=PLOTLY_TEMPLATE,
                title="Most Desired Platform Features", labels={"x": "Share of Respondents Selecting (%)", "y": ""},
                text=[f"{v:.1f}%" for v in feature_pct.values],
            )
            fig.update_traces(marker_color=PALETTE["primary"], textposition="outside")
            fig.update_layout(height=420, showlegend=False)
            st.plotly_chart(fig, width="stretch")
        with col2:
            persona_pct = df["persona_latent"].value_counts(normalize=True) * 100
            fig = px.bar(
                x=persona_pct.index, y=persona_pct.values, template=PLOTLY_TEMPLATE,
                title="Persona Segment Distribution<br><sup>Reference segmentation -- see Customer Segmentation page for the independently discovered clusters</sup>",
                labels={"x": "", "y": "Share of Respondents (%)"},
                text=[f"{v:.1f}%" for v in persona_pct.values],
                color=persona_pct.index, color_discrete_map=PERSONA_COLORS,
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(height=420, showlegend=False, xaxis_tickangle=-15)
            st.plotly_chart(fig, width="stretch")

        pain_means = df[list(PAIN_COLUMN_LABELS.keys())].mean().rename(index=PAIN_COLUMN_LABELS).sort_values()
        fig = px.bar(
            x=pain_means.values, y=pain_means.index, orientation="h", template=PLOTLY_TEMPLATE,
            title="Pain Point Severity Profile (Mean Agreement, 1-5 Scale)",
            labels={"x": "Mean Agreement Score", "y": ""},
            text=[f"{v:.2f}" for v in pain_means.values],
        )
        fig.update_traces(marker_color=PALETTE["warning"], textposition="outside")
        fig.add_vline(x=3.0, line_dash="dash", line_color="#888888", annotation_text="Neutral midpoint")
        fig.update_layout(height=400, showlegend=False, xaxis_range=[1, 5])
        st.plotly_chart(fig, width="stretch")

        st.markdown("")
        render_section_header("\U0001F333 Feature Demand Treemap")
        feature_pct_tree = explode_multiselect(df, "desired_features")
        fig = px.treemap(
            names=feature_pct_tree.index, parents=[""] * len(feature_pct_tree),
            values=feature_pct_tree.values, template=PLOTLY_TEMPLATE,
            color=feature_pct_tree.values, color_continuous_scale=["#BEE9E8", "#1B4965"],
            title="Feature Demand Sized by Selection Rate (click to explore)",
        )
        fig.update_traces(textinfo="label+percent root", hovertemplate="<b>%{label}</b><br>%{value:.1f}% of respondents<extra></extra>")
        fig.update_layout(height=420, margin=dict(t=60, l=10, r=10, b=10), coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")

        render_insight_box(
            "<strong>Business insight:</strong> 'Lack of personalised styling advice' is the "
            "single highest-ranked pain point -- ahead of modesty, climate, or budget "
            "individually. This means the AI personalisation engine itself, not any one "
            "vertical, is the platform's biggest differentiator."
        )
