"""
================================================================================
Page 1: Business Overview (Executive Overview)
================================================================================
Landing page redesigned with a richer visual language: delta-styled KPI
cards, a sunburst drill-down, a waterfall funnel chart, a nested donut, and
emoji-coded insight cards -- while staying grounded in the same underlying
survey data and business story as before.
================================================================================
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.styling import (
    CLUSTER_COLORS,
    PALETTE,
    PERSONA_COLORS,
    PLOTLY_TEMPLATE,
    render_insight_card,
    render_kpi_card_v2,
    render_section_header,
)


def render(df_full: pd.DataFrame, df_filtered: pd.DataFrame, filters_active: bool) -> None:
    """Render the Business Overview page.

    Args:
        df_full: The complete, unfiltered survey DataFrame.
        df_filtered: The survey DataFrame after global sidebar filters are applied.
        filters_active: Whether any global filter is currently active.
    """
    df = df_filtered

    st.title("\U0001F455 AI-Powered Styling Platform for Dubai")
    st.markdown(
        "##### Climate-appropriate, modest, sustainable, and budget-smart outfit "
        "recommendations -- tailored to body type, lifestyle, and occasion."
    )

    if filters_active:
        st.caption(f"Showing {len(df):,} of {len(df_full):,} respondents based on active sidebar filters.")

    if len(df) == 0:
        st.warning(
            "No respondents match the current filter combination. Please broaden your "
            "sidebar filters to see the business overview.", icon="\u26A0\ufe0f",
        )
        return

    st.markdown("---")

    # --------------------------------------------------------------------
    # THE BUSINESS PROBLEM
    # --------------------------------------------------------------------
    render_section_header("\U0001F3AF The Business Problem")
    col1, col2 = st.columns([1.3, 1])
    with col1:
        st.markdown(
            """
            Dubai residents face a genuine, validated styling problem: extreme heat makes
            most fashion impractical, a large share of the population needs modest dressing
            options that are still stylish, budgets vary widely, and existing styling advice
            comes from social media and friends rather than anything personalised.

            This project used **primary market research (n = 1,100 respondents)** to test
            whether an AI-powered styling assistant -- one that understands climate, modesty
            preference, budget, and body type simultaneously -- represents a real, fundable
            business opportunity in this market.
            """
        )
    with col2:
        st.markdown(
            render_insight_card(
                "\U0001F4A1", "Bottom Line",
                "62% of respondents rate high interest in this concept, and over "
                "three-quarters say they would pay something for it. The demand signal "
                "is real -- the question this dashboard answers is <em>who to target "
                "first, and why.</em>",
                accent="success",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("")

    # --------------------------------------------------------------------
    # HEADLINE KPIs WITH DELTA INDICATORS AND EMOJI ICONS
    # --------------------------------------------------------------------
    render_section_header("\U0001F4CA At a Glance")

    high_interest_rate = df["high_interest_target"].mean() * 100
    avg_wtp = df["wtp_midpoint_aed"].mean()
    would_pay_rate = (df["willingness_to_pay"] != "Nothing, free version only").mean() * 100
    avg_pain = df["avg_pain_score"].mean()

    kpi_cols = st.columns(4)
    with kpi_cols[0]:
        st.markdown(
            render_kpi_card_v2("High-Interest Customers", f"{high_interest_rate:.1f}%",
                                "vs. 50% baseline expectation", delta_positive=True, icon="\U0001F525"),
            unsafe_allow_html=True,
        )
    with kpi_cols[1]:
        st.markdown(
            render_kpi_card_v2("Would Pay Something", f"{would_pay_rate:.1f}%",
                                "strong monetisation signal", delta_positive=True, icon="\U0001F4B0"),
            unsafe_allow_html=True,
        )
    with kpi_cols[2]:
        st.markdown(
            render_kpi_card_v2("Avg. Willingness to Pay", f"AED {avg_wtp:.0f}/mo",
                                "entry-tier price point validated", delta_positive=True, icon="\U0001F3F7\uFE0F"),
            unsafe_allow_html=True,
        )
    with kpi_cols[3]:
        st.markdown(
            render_kpi_card_v2("Avg. Pain Score", f"{avg_pain:.2f} / 5",
                                "above-neutral unmet need", delta_positive=False, icon="\U0001F614"),
            unsafe_allow_html=True,
        )

    st.markdown("")

    # --------------------------------------------------------------------
    # WATERFALL: CUSTOMER INTEREST FUNNEL
    # --------------------------------------------------------------------
    render_section_header("\U0001F4C9 Customer Interest Funnel (Waterfall)")
    col_chart, col_text = st.columns([1.4, 1])

    with col_chart:
        # NOTE: "Would pay something" and "AI platform interest" are two
        # independent survey questions, not a strict subset relationship --
        # 1,031 respondents say they would pay something, which is MORE than
        # the 683 who rate high interest (you can be willing to pay something
        # even at moderate interest). A waterfall chart would visually imply
        # false sequential narrowing here, so only the genuinely nested
        # interest-level steps use the waterfall; willingness-to-pay is shown
        # as a separate annotation instead, to avoid a misleading funnel.
        total = len(df)
        interested = int(df["ai_platform_interest_likert"].ge(3).sum())
        high_interest = int(df["ai_platform_interest_likert"].ge(4).sum())
        would_pay = int((df["willingness_to_pay"] != "Nothing, free version only").sum())

        drop_1 = interested - total
        drop_2 = high_interest - interested

        fig = go.Figure(go.Waterfall(
            orientation="v",
            measure=["absolute", "relative", "relative"],
            x=["All Respondents", "Moderately Interested (3+)", "High Interest (4-5)"],
            y=[total, drop_1, drop_2],
            text=[f"{total:,}", f"{drop_1:+,}", f"{drop_2:+,}"],
            textposition="outside",
            connector={"line": {"color": "#CCCCCC"}},
            decreasing={"marker": {"color": PALETTE["warning"]}},
            increasing={"marker": {"color": PALETTE["success"]}},
            totals={"marker": {"color": PALETTE["primary"]}},
        ))
        fig.add_annotation(
            text=f"💰 Separately: {would_pay:,} respondents ({would_pay/total*100:.0f}%) "
                 "say they would pay something -- a different survey question, shown for "
                 "context rather than as a funnel step.",
            xref="paper", yref="paper", x=0.5, y=-0.28, showarrow=False,
            font=dict(size=11, color="#5B6B79"), align="center",
        )
        fig.update_layout(template=PLOTLY_TEMPLATE, height=460, showlegend=False,
                           title="Interest Narrowing Funnel", yaxis_title="Respondents",
                           margin=dict(b=90))
        st.plotly_chart(fig, width="stretch")

    with col_text:
        st.markdown(
            f"""
            Out of **{total:,} respondents**:

            - **{interested:,}** show at least moderate interest in the concept
            - **{high_interest:,}** are genuinely high-interest prospects
            - **{would_pay:,}** say they would pay something monthly

            This funnel doesn't narrow sharply -- a strong signal that interest converts
            into monetisable intent rather than dropping off, which is the single most
            important validation finding for the business case.
            """
        )

    st.markdown("")

    # --------------------------------------------------------------------
    # SUNBURST: PERSONA -> DRESS STYLE -> INTEREST LEVEL DRILL-DOWN
    # --------------------------------------------------------------------
    render_section_header("\U0001F300 Customer Composition Drill-Down (Sunburst)")
    col_sun, col_donut = st.columns([1.1, 1])

    with col_sun:
        sun_df = df.copy()
        sun_df["interest_band"] = sun_df["ai_platform_interest_likert"].apply(
            lambda x: "High Interest (4-5)" if x >= 4 else ("Moderate (3)" if x == 3 else "Low Interest (1-2)")
        )
        grouped = sun_df.groupby(["persona_latent", "interest_band"]).size().reset_index(name="count")

        labels, parents, values, colors = [], [], [], []
        for persona in grouped["persona_latent"].unique():
            labels.append(persona)
            parents.append("")
            values.append(grouped[grouped["persona_latent"] == persona]["count"].sum())
            colors.append(PERSONA_COLORS.get(persona, PALETTE["neutral"]))
        for _, row in grouped.iterrows():
            labels.append(f"{row['persona_latent']} - {row['interest_band']}")
            parents.append(row["persona_latent"])
            values.append(row["count"])
            colors.append(PERSONA_COLORS.get(row["persona_latent"], PALETTE["neutral"]))

        fig = go.Figure(go.Sunburst(
            labels=labels, parents=parents, values=values, marker=dict(colors=colors),
            branchvalues="total", hovertemplate="<b>%{label}</b><br>Respondents: %{value}<extra></extra>",
        ))
        fig.update_layout(template=PLOTLY_TEMPLATE, height=480,
                           title="Persona \u2192 AI Interest Level (click to drill down)", margin=dict(t=60, l=10, r=10, b=10))
        st.plotly_chart(fig, width="stretch")

    with col_donut:
        donut_df = df.copy()
        inner = donut_df["dress_style"].value_counts()
        fig = go.Figure(go.Pie(
            labels=inner.index, values=inner.values, hole=0.55,
            marker=dict(colors=[PALETTE["primary"], PALETTE["secondary"], PALETTE["success"],
                                 PALETTE["highlight"], PALETTE["neutral"]]),
            textinfo="percent", hovertemplate="<b>%{label}</b><br>%{percent}<extra></extra>",
        ))
        fig.update_layout(template=PLOTLY_TEMPLATE, height=480, title="\U0001F457 Dress Style Mix",
                           annotations=[dict(text="Dress<br>Style", x=0.5, y=0.5, showarrow=False, font_size=13)])
        st.plotly_chart(fig, width="stretch")

    st.markdown("")

    # --------------------------------------------------------------------
    # KEY INSIGHTS FOOTER CARDS
    # --------------------------------------------------------------------
    render_section_header("\U0001F4A1 Key Insights")
    insight_cols = st.columns(4)
    insights = [
        ("\U0001F525", "Validated Demand", "62% rate high interest -- the strongest single signal supporting the business case.", "success"),
        ("\U0001F3AF", "Personalisation Wins", "Lack of personalised advice ranks above modesty, climate, and budget pain individually.", "primary"),
        ("\U0001F30D", "Climate is Core", "35.6% find it hard to dress for Dubai heat -- a validated, headline-worthy pain point.", "warning"),
        ("\U0001F48E", "Premium Upside", "The smallest segment shows the highest willingness to pay -- a clear two-sided strategy.", "highlight"),
    ]
    for col, (emoji, title, text, accent) in zip(insight_cols, insights):
        with col:
            st.markdown(render_insight_card(emoji, title, text, accent=accent), unsafe_allow_html=True)

    st.markdown("")

    # --------------------------------------------------------------------
    # WHAT'S IN THIS DASHBOARD
    # --------------------------------------------------------------------
    render_section_header("\U0001F9ED What This Dashboard Covers")
    nav_cols = st.columns(4)
    nav_items = [
        ("\U0001F4CB", "Dataset Overview", "Who was surveyed, and how clean is the data."),
        ("\U0001F4CA", "Descriptive Analytics", "What the market looks like today."),
        ("\U0001F50D", "Diagnostic Analytics", "Why customers behave the way they do."),
        ("\U0001F3AF", "Classification", "Predicting which customers are high-interest."),
        ("\U0001F4C8", "Regression", "Predicting how much customers will spend."),
        ("\U0001F9E9", "Customer Segmentation", "The 4 customer personas, discovered statistically."),
        ("\U0001F517", "Association Rule Mining", "Which product features belong together."),
        ("\U0001F4A1", "Insights & Recommendations", "The complete go-to-market strategy."),
    ]
    for i, (emoji, title, desc) in enumerate(nav_items):
        with nav_cols[i % 4]:
            st.markdown(
                f"""
                <div style="background:white; border:1px solid #E2E8EC; border-radius:10px;
                            padding:0.85rem 1rem; margin-bottom:0.8rem; height:120px;">
                    <div style="font-size:1.3rem;">{emoji}</div>
                    <div style="font-weight:700; color:#1B4965; font-size:0.92rem; margin-top:0.2rem;">{title}</div>
                    <div style="font-size:0.82rem; color:#5B6B79; margin-top:0.3rem;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
