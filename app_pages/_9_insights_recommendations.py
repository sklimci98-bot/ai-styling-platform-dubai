"""
================================================================================
Page 9: Insights & Recommendations
================================================================================
The synthesis page: pulls together the strongest findings from every prior
stage into a single, decision-ready summary -- the page a founder, investor,
or professor would read if they only had time for one.
================================================================================
"""

import pandas as pd
import streamlit as st

from utils.styling import render_insight_box, render_kpi_card_v2, render_recommendation_box, render_section_header


def render(df_full: pd.DataFrame) -> None:
    """Render the Insights & Recommendations page.

    Args:
        df_full: The complete, unfiltered survey DataFrame.
    """
    st.title("\U0001F4A1 Insights & Recommendations")
    st.markdown("The complete story, from validated problem to go-to-market strategy.")

    st.markdown("---")

    # --------------------------------------------------------------------
    # TOP-LINE VALIDATION
    # --------------------------------------------------------------------
    render_section_header("\U0001F3C6 Is This a Viable Business? The Headline Numbers")
    kpi_cols = st.columns(4)
    metrics = [
        ("High-Interest Customers", f"{df_full['high_interest_target'].mean()*100:.1f}%", "Rate AI styling interest 4-5/5", "\U0001F525"),
        ("Would Pay Something", f"{(df_full['willingness_to_pay'] != 'Nothing, free version only').mean()*100:.1f}%", "Of all respondents", "\U0001F4B0"),
        ("Best Classification AUC", "0.910", "Gradient Boosting model", "\U0001F3AF"),
        ("Strongest ARM Lift", "2.20", "Virtual try-on \u2192 Fit guidance", "\U0001F517"),
    ]
    for col, (label, value, delta, icon) in zip(kpi_cols, metrics):
        with col:
            st.markdown(render_kpi_card_v2(label, value, delta, delta_positive=True, icon=icon), unsafe_allow_html=True)

    render_insight_box(
        "<strong>Verdict: Yes.</strong> Every stage of this analysis -- descriptive, "
        "diagnostic, predictive, and unsupervised -- independently points to the same "
        "conclusion: validated demand exists, it is segmentable into actionable groups, "
        "it is predictable with a deployable model, and the desired features cluster into "
        "a clear, phased product roadmap."
    )

    st.markdown("")

    # --------------------------------------------------------------------
    # TOP 10 INSIGHTS ACROSS ALL STAGES
    # --------------------------------------------------------------------
    render_section_header("\U0001F31F Top 10 Insights Across All Stages")

    insights = [
        ("Demand is validated, not assumed", "62.1% express high interest in the AI styling concept -- the strongest single number supporting the business case."),
        ("Personalisation is the #1 unmet need", "Ranks above modesty, climate, and budget pain individually -- the AI engine itself, not any one vertical, is the platform's core differentiator."),
        ("Persona/segment beats demographics as a driver", "Segment membership explains far more variance in willingness-to-pay (\u03b7\u00b2=0.261) than age, gender, or any single demographic."),
        ("A deployable lead-scoring model exists today", "Gradient Boosting achieves 91% ROC-AUC predicting high-interest customers using only pre-purchase behavioural signals."),
        ("Spend prediction is honestly moderate, and pain-driven", "R\u00b2\u22480.39 -- realistic for survey data -- and driven more by pain-point intensity than income alone."),
        ("Climate-fit is a top-tier, validated pain point", "35.6% high agreement that it's hard to dress for Dubai's heat -- this should remain a headline pillar."),
        ("Sustainability is a secondary but premium-worthy driver", "Lowest-ranked pain point overall, yet the strongest single predictor of high willingness-to-pay within the segment that cares."),
        ("Blind clustering independently confirms 4 real segments", "K-Means run without any predefined label recovers the original persona structure at 92%+ purity in 3 of 4 clusters."),
        ("Feature demand clusters into a clear roadmap", "4 strong association rules (lift 2.0-2.2) map directly onto natural MVP, mid-tier, and premium-tier bundles."),
        ("Targeting strategy is two-sided, not one-size-fits-all", "Value-Driven Modest Shoppers for scale (largest, most underserved); Premium Sustainability Champions for margin (highest WTP, highest interest rate)."),
    ]

    for i, (title, detail) in enumerate(insights, 1):
        st.markdown(
            f"""
            <div style="background:white; border:1px solid #E2E8EC; border-radius:8px;
                        padding:0.75rem 1rem; margin-bottom:0.55rem; display:flex; align-items:flex-start;">
                <div style="background:#1B4965; color:white; font-weight:700; border-radius:50%;
                            width:28px; height:28px; min-width:28px; display:flex; align-items:center;
                            justify-content:center; margin-right:0.8rem; font-size:0.85rem;">{i}</div>
                <div>
                    <div style="font-weight:700; color:#1B2733; font-size:0.95rem;">{title}</div>
                    <div style="font-size:0.85rem; color:#5B6B79; margin-top:0.15rem;">{detail}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("")

    # --------------------------------------------------------------------
    # GO-TO-MARKET STRATEGY
    # --------------------------------------------------------------------
    render_section_header("\U0001F680 Go-To-Market Strategy")
    col1, col2 = st.columns(2)
    with col1:
        render_recommendation_box(
            "<strong>Target first: Value-Driven Modest Shoppers (30% of market).</strong><br>"
            "Largest segment, highest unmet pain, strong latent interest (68.8%). Build the "
            "user base and word-of-mouth here before expanding into smaller, premium segments."
        )
    with col2:
        render_recommendation_box(
            "<strong>Highest potential: Premium Sustainability Champions (22.2% of market).</strong><br>"
            "Highest interest rate (77.9%) and 3x the willingness-to-pay of the lowest "
            "segment. Layer a premium tier on top of the mass-market core once scale is established."
        )

    st.markdown("")

    # --------------------------------------------------------------------
    # PRODUCT ROADMAP RECAP
    # --------------------------------------------------------------------
    render_section_header("\U0001F5FA\ufe0f Product Roadmap")
    roadmap_data = pd.DataFrame([
        {"Phase": "1: MVP", "Features": "Modesty customization + Budget filters", "Target Segment": "Value-Driven Modest Shoppers"},
        {"Phase": "2", "Features": "Climate-smart suggestions + Wardrobe organization/reuse", "Target Segment": "Climate-Stressed Pragmatists"},
        {"Phase": "3", "Features": "Virtual try-on + Body-type/fit guidance", "Target Segment": "All segments (retention/engagement)"},
        {"Phase": "4: Premium", "Features": "Occasion-based planning + Sustainable brand recommendations", "Target Segment": "Premium Sustainability Champions"},
    ])
    st.dataframe(roadmap_data, hide_index=True, width="stretch")

    st.markdown("")

    # --------------------------------------------------------------------
    # METHODOLOGY TRANSPARENCY RECAP
    # --------------------------------------------------------------------
    with st.expander("Methodology notes carried through this dashboard", expanded=False):
        st.markdown(
            """
            - **Proxy variables**: Several requested metrics (shopping channels, sustainability
              preference, climate concern, subscription interest) were not directly captured in
              the original questionnaire. The closest valid proxy was used in each case, flagged
              explicitly wherever shown.
            - **Bracket midpoints**: Income, spending, and willingness-to-pay are categorical
              brackets in the raw survey. Midpoints were used to enable correlation, regression,
              and clustering -- a standard, transparent approximation that carries inherent
              within-bracket uncertainty.
            - **Data leakage**: The classification target was excluded from its own feature set,
              along with the raw interest score it was derived from.
            - **Clustering independence**: The persona label was excluded from clustering inputs
              throughout, so the 4 discovered segments are a genuine, independent validation of
              the original segmentation -- not a circular result.
            - **Fixed-sample modelling**: Classification, regression, and clustering train on the
              full sample for statistical validity and do not respond to sidebar filters, which
              is stated explicitly on each of those pages.
            """
        )
