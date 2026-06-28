"""
================================================================================
Page 8: Association Rule Mining
================================================================================
Mines which platform features tend to be desired together, using Apriori on
the desired_features multi-select survey question. Includes interactive
support/confidence thresholds, a rule map, and the resulting product
roadmap recommendation.
================================================================================
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.ml_models import get_deduped_top_rules, run_arm_pipeline
from utils.styling import (
    PALETTE,
    PLOTLY_TEMPLATE,
    render_kpi_card_v2,
    render_insight_box,
    render_recommendation_box,
    render_section_header,
)


def render(df_full: pd.DataFrame) -> None:
    """Render the Association Rule Mining page.

    Args:
        df_full: The complete, unfiltered survey DataFrame.
    """
    st.title("\U0001F517 Association Rule Mining: Feature Bundling Strategy")
    st.markdown("Which platform features tend to be desired together by the same customers? This drives MVP scope, bundling, and the product roadmap.")

    total_selections = df_full["desired_features"].dropna().str.split("; ").apply(len).sum()
    avg_features_per_respondent = df_full["desired_features"].dropna().str.split("; ").apply(len).mean()

    kpi_cols = st.columns(3)
    with kpi_cols[0]:
        st.markdown(render_kpi_card_v2("Respondents Surveyed", f"{df_full['desired_features'].notna().sum():,}",
                                        "answered the feature question", delta_positive=True, icon="\U0001F465"),
                    unsafe_allow_html=True)
    with kpi_cols[1]:
        st.markdown(render_kpi_card_v2("Total Feature Selections", f"{total_selections:,}",
                                        "across all respondents", delta_positive=True, icon="\U0001F4DD"),
                    unsafe_allow_html=True)
    with kpi_cols[2]:
        st.markdown(render_kpi_card_v2("Avg. Features per Respondent", f"{avg_features_per_respondent:.1f}",
                                        "out of 8 possible features", delta_positive=True, icon="\U0001F3AF"),
                    unsafe_allow_html=True)

    st.markdown("---")

    # --------------------------------------------------------------------
    # INTERACTIVE THRESHOLDS
    # --------------------------------------------------------------------
    render_section_header("\U0001F39B\ufe0f Mining Parameters")
    col1, col2 = st.columns(2)
    with col1:
        min_support = st.slider("Minimum Support", 0.02, 0.20, 0.05, 0.01,
                                 help="Minimum % of respondents who must select an itemset for it to count as 'frequent'.")
    with col2:
        min_confidence = st.slider("Minimum Confidence", 0.10, 0.80, 0.30, 0.05,
                                    help="Minimum probability that the consequent is selected, given the antecedent was selected.")

    with st.spinner("Mining frequent itemsets and association rules..."):
        arm_data = run_arm_pipeline(df_full, min_support=min_support, min_confidence=min_confidence)

    itemsets = arm_data["itemsets"]
    rules = arm_data["rules"]

    if rules.empty:
        st.warning("No rules found at these thresholds. Try lowering minimum support or confidence.", icon="\u26A0\ufe0f")
        return

    top_rules = get_deduped_top_rules(rules, n=10)

    st.markdown("")

    # --------------------------------------------------------------------
    # FREQUENT ITEMSETS
    # --------------------------------------------------------------------
    render_section_header("\U0001F333 Frequent Itemsets: Individual Feature Demand")
    single_items = itemsets[itemsets["itemset_size"] == 1].copy()
    single_items["item_name"] = single_items["itemsets"].apply(lambda x: list(x)[0])
    single_items = single_items.sort_values("support")

    fig = px.bar(
        x=single_items["support"] * 100, y=single_items["item_name"], orientation="h",
        template=PLOTLY_TEMPLATE, title="Feature Selection Rate", labels={"x": "Support (%)", "y": ""},
        text=[f"{v*100:.1f}%" for v in single_items["support"]],
    )
    fig.update_traces(marker_color=PALETTE["primary"], textposition="outside")
    fig.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig, width="stretch")

    st.markdown("")

    # --------------------------------------------------------------------
    # TOP ASSOCIATION RULES
    # --------------------------------------------------------------------
    render_section_header(f"\U0001F31F Top Association Rules ({len(top_rules)} found)")
    st.dataframe(
        top_rules.rename(columns={
            "antecedents_str": "If a customer wants...", "consequents_str": "...they also tend to want",
            "support": "Support", "confidence": "Confidence", "lift": "Lift",
        }).style.format({"Support": "{:.1%}", "Confidence": "{:.1%}", "Lift": "{:.2f}"}),
        hide_index=True, width="stretch",
    )

    col1, col2 = st.columns(2)
    with col1:
        rule_labels = [f"{r.antecedents_str} \u2192 {r.consequents_str}" for r in top_rules.itertuples()]
        fig = go.Figure()
        fig.add_trace(go.Bar(y=rule_labels, x=top_rules["confidence"], orientation="h", name="Confidence", marker_color=PALETTE["primary"]))
        fig.update_layout(template=PLOTLY_TEMPLATE, height=420, title="Rule Confidence", xaxis_title="Confidence", yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")
    with col2:
        fig = px.scatter(
            top_rules, x="confidence", y="lift", size="support", template=PLOTLY_TEMPLATE,
            hover_data={"antecedents_str": True, "consequents_str": True},
            title="Rule Map (bubble size = support)", labels={"confidence": "Confidence", "lift": "Lift"},
            color_discrete_sequence=[PALETTE["primary"]],
        )
        fig.add_hline(y=1.0, line_dash="dash", line_color="#888888", annotation_text="Lift = 1 (no association)")
        fig.update_layout(height=420)
        st.plotly_chart(fig, width="stretch")

    render_insight_box(
        "<strong>Strongest rule:</strong> customers who want <em>Virtual try-on</em> are "
        "over twice as likely to also want <em>Body-type/fit guidance</em> (lift 2.20) -- "
        "almost a technical necessity, since try-on without fit guidance is half a feature. "
        "The <em>Modesty customization + Budget filters</em> pairing (lift 2.18) maps "
        "directly onto the largest customer segment from the clustering analysis."
    )

    st.markdown("")

    # --------------------------------------------------------------------
    # BUNDLING & ROADMAP RECOMMENDATIONS
    # --------------------------------------------------------------------
    render_section_header("\U0001F4E6 Bundling Strategy & Product Roadmap")

    tab1, tab2 = st.tabs(["Bundling & Cross-Sell Strategy", "Suggested Product Roadmap"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            render_recommendation_box(
                "<strong>Launch first:</strong> Modesty customization + Budget filters -- "
                "strong lift, serves the largest customer segment, addresses the "
                "highest-severity validated pain point."
            )
            render_recommendation_box(
                "<strong>Cross-sell opportunity:</strong> Customers engaging with "
                "<em>Wardrobe organization/reuse</em> are strong candidates for "
                "<em>Climate-smart suggestions</em> -- frame it as 'see how your existing "
                "wardrobe performs in Dubai's heat.'"
            )
        with col2:
            render_recommendation_box(
                "<strong>Bundle pairs:</strong><br>"
                "&bull; Core/Free: Modesty customization + Budget filters<br>"
                "&bull; Mid-tier: Virtual try-on + Body-type/fit guidance<br>"
                "&bull; Premium: Occasion-based planning + Sustainable brand recs"
            )
            render_recommendation_box(
                "<strong>Upsell opportunity:</strong> Customers active on "
                "<em>Occasion-based outfit planning</em> are prime candidates for the "
                "<em>Sustainable brand recommendations</em> premium add-on -- they already "
                "plan thoughtfully, so curated ethical options sell naturally."
            )

    with tab2:
        roadmap_steps = [
            ("Phase 1: MVP", "Modesty customization + Budget filters", "Wins the largest, highest-pain segment (Value-Driven Modest Shoppers) fastest."),
            ("Phase 2", "Climate-smart suggestions + Wardrobe organization/reuse", "Wins the Climate-Stressed Pragmatist segment using a shared 'smart wardrobe' engine."),
            ("Phase 3", "Virtual try-on + Body-type/fit guidance", "Heavier technical build (computer vision/AR); justified once the user base is established."),
            ("Phase 4: Premium Tier", "Occasion-based outfit planning + Sustainable brand recommendations", "Monetises the smallest but highest-value segment once the platform has scale and credibility."),
        ]
        for phase, features, rationale in roadmap_steps:
            st.markdown(
                f"""
                <div style="background:white; border-left:4px solid {PALETTE['primary']}; border-radius:8px;
                            padding:0.9rem 1.1rem; margin-bottom:0.7rem;">
                    <div style="font-weight:700; color:#1B4965; font-size:0.95rem;">{phase}</div>
                    <div style="font-weight:600; color:#2B3A33; margin-top:0.2rem;">{features}</div>
                    <div style="font-size:0.85rem; color:#5B6B79; margin-top:0.3rem;">{rationale}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
