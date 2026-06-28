"""
================================================================================
Page 4: Diagnostic Analytics
================================================================================
Answers WHY customer behaviour exists: correlation structure, crosstabs,
chi-square tests, and ANOVA -- rebuilt as interactive Plotly visuals with
live statistical computation so results respond to the global filters.
================================================================================
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import scipy.stats as stats
import streamlit as st

from utils.styling import PALETTE, PERSONA_COLORS, PLOTLY_TEMPLATE, render_insight_box, render_section_header

CORRELATION_LABELS = {
    "stress_indecision_freq": "Stress/Indecision Freq.",
    "pain_modest_stylish": "Pain: Modest-Stylish Gap",
    "pain_climate_heat": "Pain: Climate Heat",
    "pain_fit_bodytype": "Pain: Body-Type Fit",
    "pain_budget_mismatch": "Pain: Budget Mismatch",
    "pain_sustainability_access": "Pain: Sustainability Access",
    "pain_lack_personalization": "Pain: Lack of Personalisation",
    "pain_wasted_purchases": "Pain: Wasted Purchases",
    "avg_pain_score": "Average Pain Score",
    "ai_platform_interest_likert": "AI Platform Interest",
    "interest_score_raw": "Interest Score (0-100)",
    "income_midpoint_aed": "Income (AED)",
    "spend_midpoint_aed": "Spend (AED)",
    "wtp_midpoint_aed": "Willingness to Pay (AED)",
}
CORRELATION_VARS = list(CORRELATION_LABELS.keys())


def _chi_square_test(df: pd.DataFrame, var_1: str, var_2: str) -> dict:
    """Run a chi-square test of independence between two categorical
    variables and compute Cramer's V effect size.

    Args:
        df: The (filtered) survey DataFrame.
        var_1: First categorical column name.
        var_2: Second categorical column name.

    Returns:
        A dictionary of chi2, p_value, dof, cramers_v, and significance flag.
    """
    contingency = pd.crosstab(df[var_1], df[var_2])
    chi2, p_value, dof, _ = stats.chi2_contingency(contingency)
    n = contingency.sum().sum()
    min_dim = min(contingency.shape) - 1
    cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else np.nan
    return {"chi2": chi2, "p_value": p_value, "dof": dof, "cramers_v": cramers_v, "significant": p_value < 0.05}


def _one_way_anova(df: pd.DataFrame, group_var: str, continuous_var: str) -> dict:
    """Run a one-way ANOVA and compute eta-squared effect size.

    Args:
        df: The (filtered) survey DataFrame.
        group_var: Categorical grouping column name.
        continuous_var: Continuous dependent variable column name.

    Returns:
        A dictionary of f_statistic, p_value, eta_squared, and significance flag.
    """
    groups = [g[continuous_var].dropna().values for _, g in df.groupby(group_var)]
    groups = [g for g in groups if len(g) > 1]
    if len(groups) < 2:
        return {"f_statistic": np.nan, "p_value": np.nan, "eta_squared": np.nan, "significant": False}

    f_stat, p_value = stats.f_oneway(*groups)
    grand_mean = df[continuous_var].mean()
    ss_total = ((df[continuous_var] - grand_mean) ** 2).sum()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    eta_squared = ss_between / ss_total if ss_total > 0 else np.nan
    return {"f_statistic": f_stat, "p_value": p_value, "eta_squared": eta_squared, "significant": p_value < 0.05}


def render(df_full: pd.DataFrame, df_filtered: pd.DataFrame, filters_active: bool) -> None:
    """Render the Diagnostic Analytics page.

    Args:
        df_full: The complete, unfiltered survey DataFrame.
        df_filtered: The survey DataFrame after global sidebar filters are applied.
        filters_active: Whether any global filter is currently active.
    """
    df = df_filtered
    st.title("\U0001F50D Diagnostic Analytics")
    st.markdown("Why does customer behaviour exist? Explore correlations and statistically test relationships between key variables.")
    if filters_active:
        st.caption(f"Showing {len(df):,} of {len(df_full):,} respondents based on active sidebar filters.")
    if len(df) < 30:
        st.warning("Sample size too small for reliable statistical testing. Broaden your filters.", icon="\u26A0\uFE0F")
        return

    st.markdown("---")

    tabs = st.tabs([
        "\U0001F321️ Correlation Heatmap", "\U0001F4B5 Income vs. Spending",
        "\U0001F30A Pain Points vs. Outcomes", "\U0001F9EA Statistical Test Explorer",
        "\U0001F300 Customer Flow (Sankey)",
    ])

    # ============================ TAB 1: CORRELATION ============================
    with tabs[0]:
        render_section_header("Correlation Heatmap")
        corr = df[CORRELATION_VARS].corr(method="pearson")
        labels = [CORRELATION_LABELS[c] for c in corr.columns]

        fig = px.imshow(
            corr.values, x=labels, y=labels, color_continuous_scale="RdBu", zmin=-1, zmax=1,
            template=PLOTLY_TEMPLATE, text_auto=".2f", aspect="auto",
        )
        fig.update_layout(height=650, title="Correlation Matrix: Pain Points, Interest, Income, Spend & WTP")
        fig.update_xaxes(tickangle=-45)
        st.plotly_chart(fig, width="stretch")

        render_insight_box(
            "<strong>Business insight:</strong> Income correlates strongly with willingness "
            "to pay (r&approx;0.70), and sustainability-access pain correlates with both income "
            "and WTP (r&approx;0.44-0.47) -- sustainability-driven frustration concentrates in "
            "higher-income respondents, supporting a premium sustainability tier rather than "
            "a mass-market one."
        )

    # ====================== TAB 2: INCOME VS SPENDING ======================
    with tabs[1]:
        render_section_header("Income vs. Monthly Fashion Spending")
        income_order = ["Below 5,000", "5,000-10,000", "10,001-20,000", "20,001-35,000", "Above 35,000"]
        spend_order = ["Under 500", "500-1,500", "1,501-3,000", "3,001-6,000", "Above 6,000"]
        ct = pd.crosstab(df["monthly_income_aed"], df["monthly_spend_aed"], normalize="index") * 100
        ct = ct.reindex(index=income_order, columns=spend_order)

        fig = px.imshow(
            ct.values, x=spend_order, y=income_order, color_continuous_scale="Blues",
            template=PLOTLY_TEMPLATE, text_auto=".1f", aspect="auto",
            labels={"x": "Monthly Spend Bracket (AED)", "y": "Monthly Income Bracket (AED)", "color": "% within income bracket"},
        )
        fig.update_layout(height=450, title="Income vs. Spending (% within each income bracket)")
        st.plotly_chart(fig, width="stretch")

        result = _chi_square_test(df, "monthly_income_aed", "monthly_spend_aed")
        sig_text = "statistically significant" if result["significant"] else "not statistically significant"
        st.caption(
            f"Chi-square test: \u03c7\u00b2 = {result['chi2']:.1f}, df = {result['dof']}, "
            f"p = {result['p_value']:.4f} ({sig_text}), Cramer's V = {result['cramers_v']:.3f}"
        )
        render_insight_box(
            "<strong>Business insight:</strong> The clear diagonal pattern confirms income-tiered "
            "pricing is statistically justified -- each income bracket's most common spend "
            "bracket shifts upward in lockstep with income."
        )

    # =================== TAB 3: PAIN POINTS VS OUTCOMES ===================
    with tabs[2]:
        render_section_header("Pain Points vs. Business Outcomes")
        col1, col2 = st.columns(2)

        with col1:
            sus_means = df.groupby("pain_sustainability_access")["wtp_midpoint_aed"].mean().reindex([1, 2, 3, 4, 5])
            fig = px.bar(
                x=sus_means.index.astype(str), y=sus_means.values, template=PLOTLY_TEMPLATE,
                title="Sustainability Pain vs. Willingness to Pay",
                labels={"x": "Sustainability Access Pain (1=Low, 5=High)", "y": "Mean WTP (AED/month)"},
                text=[f"AED {v:.0f}" for v in sus_means.values],
                color=sus_means.index.astype(str),
                color_discrete_sequence=[PALETTE["accent"], PALETTE["accent"], PALETTE["neutral"], PALETTE["success"], PALETTE["success"]],
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig, width="stretch")

        with col2:
            fig = px.scatter(
                df, x="avg_pain_score", y="wtp_midpoint_aed", color="persona_latent",
                color_discrete_map=PERSONA_COLORS, template=PLOTLY_TEMPLATE, opacity=0.6,
                trendline="ols", trendline_scope="overall",
                title="Pain Severity vs. Willingness to Pay, by Persona",
                labels={"avg_pain_score": "Average Pain Score (1-5)", "wtp_midpoint_aed": "Willingness to Pay (AED/month)", "persona_latent": "Persona"},
            )
            fig.update_layout(height=400, legend=dict(font=dict(size=9)))
            st.plotly_chart(fig, width="stretch")

        render_insight_box(
            "<strong>Important nuance:</strong> The pooled trend line across all personas is "
            "nearly flat (slightly negative) -- but this is a confounding effect, not the real "
            "story. Budget Modest Dressers have high pain but low WTP, while Affluent "
            "Sustainable Stylists have high pain <em>and</em> high WTP. Never read 'pain' as a "
            "single number -- always segment by persona first."
        )

    # =================== TAB 4: STATISTICAL TEST EXPLORER ===================
    with tabs[3]:
        render_section_header("Statistical Test Explorer")
        st.caption("Select any two variables to run a live chi-square test (categorical vs. categorical) or ANOVA (categorical vs. continuous).")

        categorical_options = ["age_group", "gender", "occupation", "dress_style", "shopping_frequency", "used_styling_app_before", "monthly_income_aed"]
        continuous_options = ["interest_score_raw", "avg_pain_score", "spend_midpoint_aed", "wtp_midpoint_aed", "income_midpoint_aed"]

        test_type = st.radio("Test type:", ["Chi-Square (categorical vs. categorical)", "ANOVA (categorical vs. continuous)"], horizontal=True)

        if test_type.startswith("Chi-Square"):
            col1, col2 = st.columns(2)
            var1 = col1.selectbox("Variable 1", categorical_options, index=0)
            var2 = col2.selectbox("Variable 2", categorical_options, index=4)
            if var1 == var2:
                st.warning("Please select two different variables.")
            else:
                result = _chi_square_test(df, var1, var2)
                m1, m2, m3 = st.columns(3)
                m1.metric("Chi-Square Statistic", f"{result['chi2']:.2f}")
                m2.metric("p-value", f"{result['p_value']:.4f}")
                m3.metric("Cramer's V (effect size)", f"{result['cramers_v']:.3f}")
                verdict = "statistically significant (p < 0.05)" if result["significant"] else "not statistically significant (p \u2265 0.05)"
                st.write(f"**Result:** the relationship between `{var1}` and `{var2}` is **{verdict}**.")
        else:
            col1, col2 = st.columns(2)
            group_var = col1.selectbox("Categorical (grouping) variable", categorical_options, index=0)
            cont_var = col2.selectbox("Continuous (outcome) variable", continuous_options, index=0)
            result = _one_way_anova(df, group_var, cont_var)
            m1, m2, m3 = st.columns(3)
            m1.metric("F-Statistic", f"{result['f_statistic']:.2f}")
            m2.metric("p-value", f"{result['p_value']:.4f}")
            m3.metric("Eta-Squared (effect size)", f"{result['eta_squared']:.3f}")
            verdict = "statistically significant (p < 0.05)" if result["significant"] else "not statistically significant (p \u2265 0.05)"
            st.write(f"**Result:** `{cont_var}` differs **{verdict}** across groups of `{group_var}`.")
            st.caption("Effect size guide: eta-squared < 0.01 negligible, 0.01-0.06 small, 0.06-0.14 medium, > 0.14 large.")

    # =================== TAB 5: CUSTOMER FLOW (SANKEY) ===================
    with tabs[4]:
        render_section_header("\U0001F300 Customer Flow: Persona \u2192 Pain Level \u2192 Interest Level")
        st.caption(
            "Each ribbon's thickness shows how many respondents flow through that path -- "
            "trace a persona across to see where their pain and interest levels lead."
        )

        sankey_df = df.copy()
        sankey_df["pain_band"] = pd.cut(
            sankey_df["avg_pain_score"], bins=[0, 2.5, 3.5, 5],
            labels=["Low Pain", "Moderate Pain", "High Pain"],
        )
        sankey_df["interest_band"] = sankey_df["ai_platform_interest_likert"].apply(
            lambda x: "High Interest" if x >= 4 else ("Moderate Interest" if x == 3 else "Low Interest")
        )

        personas = sorted(sankey_df["persona_latent"].unique())
        pain_bands = ["Low Pain", "Moderate Pain", "High Pain"]
        interest_bands = ["Low Interest", "Moderate Interest", "High Interest"]
        all_nodes = personas + pain_bands + interest_bands
        node_index = {name: i for i, name in enumerate(all_nodes)}

        link1 = sankey_df.groupby(["persona_latent", "pain_band"], observed=True).size().reset_index(name="count")
        link2 = sankey_df.groupby(["pain_band", "interest_band"], observed=True).size().reset_index(name="count")

        sources, targets, values = [], [], []
        for _, row in link1.iterrows():
            sources.append(node_index[row["persona_latent"]])
            targets.append(node_index[row["pain_band"]])
            values.append(row["count"])
        for _, row in link2.iterrows():
            sources.append(node_index[row["pain_band"]])
            targets.append(node_index[row["interest_band"]])
            values.append(row["count"])

        node_colors = (
            [PERSONA_COLORS.get(p, PALETTE["neutral"]) for p in personas]
            + [PALETTE["accent"], PALETTE["neutral"], PALETTE["warning"]]
            + [PALETTE["warning"], PALETTE["neutral"], PALETTE["success"]]
        )

        fig = go.Figure(go.Sankey(
            node=dict(label=all_nodes, color=node_colors, pad=18, thickness=18,
                      line=dict(color="white", width=0.5)),
            link=dict(source=sources, target=targets, value=values, color="rgba(150,160,170,0.35)"),
        ))
        fig.update_layout(template=PLOTLY_TEMPLATE, height=560,
                           title="How Customers Flow from Persona to Pain Level to AI Interest",
                           font=dict(size=12))
        st.plotly_chart(fig, width="stretch")

        render_insight_box(
            "<strong>Business insight:</strong> Most flow paths converge into "
            "<em>High Interest</em> regardless of pain level -- but the thickest single "
            "path runs through <em>Moderate Pain \u2192 High Interest</em>, confirming that "
            "even moderately frustrated customers are strong conversion candidates, not "
            "just the most extreme pain cases."
        )
