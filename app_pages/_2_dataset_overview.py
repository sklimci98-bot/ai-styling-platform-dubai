"""
================================================================================
Page 2: Dataset Overview
================================================================================
Transparent data quality summary: shape, variable types, missingness,
duplicates, and a raw data preview. Builds trust before any analysis is shown.
================================================================================
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.data_loader import MULTISELECT_COLUMNS, PAIN_COLUMNS
from utils.styling import (
    PALETTE,
    PLOTLY_TEMPLATE,
    render_gauge_chart,
    render_insight_box,
    render_kpi_card_v2,
    render_section_header,
)


def render(df_full: pd.DataFrame, df_filtered: pd.DataFrame, filters_active: bool) -> None:
    """Render the Dataset Overview page.

    Args:
        df_full: The complete, unfiltered survey DataFrame.
        df_filtered: The survey DataFrame after global sidebar filters are applied.
        filters_active: Whether any global filter is currently active.
    """
    st.title("\U0001F4CB Dataset Overview")
    st.markdown(
        "A transparent look at the data behind this analysis: where it came from, "
        "how complete it is, and what each variable represents."
    )
    if filters_active:
        st.caption(f"Statistics below reflect the filtered sample ({len(df_filtered):,} of {len(df_full):,} respondents).")
    df = df_filtered

    if len(df) == 0:
        st.warning(
            "No respondents match the current filter combination. Please broaden your "
            "sidebar filters to see the dataset overview.", icon="\u26A0\ufe0f",
        )
        return

    st.markdown("---")

    # --------------------------------------------------------------------
    # SHAPE & QUALITY KPIs
    # --------------------------------------------------------------------
    render_section_header("\U0001F4CA Data Quality Summary")
    dup_count = df.duplicated().sum()
    completeness = (1 - df.isna().sum().sum() / (df.shape[0] * df.shape[1])) * 100

    kpi_col, gauge_col = st.columns([2, 1])
    with kpi_col:
        sub_cols = st.columns(3)
        with sub_cols[0]:
            st.markdown(render_kpi_card_v2("Respondents", f"{len(df):,}", "survey sample size",
                                            delta_positive=True, icon="\U0001F465"), unsafe_allow_html=True)
        with sub_cols[1]:
            st.markdown(render_kpi_card_v2("Survey Questions", f"{df_full.shape[1]}", "columns collected",
                                            delta_positive=True, icon="\U0001F4DD"), unsafe_allow_html=True)
        with sub_cols[2]:
            st.markdown(render_kpi_card_v2("Duplicate Records", f"{dup_count}", "zero is ideal",
                                            delta_positive=(dup_count == 0), icon="\U0001F6AB"), unsafe_allow_html=True)
    with gauge_col:
        fig = render_gauge_chart(completeness, "Overall Completeness (%)", max_value=100,
                                  color=PALETTE["success"], height=200)
        st.plotly_chart(fig, width="stretch")

    render_insight_box(
        "<strong>Why this matters:</strong> Zero duplicate records and over 96% overall "
        "completeness means the analysis throughout this dashboard rests on a clean "
        "foundation -- missingness is confined to optional open-text questions, never to "
        "the core variables driving segmentation, classification, or pricing decisions."
    )

    st.markdown("")

    # --------------------------------------------------------------------
    # MISSING VALUES
    # --------------------------------------------------------------------
    render_section_header("Missing Values by Field")
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    if missing.empty:
        st.success("No missing values in the current filtered sample.")
    else:
        missing_pct = (missing / len(df) * 100).round(1)
        missing_df = pd.DataFrame({"Field": missing.index, "Missing Count": missing.values,
                                    "Missing %": missing_pct.values})
        col_chart, col_table = st.columns([1.3, 1])
        with col_chart:
            fig = px.bar(
                missing_df.sort_values("Missing %"), x="Missing %", y="Field", orientation="h",
                template=PLOTLY_TEMPLATE, color_discrete_sequence=[PALETTE["warning"]],
                title="Missing Data Concentration",
            )
            fig.update_layout(height=320, yaxis_title="", xaxis_title="Missing (%)")
            st.plotly_chart(fig, width="stretch")
        with col_table:
            st.dataframe(missing_df, hide_index=True, width="stretch", height=320)
        st.caption(
            "All missing values are confined to optional open-ended text questions "
            "(reasons for frustration, distrust, and the 'magic wand' wish question) "
            "plus one location field. No structured/quantitative variable used in "
            "modelling has any missing data."
        )

    st.markdown("")

    # --------------------------------------------------------------------
    # VARIABLE CLASSIFICATION
    # --------------------------------------------------------------------
    render_section_header("Variable Classification")

    tab1, tab2, tab3, tab4 = st.tabs(["Numerical", "Categorical", "Multi-Select", "Free Text"])

    numerical_cols = [
        "stress_indecision_freq", *PAIN_COLUMNS, "avg_pain_score",
        "ai_platform_interest_likert", "high_interest_target", "interest_score_raw",
    ]
    categorical_cols = [
        "age_group", "gender", "nationality", "occupation", "monthly_income_aed",
        "area_residence", "dress_style", "time_deciding_outfit", "shopping_frequency",
        "monthly_spend_aed", "used_styling_app_before", "willingness_to_pay", "persona_latent",
    ]
    text_cols = ["q18_frustration_text", "q23_distrust_text", "q24_magic_wand_text"]

    with tab1:
        st.write(f"**{len(numerical_cols)} numerical variables** -- Likert scales, pain scores, and engineered targets.")
        st.dataframe(df[numerical_cols].describe().T.round(2), width="stretch")

    with tab2:
        st.write(f"**{len(categorical_cols)} categorical variables** -- single-select demographic and behavioural fields.")
        selected_cat = st.selectbox("Preview a categorical variable's distribution:", categorical_cols, index=0)
        st.dataframe(
            df[selected_cat].value_counts(normalize=True).mul(100).round(1).rename("Share (%)").reset_index(),
            hide_index=True, width="stretch",
        )

    with tab3:
        st.write(f"**{len(MULTISELECT_COLUMNS)} multi-select variables** -- respondents could choose more than one option.")
        for col in MULTISELECT_COLUMNS:
            st.caption(f"`{col}`")
        st.info(
            "These fields are semicolon-delimited (e.g. 'Comfort; Budget; Modesty requirements') "
            "and are exploded into individual items before charting -- see Descriptive Analytics "
            "and Association Rule Mining pages."
        )

    with tab4:
        st.write(f"**{len(text_cols)} free-text variables** -- open-ended qualitative responses, not used in modelling.")
        sample_text_col = st.selectbox("Preview sample responses:", text_cols, index=0)
        samples = df[sample_text_col].dropna().sample(min(5, df[sample_text_col].notna().sum()), random_state=1)
        for s in samples:
            st.markdown(f"> {s}")

    st.markdown("")

    # --------------------------------------------------------------------
    # RAW DATA PREVIEW
    # --------------------------------------------------------------------
    render_section_header("Raw Data Preview")
    n_rows = st.slider("Number of rows to preview:", min_value=5, max_value=50, value=10, step=5)
    st.dataframe(df.head(n_rows), width="stretch")

    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Dataset (CSV)",
        data=csv_data,
        file_name="dubai_ai_styling_survey_filtered.csv",
        mime="text/csv",
    )
