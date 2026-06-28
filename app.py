"""
================================================================================
Dubai AI Styling Platform -- Business Analytics Dashboard
Main Application Entry Point
================================================================================
Run with: streamlit run app.py

This file configures the page, applies global styling, loads the dataset
once into session state, renders the sidebar navigation + global filters,
and routes to the selected page module. Each page lives in pages/ as a
self-contained render(df) function for clean separation of concerns.
================================================================================
"""

import streamlit as st

from utils.data_loader import load_data, apply_global_filters
from utils.styling import NAV_LABELS, PAGE_EMOJIS, inject_custom_css, register_plotly_template

# ------------------------------------------------------------------------------
# PAGE CONFIGURATION (must be the first Streamlit command)
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Dubai AI Styling Platform | Analytics Dashboard",
    page_icon="\U0001F455",
    layout="wide",
    initial_sidebar_state="expanded",
)

register_plotly_template()
inject_custom_css()

# ------------------------------------------------------------------------------
# DATA LOADING (cached -- runs once per session)
# ------------------------------------------------------------------------------
df_full = load_data()

# ------------------------------------------------------------------------------
# SIDEBAR: BRANDING, NAVIGATION, AND GLOBAL FILTERS
# ------------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="text-align: center; padding: 0.5rem 0 1rem 0;">
            <div style="font-size: 2.1rem;">&#128085;</div>
            <div style="font-size: 1.15rem; font-weight: 700; color: #FFFFFF; line-height: 1.3;">
                AI Styling Platform
            </div>
            <div style="font-size: 0.78rem; color: #9FB3C0; letter-spacing: 0.03em;">
                DUBAI MARKET ANALYTICS
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")

    PAGES = [
        "Business Overview",
        "Dataset Overview",
        "Descriptive Analytics",
        "Diagnostic Analytics",
        "Classification",
        "Regression",
        "Customer Segmentation",
        "Association Rule Mining",
        "Insights & Recommendations",
    ]
    nav_display_options = [NAV_LABELS[p] for p in PAGES]
    selected_display = st.radio("Navigate", nav_display_options, label_visibility="collapsed")
    # Strip the emoji prefix back out to get the canonical page name used by routing
    selected_page = PAGES[nav_display_options.index(selected_display)]

    st.markdown("---")
    st.markdown(
        '<div style="font-size: 0.82rem; font-weight: 600; color: #C7D4DB; '
        'text-transform: uppercase; letter-spacing: 0.04em;">Global Filters</div>',
        unsafe_allow_html=True,
    )
    st.caption("Filters apply across every page except Classification, Regression, and Segmentation, which use fixed models trained on the full sample for statistical validity.")

    age_filter = st.multiselect(
        "Age Group", options=sorted(df_full["age_group"].unique(),
        key=lambda x: ["Under 18", "18-24", "25-34", "35-44", "45-54", "55+"].index(x)),
    )
    gender_filter = st.multiselect("Gender", options=sorted(df_full["gender"].unique()))
    dress_style_filter = st.multiselect("Dress Style", options=sorted(df_full["dress_style"].unique()))
    income_filter = st.multiselect(
        "Income Bracket (AED)",
        options=["Below 5,000", "5,000-10,000", "10,001-20,000", "20,001-35,000", "Above 35,000"],
    )

    if st.button("Reset Filters", width="stretch"):
        st.rerun()

    st.markdown("---")
    st.caption("Data: Primary research survey (synthetic), n = 1,100 respondents")
    st.caption("Built with Streamlit · Plotly · scikit-learn")

# ------------------------------------------------------------------------------
# APPLY GLOBAL FILTERS
# ------------------------------------------------------------------------------
df_filtered = apply_global_filters(
    df_full, age_groups=age_filter, genders=gender_filter,
    dress_styles=dress_style_filter, income_brackets=income_filter,
)

filters_active = bool(age_filter or gender_filter or dress_style_filter or income_filter)

if filters_active and len(df_filtered) < 30:
    st.warning(
        f"Only {len(df_filtered)} respondents match the current filter combination. "
        "Results below may be statistically unstable with such a small sample -- "
        "consider broadening your filters.",
        icon="\u26A0\uFE0F",
    )

# ------------------------------------------------------------------------------
# PAGE ROUTING
# ------------------------------------------------------------------------------
if selected_page == "Business Overview":
    from app_pages import _1_business_overview
    _1_business_overview.render(df_full, df_filtered, filters_active)

elif selected_page == "Dataset Overview":
    from app_pages import _2_dataset_overview
    _2_dataset_overview.render(df_full, df_filtered, filters_active)

elif selected_page == "Descriptive Analytics":
    from app_pages import _3_descriptive_analytics
    _3_descriptive_analytics.render(df_full, df_filtered, filters_active)

elif selected_page == "Diagnostic Analytics":
    from app_pages import _4_diagnostic_analytics
    _4_diagnostic_analytics.render(df_full, df_filtered, filters_active)

elif selected_page == "Classification":
    from app_pages import _5_classification
    _5_classification.render(df_full)

elif selected_page == "Regression":
    from app_pages import _6_regression
    _6_regression.render(df_full)

elif selected_page == "Customer Segmentation":
    from app_pages import _7_segmentation
    _7_segmentation.render(df_full)

elif selected_page == "Association Rule Mining":
    from app_pages import _8_association_rules
    _8_association_rules.render(df_full)

elif selected_page == "Insights & Recommendations":
    from app_pages import _9_insights_recommendations
    _9_insights_recommendations.render(df_full)
