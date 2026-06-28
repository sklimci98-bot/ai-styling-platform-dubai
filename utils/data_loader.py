"""
================================================================================
Dubai AI Styling Platform -- Analytics Dashboard
Data Loading & Feature Engineering Module
================================================================================
Centralises dataset loading, bracket-to-midpoint conversion, and variable
grouping logic established across Stages 1-3, wrapped in Streamlit caching
so the dataset is read from disk and processed only once per session.
================================================================================
"""

import os

import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------------------------
# PATHS
# ------------------------------------------------------------------------------

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(_CURRENT_DIR, "..", "data", "dubai_ai_styling_survey_synthetic.csv")

# ------------------------------------------------------------------------------
# BRACKET -> MIDPOINT MAPPINGS (carried over from Stage 2 for full continuity)
# ------------------------------------------------------------------------------

INCOME_MIDPOINTS = {
    "Below 5,000": 2500,
    "5,000-10,000": 7500,
    "10,001-20,000": 15000,
    "20,001-35,000": 27500,
    "Above 35,000": 45000,
}

SPEND_MIDPOINTS = {
    "Under 500": 250,
    "500-1,500": 1000,
    "1,501-3,000": 2250,
    "3,001-6,000": 4500,
    "Above 6,000": 8000,
}

WTP_MIDPOINTS = {
    "Nothing, free version only": 0,
    "AED 1-20": 10,
    "AED 21-50": 35,
    "AED 51-100": 75,
    "More than AED 100": 130,
}

INCOME_ORDER = list(INCOME_MIDPOINTS.keys())
SPEND_ORDER = list(SPEND_MIDPOINTS.keys())
WTP_ORDER = list(WTP_MIDPOINTS.keys())
AGE_ORDER = ["Under 18", "18-24", "25-34", "35-44", "45-54", "55+"]
DRESS_STYLE_ORDER = [
    "Fully modest/conservative", "Modest-leaning",
    "Mixed, depending on occasion", "Western/contemporary", "Other",
]

PAIN_COLUMN_LABELS = {
    "pain_modest_stylish": "Modest clothing isn't stylish enough",
    "pain_climate_heat": "Hard to dress for Dubai's heat",
    "pain_fit_bodytype": "Clothes don't fit my body type well",
    "pain_budget_mismatch": "Fashion doesn't fit my budget",
    "pain_sustainability_access": "Sustainable fashion is hard to access",
    "pain_lack_personalization": "Lack of personalised styling advice",
    "pain_wasted_purchases": "I waste money on clothes I rarely wear",
}

PAIN_COLUMNS = list(PAIN_COLUMN_LABELS.keys())

MULTISELECT_COLUMNS = [
    "factors_choosing_outfit", "hardest_occasions",
    "inspiration_sources", "desired_features",
]


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    """Load the survey dataset and attach engineered midpoint columns for
    bracketed financial variables. Cached so the CSV is read from disk and
    processed only once per Streamlit session.

    Returns:
        The full survey DataFrame, including income/spend/WTP midpoint
        columns (income_midpoint_aed, spend_midpoint_aed, wtp_midpoint_aed).
    """
    df = pd.read_csv(DATA_PATH)
    df["income_midpoint_aed"] = df["monthly_income_aed"].map(INCOME_MIDPOINTS)
    df["spend_midpoint_aed"] = df["monthly_spend_aed"].map(SPEND_MIDPOINTS)
    df["wtp_midpoint_aed"] = df["willingness_to_pay"].map(WTP_MIDPOINTS)
    return df


def explode_multiselect(df: pd.DataFrame, column: str) -> pd.Series:
    """Split a semicolon-delimited multi-select column into individual
    items and return their normalised frequency (% of respondents who
    selected each item).

    Args:
        df: The survey DataFrame (or a filtered subset of it).
        column: Name of the multi-select column to explode.

    Returns:
        A pandas Series mapping item -> percentage of respondents who
        selected it, sorted descending. Returns an empty Series if the
        input DataFrame has no non-null values in the column.
    """
    non_null = df[column].dropna()
    if non_null.empty:
        return pd.Series(dtype=float)
    exploded = non_null.str.split("; ").explode().str.strip()
    counts = exploded.value_counts()
    pct = (counts / len(non_null) * 100).round(1)
    return pct.sort_values(ascending=False)


def apply_global_filters(df: pd.DataFrame, age_groups: list, genders: list,
                          dress_styles: list, income_brackets: list) -> pd.DataFrame:
    """Apply the dashboard's global sidebar filters to the dataset.

    Args:
        df: The full survey DataFrame.
        age_groups: List of selected age_group values (empty list = no filter).
        genders: List of selected gender values (empty list = no filter).
        dress_styles: List of selected dress_style values (empty list = no filter).
        income_brackets: List of selected monthly_income_aed values (empty = no filter).

    Returns:
        The filtered DataFrame. If a filter list is empty, that dimension
        is treated as "show all" rather than "show none."
    """
    filtered = df.copy()
    if age_groups:
        filtered = filtered[filtered["age_group"].isin(age_groups)]
    if genders:
        filtered = filtered[filtered["gender"].isin(genders)]
    if dress_styles:
        filtered = filtered[filtered["dress_style"].isin(dress_styles)]
    if income_brackets:
        filtered = filtered[filtered["monthly_income_aed"].isin(income_brackets)]
    return filtered


def format_aed(value: float) -> str:
    """Format a numeric value as an AED currency string with thousands
    separators and no decimal places.

    Args:
        value: The numeric AED amount.

    Returns:
        A formatted string, e.g. 'AED 2,737'.
    """
    return f"AED {value:,.0f}"


def format_pct(value: float, decimals: int = 1) -> str:
    """Format a fractional or percentage numeric value as a percentage string.

    Args:
        value: The numeric value. If <= 1, treated as a fraction (multiplied
            by 100); otherwise treated as already a percentage.
        decimals: Number of decimal places to display.

    Returns:
        A formatted percentage string, e.g. '64.7%'.
    """
    display_value = value * 100 if value <= 1 else value
    return f"{display_value:.{decimals}f}%"
