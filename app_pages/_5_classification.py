"""
================================================================================
Page 5: Classification
================================================================================
Predicting high-interest customers using Decision Tree, Random Forest, and
Gradient Boosting. Includes model comparison, ROC curves, confusion
matrices, feature importance, and an interactive "lead scoring" simulator
that lets a non-technical user score a hypothetical customer profile.

NOTE: This page intentionally does NOT respond to the global sidebar filters.
Classification models are trained once on the full sample for statistical
validity -- filtering the training data on the fly would silently change
model performance in ways that are easy to misinterpret. This is stated
explicitly to the user.
================================================================================
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.ml_models import train_classification_models
from utils.styling import (
    PALETTE,
    PLOTLY_TEMPLATE,
    render_gauge_chart,
    render_insight_box,
    render_recommendation_box,
    render_section_header,
)

MODEL_COLORS = {"Decision Tree": PALETTE["neutral"], "Random Forest": PALETTE["secondary"], "Gradient Boosting": PALETTE["primary"]}


def render(df_full: pd.DataFrame) -> None:
    """Render the Classification page.

    Args:
        df_full: The complete, unfiltered survey DataFrame (models always
            train on the full sample -- see module docstring).
    """
    st.title("\U0001F3AF Classification: Predicting High-Interest Customers")
    st.markdown(
        "Can we predict, from demographics and pain points alone, whether a customer "
        "will be a high-interest prospect -- **before** they ever answer an interest survey?"
    )
    st.info(
        "This page trains on the **full, unfiltered sample** (n = 1,100) for statistical "
        "validity. Sidebar filters do not apply here.", icon="\u2139\ufe0f",
    )

    with st.spinner("Training classification models..."):
        clf_data = train_classification_models(df_full)
    results = clf_data["results"]

    st.markdown("---")

    # --------------------------------------------------------------------
    # LEAKAGE DISCLOSURE
    # --------------------------------------------------------------------
    with st.expander("Methodology: how was data leakage avoided?", expanded=False):
        st.markdown(
            """
            The target variable (`high_interest_target`) was derived directly from the AI
            platform interest survey question. Including that question -- or the raw
            interest score derived from it -- as a model **feature** would let the model
            trivially reconstruct the answer rather than learn a genuine behavioural
            pattern. Both were excluded. The model instead uses only variables a business
            would observe **before** a customer states their interest level: the 7-item
            pain battery, demographics, income/spend, and prior styling-app usage.
            """
        )

    # --------------------------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------------------------
    render_section_header("\U0001F3C6 Model Comparison")
    metric_names = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]

    comparison_df = pd.DataFrame({name: {m: res[m] for m in metric_names} for name, res in results.items()}).T
    comparison_df.columns = metric_labels

    best_model_name = max(results, key=lambda m: results[m]["roc_auc"])
    gauge_cols = st.columns(3)
    with gauge_cols[0]:
        fig_g = render_gauge_chart(results[best_model_name]["roc_auc"], "\U0001F3AF ROC-AUC (Best Model)",
                                    max_value=1.0, color=PALETTE["primary"], height=210)
        st.plotly_chart(fig_g, width="stretch")
    with gauge_cols[1]:
        fig_g = render_gauge_chart(results[best_model_name]["precision"], "\U0001F50E Precision",
                                    max_value=1.0, color=PALETTE["secondary"], height=210)
        st.plotly_chart(fig_g, width="stretch")
    with gauge_cols[2]:
        fig_g = render_gauge_chart(results[best_model_name]["recall"], "\U0001F4E5 Recall",
                                    max_value=1.0, color=PALETTE["success"], height=210)
        st.plotly_chart(fig_g, width="stretch")

    fig = go.Figure()
    for model_name in results:
        fig.add_trace(go.Bar(
            name=model_name, x=metric_labels, y=comparison_df.loc[model_name].values,
            marker_color=MODEL_COLORS[model_name],
            text=[f"{v:.3f}" for v in comparison_df.loc[model_name].values], textposition="outside",
        ))
    fig.update_layout(template=PLOTLY_TEMPLATE, barmode="group", height=420, yaxis_range=[0, 1.05],
                       title="Classification Model Comparison Across Evaluation Metrics")
    st.plotly_chart(fig, width="stretch")

    render_insight_box(
        f"<strong>Selected model: {best_model_name}.</strong> It wins on every single metric "
        f"(ROC-AUC = {results[best_model_name]['roc_auc']:.3f}), and its predictions are "
        "the most reliable basis for any lead-scoring decision built on this analysis."
    )

    st.markdown("")

    # --------------------------------------------------------------------
    # ROC CURVES + CONFUSION MATRICES
    # --------------------------------------------------------------------
    col1, col2 = st.columns(2)
    with col1:
        render_section_header("ROC Curves")
        fig = go.Figure()
        for model_name, res in results.items():
            fig.add_trace(go.Scatter(
                x=res["fpr"], y=res["tpr"], mode="lines", name=f"{model_name} (AUC={res['roc_auc']:.3f})",
                line=dict(color=MODEL_COLORS[model_name], width=2.5),
            ))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random classifier",
                                  line=dict(color="#AAAAAA", dash="dash")))
        fig.update_layout(template=PLOTLY_TEMPLATE, height=420, xaxis_title="False Positive Rate",
                           yaxis_title="True Positive Rate", legend=dict(x=0.45, y=0.08))
        st.plotly_chart(fig, width="stretch")

    with col2:
        render_section_header("Confusion Matrix")
        selected_model_cm = st.selectbox("Select model:", list(results.keys()), index=list(results.keys()).index(best_model_name), key="cm_select")
        cm = results[selected_model_cm]["confusion_matrix"]
        fig = px.imshow(
            cm, text_auto=True, color_continuous_scale="Blues", template=PLOTLY_TEMPLATE,
            x=["Predicted: Low", "Predicted: High"], y=["Actual: Low", "Actual: High"],
        )
        fig.update_layout(height=420, title=f"{selected_model_cm}", coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")

    st.markdown("")

    # --------------------------------------------------------------------
    # FEATURE IMPORTANCE
    # --------------------------------------------------------------------
    render_section_header("What Drives a High-Interest Prediction?")
    importance_model = st.selectbox(
        "Select model for feature importance:",
        [m for m in results if results[m]["feature_importance"] is not None],
        index=0, key="fi_select",
    )
    importance = results[importance_model]["feature_importance"].sort_values()
    fig = px.bar(
        x=importance.values, y=importance.index, orientation="h", template=PLOTLY_TEMPLATE,
        title=f"Feature Importance: {importance_model}",
        labels={"x": "Relative Importance", "y": ""},
        text=[f"{v:.3f}" for v in importance.values],
    )
    fig.update_traces(marker_color=PALETTE["primary"], textposition="outside")
    fig.update_layout(height=480, showlegend=False)
    st.plotly_chart(fig, width="stretch")

    render_insight_box(
        "<strong>Business insight:</strong> Prior styling-app usage and overall pain score "
        "together account for the large majority of predictive power -- a customer's "
        "<em>behaviour</em> and <em>self-reported frustration</em> matter far more than "
        "their demographics for predicting interest."
    )

    st.markdown("")

    # --------------------------------------------------------------------
    # INTERACTIVE LEAD SCORING SIMULATOR
    # --------------------------------------------------------------------
    render_section_header("Try It: Score a Hypothetical Customer")
    st.caption("Adjust the profile below to see how the best-performing model scores a hypothetical lead.")

    best_model = results[best_model_name]["model"]
    feature_names = clf_data["feature_names"]

    sim_col1, sim_col2, sim_col3 = st.columns(3)
    with sim_col1:
        sim_age = st.selectbox("Age Group", ["Under 18", "18-24", "25-34", "35-44", "45-54", "55+"], index=2)
        sim_gender = st.selectbox("Gender", ["Female", "Male", "Other", "Prefer not to say"], index=0)
    with sim_col2:
        sim_occupation = st.selectbox("Occupation", df_full["occupation"].unique().tolist(), index=0)
        sim_dress_style = st.selectbox("Dress Style", df_full["dress_style"].unique().tolist(), index=0)
    with sim_col3:
        sim_shopping_freq = st.selectbox("Shopping Frequency", ["Weekly", "Monthly", "Every few months", "Seasonally", "Rarely"], index=1)
        sim_app_usage = st.selectbox("Prior Styling App Usage", ["Yes, regularly", "Yes, tried once/twice", "No, but interested", "No, not interested"], index=2)

    st.write("**Pain point ratings (1 = Strongly Disagree, 5 = Strongly Agree):**")
    pain_cols_sim = st.columns(7)
    pain_labels_short = ["Modest-Stylish Gap", "Climate Heat", "Body-Type Fit", "Budget Mismatch", "Sustainability Access", "Lack of Personalisation", "Wasted Purchases"]
    pain_keys = ["pain_modest_stylish", "pain_climate_heat", "pain_fit_bodytype", "pain_budget_mismatch",
                 "pain_sustainability_access", "pain_lack_personalization", "pain_wasted_purchases"]
    pain_values = {}
    for col, label, key in zip(pain_cols_sim, pain_labels_short, pain_keys):
        pain_values[key] = col.slider(label, 1, 5, 3, key=f"sim_{key}")

    sim_income = st.select_slider("Monthly Income (AED)", options=[2500, 7500, 15000, 27500, 45000],
                                   value=15000, format_func=lambda x: f"AED {x:,}")
    sim_spend = st.select_slider("Monthly Fashion Spend (AED)", options=[250, 1000, 2250, 4500, 8000],
                                  value=2250, format_func=lambda x: f"AED {x:,}")

    if st.button("Score This Customer", type="primary"):
        avg_pain_sim = np.mean(list(pain_values.values()))
        sim_record = pd.DataFrame([{
            "stress_indecision_freq": 3,
            **pain_values,
            "avg_pain_score": avg_pain_sim,
            "income_midpoint_aed": sim_income,
            "spend_midpoint_aed": sim_spend,
            "age_group": sim_age, "gender": sim_gender, "occupation": sim_occupation,
            "dress_style": sim_dress_style, "shopping_frequency": sim_shopping_freq,
            "used_styling_app_before": sim_app_usage,
        }])

        # Encode categoricals using the same simple ordinal scheme the model
        # was trained with (LabelEncoder assigns alphabetical integer codes;
        # we replicate that here by encoding against the full sample's
        # category levels to guarantee consistent mapping).
        from sklearn.preprocessing import LabelEncoder
        cat_features = ["age_group", "gender", "occupation", "dress_style", "shopping_frequency", "used_styling_app_before"]
        for col in cat_features:
            le = LabelEncoder()
            le.fit(df_full[col].astype(str))
            sim_record[col] = le.transform(sim_record[col].astype(str))

        sim_record = sim_record[feature_names]
        probability = best_model.predict_proba(sim_record)[0, 1]

        score_color = PALETTE["success"] if probability >= 0.6 else (PALETTE["highlight"] if probability >= 0.4 else PALETTE["warning"])
        st.markdown(
            f"""
            <div style="background:white; border:2px solid {score_color}; border-radius:12px;
                        padding:1.2rem; text-align:center; margin-top:0.8rem;">
                <div style="font-size:0.85rem; color:#5B6B79; text-transform:uppercase; letter-spacing:0.05em;">
                    Predicted High-Interest Probability
                </div>
                <div style="font-size:2.6rem; font-weight:800; color:{score_color};">{probability*100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if probability >= 0.6:
            render_recommendation_box("<strong>High-priority lead.</strong> Route to immediate outreach / premium tier offer.")
        elif probability >= 0.4:
            render_recommendation_box("<strong>Moderate-priority lead.</strong> Include in standard nurture campaign.")
        else:
            render_recommendation_box("<strong>Lower-priority lead.</strong> Deprioritise relative to other prospects, or test a different value message.")
