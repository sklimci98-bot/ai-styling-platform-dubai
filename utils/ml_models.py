"""
================================================================================
Dubai AI Styling Platform -- Analytics Dashboard
Machine Learning Models Module
================================================================================
Wraps the Stage 2 (Classification, Regression) and Stage 3 (Clustering, ARM)
modelling logic in Streamlit's caching layer, so models are trained once per
session rather than on every widget interaction. All modelling choices
(feature sets, leakage exclusions, hyperparameter grids) are carried over
unchanged from the validated Stage 2-3 analysis for full project continuity.
================================================================================
"""

import warnings

import numpy as np
import pandas as pd
import streamlit as st
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

# ------------------------------------------------------------------------------
# CLASSIFICATION (Stage 2, Part B) -- leakage-free feature set
# ------------------------------------------------------------------------------

CLASSIFICATION_NUMERIC_FEATURES = [
    "stress_indecision_freq", "pain_modest_stylish", "pain_climate_heat",
    "pain_fit_bodytype", "pain_budget_mismatch", "pain_sustainability_access",
    "pain_lack_personalization", "pain_wasted_purchases", "avg_pain_score",
    "income_midpoint_aed", "spend_midpoint_aed",
]
CLASSIFICATION_CATEGORICAL_FEATURES = [
    "age_group", "gender", "occupation", "dress_style",
    "shopping_frequency", "used_styling_app_before",
]
CLASSIFICATION_TARGET = "high_interest_target"


@st.cache_resource(show_spinner=False)
def train_classification_models(df: pd.DataFrame) -> dict:
    """Train and evaluate Decision Tree, Random Forest, and Gradient
    Boosting classifiers predicting high-interest customers. Note: this
    uses fixed, previously-tuned hyperparameters (carried over from the
    Stage 2 GridSearchCV results) rather than re-running the full grid
    search inside the dashboard, to keep the app responsive.

    Args:
        df: The full survey DataFrame with midpoint columns attached.

    Returns:
        A dictionary containing fitted models, test data, predictions,
        evaluation metrics, and feature importances.
    """
    X = df[CLASSIFICATION_NUMERIC_FEATURES + CLASSIFICATION_CATEGORICAL_FEATURES].copy()
    y = df[CLASSIFICATION_TARGET].copy()

    encoders = {}
    for col in CLASSIFICATION_CATEGORICAL_FEATURES:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=None, min_samples_leaf=10, criterion="gini", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=None, min_samples_leaf=2, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.1, max_depth=2, random_state=RANDOM_STATE
        ),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)

        results[name] = {
            "model": model,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "fpr": fpr,
            "tpr": tpr,
            "feature_importance": (
                pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
                if hasattr(model, "feature_importances_") else None
            ),
        }

    return {
        "results": results,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": X.columns.tolist(),
    }


# ------------------------------------------------------------------------------
# REGRESSION (Stage 2, Part C)
# ------------------------------------------------------------------------------

REGRESSION_NUMERIC_FEATURES = [
    "stress_indecision_freq", "pain_modest_stylish", "pain_climate_heat",
    "pain_fit_bodytype", "pain_budget_mismatch", "pain_sustainability_access",
    "pain_lack_personalization", "pain_wasted_purchases", "avg_pain_score",
    "income_midpoint_aed",
]
REGRESSION_CATEGORICAL_FEATURES = [
    "age_group", "gender", "occupation", "dress_style",
    "shopping_frequency", "used_styling_app_before",
]
REGRESSION_TARGET = "spend_midpoint_aed"


@st.cache_resource(show_spinner=False)
def train_regression_models(df: pd.DataFrame) -> dict:
    """Train and evaluate Linear Regression, Random Forest, and Gradient
    Boosting regressors predicting monthly fashion spending (bracket
    midpoint AED). Hyperparameters carried over from Stage 2's tuned results.

    Args:
        df: The full survey DataFrame with midpoint columns attached.

    Returns:
        A dictionary containing fitted models, test data, predictions,
        evaluation metrics, and feature importances.
    """
    X = df[REGRESSION_NUMERIC_FEATURES + REGRESSION_CATEGORICAL_FEATURES].copy()
    y = df[REGRESSION_TARGET].copy()

    encoders = {}
    for col in REGRESSION_CATEGORICAL_FEATURES:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=4, min_samples_leaf=2, random_state=RANDOM_STATE
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.05, max_depth=2, random_state=RANDOM_STATE
        ),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        results[name] = {
            "model": model,
            "y_pred": y_pred,
            "mae": mean_absolute_error(y_test, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
            "r2": r2_score(y_test, y_pred),
            "feature_importance": (
                pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
                if hasattr(model, "feature_importances_") else None
            ),
        }

    return {
        "results": results,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": X.columns.tolist(),
    }


# ------------------------------------------------------------------------------
# CLUSTERING (Stage 3, Part A) -- persona_latent deliberately excluded
# ------------------------------------------------------------------------------

CLUSTERING_FEATURES = [
    "stress_indecision_freq", "pain_modest_stylish", "pain_climate_heat",
    "pain_fit_bodytype", "pain_budget_mismatch", "pain_sustainability_access",
    "pain_lack_personalization", "pain_wasted_purchases",
    "ai_platform_interest_likert", "income_midpoint_aed",
    "spend_midpoint_aed", "wtp_midpoint_aed",
]


@st.cache_resource(show_spinner=False)
def run_clustering_pipeline(df: pd.DataFrame, k_range=tuple(range(2, 11)), chosen_k: int = 4) -> dict:
    """Run the full K-Means clustering pipeline: standardisation, elbow
    method across a range of k, silhouette scoring, final model fit at the
    chosen k, and a 2D PCA projection for visualisation.

    Args:
        df: The full survey DataFrame with midpoint columns attached.
        k_range: Range of k values to evaluate for elbow/silhouette analysis.
        chosen_k: The final number of clusters to fit.

    Returns:
        A dictionary with elbow/silhouette diagnostics, cluster labels,
        PCA coordinates, and per-cluster feature profiles.
    """
    from sklearn.metrics import silhouette_score

    X_raw = df[CLUSTERING_FEATURES].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    elbow_records, silhouette_records = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels_k = km.fit_predict(X_scaled)
        elbow_records.append({"k": k, "inertia": km.inertia_})
        silhouette_records.append({"k": k, "silhouette_score": silhouette_score(X_scaled, labels_k)})

    final_km = KMeans(n_clusters=chosen_k, random_state=RANDOM_STATE, n_init=10)
    final_labels = final_km.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca_coords = pca.fit_transform(X_scaled)

    profile_df = df[CLUSTERING_FEATURES].copy()
    profile_df["cluster"] = final_labels
    cluster_profile = profile_df.groupby("cluster").mean().round(2)
    cluster_profile["cluster_size"] = profile_df.groupby("cluster").size()
    cluster_profile["cluster_pct"] = (cluster_profile["cluster_size"] / len(profile_df) * 100).round(1)

    return {
        "elbow_df": pd.DataFrame(elbow_records),
        "silhouette_df": pd.DataFrame(silhouette_records),
        "labels": final_labels,
        "pca_coords": pca_coords,
        "pca_explained_variance": pca.explained_variance_ratio_,
        "cluster_profile": cluster_profile,
        "chosen_k": chosen_k,
    }


# ------------------------------------------------------------------------------
# ASSOCIATION RULE MINING (Stage 3, Part B)
# ------------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def run_arm_pipeline(df: pd.DataFrame, min_support: float = 0.05, min_confidence: float = 0.3) -> dict:
    """Run the full Association Rule Mining pipeline on the desired_features
    multi-select column: transaction encoding, Apriori frequent itemset
    mining, and rule generation.

    Args:
        df: The full survey DataFrame.
        min_support: Minimum support threshold for frequent itemsets.
        min_confidence: Minimum confidence threshold for generated rules.

    Returns:
        A dictionary with the encoded transaction matrix, frequent
        itemsets, and the full association rules table.
    """
    transactions = df["desired_features"].dropna().str.split("; ").tolist()

    encoder = TransactionEncoder()
    encoded_array = encoder.fit(transactions).transform(transactions)
    encoded_df = pd.DataFrame(encoded_array, columns=encoder.columns_)

    itemsets = apriori(encoded_df, min_support=min_support, use_colnames=True)
    itemsets["itemset_size"] = itemsets["itemsets"].apply(len)
    itemsets = itemsets.sort_values("support", ascending=False).reset_index(drop=True)

    rules = association_rules(itemsets, metric="confidence", min_threshold=min_confidence)
    rules["antecedents_str"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
    rules["consequents_str"] = rules["consequents"].apply(lambda x: ", ".join(sorted(x)))
    rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)

    return {
        "encoded_df": encoded_df,
        "itemsets": itemsets,
        "rules": rules,
    }


def get_deduped_top_rules(rules: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return the top-N rules by lift, keeping only one direction per
    unordered item pair (the direction with higher confidence).

    Args:
        rules: The full rules DataFrame from run_arm_pipeline().
        n: Number of top rules to return.

    Returns:
        A deduplicated, lift-sorted DataFrame of the top N rules.
    """
    display_cols = ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
    result = rules[display_cols].copy()
    result["pair_key"] = result.apply(
        lambda row: tuple(sorted([row["antecedents_str"], row["consequents_str"]])), axis=1
    )
    result = result.sort_values("confidence", ascending=False).drop_duplicates("pair_key")
    result = result.drop(columns="pair_key")
    return result.sort_values("lift", ascending=False).head(n).reset_index(drop=True)
