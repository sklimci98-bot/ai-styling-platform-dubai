"""
================================================================================
Page 7: Customer Segmentation (K-Means Clustering)
================================================================================
Discovers 4 customer segments using K-Means on behavioural/pain-point/
financial variables, deliberately excluding the predefined persona label.
Includes elbow method, silhouette analysis, an interactive 3D PCA cluster
view, a pain-point radar profile, and the full business summary table.

NOTE: Like Classification/Regression, clustering trains on the full
unfiltered sample for statistical validity.
================================================================================
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.ml_models import run_clustering_pipeline
from utils.styling import CLUSTER_BUSINESS_NAMES, CLUSTER_COLORS, PLOTLY_TEMPLATE, render_insight_box, render_recommendation_box, render_section_header

PAIN_RADAR_LABELS = {
    "pain_modest_stylish": "Modest-Stylish Gap",
    "pain_climate_heat": "Climate Heat",
    "pain_fit_bodytype": "Body-Type Fit",
    "pain_budget_mismatch": "Budget Mismatch",
    "pain_sustainability_access": "Sustainability Access",
    "pain_lack_personalization": "Lack of Personalisation",
    "pain_wasted_purchases": "Wasted Purchases",
}

CLUSTER_SUMMARY_TABLE = pd.DataFrame([
    {
        "Cluster": "Budget-Conscious Trend Seekers", "Size": "21.5%",
        "Customer Characteristics": "Young, high spenders, low platform interest, regret-prone purchases",
        "Business Opportunity": "Low -- hard to convert; churn risk even if acquired",
        "Marketing Strategy": "Lead with 'stop wasting money', not 'get styled'",
        "Product Recommendation": "Wardrobe/closet tracking to reduce impulse-buy regret",
    },
    {
        "Cluster": "Value-Driven Modest Shoppers", "Size": "30.0%",
        "Customer Characteristics": "Largest segment, low income, highest pain, strong interest",
        "Business Opportunity": "High volume, low margin -- the mass-market core",
        "Marketing Strategy": "Affordable entry tier; modest + budget messaging; word-of-mouth",
        "Product Recommendation": "Budget filters + modesty customization as flagship MVP pair",
    },
    {
        "Cluster": "Climate-Stressed Pragmatists", "Size": "26.4%",
        "Customer Characteristics": "Single clear pain point, moderate spend, strong interest",
        "Business Opportunity": "Medium-high -- easy single-feature win",
        "Marketing Strategy": "\"Beat the Dubai heat\" campaign; practical, function-first",
        "Product Recommendation": "Climate-smart suggestion engine as core hero feature",
    },
    {
        "Cluster": "Premium Sustainability Champions", "Size": "22.2%",
        "Customer Characteristics": "Smallest, highest income, highest WTP, highest interest",
        "Business Opportunity": "Highest per-customer value -- premium tier candidate",
        "Marketing Strategy": "Premium positioning; sustainability credentials; curated brands",
        "Product Recommendation": "Premium tier: sustainable brand recs + occasion planning",
    },
])


GENERIC_CLUSTER_COLORS = ["#1B4965", "#5FA8D3", "#81B29A", "#F2CC8F", "#E07A5F", "#8D99AE", "#BEE9E8", "#3D5A80", "#98C1D9", "#EE6C4D"]


def _get_cluster_name(cluster_id: int, k: int) -> str:
    """Return the curated business name for a cluster if k=4 (the validated
    segmentation), otherwise a generic 'Cluster N' label -- since the
    business names and CLUSTER_SUMMARY_TABLE narrative were derived
    specifically from the k=4 analysis and do not transfer to other k values.

    Args:
        cluster_id: The numeric cluster label (0-indexed).
        k: The currently selected number of clusters.

    Returns:
        A business-friendly name (k=4) or a generic numbered label (other k).
    """
    if k == 4:
        return CLUSTER_BUSINESS_NAMES[cluster_id]
    return f"Cluster {cluster_id}"


def _get_cluster_color(cluster_id: int, k: int) -> str:
    """Return the curated colour for a cluster if k=4, otherwise a colour
    from the generic palette cycle.

    Args:
        cluster_id: The numeric cluster label (0-indexed).
        k: The currently selected number of clusters.

    Returns:
        A hex colour string.
    """
    if k == 4:
        return CLUSTER_COLORS[cluster_id]
    return GENERIC_CLUSTER_COLORS[cluster_id % len(GENERIC_CLUSTER_COLORS)]


def render(df_full: pd.DataFrame) -> None:
    """Render the Customer Segmentation page.

    Args:
        df_full: The complete, unfiltered survey DataFrame.
    """
    st.title("\U0001F9E9 Customer Segmentation")
    st.markdown(
        "Without using any predefined label, can K-Means discover meaningful customer "
        "segments purely from behaviour, pain points, and financial variables?"
    )
    st.info(
        "Clustering trains on the **full, unfiltered sample** (n = 1,100) for statistical "
        "validity. Sidebar filters do not apply here.", icon="\u2139\ufe0f",
    )

    render_section_header("\U0001F39B\ufe0f Try It Yourself: Pick Your Own k")
    selected_k = st.slider(
        "Number of clusters (k)", min_value=2, max_value=10, value=4, step=1,
        help="Drag to re-fit K-Means live with a different number of clusters and watch every chart below update.",
    )
    if selected_k != 4:
        st.warning(
            f"You've selected k={selected_k}. The curated business names, colours, and the "
            "go-to-market summary table below were derived specifically from the validated "
            "k=4 analysis (see the explanation under 'Choosing the Number of Clusters') and "
            "do not carry over to other k values. Charts will still update correctly using "
            "generic cluster labels, but the business narrative is only meaningful at k=4.",
            icon="\u26A0\ufe0f",
        )

    with st.spinner("Running clustering pipeline..."):
        cluster_data = run_clustering_pipeline(df_full, chosen_k=selected_k)

    st.markdown("---")

    # --------------------------------------------------------------------
    # CHOOSING K
    # --------------------------------------------------------------------
    render_section_header("\U0001F4D0 Choosing the Number of Clusters")
    col1, col2 = st.columns(2)

    with col1:
        elbow_df = cluster_data["elbow_df"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=elbow_df["k"], y=elbow_df["inertia"], mode="lines+markers",
                                  line=dict(color="#1B4965", width=2.5), marker=dict(size=8), name="Inertia"))
        chosen_row = elbow_df[elbow_df["k"] == cluster_data["chosen_k"]]
        fig.add_trace(go.Scatter(x=chosen_row["k"], y=chosen_row["inertia"], mode="markers",
                                  marker=dict(size=16, color="#E07A5F"), name=f"Chosen k={cluster_data['chosen_k']}"))
        fig.update_layout(template=PLOTLY_TEMPLATE, height=380, title="Elbow Method",
                           xaxis_title="Number of Clusters (k)", yaxis_title="Inertia")
        st.plotly_chart(fig, width="stretch")

    with col2:
        sil_df = cluster_data["silhouette_df"]
        colors = ["#E07A5F" if k == cluster_data["chosen_k"] else "#5FA8D3" for k in sil_df["k"]]
        fig = px.bar(x=sil_df["k"], y=sil_df["silhouette_score"], template=PLOTLY_TEMPLATE,
                     title="Silhouette Score by k", labels={"x": "Number of Clusters (k)", "y": "Mean Silhouette Score"},
                     text=[f"{v:.3f}" for v in sil_df["silhouette_score"]])
        fig.update_traces(marker_color=colors, textposition="outside")
        fig.update_layout(height=380, showlegend=False)
        st.plotly_chart(fig, width="stretch")

    render_insight_box(
        "<strong>Why k = 4, even though k = 2 scores higher on silhouette:</strong> "
        "k = 2 is statistically cleanest but commercially useless (just 'high-pain' vs. "
        "'low-pain'). The elbow curve clearly flattens after k = 4, and -- critically -- "
        "when these blind clusters are cross-checked against the original persona labels "
        "(never used in clustering), 3 of 4 clusters match their corresponding persona at "
        "92%+ purity. That is strong independent evidence that 4 is the real number of "
        "underlying groups, not a forced choice."
    )

    st.markdown("")

    # --------------------------------------------------------------------
    # 3D CLUSTER VISUALIZATION
    # --------------------------------------------------------------------
    render_section_header("\U0001F300 Customer Segments in 3D")
    st.caption(
        "Why 3D here: with 12 clustering variables compressed down to just 2 principal "
        "components, nearly 30% of the original variance is lost off-screen. Adding a "
        "third component recovers meaningfully more structure and makes the separation "
        "between segments easier to see and rotate around -- this is not decoration, it "
        "directly improves how clearly the 4 segments can be told apart."
    )

    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from utils.ml_models import CLUSTERING_FEATURES

    X_raw = df_full[CLUSTERING_FEATURES].copy()
    X_scaled = StandardScaler().fit_transform(X_raw)
    pca_3d = PCA(n_components=3, random_state=42)
    coords_3d = pca_3d.fit_transform(X_scaled)

    unique_cluster_ids = sorted(set(cluster_data["labels"]))
    plot_df = pd.DataFrame(coords_3d, columns=["PC1", "PC2", "PC3"])
    plot_df["Cluster"] = [_get_cluster_name(c, selected_k) for c in cluster_data["labels"]]

    fig = px.scatter_3d(
        plot_df, x="PC1", y="PC2", z="PC3", color="Cluster",
        color_discrete_map={_get_cluster_name(cid, selected_k): _get_cluster_color(cid, selected_k)
                             for cid in unique_cluster_ids},
        opacity=0.65, template=PLOTLY_TEMPLATE,
        title=f"3D PCA Projection of Customer Segments (k={selected_k}, Discovered Without Predefined Labels)",
    )
    fig.update_traces(marker=dict(size=4))
    fig.update_layout(height=650, scene=dict(
        xaxis_title=f"PC1 ({pca_3d.explained_variance_ratio_[0]*100:.1f}%)",
        yaxis_title=f"PC2 ({pca_3d.explained_variance_ratio_[1]*100:.1f}%)",
        zaxis_title=f"PC3 ({pca_3d.explained_variance_ratio_[2]*100:.1f}%)",
    ))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Together, these 3 components explain {pca_3d.explained_variance_ratio_.sum()*100:.1f}% of total variance (vs. {(cluster_data['pca_explained_variance'].sum())*100:.1f}% in the 2D version).")

    st.markdown("")

    # --------------------------------------------------------------------
    # PAIN POINT RADAR PROFILE
    # --------------------------------------------------------------------
    render_section_header("\U0001F578\ufe0f Pain Point Profile by Segment")
    profile = cluster_data["cluster_profile"]

    fig = go.Figure()
    for cluster_id in profile.index:
        values = profile.loc[cluster_id, list(PAIN_RADAR_LABELS.keys())].tolist()
        values += values[:1]
        labels = list(PAIN_RADAR_LABELS.values()) + [list(PAIN_RADAR_LABELS.values())[0]]
        fig.add_trace(go.Scatterpolar(
            r=values, theta=labels, fill="toself", name=_get_cluster_name(cluster_id, selected_k),
            line_color=_get_cluster_color(cluster_id, selected_k), opacity=0.75,
        ))
    fig.update_layout(
        template=PLOTLY_TEMPLATE, height=550, polar=dict(radialaxis=dict(visible=True, range=[1, 5])),
        title="Pain Point Severity by Customer Segment", legend=dict(orientation="h", y=-0.15),
    )
    st.plotly_chart(fig, width="stretch")

    st.markdown("")

    # --------------------------------------------------------------------
    # CLUSTER DEEP DIVE (selectable)
    # --------------------------------------------------------------------
    render_section_header("\U0001F50E Segment Deep Dive")

    df_with_clusters = df_full.copy()
    df_with_clusters["cluster"] = cluster_data["labels"]
    available_ids = sorted(df_with_clusters["cluster"].unique())
    display_names = [_get_cluster_name(cid, selected_k) for cid in available_ids]

    selected_cluster_name = st.selectbox("Select a segment to explore:", display_names)
    selected_cluster_id = available_ids[display_names.index(selected_cluster_name)]
    cluster_subset = df_with_clusters[df_with_clusters["cluster"] == selected_cluster_id]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Segment Size", f"{len(cluster_subset):,} ({len(cluster_subset)/len(df_full)*100:.1f}%)")
    m2.metric("Avg. Interest Score", f"{cluster_subset['interest_score_raw'].mean():.1f} / 100")
    m3.metric("Avg. Willingness to Pay", f"AED {cluster_subset['wtp_midpoint_aed'].mean():.0f}/mo")
    m4.metric("High-Interest Rate", f"{cluster_subset['high_interest_target'].mean()*100:.1f}%")

    if selected_k == 4:
        row = CLUSTER_SUMMARY_TABLE[CLUSTER_SUMMARY_TABLE["Cluster"] == selected_cluster_name].iloc[0]
        render_recommendation_box(
            f"<strong>{row['Cluster']}:</strong> {row['Customer Characteristics']}.<br>"
            f"<strong>Opportunity:</strong> {row['Business Opportunity']}.<br>"
            f"<strong>Strategy:</strong> {row['Marketing Strategy']}.<br>"
            f"<strong>Product focus:</strong> {row['Product Recommendation']}."
        )
    else:
        st.caption(
            f"Live metrics for this k={selected_k} cluster are shown above. The curated "
            "business narrative (opportunity, strategy, product focus) is only available "
            "at k=4 -- switch the slider back to 4 to see the full go-to-market summary."
        )

    st.markdown("")

    # --------------------------------------------------------------------
    # FULL SUMMARY TABLE (only meaningful at the validated k=4)
    # --------------------------------------------------------------------
    if selected_k == 4:
        render_section_header("\U0001F4CB Full Segment Summary")
        st.dataframe(CLUSTER_SUMMARY_TABLE, hide_index=True, width="stretch")

        col1, col2 = st.columns(2)
        with col1:
            render_recommendation_box(
                "<strong>\U0001F3AF Target first: Value-Driven Modest Shoppers.</strong> Largest segment "
                "(30%), highest unmet pain, strong latent interest (68.8%) -- the clearest case "
                "of acute, validated demand at scale, and the fastest path to a user base."
            )
        with col2:
            render_recommendation_box(
                "<strong>\U0001F48E Highest potential: Premium Sustainability Champions.</strong> Smallest "
                "segment (22.2%) but highest interest rate (77.9%) and 3x the willingness-to-pay "
                "of the lowest segment -- revenue potential is size &times; conversion &times; price, "
                "and this segment wins on the latter two by a wide margin."
            )
    else:
        render_section_header("\U0001F4CB Full Segment Summary")
        st.info(
            f"The go-to-market summary table is calibrated specifically to the validated "
            f"k=4 segmentation. At k={selected_k}, use the Elbow Method and Silhouette Score "
            "charts above, plus the Segment Deep Dive metrics, to explore this alternative "
            "clustering -- then switch back to k=4 for the full business narrative.",
            icon="\U0001F4A1",
        )
