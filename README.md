# Dubai AI Styling Platform -- Business Analytics Dashboard

An interactive Streamlit business intelligence dashboard presenting the
complete analytics workflow for an AI-powered styling platform concept
targeting the Dubai market: from raw survey data through descriptive,
diagnostic, predictive, and prescriptive analysis, to a final go-to-market
recommendation.

This dashboard is the final deliverable of a multi-stage Individual
Applied Project-Based Learning (IAPBL) analysis. It consolidates every
prior analytical stage into one live, filterable, explorable application.

---

## What's Inside

| Page | What It Answers |
|---|---|
| **Business Overview** | What's the business idea, and is there validated demand? |
| **Dataset Overview** | How clean and trustworthy is the underlying data? |
| **Descriptive Analytics** | What does the market look like today? |
| **Diagnostic Analytics** | Why do customers behave the way they do? (correlation, chi-square, ANOVA) |
| **Classification** | Can we predict which customers are high-interest prospects? |
| **Regression** | Can we predict how much a customer will spend? |
| **Customer Segmentation** | What natural customer groups exist, discovered independently via K-Means? |
| **Association Rule Mining** | Which product features should be bundled together? |
| **Insights & Recommendations** | The complete synthesis: go-to-market strategy and product roadmap. |

---

## Visual & Interactive Highlights

- **Emoji-coded navigation and section headers** throughout, for quick visual scanning
- **Delta-styled KPI cards** with icons and colour-coded context on every page
- **Sunburst drill-down** (Persona -> AI Interest Level) on Business Overview
- **Waterfall funnel chart** showing genuine interest narrowing (with willingness-to-pay
  shown separately, since it's an independent survey question, not a funnel subset --
  see in-code comments for why this distinction matters)
- **Treemap** of feature demand on Descriptive Analytics
- **Violin plots** showing full spend distribution shape by persona
- **Sankey diagram** tracing customer flow: Persona -> Pain Level -> AI Interest, on
  Diagnostic Analytics
- **Gauge charts** for model performance (ROC-AUC, Precision, Recall, R-squared, MAE,
  RMSE) on Classification and Regression
- **Interactive K-Means slider** on Customer Segmentation -- drag k from 2 to 10 and
  watch the PCA projection, pain-point radar, and cluster profile re-fit live. The
  curated business names and the go-to-market summary table are calibrated specifically
  to the validated k=4 result and display a generic "Cluster N" fallback at any other k,
  rather than presenting unvalidated business narratives.
- **3D PCA cluster visualisation** for clearer segment separation than the 2D equivalent

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## Project Structure

**Note:** the page modules live in a folder named `app_pages/`, not `pages/`.
This is intentional -- Streamlit automatically treats any folder literally
named `pages` as its built-in multipage-app feature, which would generate
broken auto-routes (e.g. `/dataset_overview`) on top of this app's own
custom sidebar navigation, causing pages to render blank when clicked. Using
`app_pages/` avoids that conflict entirely.

```
dubai_styling_dashboard/
├── app.py                          # Main entry point: page config, sidebar, routing
├── requirements.txt                # Python dependencies (pinned versions)
├── README.md                       # This file
├── .streamlit/
│   └── config.toml                 # Theme and server configuration
├── data/
│   └── dubai_ai_styling_survey_synthetic.csv   # Source dataset (n=1,100)
├── assets/
│   ├── README.md                   # Notes on asset usage (charts are generated live, not stored as static images)
│   └── charts/                     # Reserved for future static exports
├── utils/
│   ├── __init__.py
│   ├── data_loader.py               # Cached data loading, bracket-to-midpoint mapping, filters
│   ├── ml_models.py                  # Cached classification/regression/clustering/ARM pipelines
│   └── styling.py                   # Shared colour palette, CSS, Plotly theme, KPI/insight card helpers
└── app_pages/
    ├── __init__.py
    ├── _1_business_overview.py
    ├── _2_dataset_overview.py
    ├── _3_descriptive_analytics.py
    ├── _4_diagnostic_analytics.py
    ├── _5_classification.py
    ├── _6_regression.py
    ├── _7_segmentation.py
    ├── _8_association_rules.py
    └── _9_insights_recommendations.py
```

---

## Design Notes

**Global filters vs. fixed-sample modelling.** The sidebar filters (age,
gender, dress style, income) apply live to the Business Overview, Dataset
Overview, Descriptive Analytics, and Diagnostic Analytics pages. The
Classification, Regression, and Customer Segmentation pages intentionally
train on the **full, unfiltered sample** for statistical validity --
silently retraining a model on a tiny filtered subset would produce
misleading metrics. This is stated explicitly on each of those pages.

**Caching.** Data loading (`st.cache_data`) and model training
(`st.cache_resource`) are both cached, so switching between pages does not
retrain models or reprocess the dataset repeatedly -- only on first load
per session.

**Proxy variables.** Several requested business metrics (shopping channels,
sustainability preference, climate concern, subscription interest) were not
directly captured in the original questionnaire. Wherever a chart uses a
proxy variable instead, this is explicitly flagged in the app with a
highlighted note explaining the substitution and why it's an appropriate
stand-in.

**No data leakage.** The classification target (`high_interest_target`)
and the regression target (`spend_midpoint_aed`) both exclude any feature
that was used to derive them, so the reported model performance reflects
genuine predictive signal, not circular reasoning.

**Clustering independence.** The `persona_latent` column (the original
synthetic segmentation label) is deliberately excluded from the clustering
feature set. The 4 segments shown on the Customer Segmentation page are
discovered blind and then cross-validated against the original labels only
as a sanity check, not used to inform the clustering itself.

---

## Data Source

`data/dubai_ai_styling_survey_synthetic.csv` -- a synthetic dataset of
1,100 respondents, generated to mirror realistic response patterns
(including noise, skew, and outliers) to a primary research questionnaire
on fashion styling needs in Dubai.

---

## Tech Stack

- **Streamlit** -- application framework
- **Plotly** -- all interactive charts (2D and 3D)
- **scikit-learn** -- classification, regression, and clustering models
- **mlxtend** -- Apriori algorithm and association rule mining
- **pandas / numpy / scipy / statsmodels** -- data processing and statistics
