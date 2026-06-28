# Assets Folder

This folder is reserved for static visual assets (logo, favicon, exported
report images) that the dashboard or future extensions may use.

The dashboard's analytical charts are **not** stored here as static images.
Every chart in the application (Descriptive Analytics, Diagnostic Analytics,
Classification, Regression, Customer Segmentation, and Association Rule
Mining pages) is generated **live** with Plotly directly from the dataset,
so charts always reflect the current sidebar filters and remain fully
interactive (hover, zoom, pan, export-to-PNG via the chart's own toolbar).

If you want to export a chart as a static image for a slide deck or report,
use the camera icon in the top-right of any Plotly chart in the running app.

## charts/
Empty by design, kept for future use if you choose to cache pre-rendered
static chart exports (e.g. for PDF report generation) -- not required for
the dashboard to function.
