# python -m streamlit run app.py
# cd "C:\Users\HP\OneDrive\Desktop\wastewise-ai\wastewise-ai"
import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="WasteWise AI | Smart Food Analytics",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "database" / "wastewise.db"

# =====================================================
# CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #ffffff;
    color: #172033;
}

[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e5e7eb;
}

[data-testid="stSidebar"] * {
    color: #172033;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #172033 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: #f3f6f9;
    border-radius: 12px;
    padding: 10px 12px;
    margin-bottom: 5px;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e3eee6;
    padding: 20px 18px;
    border-radius: 18px;
    box-shadow: 0 5px 20px rgba(15, 65, 40, 0.055);
}

[data-testid="stMetricLabel"] {
    color: #64746a;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #103d2c;
    font-weight: 800;
}

h1, h2, h3, p, label {
    color: #172033;
    letter-spacing: -0.2px;
}

.hero h1, .hero p {
    color: #ffffff !important;
}

.hero {
    background: linear-gradient(120deg, #073d30, #13774a);
    color: white;
    border-radius: 24px;
    padding: 30px 32px;
    margin: 4px 0 24px 0;
    box-shadow: 0 12px 35px rgba(8, 65, 42, 0.15);
}

.hero h1 {
    color: white;
    font-size: 35px;
    margin-bottom: 8px;
}

.hero p {
    color: #d8f4e1;
    font-size: 15px;
    margin-bottom: 0;
}

.eyebrow {
    color: #a8edbd;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 2px;
    font-size: 11px;
}

.section-card {
    background: white;
    border: 1px solid #e3eee6;
    border-radius: 18px;
    padding: 20px;
    margin-bottom: 14px;
}

.insight {
    background: linear-gradient(120deg, #e8f8e9, #f8fff3);
    border: 1px solid #d2ebd4;
    border-radius: 18px;
    padding: 20px;
}

div[data-testid="stButton"] button {
    border-radius: 11px;
    font-weight: 600;
}

[data-testid="stDataFrame"] {
    border: 1px solid #e3eee6;
    border-radius: 12px;
}

footer {visibility: hidden;}
#MainMenu {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# =====================================================
# DATABASE
# =====================================================

@st.cache_data
def load_tables():
    if not DB_PATH.exists():
        return None

    with sqlite3.connect(DB_PATH) as conn:
        demand = pd.read_sql_query(
            "SELECT * FROM daily_demand", conn
        )
        forecasts = pd.read_sql_query(
            "SELECT * FROM demand_forecasts", conn
        )
        inventory = pd.read_sql_query(
            "SELECT * FROM inventory_simulations", conn
        )

    for frame in (demand, forecasts, inventory):
        if "dt" in frame.columns:
            frame["dt"] = pd.to_datetime(
                frame["dt"], errors="coerce"
            )

    return demand, forecasts, inventory


loaded = load_tables()

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:
    st.markdown("""
    <div style="padding:14px 4px 24px 4px;">
        <div style="font-size:42px;">🌱</div>
        <div style="font-size:25px;font-weight:800;">
            WasteWise AI
        </div>
        <div style="font-size:12px;color:#64748b;">
            PREDICT · OPTIMIZE · REDUCE
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "NAVIGATION",
        [
            "🏡  Dashboard",
            "📈  Demand Forecasting",
            "📦  Inventory Analysis",
            "🤖  Live Prediction",
            "🔎  Data Explorer",
            "📤  Smart Data Analyzer",
        ],
        label_visibility="visible",
    )

    st.divider()
    st.caption("AI-powered food demand analytics")
    st.caption("Built with Python · LightGBM · SQL")

# =====================================================
# DATABASE ERROR HANDLING
# =====================================================

if loaded is None:
    st.error(
        f"Database not found at: {DB_PATH}\n\n"
        "Check that database/wastewise.db exists."
    )
    st.stop()

demand, forecasts, inventory = loaded

required = {
    "demand": {"dt", "store_id", "product_id", "actual_demand"},
    "forecasts": {
        "dt", "store_id", "product_id",
        "model", "predicted_demand"
    },
    "inventory": {
        "dt", "store_id", "product_id", "model",
        "unmet_demand", "stockout_day"
    },
}

for name, frame in [
    ("demand", demand),
    ("forecasts", forecasts),
    ("inventory", inventory),
]:
    missing = required[name] - set(frame.columns)
    if missing:
        st.error(
            f"The {name} table is missing columns: "
            f"{', '.join(sorted(missing))}"
        )
        st.stop()

if demand.empty or forecasts.empty or inventory.empty:
    st.warning(
        "One or more database tables are empty. "
        "Run your data-loading scripts before using the dashboard."
    )
    st.stop()

# =====================================================
# FILTERS
# =====================================================

with st.sidebar:
    st.markdown("### 🎯 Quick filters")

    stores = sorted(demand["store_id"].dropna().unique().tolist())
    products = sorted(demand["product_id"].dropna().unique().tolist())

    selected_store = st.selectbox(
        "Store",
        ["All stores"] + stores,
        key="store_filter",
    )

    selected_product = st.selectbox(
        "Product",
        ["All products"] + products,
        key="product_filter",
    )

    date_values = demand["dt"].dropna()

    if not date_values.empty:
        min_date = date_values.min().date()
        max_date = date_values.max().date()

        date_range = st.date_input(
            "Date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
    else:
        date_range = None

def apply_filters(frame):
    result = frame.copy()

    if selected_store != "All stores":
        result = result[
            result["store_id"] == selected_store
        ]

    if selected_product != "All products":
        result = result[
            result["product_id"] == selected_product
        ]

    if date_range and len(date_range) == 2 and "dt" in result.columns:
        start, end = date_range
        result = result[
            result["dt"].dt.date.between(start, end)
        ]

    return result

filtered_demand = apply_filters(demand)
filtered_forecasts = apply_filters(forecasts)
filtered_inventory = apply_filters(inventory)

# =====================================================
# REUSABLE HELPERS
# =====================================================

def metric_value(frame, column):
    if frame.empty or column not in frame.columns:
        return 0.0
    return pd.to_numeric(
        frame[column], errors="coerce"
    ).fillna(0).sum()

def show_hero(title, subtitle):
    st.markdown(f"""
    <div class="hero">
        <div class="eyebrow">SMART FOOD ANALYTICS PLATFORM</div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)

def format_number(value):
    return f"{value:,.2f}"

# =====================================================
# PAGE 1 — DASHBOARD
# =====================================================

if page == "🏡  Dashboard":

    show_hero(
        "Smarter Inventory. Less Food Waste.",
        "Turn demand data into better forecasting and inventory decisions."
    )

    st.markdown("### 📊 Your performance at a glance")

    total_demand = metric_value(
        filtered_demand, "actual_demand"
    )
    total_unmet = metric_value(
        filtered_inventory, "unmet_demand"
    )
    stockout_days = metric_value(
        filtered_inventory, "stockout_day"
    )

    unmet_rate = (
        100 * total_unmet / total_demand
        if total_demand > 0 else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("🛒 Total Demand", format_number(total_demand))
    c2.metric("⚠️ Unmet Demand", format_number(total_unmet))
    c3.metric("📦 Stockout Days", f"{stockout_days:,.0f}")
    c4.metric("📉 Unmet Demand Rate", f"{unmet_rate:.2f}%")

    st.caption(
        "Demand values are normalized dataset values, not kilograms "
        "or currency. Stockout days are summed simulation records."
    )

    st.markdown("### 📈 Demand and inventory overview")

    left, right = st.columns([1.65, 1])

    with left:
        st.markdown("#### Daily actual demand")

        if not filtered_demand.empty:
            daily = (
                filtered_demand.groupby("dt")["actual_demand"]
                .sum()
                .sort_index()
            )
            st.line_chart(daily, height=300)
        else:
            st.info("No demand records match these filters.")

    with right:
        st.markdown("#### Unmet demand by store")

        if not filtered_inventory.empty:
            by_store = (
                filtered_inventory.groupby("store_id")["unmet_demand"]
                .sum()
                .sort_values(ascending=False)
                .head(8)
            )
            st.bar_chart(by_store, height=300)
        else:
            st.info("No inventory records match these filters.")

    st.markdown("### 💡 Key insights")

    i1, i2 = st.columns(2)

    with i1:
        st.markdown('<div class="insight">', unsafe_allow_html=True)
        st.markdown("**🌿 Inventory health**")
        st.write(
            f"Recorded unmet demand is {format_number(total_unmet)} "
            f"for the selected filters."
        )
        st.write(
            f"The unmet-demand-to-demand ratio is {unmet_rate:.2f}% "
            "where demand is positive."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with i2:
        st.markdown('<div class="insight">', unsafe_allow_html=True)
        st.markdown("**🤖 Forecasting coverage**")
        st.write(
            f"{filtered_forecasts['model'].nunique()} forecast model(s) "
            "are represented in the filtered dataset."
        )
        st.write(
            f"{len(filtered_forecasts):,} forecast records match "
            "the current filters."
        )
        st.markdown("</div>", unsafe_allow_html=True)

# =====================================================
# PAGE 2 — FORECASTING
# =====================================================

elif page == "📈  Demand Forecasting":

    show_hero(
        "Demand Forecasting",
        "Compare model predictions with recorded demand."
    )

    models = sorted(
        filtered_forecasts["model"].dropna().unique().tolist()
    )

    if not models:
        st.warning("No forecast models match the selected filters.")
        st.stop()

    selected_model = st.selectbox(
        "Choose forecasting model",
        models,
    )

    model_forecasts = filtered_forecasts[
        filtered_forecasts["model"] == selected_model
    ]

    comparison = model_forecasts.merge(
        filtered_demand[
            ["dt", "store_id", "product_id", "actual_demand"]
        ],
        on=["dt", "store_id", "product_id"],
        how="inner",
    )

    if comparison.empty:
        st.warning("No matching actual and forecast records were found.")
        st.stop()

    comparison["error"] = (
        comparison["actual_demand"]
        - comparison["predicted_demand"]
    )

    comparison["absolute_error"] = comparison["error"].abs()

    actual_total = comparison["actual_demand"].sum()
    abs_error_total = comparison["absolute_error"].sum()

    mae = comparison["absolute_error"].mean()
    wape = (
        100 * abs_error_total / actual_total
        if actual_total > 0 else 0
    )

    a, b, c = st.columns(3)
    a.metric("Selected Model", selected_model)
    b.metric("MAE", f"{mae:.3f}")
    c.metric("WAPE", f"{wape:.2f}%")

    st.caption(
        "Metrics are calculated from the currently filtered joined records. "
        "They may differ from the full rolling-backtest results."
    )

    st.markdown("### Actual vs predicted demand")

    chart = (
        comparison.groupby("dt")[
            ["actual_demand", "predicted_demand"]
        ]
        .sum()
        .sort_index()
    )

    chart.columns = ["Actual demand", "Predicted demand"]
    st.line_chart(chart, height=350)

    st.markdown("### Forecast records")
    st.dataframe(
        comparison.sort_values("dt", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "⬇️ Download filtered forecast data",
        data=comparison.to_csv(index=False).encode("utf-8"),
        file_name="wastewise_forecast_results.csv",
        mime="text/csv",
    )

# =====================================================
# PAGE 3 — INVENTORY
# =====================================================

elif page == "📦  Inventory Analysis":

    show_hero(
        "Inventory Risk Centre",
        "Identify store-product combinations with the highest simulated shortages."
    )

    inv = filtered_inventory.copy()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Unmet Demand",
        format_number(metric_value(inv, "unmet_demand"))
    )
    col2.metric(
        "Stockout Days",
        f"{metric_value(inv, 'stockout_day'):,.0f}"
    )
    col3.metric(
        "Store–Product Pairs",
        f"{inv[['store_id', 'product_id']].drop_duplicates().shape[0]:,}"
        if not inv.empty else "0"
    )

    if inv.empty:
        st.info("No inventory records match the selected filters.")
        st.stop()

    st.markdown("### Store shortage ranking")

    store_risk = (
        inv.groupby("store_id")
        .agg(
            unmet_demand=("unmet_demand", "sum"),
            stockout_days=("stockout_day", "sum"),
        )
        .sort_values("unmet_demand", ascending=False)
    )

    st.bar_chart(store_risk["unmet_demand"], height=320)

    st.markdown("### Highest-risk store-product pairs")

    pair_risk = (
        inv.groupby(["store_id", "product_id"])
        .agg(
            unmet_demand=("unmet_demand", "sum"),
            stockout_days=("stockout_day", "sum"),
        )
        .reset_index()
        .sort_values("unmet_demand", ascending=False)
        .head(20)
    )

    st.dataframe(
        pair_risk,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "⬇️ Download inventory risk report",
        data=pair_risk.to_csv(index=False).encode("utf-8"),
        file_name="wastewise_inventory_risk.csv",
        mime="text/csv",
    )

    st.info(
        "This page reports simulation results, not verified real-world "
        "inventory or measured food waste. Replenishment assumptions "
        "affect the results."
    )

# =====================================================
# PAGE 4 — LIVE PREDICTION
# =====================================================

elif page == "🤖  Live Prediction":

    show_hero(
        "Live Demand Prediction",
        "Generate a fresh LightGBM prediction for a supported store-product pair."
    )

    try:
        from src.live_predictor import load_predictor, predict_demand

        @st.cache_resource
        def get_live_predictor():
            return load_predictor()

        live_model, feature_lookup = get_live_predictor()

    except Exception as exc:
        st.error("The live prediction model could not be loaded.")
        st.code(str(exc))
        st.info(
            "Check that models/lightgbm_demand_model.joblib, "
            "data/model_feature_lookup.csv, and src/live_predictor.py exist."
        )
        st.stop()

    st.caption(
        "The model returns normalized demand, not kilograms, item counts, "
        "or currency. Results are estimates based on the trained dataset."
    )

    pairs = (
        feature_lookup[["store_id", "product_id"]]
        .drop_duplicates()
        .sort_values(["store_id", "product_id"])
        .reset_index(drop=True)
    )

    if pairs.empty:
        st.warning("No supported store-product pairs were found in the lookup.")
        st.stop()

    left, right = st.columns(2)

    with left:
        store_options = sorted(pairs["store_id"].astype(int).unique().tolist())
        live_store = st.selectbox(
            "Choose store ID",
            store_options,
            key="live_prediction_store",
        )

    available_products = sorted(
        pairs.loc[pairs["store_id"] == live_store, "product_id"]
        .astype(int)
        .unique()
        .tolist()
    )

    with right:
        live_product = st.selectbox(
            "Choose product ID",
            available_products,
            key="live_prediction_product",
        )

    live_date = st.date_input(
        "Forecast date",
        value=date.today(),
        key="live_prediction_date",
    )

    st.markdown("### Optional conditions")
    use_overrides = st.checkbox(
        "Override the historical median conditions with my own values",
        value=False,
        help=(
            "If unchecked, the predictor uses the historical median conditions "
            "stored for this store-product pair."
        ),
    )

    override_values = {}
    if use_overrides:
        st.caption(
            "Enter values on a scale consistent with the original training dataset. "
            "Leave the defaults as shown only if they match your intended scenario."
        )

        o1, o2, o3 = st.columns(3)
        with o1:
            override_values["discount"] = st.number_input(
                "Discount", min_value=0.0, value=0.9, step=0.05,
                key="live_discount",
            )
            override_values["holiday_flag"] = float(st.selectbox(
                "Holiday flag", [0.0, 1.0], key="live_holiday"
            ))
            override_values["activity_flag"] = float(st.selectbox(
                "Activity flag", [0.0, 1.0], key="live_activity"
            ))
        with o2:
            override_values["precpt"] = st.number_input(
                "Precipitation", value=0.0, step=0.1, key="live_precpt"
            )
            override_values["avg_temperature"] = st.number_input(
                "Average temperature", value=20.0, step=1.0,
                key="live_temperature",
            )
        with o3:
            override_values["avg_humidity"] = st.number_input(
                "Average humidity", min_value=0.0, max_value=100.0,
                value=70.0, step=1.0, key="live_humidity",
            )
            override_values["avg_wind_level"] = st.number_input(
                "Average wind level", min_value=0.0, value=1.0, step=0.1,
                key="live_wind",
            )

    st.markdown("### Illustrative inventory assumptions")
    st.caption(
        "These fields are normalized-demand-equivalent values, not verified physical stock."
    )

    inv1, inv2, inv3, inv4 = st.columns(4)
    with inv1:
        current_stock = st.number_input(
            "Current stock equivalent", min_value=0.0, value=2.0, step=0.5,
            key="live_current_stock",
        )
    with inv2:
        lead_time_days = st.number_input(
            "Lead time (days)", min_value=0, max_value=60, value=3, step=1,
            key="live_lead_time",
        )
    with inv3:
        review_period_days = st.number_input(
            "Review period (days)", min_value=1, max_value=90, value=7, step=1,
            key="live_review_period",
        )
    with inv4:
        safety_stock = st.number_input(
            "Safety stock equivalent", min_value=0.0, value=1.0, step=0.5,
            key="live_safety_stock",
        )

    outstanding_orders = st.number_input(
        "Outstanding orders (normalized-demand-equivalent)",
        min_value=0.0,
        value=0.0,
        step=0.5,
        key="live_outstanding_orders",
    )

    if st.button("🔮 Predict demand and calculate reorder", type="primary"):
        try:
            result = predict_demand(
                model=live_model,
                lookup=feature_lookup,
                store_id=live_store,
                product_id=live_product,
                forecast_date=live_date.isoformat(),
                **override_values,
            )

            predicted_daily_demand = result["predicted_normalized_demand"]
            reorder_point = (
                predicted_daily_demand * lead_time_days + safety_stock
            )
            target_stock = (
                predicted_daily_demand
                * (lead_time_days + review_period_days)
                + safety_stock
            )
            suggested_order = max(
                0.0,
                target_stock - current_stock - outstanding_orders,
            )

            st.markdown("### Prediction result")
            p1, p2, p3 = st.columns(3)
            p1.metric(
                "Predicted normalized demand",
                f"{predicted_daily_demand:.4f}",
            )
            p2.metric(
                "Illustrative reorder point",
                f"{reorder_point:.4f}",
            )
            p3.metric(
                "Suggested order equivalent",
                f"{suggested_order:.4f}",
            )

            if current_stock + outstanding_orders <= reorder_point:
                st.warning(
                    "The entered stock equivalent is at or below the "
                    "illustrative reorder point."
                )
            else:
                st.success(
                    "The entered stock equivalent is above the "
                    "illustrative reorder point."
                )

            result_summary = pd.DataFrame([{
                "store_id": result["store_id"],
                "product_id": result["product_id"],
                "forecast_date": result["forecast_date"],
                "predicted_normalized_demand": predicted_daily_demand,
                "current_stock_equivalent": current_stock,
                "lead_time_days": lead_time_days,
                "review_period_days": review_period_days,
                "safety_stock_equivalent": safety_stock,
                "outstanding_orders_equivalent": outstanding_orders,
                "illustrative_reorder_point": reorder_point,
                "illustrative_target_stock": target_stock,
                "suggested_order_equivalent": suggested_order,
            }])

            st.dataframe(
                result_summary,
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "⬇️ Download prediction and reorder estimate",
                data=result_summary.to_csv(index=False).encode("utf-8"),
                file_name="wastewise_live_prediction.csv",
                mime="text/csv",
            )

            st.info(
                "Prototype limitation: the prediction is normalized demand, and "
                "the stock, safety-stock, reorder-point, and order-quantity figures "
                "are illustrative equivalents. Do not use them as physical inventory "
                "orders until you connect verified stock quantities, product units, "
                "and supplier data."
            )

        except Exception as exc:
            st.error("Prediction failed for this selection.")
            st.code(str(exc))


# =====================================================
# PAGE 5 — DATA EXPLORER
# =====================================================

elif page == "🔎  Data Explorer":

    show_hero(
        "Explore Your Data",
        "Inspect the data powering WasteWise AI."
    )

    dataset_name = st.selectbox(
        "Choose a dataset",
        [
            "Daily Demand",
            "Demand Forecasts",
            "Inventory Simulations",
        ],
    )

    datasets = {
        "Daily Demand": filtered_demand,
        "Demand Forecasts": filtered_forecasts,
        "Inventory Simulations": filtered_inventory,
    }

    selected_data = datasets[dataset_name]

    c1, c2 = st.columns(2)
    c1.metric("Rows", f"{len(selected_data):,}")
    c2.metric("Columns", f"{len(selected_data.columns):,}")

    st.dataframe(
        selected_data,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "⬇️ Export this dataset",
        data=selected_data.to_csv(index=False).encode("utf-8"),
        file_name=dataset_name.lower().replace(" ", "_") + ".csv",
        mime="text/csv",
    )


# =====================================================
# PAGE 6 — SMART DATA ANALYZER (UNSEEN DATASETS)
# =====================================================

elif page == "📤  Smart Data Analyzer":

    show_hero(
        "Smart Data Analyzer",
        "Upload a new CSV, Excel, or Parquet dataset and automatically profile, "
        "clean, visualize, and inspect it."
    )

    st.markdown("### 📤 Upload an unseen dataset")
    uploaded_file = st.file_uploader(
        "Choose a dataset",
        type=["csv", "xlsx", "xls", "parquet"],
        help="Supported formats: CSV, XLSX, XLS and Parquet."
    )

    if uploaded_file is None:
        st.info(
            "Upload a dataset to start. This analyzer works independently "
            "of the sample dataset already connected to the WasteWise dashboard."
        )
        st.markdown("**What you will get:** dataset overview, automatic column "
                    "detection, data-quality checks, statistics, visualizations, "
                    "food/inventory field suggestions, and downloadable cleaned data.")
    else:
        try:
            file_name = uploaded_file.name.lower()

            if file_name.endswith(".csv"):
                try:
                    uploaded_df = pd.read_csv(
                        uploaded_file,
                        low_memory=False,
                        encoding="utf-8-sig"
                    )
                except UnicodeDecodeError:
                    uploaded_file.seek(0)
                    uploaded_df = pd.read_csv(
                        uploaded_file,
                        low_memory=False,
                        encoding="latin-1"
                    )
            elif file_name.endswith((".xlsx", ".xls")):
                uploaded_df = pd.read_excel(uploaded_file)
            elif file_name.endswith(".parquet"):
                uploaded_df = pd.read_parquet(uploaded_file)
            else:
                st.error("Unsupported file format.")
                st.stop()

            if uploaded_df.empty:
                st.error("The uploaded dataset contains no rows.")
                st.stop()

            # Work on a copy so the uploaded data is never modified.
            df_upload = uploaded_df.copy()
            st.success(
                f"Dataset loaded successfully: {len(df_upload):,} rows "
                f"and {len(df_upload.columns):,} columns."
            )

            # -------------------------------------------------
            # OVERVIEW
            # -------------------------------------------------
            st.markdown("### 📊 Dataset overview")
            missing_total = int(df_upload.isna().sum().sum())
            duplicate_total = int(df_upload.duplicated().sum())

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total rows", f"{len(df_upload):,}")
            m2.metric("Total columns", f"{len(df_upload.columns):,}")
            m3.metric("Missing cells", f"{missing_total:,}")
            m4.metric("Duplicate rows", f"{duplicate_total:,}")

            with st.expander("Preview uploaded data", expanded=True):
                st.dataframe(
                    df_upload.head(100),
                    use_container_width=True,
                    hide_index=True
                )

            # -------------------------------------------------
            # AUTOMATIC SCHEMA DETECTION
            # -------------------------------------------------
            st.markdown("### 🧠 Automatic column detection")

            schema = pd.DataFrame({
                "Column": df_upload.columns.astype(str),
                "Data type": df_upload.dtypes.astype(str).values,
                "Missing values": df_upload.isna().sum().values,
                "Missing (%)": (
                    df_upload.isna().mean().mul(100).round(2).values
                ),
                "Unique values": df_upload.nunique(dropna=True).values
            })

            st.dataframe(schema, use_container_width=True, hide_index=True)

            numeric_cols = df_upload.select_dtypes(
                include="number"
            ).columns.tolist()

            categorical_cols = df_upload.select_dtypes(
                include=["object", "category", "bool"]
            ).columns.tolist()

            datetime_cols = df_upload.select_dtypes(
                include=["datetime", "datetimetz"]
            ).columns.tolist()

            # Detect likely date/time columns from their names.
            for col in df_upload.columns:
                name = str(col).lower()
                if col not in datetime_cols and any(
                    token in name for token in ["date", "datetime", "timestamp"]
                ):
                    parsed = pd.to_datetime(
                        df_upload[col], errors="coerce"
                    )
                    if parsed.notna().mean() >= 0.70:
                        df_upload[col] = parsed
                        datetime_cols.append(col)

            st.caption(
                f"Detected {len(numeric_cols)} numerical, "
                f"{len(categorical_cols)} categorical, and "
                f"{len(datetime_cols)} date/time column(s)."
            )

            # -------------------------------------------------
            # DATA QUALITY
            # -------------------------------------------------
            st.markdown("### 🧹 Data quality analysis")
            quality_left, quality_right = st.columns(2)

            with quality_left:
                st.markdown("**Missing values by column**")
                missing_by_col = (
                    df_upload.isna().sum()
                    .loc[lambda values: values > 0]
                    .sort_values(ascending=False)
                )
                if missing_by_col.empty:
                    st.success("No missing values detected.")
                else:
                    st.bar_chart(missing_by_col, height=260)

            with quality_right:
                st.markdown("**Duplicate records**")
                if duplicate_total:
                    st.warning(
                        f"{duplicate_total:,} duplicate row(s) detected."
                    )
                else:
                    st.success("No duplicate rows detected.")

                constant_cols = [
                    col for col in df_upload.columns
                    if df_upload[col].nunique(dropna=False) <= 1
                ]
                if constant_cols:
                    st.caption(
                        "Columns with one or fewer distinct values: "
                        + ", ".join(map(str, constant_cols))
                    )
                else:
                    st.caption("No constant columns detected.")

            # -------------------------------------------------
            # STATISTICAL SUMMARY
            # -------------------------------------------------
            st.markdown("### 📐 Statistical summary")
            if numeric_cols:
                st.dataframe(
                    df_upload[numeric_cols].describe().T.round(3),
                    use_container_width=True
                )
            else:
                st.info(
                    "No numerical columns were detected, so numerical "
                    "statistics and correlation analysis are unavailable."
                )

            # -------------------------------------------------
            # CORRELATION
            # -------------------------------------------------
            st.markdown("### 🔗 Correlation analysis")
            if len(numeric_cols) >= 2:
                correlation = df_upload[numeric_cols].corr(numeric_only=True)
                st.dataframe(
                    correlation.round(3),
                    use_container_width=True
                )
                st.caption(
                    "Correlation indicates association, not causation."
                )
            else:
                st.info(
                    "At least two numerical columns are needed for correlation."
                )

            # -------------------------------------------------
            # INTERACTIVE VISUALIZATION
            # -------------------------------------------------
            st.markdown("### 📈 Interactive visualization")

            if numeric_cols:
                selected_metric = st.selectbox(
                    "Select a numerical column",
                    numeric_cols,
                    key="upload_numeric_column"
                )

                chart_options = [
                    "Distribution",
                    "Top values",
                    "Trend over time"
                ]
                selected_chart = st.selectbox(
                    "Choose visualization",
                    chart_options,
                    key="upload_chart_type"
                )

                if selected_chart == "Distribution":
                    values = pd.to_numeric(
                        df_upload[selected_metric], errors="coerce"
                    ).dropna()
                    if not values.empty:
                        bins = min(30, max(5, int(values.nunique()) if values.nunique() < 30 else 30))
                        distribution = pd.cut(
                            values, bins=bins, duplicates="drop"
                        ).value_counts().sort_index()
                        st.bar_chart(distribution, height=300)
                    else:
                        st.info("No valid numeric values are available.")

                elif selected_chart == "Top values":
                    top_values = (
                        df_upload[selected_metric]
                        .value_counts(dropna=False)
                        .head(20)
                    )
                    st.bar_chart(top_values, height=300)

                else:
                    if datetime_cols:
                        selected_date = st.selectbox(
                            "Select date/time column",
                            datetime_cols,
                            key="upload_date_column"
                        )
                        trend_data = df_upload[
                            [selected_date, selected_metric]
                        ].copy()
                        trend_data[selected_date] = pd.to_datetime(
                            trend_data[selected_date], errors="coerce"
                        )
                        trend_data[selected_metric] = pd.to_numeric(
                            trend_data[selected_metric], errors="coerce"
                        )
                        trend_data = trend_data.dropna()
                        if not trend_data.empty:
                            trend = (
                                trend_data.groupby(selected_date)[selected_metric]
                                .mean()
                                .sort_index()
                            )
                            st.line_chart(trend, height=300)
                        else:
                            st.info("No valid date and numeric pairs found.")
                    else:
                        st.info(
                            "No date/time column was detected. Choose "
                            "'Distribution' or 'Top values', or upload a "
                            "dataset containing a date/time column."
                        )
            else:
                st.info("Upload a dataset with numerical columns to create charts.")

            if categorical_cols:
                st.markdown("### 🗂️ Category analysis")
                selected_category = st.selectbox(
                    "Select a category column",
                    categorical_cols,
                    key="upload_category_column"
                )
                category_counts = (
                    df_upload[selected_category]
                    .astype("string")
                    .fillna("(Missing)")
                    .value_counts()
                    .head(20)
                )
                st.bar_chart(category_counts, height=300)

            # -------------------------------------------------
            # WASTEWISE FIELD MAPPING
            # -------------------------------------------------
            st.markdown("### 🌱 WasteWise field recognition")
            st.write(
                "The analyzer looks for common food retail and inventory "
                "fields. Confirm these suggestions before using them in "
                "a future forecasting or waste-analysis workflow."
            )

            def suggest_column(keywords):
                for column in df_upload.columns:
                    normalized = str(column).strip().lower().replace(" ", "_")
                    if any(word in normalized for word in keywords):
                        return column
                return None

            all_cols = ["Not mapped"] + list(df_upload.columns)
            suggested_fields = {
                "Date": suggest_column(["date", "datetime", "timestamp", "dt"]),
                "Product": suggest_column(["product", "item", "sku"]),
                "Sales / quantity": suggest_column(
                    ["quantity_sold", "sales", "sale_amount", "demand", "qty"]
                ),
                "Available stock": suggest_column(
                    ["stock", "inventory", "available_quantity", "on_hand"]
                ),
                "Food waste": suggest_column(
                    ["waste", "wastage", "expired", "discarded", "spoilage"]
                )
            }

            mapping_cols = st.columns(2)
            confirmed_mapping = {}
            for index, (field, suggestion) in enumerate(suggested_fields.items()):
                with mapping_cols[index % 2]:
                    default_index = (
                        all_cols.index(suggestion)
                        if suggestion in all_cols else 0
                    )
                    confirmed_mapping[field] = st.selectbox(
                        field,
                        all_cols,
                        index=default_index,
                        key=f"upload_map_{field}"
                    )

            mapped_count = sum(
                value != "Not mapped"
                for value in confirmed_mapping.values()
            )
            st.caption(
                f"{mapped_count} of {len(confirmed_mapping)} business fields mapped."
            )

            if confirmed_mapping["Food waste"] != "Not mapped":
                waste_col = confirmed_mapping["Food waste"]
                waste_values = pd.to_numeric(
                    df_upload[waste_col], errors="coerce"
                ).dropna()
                if not waste_values.empty:
                    st.metric(
                        "Total recorded food waste",
                        f"{waste_values.sum():,.2f}"
                    )
                    st.caption(
                        f"Calculated from the uploaded column '{waste_col}'. "
                        "The unit depends on the source dataset."
                    )
            elif confirmed_mapping["Sales / quantity"] != "Not mapped":
                st.info(
                    "A sales/quantity field was identified, but no food-waste "
                    "column was mapped. Actual food waste cannot be calculated "
                    "from sales alone."
                )

            # -------------------------------------------------
            # CLEANING AND EXPORT
            # -------------------------------------------------
            st.markdown("### 🛠️ Clean and export uploaded data")
            st.caption(
                "Cleaning creates a separate downloadable copy. "
                "The original uploaded dataset is not changed."
            )

            remove_duplicates = st.checkbox(
                "Remove duplicate rows",
                value=True,
                key="upload_remove_duplicates"
            )
            missing_strategy = st.selectbox(
                "How should missing values be handled?",
                [
                    "Keep missing values",
                    "Fill numerical with median and categories with mode",
                    "Drop rows containing missing values"
                ],
                key="upload_missing_strategy"
            )

            if st.button(
                "✨ Clean uploaded dataset",
                type="primary",
                key="clean_uploaded_dataset"
            ):
                cleaned_df = df_upload.copy()

                if remove_duplicates:
                    cleaned_df = cleaned_df.drop_duplicates()

                if missing_strategy.startswith("Fill"):
                    for col in cleaned_df.columns:
                        if pd.api.types.is_numeric_dtype(cleaned_df[col]):
                            median_value = cleaned_df[col].median()
                            if pd.notna(median_value):
                                cleaned_df[col] = cleaned_df[col].fillna(
                                    median_value
                                )
                        elif (
                            pd.api.types.is_object_dtype(cleaned_df[col])
                            or isinstance(cleaned_df[col].dtype, pd.CategoricalDtype)
                        ):
                            modes = cleaned_df[col].mode(dropna=True)
                            if not modes.empty:
                                cleaned_df[col] = cleaned_df[col].fillna(
                                    modes.iloc[0]
                                )

                elif missing_strategy.startswith("Drop"):
                    cleaned_df = cleaned_df.dropna()

                st.session_state["wastewise_uploaded_cleaned"] = cleaned_df
                st.success(
                    f"Cleaning complete. {len(cleaned_df):,} rows and "
                    f"{len(cleaned_df.columns):,} columns remain."
                )

            cleaned_result = st.session_state.get(
                "wastewise_uploaded_cleaned"
            )
            if cleaned_result is not None:
                st.dataframe(
                    cleaned_result.head(100),
                    use_container_width=True,
                    hide_index=True
                )
                st.download_button(
                    "⬇️ Download cleaned dataset (CSV)",
                    data=cleaned_result.to_csv(index=False).encode("utf-8"),
                    file_name="wastewise_cleaned_uploaded_data.csv",
                    mime="text/csv",
                    key="download_uploaded_cleaned_csv"
                )

            # -------------------------------------------------
            # DATASET PROFILE EXPORT
            # -------------------------------------------------
            st.markdown("### 📥 Export dataset profile")
            st.download_button(
                "⬇️ Download dataset profile (CSV)",
                data=schema.to_csv(index=False).encode("utf-8"),
                file_name="wastewise_dataset_profile.csv",
                mime="text/csv",
                key="download_uploaded_profile"
            )

            st.info(
                "Model limitation: this page can profile and analyze unseen "
                "structured datasets, but it does not automatically run your "
                "existing LightGBM model on arbitrary columns. Demand or waste "
                "prediction requires compatible input features, preprocessing, "
                "and a suitable trained target/model."
            )

        except Exception as exc:
            st.error("The uploaded dataset could not be analyzed.")
            st.exception(exc)


st.divider()
st.caption(
    "WasteWise AI · Food Waste Prediction & Inventory Optimization · "
    "Academic prototype"
)