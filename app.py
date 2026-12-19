import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer

from src.clustering.train import run_all_clustering
from src.data.regression_data import load_regression_dataset
from src.evaluation.classification_evaluation import load_saved_reports
from src.features.classification_features import load_and_split as load_clf_split
from src.features.regression_features import TARGET_COLUMN as REG_TARGET, engineer_regression_features
from src.inference.classification_inference import load_model as load_clf_model, predict_booking
from src.inference.clustering_inference import MODEL_FILES, load_clustering_bundle, predict_cluster
from src.inference.regression_inference import load_adr_model, predict_adr
from src.preprocessing.clustering_preprocess import load_clustering_data

st.set_page_config(
    page_title="City Hotel (H2) ML System",
    page_icon="🏨",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "H2_cleaned_no_duplicates.csv"
REG_ART_PATH = ROOT / "artifacts" / "regression" / "all_adr_models.joblib"
REG_OUT_DIR = ROOT / "outputs" / "regression"
CLF_OUT_DIR = ROOT / "outputs" / "classification"
CLU_OUT_DIR = ROOT / "outputs" / "clustering"

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
MEALS = ["BB", "HB", "SC", "FB"]
ROOMS = ["A", "B", "C", "D", "E", "F", "G"]
SEGMENTS = ["Online TA", "Offline TA/TO", "Direct", "Groups", "Corporate", "Complementary", "Aviation"]
CHANNELS = ["TA/TO", "Direct", "Corporate", "GDS"]
DEPOSITS = ["No Deposit", "Non Refund", "Refundable"]
CUST_TYPES = ["Transient", "Transient-Party", "Contract", "Group"]

CLUSTER_MEANINGS = {
    "kmeans": {
        0: ("Early-Bird Leisure Couples", "Booked ~110 days ahead, ~4-night stays, 2 guests, moderate ADR (~€101)."),
        1: ("Short-Stay / Last-Minute Couples", "Booked ~38 days ahead, quick ~1.7-night stays, 2 guests, higher ADR (~€117)."),
        2: ("Solo / Business Travelers", "1 guest, lowest ADR (~€95), short ~2.2-night stays, fewest special requests."),
        3: ("High-Spend Families & Groups", "3+ guests, highest ADR (~€154), ~3.4-night stays, most special requests."),
    },
    "gmm_k4": {
        0: ("High-Spend Families & Groups", "3+ guests, highest ADR (~€152), booked ~90 days ahead, ~3.4-night stays."),
        1: ("Early-Bird Leisure Couples", "2 guests, long lead time (~103 days), ~3.9-night stays, moderate ADR (~€102)."),
        2: ("Short-Stay / Last-Minute Couples", "2 guests, short lead time (~33 days), quick ~1.5-night stays, ADR ~€118."),
        3: ("Solo / Business Travelers", "1 guest, lowest ADR (~€95), ~2.4-night stays, fewest special requests."),
    },
    "gmm_k5": {
        0: ("Mid-Range Standard Couples", "2 guests, ~76 days lead time, ~2.9-night stays, ADR ~€111."),
        1: ("Long-Stay Early-Bird Budget Couples", "2 guests, longest lead time (~133 days), ~4.9-night stays, lowest couple ADR (~€93)."),
        2: ("Last-Minute Express Couples", "2 guests, very short lead time (~25 days), ~1.3-night stays, ADR ~€116."),
        3: ("Solo / Business Travelers", "1 guest, lowest ADR (~€95), ~2.4-night stays, fewest special requests."),
        4: ("High-Spend Families & Groups", "3+ guests, highest ADR (~€152), ~3.4-night stays, most special requests."),
    },
    "agg_k4": {
        0: ("Solo / Business Travelers", "1 guest, lowest ADR (~€95), ~2.4-night stays, fewest special requests."),
        1: ("Early-Bird Leisure Couples", "2 guests, ~102 days lead time, ~3.8-night stays, moderate ADR (~€102)."),
        2: ("High-Spend Families & Groups", "3+ guests, highest ADR (~€152), ~3.4-night stays, most special requests."),
        3: ("Short-Stay / Last-Minute Couples", "2 guests, short lead time (~29 days), ~1.5-night stays, ADR ~€122."),
    },
    "agg_k5": {
        0: ("Early-Bird Leisure Couples", "2 guests, ~101 days lead time, ~3.8-night stays, moderate ADR (~€102)."),
        1: ("Planned Solo Travelers", "1 guest, ~78 days lead time, ~3.2-night stays, budget ADR (~€94)."),
        2: ("High-Spend Families & Groups", "3+ guests, highest ADR (~€152), ~3.4-night stays, most special requests."),
        3: ("Short-Stay / Last-Minute Couples", "2 guests, short lead time (~29 days), ~1.5-night stays, ADR ~€122."),
        4: ("Last-Minute Express Solo Travelers", "1 guest, very short lead time (~12 days), ~1.2-night stays, ADR ~€96."),
    },
    "dbscan": {
        0: ("Mainstream Couples (2 Guests)", "Largest dense band (~32,914 bookings): 2 guests, ~84d lead time, avg ADR ~€106."),
        1: ("Solo / Business Travelers (1 Guest)", "Dense solo band (~9,167 bookings): 1 guest, ~50d lead time, lowest ADR (~€97)."),
        2: ("Mid-Size Families (3 Guests)", "Dense 3-guest band (~6,903 bookings): 3 guests, ~90d lead time, ADR ~€144, most special requests."),
        3: ("Premium Large Families (4 Guests)", "Distinct high-spend band (~1,145 bookings): 4 guests, ~90d lead time, highest ADR (~€187)."),
    },
}


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def get_adr_model(model_key: str):
    return load_adr_model(REG_ART_PATH, model_key)


@st.cache_data
def get_reg_test_sample():
    raw = load_regression_dataset(DATA_PATH, zero_drop_fraction=0.9, random_state=42)
    X = engineer_regression_features(raw)
    y = raw[REG_TARGET].copy()
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    sample_idx = X_test.sample(min(3000, len(X_test)), random_state=42).index
    return X_test.loc[sample_idx], y_test.loc[sample_idx]


@st.cache_data
def get_clf_test_sample():
    _, X_test, _, y_test = load_clf_split()
    sample_idx = X_test.sample(min(3000, len(X_test)), random_state=42).index
    return X_test.loc[sample_idx], y_test.loc[sample_idx]


@st.cache_data
def get_clustering_plot_data(model_name: str):
    df_clu, X_clu, _ = load_clustering_data("data/H2_cleaned.csv")
    bundle, _ = load_clustering_bundle(model_name)
    pipe = bundle["pipeline"]

    sample_idx = X_clu.sample(min(5000, len(X_clu)), random_state=42).index
    X_s = X_clu.loc[sample_idx]
    df_s = df_clu.loc[sample_idx]

    X_pca = pipe.named_steps["features"].transform(X_s)
    labels = pipe.predict(X_s)
    return pd.DataFrame({
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        "Cluster": [f"Cluster {c}" for c in labels],
        "CustomerType": df_s["CustomerType"].values,
        "ADR": df_s["ADR"].values,
        "LeadTime": df_s["LeadTime"].values,
        "TotalGuests": df_s["TotalGuests"].values,
    })


def raw_booking_form(
    form_key: str,
    submit_label: str,
    include_adr: bool = True,
    include_is_canceled: bool = True,
):
    """Full 31-column original H2.csv form (hides only the task's target); pipelines handle leakage & engineering."""
    with st.form(form_key):
        st.caption(
            "Enter original H2.csv fields. Each task's pipeline automatically drops leakage columns "
            "and performs all feature engineering and preprocessing."
        )
        c1, c2, c3 = st.columns(3)

        with c1:
            lead_time = st.number_input("LeadTime", 0, 700, 45)
            year = st.selectbox("ArrivalDateYear", [2015, 2016, 2017], index=2)
            month = st.selectbox("ArrivalDateMonth", MONTHS, index=6)
            week = st.number_input("ArrivalDateWeekNumber", 1, 53, 28)
            day = st.number_input("ArrivalDateDayOfMonth", 1, 31, 15)
            weekend_nights = st.number_input("StaysInWeekendNights", 0, 14, 1)
            week_nights = st.number_input("StaysInWeekNights", 0, 30, 2)
            adults = st.number_input("Adults", 1, 10, 2)
            children = st.number_input("Children", 0, 10, 0)
            babies = st.number_input("Babies", 0, 5, 0)
            meal = st.selectbox("Meal", MEALS)

        with c2:
            country = st.text_input("Country (e.g. PRT, FRA, GBR)", "PRT")
            segment = st.selectbox("MarketSegment", SEGMENTS)
            channel = st.selectbox("DistributionChannel", CHANNELS)
            is_rep = st.selectbox("IsRepeatedGuest", [0, 1])
            prev_canc = st.number_input("PreviousCancellations", 0, 25, 0)
            prev_not_canc = st.number_input("PreviousBookingsNotCanceled", 0, 75, 0)
            reserved_room = st.selectbox("ReservedRoomType", ROOMS)
            assigned_room = st.selectbox("AssignedRoomType", ROOMS)
            booking_changes = st.number_input("BookingChanges", 0, 20, 0)
            deposit = st.selectbox("DepositType", DEPOSITS)

        with c3:
            agent = st.text_input("Agent (leave blank if NULL)", "9")
            company = st.text_input("Company (leave blank if NULL)", "")
            wait_days = st.number_input("DaysInWaitingList", 0, 400, 0)
            cust_type = st.selectbox("CustomerType", CUST_TYPES)
            parking = st.number_input("RequiredCarParkingSpaces", 0, 5, 0)
            special_req = st.number_input("TotalOfSpecialRequests", 0, 5, 1)
            res_status = st.selectbox("ReservationStatus", ["Check-Out", "Canceled", "No-Show"])
            res_status_date = st.text_input("ReservationStatusDate (YYYY-MM-DD)", "2017-07-18")
            adr = st.number_input("ADR (€)", 0.0, 500.0, 125.0) if include_adr else None
            is_canceled = st.selectbox("IsCanceled", [0, 1]) if include_is_canceled else None

        submitted = st.form_submit_button(submit_label, type="primary")

    if not submitted:
        return None

    comp_clean = company.strip()
    has_company = 0 if comp_clean in ("", "0", "None", "NULL", "nan") else 1

    booking = {
        "LeadTime": lead_time,
        "ArrivalDateYear": year,
        "ArrivalDateMonth": month,
        "ArrivalDateWeekNumber": week,
        "ArrivalDateDayOfMonth": day,
        "StaysInWeekendNights": weekend_nights,
        "StaysInWeekNights": week_nights,
        "Adults": adults,
        "Children": children,
        "Babies": babies,
        "Meal": meal,
        "Country": country.strip().upper() or "PRT",
        "MarketSegment": segment,
        "DistributionChannel": channel,
        "IsRepeatedGuest": is_rep,
        "PreviousCancellations": prev_canc,
        "PreviousBookingsNotCanceled": prev_not_canc,
        "ReservedRoomType": reserved_room,
        "AssignedRoomType": assigned_room,
        "BookingChanges": booking_changes,
        "DepositType": deposit,
        "Agent": agent.strip() or None,
        "Company": comp_clean or None,
        "HasCompany": has_company,
        "DaysInWaitingList": wait_days,
        "CustomerType": cust_type,
        "RequiredCarParkingSpaces": parking,
        "TotalOfSpecialRequests": special_req,
        "ReservationStatus": res_status,
        "ReservationStatusDate": res_status_date,
    }
    if include_adr:
        booking["ADR"] = adr
    if include_is_canceled:
        booking["IsCanceled"] = is_canceled
    return booking


# ---------------- Sidebar Navigation ----------------
st.sidebar.title("🏨 City Hotel (H2) ML")
page = st.sidebar.radio(
    "Navigate",
    [
        "📊 Dataset, EDA & Gaussian",
        "💰 ADR Prediction (Regression)",
        "❌ Cancellation (Classification)",
        "🧩 Customer Segments (Clustering)",
        "🏆 Models, How They Work & Artifacts",
    ],
)
st.sidebar.markdown("---")
st.sidebar.caption("CSE382 End-to-End ML System\nInference loads saved `.joblib` artifacts.")


# ====================================================
# PAGE 1: DATASET, EDA & GAUSSIAN TRANSFORMATION
# ====================================================
if page == "📊 Dataset, EDA & Gaussian":
    st.title("📊 City Hotel (H2) Dataset, EDA & Gaussian Transformation")
    df = load_dataset()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cleaned Bookings", f"{len(df):,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Cancellation Rate", f"{df['IsCanceled'].mean() * 100:.1f}%")
    c4.metric("Average ADR (EUR)", f"€{df['ADR'].mean():.2f}")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("ADR Distribution")
        fig_adr = px.histogram(df[df["ADR"] < 300], x="ADR", nbins=40, color_discrete_sequence=["#2E86AB"])
        st.plotly_chart(fig_adr, use_container_width=True)
        st.caption("**Meaning:** Most nightly rates fall between €70 and €150, with a right tail of expensive stays and a spike at €0 (complementary bookings).")

    with col2:
        st.subheader("Mean ADR by Arrival Month")
        month_adr = df.groupby("ArrivalDateMonth")["ADR"].mean().reindex(MONTHS).reset_index()
        fig_m = px.line(month_adr, x="ArrivalDateMonth", y="ADR", markers=True)
        st.plotly_chart(fig_m, use_container_width=True)
        st.caption("**Meaning:** Clear seasonality — prices peak in Spring/Summer (May–August) and drop in Winter (November–February).")

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Cancellation Rate by Market Segment")
        seg_cancel = df.groupby("MarketSegment")["IsCanceled"].mean().mul(100).reset_index()
        fig_seg = px.bar(seg_cancel, x="MarketSegment", y="IsCanceled", labels={"IsCanceled": "Cancel Rate (%)"})
        st.plotly_chart(fig_seg, use_container_width=True)
        st.caption("**Meaning:** Online TA and Groups cancel much more frequently than Direct or Corporate bookings.")

    with col4:
        st.subheader("Correlation Heatmap (Key Numeric Features)")
        corr_cols = ["ADR", "LeadTime", "Adults", "Children", "StaysInWeekNights", "StaysInWeekendNights", "TotalOfSpecialRequests", "IsCanceled"]
        fig_corr = px.imshow(df[corr_cols].corr().round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
        st.plotly_chart(fig_corr, use_container_width=True)
        st.caption("**Meaning:** Children and Adults correlate positively with ADR; LeadTime correlates positively with IsCanceled.")

    st.markdown("---")
    st.subheader("🔔 Making the Data Gaussian (Yeo-Johnson Transformation for Clustering)")
    st.write(
        "Raw hotel features like `LeadTime` and `TotalNights` are heavily right-skewed. "
        "Distance-based clustering (K-Means, Agglomerative, DBSCAN) and Gaussian Mixture Models (GMM) perform much better "
        "when numerical features follow a bell-shaped (Gaussian) distribution. After removing extreme outliers "
        "(`30 <= ADR < 235`, `TotalNights < 14`, `TotalGuests < 5`), we apply **`PowerTransformer(method='yeo-johnson')`** "
        "(which works even when values are `0`)."
    )
    df_gauss_raw, _, _ = load_clustering_data("data/H2_cleaned.csv")
    g_col = st.selectbox("Inspect Feature Before vs. After Yeo-Johnson", ["LeadTime", "ADR", "TotalNights", "TotalGuests", "TotalOfSpecialRequests"])
    raw_vals = df_gauss_raw[g_col].dropna().values.reshape(-1, 1)
    pt = PowerTransformer(method="yeo-johnson")
    trans_vals = pt.fit_transform(raw_vals).ravel()

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(px.histogram(x=raw_vals.ravel(), nbins=35, title=f"{g_col} — Raw (Skew = {pd.Series(raw_vals.ravel()).skew():.2f})"), use_container_width=True)
    with g2:
        st.plotly_chart(px.histogram(x=trans_vals, nbins=35, title=f"{g_col} — After Yeo-Johnson (Skew = {pd.Series(trans_vals).skew():.2f})", color_discrete_sequence=["#2A9D8F"]), use_container_width=True)
    st.caption("**Meaning:** Yeo-Johnson pulls skewness close to 0 so extreme values no longer distort Euclidean distances or Gaussian ellipses.")

    st.subheader("Sample Records & Summary Statistics")
    st.dataframe(df.head(10), use_container_width=True)
    st.dataframe(df.describe().round(2), use_container_width=True)


# ====================================================
# PAGE 2: ADR REGRESSION
# ====================================================
elif page == "💰 ADR Prediction (Regression)":
    st.title("💰 Average Daily Rate (ADR) Prediction")
    tab_pred, tab_diag, tab_eval, tab_tune = st.tabs(["Live Prediction", "Diagrams & Analysis", "Model Comparison", "Tuning Results"])

    reg_model_key = st.selectbox(
        "Select Regression Model",
        ["weighted_blend", "tuned_lightgbm", "tuned_xgboost", "tuned_catboost",
         "baseline_xgboost", "baseline_lightgbm", "baseline_catboost"],
    )

    with tab_pred:
        booking = raw_booking_form("reg_form", "Predict ADR (€)", include_adr=False, include_is_canceled=True)
        if booking is not None:
            model = get_adr_model(reg_model_key)
            pred_adr = float(predict_adr(pd.DataFrame([booking]), model)["PredictedADR"].iloc[0])
            st.success(f"**Predicted Average Daily Rate (ADR): €{pred_adr:.2f}** (Model: `{reg_model_key}`)")

    with tab_diag:
        st.subheader(f"Actual vs. Predicted ADR Scatter Plot (`{reg_model_key}`)")
        X_test_s, y_test_s = get_reg_test_sample()
        model = get_adr_model(reg_model_key)
        preds = model.predict(X_test_s)
        residuals = y_test_s.values - preds

        d1, d2 = st.columns(2)
        with d1:
            fig_sc = px.scatter(
                x=y_test_s.values, y=preds, opacity=0.45,
                labels={"x": "Actual ADR (€)", "y": "Predicted ADR (€)"},
                title=f"Actual vs. Predicted ADR ({reg_model_key})",
            )
            max_v = max(float(y_test_s.max()), float(np.max(preds)))
            fig_sc.add_trace(go.Scatter(x=[0, max_v], y=[0, max_v], mode="lines", name="Perfect Fit (y=x)", line=dict(color="red", dash="dash")))
            st.plotly_chart(fig_sc, use_container_width=True)
            st.caption("**Meaning:** Points tightly clustered around the red diagonal line mean accurate predictions. Spread away from the line shows pricing errors on rare luxury/promo stays.")

        with d2:
            fig_res = px.histogram(x=residuals, nbins=50, labels={"x": "Residual (Actual - Predicted €)"}, title=f"Residual Error Distribution ({reg_model_key})")
            st.plotly_chart(fig_res, use_container_width=True)
            st.caption("**Meaning:** Residuals centered sharply at €0 with a symmetric bell shape confirm the model is unbiased (no systematic over- or under-pricing).")

        if (REG_OUT_DIR / "test_results.csv").exists():
            st.subheader("Test R² and MAE Across All Regression Models")
            df_reg_test = pd.read_csv(REG_OUT_DIR / "test_results.csv")
            b1, b2 = st.columns(2)
            with b1:
                st.plotly_chart(px.bar(df_reg_test, x="Model", y="R2", title="Held-Out Test R² (Higher is Better)", range_y=[0.8, 0.92]), use_container_width=True)
            with b2:
                st.plotly_chart(px.bar(df_reg_test, x="Model", y="MAE", title="Held-Out Test MAE in € (Lower is Better)"), use_container_width=True)
            st.caption("**Meaning:** Tuning improves every boosting model over its baseline, and the weighted ensemble (`0.30 XGB + 0.50 LGBM + 0.20 CatBoost`) achieves the highest test R² (`0.8873`).")

    with tab_eval:
        st.subheader("Held-Out Test Results")
        if (REG_OUT_DIR / "test_results.csv").exists():
            st.dataframe(pd.read_csv(REG_OUT_DIR / "test_results.csv"), use_container_width=True)
        st.subheader("Cross-Validation Comparison (Baseline vs Tuned vs Ensemble)")
        if (REG_OUT_DIR / "cv_comparison.csv").exists():
            st.dataframe(pd.read_csv(REG_OUT_DIR / "cv_comparison.csv"), use_container_width=True)

    with tab_tune:
        st.subheader("Best Hyperparameters Found (RandomizedSearchCV)")
        if (REG_OUT_DIR / "tuning_results.json").exists():
            st.json(json.loads((REG_OUT_DIR / "tuning_results.json").read_text()))


# ====================================================
# PAGE 3: CANCELLATION CLASSIFICATION
# ====================================================
elif page == "❌ Cancellation (Classification)":
    st.title("❌ Booking Cancellation Prediction (`IsCanceled`)")
    tab_pred, tab_diag, tab_eval, tab_tune = st.tabs(["Live Prediction", "Diagrams & Analysis", "Model Comparison", "Tuning Results"])

    clf_model = st.selectbox(
        "Select Classification Model",
        [
            "xgboost_tuned.joblib",
            "lightgbm_tuned.joblib",
            "random_forest_tuned.joblib",
            "hist_gradient_boosting_tuned.joblib",
            "logistic_regression_tuned.joblib",
            "decision_tree_tuned.joblib",
        ],
    )

    with tab_pred:
        booking = raw_booking_form("clf_form", "Predict Cancellation", include_adr=True, include_is_canceled=False)
        if booking is not None:
            res = predict_booking(booking, model_file=clf_model)
            prob = res["cancel_probability"]
            if res["prediction"] == 1:
                st.error(f"**Prediction: Canceled** — Cancellation Probability: **{prob * 100:.1f}%**")
            else:
                st.success(f"**Prediction: Not Canceled** — Cancellation Probability: **{prob * 100:.1f}%**")
            st.progress(prob)

    reports = load_saved_reports()
    with tab_diag:
        st.subheader(f"Predicted Cancellation Probability Scatter & Distribution (`{clf_model}`)")
        X_clf_s, y_clf_s = get_clf_test_sample()
        pipe_clf = load_clf_model(clf_model)
        probs = pipe_clf.predict_proba(X_clf_s)[:, 1]
        clf_plot_df = pd.DataFrame({
            "LeadTime": X_clf_s["LeadTime"].values,
            "CancelProb": probs,
            "Actual": np.where(y_clf_s.values == 1, "Canceled (1)", "Not Canceled (0)"),
        })

        c1, c2 = st.columns(2)
        with c1:
            fig_c_sc = px.scatter(
                clf_plot_df, x="LeadTime", y="CancelProb", color="Actual", opacity=0.45,
                title=f"LeadTime vs. Predicted Cancel Probability ({clf_model})",
                labels={"CancelProb": "Predicted Cancel Probability"},
            )
            st.plotly_chart(fig_c_sc, use_container_width=True)
            st.caption("**Meaning:** Higher LeadTime bookings cluster toward higher cancellation probabilities; clear vertical separation between blue and red points shows strong discrimination.")

        with c2:
            fig_c_hist = px.histogram(
                clf_plot_df, x="CancelProb", color="Actual", barmode="overlay", nbins=35, opacity=0.6,
                title="Predicted Probability Distribution by True Class",
            )
            st.plotly_chart(fig_c_hist, use_container_width=True)
            st.caption("**Meaning:** Not Canceled bookings peak near 0.0–0.2 while Canceled bookings peak near 0.7–1.0, explaining the strong ROC-AUC (~0.856).")

        if "baseline_vs_tuned.csv" in reports:
            st.subheader("Baseline vs. Tuned F1 Score")
            df_bt = reports["baseline_vs_tuned.csv"]
            fig_bt = px.bar(df_bt, x="model", y="f1", color="config", barmode="group", title="5-Fold CV F1 Score: Baseline vs. Tuned")
            st.plotly_chart(fig_bt, use_container_width=True)
            st.caption("**Meaning:** Tuning with class balancing (`scale_pos_weight` / `class_weight='balanced'`) raises F1 by +7 to +16 points across all 6 models by catching far more cancellations (higher recall).")

        if (CLF_OUT_DIR / "confusion_matrices.png").exists():
            st.subheader("Held-Out Test Confusion Matrices (All 6 Tuned Models)")
            st.image(str(CLF_OUT_DIR / "confusion_matrices.png"), use_container_width=True)
            st.caption("**Meaning:** Diagonal cells are correct predictions (True Negatives & True Positives). Tuned XGBoost and LightGBM capture ~82–83% of true cancellations while keeping false alarms controlled.")

    with tab_eval:
        st.subheader("Held-Out Test Results")
        if "final_test_results.csv" in reports:
            st.dataframe(reports["final_test_results.csv"], use_container_width=True)
        st.subheader("Baseline vs Tuned CV Comparison")
        if "baseline_vs_tuned.csv" in reports:
            st.dataframe(reports["baseline_vs_tuned.csv"], use_container_width=True)

    with tab_tune:
        st.subheader("Best Hyperparameters")
        if "best_params.json" in reports:
            st.json(reports["best_params.json"])


# ====================================================
# PAGE 4: CUSTOMER SEGMENTATION (CLUSTERING)
# ====================================================
elif page == "🧩 Customer Segments (Clustering)":
    st.title("🧩 Unsupervised Customer Segmentation (Clustering)")
    tab_pred, tab_diag, tab_eval, tab_tune = st.tabs(["Live Segment Prediction", "Diagrams & Analysis", "Baseline vs Tuned", "Tuning Results"])

    clu_model = st.selectbox("Select Clustering Model", list(MODEL_FILES.keys()))

    with tab_pred:
        booking = raw_booking_form("clu_form", "Predict Customer Segment", include_adr=True, include_is_canceled=True)

        if booking is not None:
            res = predict_cluster(booking, model_name=clu_model)
            cid = res["cluster"]
            seg_name, seg_desc = CLUSTER_MEANINGS.get(clu_model, {}).get(cid, (f"Cluster {cid}", ""))
            st.success(f"**Assigned Segment: Cluster {cid} — {seg_name}** (Model: `{clu_model}`)")
            if seg_desc:
                st.info(f"**What this cluster means:** {seg_desc}")

            if res["probabilities"] is not None:
                prob_df = pd.DataFrame({
                    "Cluster": [f"Cluster {i}" for i in range(len(res["probabilities"]))],
                    "Probability": res["probabilities"],
                })
                st.plotly_chart(px.bar(prob_df, x="Cluster", y="Probability", range_y=[0, 1], title="Cluster Membership Probabilities"), use_container_width=True)

        st.subheader(f"Cluster Profiles & Meanings ({clu_model}) — Real Units")
        _, summary = load_clustering_bundle(clu_model)
        if summary is not None:
            summary_display = summary.copy()
            meanings = CLUSTER_MEANINGS.get(clu_model, {})
            summary_display["Segment_Name"] = [meanings.get(i, (f"Cluster {i}", ""))[0] for i in summary_display.index]
            summary_display["Meaning"] = [meanings.get(i, ("", ""))[1] for i in summary_display.index]
            st.dataframe(summary_display, use_container_width=True)

    with tab_diag:
        plot_df = get_clustering_plot_data(clu_model)

        s1, s2 = st.columns(2)
        with s1:
            st.subheader(f"2D PCA Cluster Scatter Plot (`{clu_model}`)")
            fig_clu = px.scatter(
                plot_df, x="PC1", y="PC2", color="Cluster", opacity=0.5,
                hover_data=["ADR", "LeadTime", "TotalGuests"],
                title=f"Discovered Clusters in 2D PCA Space ({clu_model})",
            )
            st.plotly_chart(fig_clu, use_container_width=True)
            st.caption(
                "**Meaning:** The diagonal bands along PC1 reflect discrete guest counts (1, 2, 3, 4 guests) after RobustScaler + Yeo-Johnson, "
                "while PC2 stretches bookings by stay length, lead time, and price (ADR)."
            )

        with s2:
            st.subheader("2D PCA Scatter Plot Colored by Actual `CustomerType`")
            fig_ct = px.scatter(
                plot_df, x="PC1", y="PC2", color="CustomerType", opacity=0.5,
                title="Actual CustomerType in 2D PCA Space (External Validation)",
            )
            st.plotly_chart(fig_ct, use_container_width=True)
            st.caption(
                "**Meaning:** Shows how real hotel `CustomerType` labels (kept strictly out of clustering to avoid leakage) map onto the discovered 2D PCA space."
            )

        if (CLU_OUT_DIR / "clustering_baseline_vs_tuned.csv").exists():
            st.subheader("Baseline vs. Tuned Silhouette & Davies-Bouldin")
            df_ce = pd.read_csv(CLU_OUT_DIR / "clustering_baseline_vs_tuned.csv")
            df_ce["Label"] = df_ce["Algorithm"] + " (" + df_ce["Stage"] + " - " + df_ce["Hyperparameters"] + ")"
            m1, m2 = st.columns(2)
            with m1:
                st.plotly_chart(px.bar(df_ce, x="Label", y="Silhouette", color="Stage", title="Silhouette Score (Higher is Better)"), use_container_width=True)
            with m2:
                st.plotly_chart(px.bar(df_ce, x="Label", y="Davies_Bouldin", color="Stage", title="Davies-Bouldin Index (Lower is Better)"), use_container_width=True)
            st.caption(
                "**Meaning:** Applying Yeo-Johnson + RobustScaler + OneHot(drop='first') + PCA(2) dramatically improves separation for K-Means, GMM, and Agglomerative. "
                "Baseline DBSCAN's high Silhouette (0.74) is an artifact of discarding almost all points as noise (MinSize = 8), whereas Tuned DBSCAN keeps 98.3% of bookings."
            )

    with tab_eval:
        st.subheader("Baseline vs Tuned Clustering Comparison")
        if (CLU_OUT_DIR / "clustering_baseline_vs_tuned.csv").exists():
            st.dataframe(pd.read_csv(CLU_OUT_DIR / "clustering_baseline_vs_tuned.csv"), use_container_width=True)

    with tab_tune:
        st.subheader("Hyperparameter Tuning Grid (38 Runs)")
        if (CLU_OUT_DIR / "clustering_tuning_results.csv").exists():
            st.dataframe(pd.read_csv(CLU_OUT_DIR / "clustering_tuning_results.csv"), use_container_width=True)


# ====================================================
# PAGE 5: MODELS, HOW THEY WORK & ARTIFACTS
# ====================================================
elif page == "🏆 Models, How They Work & Artifacts":
    st.title("🏆 Selected Models, Simple Explanations & Local Artifacts")

    col1, col2, col3 = st.columns(3)
    col1.info("**Regression (ADR)**\n\nSelected: `weighted_blend`\nTest R² = `0.8873` | MAE = `€7.55` | RMSE = `€13.16`")
    col2.info("**Classification (IsCanceled)**\n\nSelected: `xgboost_tuned`\nTest F1 = `0.6673` | ROC-AUC = `0.8555`")
    col3.info("**Clustering (Segments)**\n\nSelected: `kmeans` / `gmm_k4`\nSilhouette = `0.4380` | DB = `0.7661`")

    st.subheader("Simple Guide: How Each Model Works")
    with st.expander("💰 Regression Models (Predicting ADR)"):
        st.markdown("""
        - **XGBoost Regressor:** Builds decision trees one after another, where each new tree fixes the pricing errors of the previous trees, using L2 regularization to prevent overfitting.
        - **LightGBM Regressor:** Also gradient-boosted trees, but grows trees leaf-by-leaf (fastest on large datasets) and captures sharp price jumps well.
        - **CatBoost Regressor:** Builds symmetric (oblivious) trees where every node at the same depth uses the same split, reducing variance and overfitting.
        - **Weighted Ensemble (`0.30 XGB + 0.50 LGBM + 0.20 CatBoost`):** Averages predictions from all three tuned models so individual errors cancel out, giving the best overall R² (`0.8873`).
        """)

    with st.expander("❌ Classification Models (Predicting IsCanceled)"):
        st.markdown("""
        - **Logistic Regression:** Draws a single linear boundary and converts the weighted sum of features into a cancellation probability (0–1) via the sigmoid function.
        - **Decision Tree:** Splits bookings step-by-step using if/else rules (e.g., `DepositType == Non Refund?`, `LeadTime > 90?`). Easy to read, prone to overfitting if unpruned.
        - **Random Forest:** Trains hundreds of independent decision trees on random subsets of rows and features, then takes a majority vote to reduce overfitting.
        - **HistGradientBoosting / XGBoost / LightGBM:** Sequential boosted trees that focus heavily on hard-to-classify bookings; adding class weighting (`balanced` / `scale_pos_weight`) prevents the model from ignoring the 30% canceled minority class.
        """)

    with st.expander("🧩 Clustering Models & Dimensionality Reduction"):
        st.markdown("""
        - **PCA (Principal Component Analysis):** Unsupervised dimensionality reduction that rotates features into new orthogonal axes (`PC1`, `PC2`, ...) capturing the maximum variance while removing sparse one-hot noise.
        - **LDA (Linear Discriminant Analysis):** Supervised dimensionality reduction for classification that projects features onto 1 axis maximizing separation between Canceled and Not Canceled.
        - **K-Means:** Places `k` centroids, assigns every booking to its nearest centroid (Euclidean distance), and moves centroids to cluster centers until convergence.
        - **Gaussian Mixture Model (GMM):** Soft/probabilistic clustering that fits `k` elliptical Gaussian distributions (`cov='full'`) and outputs the probability that a booking belongs to each cluster.
        - **Agglomerative Hierarchical Clustering:** Starts with each booking as its own cluster and repeatedly merges the two closest clusters using **Ward linkage** (minimizing within-cluster variance), producing a dendrogram tree. Since it has no `.predict()`, a `10-NN` classifier learns its boundaries for live inference.
        - **DBSCAN:** Groups points packed densely within radius `eps` (at least `min_samples` neighbors) and flags isolated outliers as noise (`-1`). Also paired with `10-NN` for live inference.
        """)

    st.subheader("Saved Inference Artifacts Check")
    for folder in ["regression", "classification", "clustering"]:
        files = sorted((ROOT / "artifacts" / folder).glob("*.joblib"))
        st.write(f"**`artifacts/{folder}/`** ({len(files)} files): " + ", ".join(f.name for f in files))

    st.markdown("---")
    st.subheader("Retrain Clustering Artifacts (Optional)")
    if st.button("Re-run Clustering Training (`src.clustering.train`)"):
        with st.spinner("Training all 6 clustering models..."):
            run_all_clustering()
        st.success("Clustering artifacts regenerated!")