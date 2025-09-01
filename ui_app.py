import io
import os
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Import core functions from CLI app
from app import (
    generate_synthetic,
    TrainConfig,
    train as train_fn,
    evaluate as evaluate_fn,
)


MODEL_PATH = "artifacts/model.joblib"
TEST_PREDS_PATH = "artifacts/test_predictions.csv"


def load_model(path: str = MODEL_PATH):
    return joblib.load(path)


def ensure_artifacts() -> bool:
    return os.path.exists(MODEL_PATH) and os.path.exists(TEST_PREDS_PATH)


def section_header(title: str, subtitle: Optional[str] = None):
    st.markdown(f"## {title}")
    if subtitle:
        st.caption(subtitle)


def page_report():
    section_header("Model Report", "Held-out test set from last training run")
    if not os.path.exists(TEST_PREDS_PATH):
        st.warning("No test predictions found. Train a model first in the 'Generate + Train' tab.")
        return
    df = pd.read_csv(TEST_PREDS_PATH)
    if "predicted_price" not in df.columns:
        st.error("'predicted_price' column missing in test predictions.")
        return

    target = "price"
    if target not in df.columns:
        st.error("'price' column not found in test predictions.")
        return

    y_true = df[target].astype(float)
    y_pred = df["predicted_price"].astype(float)
    mae = float(np.mean(np.abs(y_pred - y_true)))
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    r2 = 1.0 - float(np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))

    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"£{mae:,.0f}")
    c2.metric("RMSE", f"£{rmse:,.0f}")
    c3.metric("R²", f"{r2:.3f}")

    with st.expander("Preview test predictions"):
        st.dataframe(df.head(50), use_container_width=True)

    fig_scatter = px.scatter(
        pd.DataFrame({"Actual": y_true, "Predicted": y_pred}),
        x="Actual",
        y="Predicted",
        opacity=0.5,
        title="Actual vs. Predicted",
    )
    lims = [float(min(y_true.min(), y_pred.min())), float(max(y_true.max(), y_pred.max()))]
    fig_scatter.add_shape(type="line", x0=lims[0], y0=lims[0], x1=lims[1], y1=lims[1], line=dict(color="red", dash="dash"))
    st.plotly_chart(fig_scatter, use_container_width=True)

    residuals = y_pred - y_true
    fig_hist = px.histogram(residuals, nbins=40, title="Residuals (Predicted − Actual)")
    st.plotly_chart(fig_hist, use_container_width=True)

    if "location" in df.columns:
        mae_by_loc = (
            df.assign(abs_err=lambda d: (d["predicted_price"] - d[target]).abs())
            .groupby("location")["abs_err"]
            .mean()
            .sort_values(ascending=False)
            .head(20)
            .reset_index()
        )
        fig_bar = px.bar(mae_by_loc, x="abs_err", y="location", orientation="h", title="MAE by Location (Top 20)")
        st.plotly_chart(fig_bar, use_container_width=True)


def page_evaluate():
    section_header("Evaluate Labeled CSV", "Upload a CSV with the target column to score and visualize")
    uploaded = st.file_uploader("Upload labeled CSV", type=["csv"])
    target = st.text_input("Target column", value="price")
    run_eval = st.button("Evaluate")
    if run_eval:
        if uploaded is None:
            st.warning("Please upload a CSV file.")
            return
        df = pd.read_csv(uploaded)
        if target not in df.columns:
            st.error(f"Target column '{target}' not found in uploaded CSV.")
            return
        if not os.path.exists(MODEL_PATH):
            st.error("Model not found. Train a model in the 'Generate + Train' tab first.")
            return
        # Save temp file to reuse evaluate() logic
        tmp_path = "_tmp_eval.csv"
        df.to_csv(tmp_path, index=False)
        metrics = evaluate_fn(MODEL_PATH, tmp_path, target, json_orient="records", output_path=None)
        y_true = df[target].astype(float)
        model = load_model(MODEL_PATH)
        preds = model.predict(df.drop(columns=[target]))
        df_out = df.copy()
        df_out["predicted_price"] = preds

        c1, c2, c3 = st.columns(3)
        c1.metric("MAE", f"£{metrics['mae']:,.0f}")
        c2.metric("RMSE", f"£{metrics['rmse']:,.0f}")
        c3.metric("R²", f"{metrics['r2']:.3f}")

        with st.expander("Preview predictions"):
            st.dataframe(df_out.head(50), use_container_width=True)
        csv_buf = io.StringIO()
        df_out.to_csv(csv_buf, index=False)
        st.download_button("Download predictions CSV", data=csv_buf.getvalue(), file_name="evaluation_predictions.csv", mime="text/csv")

        fig_scatter = px.scatter(pd.DataFrame({"Actual": y_true, "Predicted": preds}), x="Actual", y="Predicted", opacity=0.5, title="Actual vs. Predicted")
        lims = [float(min(y_true.min(), preds.min())), float(max(y_true.max(), preds.max()))]
        fig_scatter.add_shape(type="line", x0=lims[0], y0=lims[0], x1=lims[1], y1=lims[1], line=dict(color="red", dash="dash"))
        st.plotly_chart(fig_scatter, use_container_width=True)


def page_predict():
    section_header("Predict Unlabeled CSV", "Upload rows without the target to get price predictions")
    uploaded = st.file_uploader("Upload CSV for prediction", type=["csv"])
    run_pred = st.button("Predict")
    if run_pred:
        if uploaded is None:
            st.warning("Please upload a CSV file.")
            return
        if not os.path.exists(MODEL_PATH):
            st.error("Model not found. Train a model in the 'Generate + Train' tab first.")
            return
        df = pd.read_csv(uploaded)
        model = load_model(MODEL_PATH)
        preds = model.predict(df)
        df_out = df.copy()
        df_out["predicted_price"] = preds
        with st.expander("Preview predictions"):
            st.dataframe(df_out.head(50), use_container_width=True)
        csv_buf = io.StringIO()
        df_out.to_csv(csv_buf, index=False)
        st.download_button("Download predictions CSV", data=csv_buf.getvalue(), file_name="predictions.csv", mime="text/csv")


def page_generate_train():
    section_header("Generate + Train", "Create synthetic data and train a new model")
    rows = st.slider("Rows to generate", min_value=1000, max_value=20000, step=1000, value=6000)
    n_estimators = st.slider("RandomForest n_estimators", 50, 1000, 300, 50)
    max_depth = st.selectbox("RandomForest max_depth", options=[None, 5, 10, 20, 40])
    test_size = st.slider("Test size fraction", 0.1, 0.5, 0.2, 0.05)
    rs = st.number_input("Random state", value=42, step=1)
    run = st.button("Generate data and train model")
    if run:
        generate_synthetic(rows, "london_house_prices.csv", "new_listings.csv", random_state=rs)
        cfg = TrainConfig(
            data_path="london_house_prices.csv",
            target="price",
            model_path=MODEL_PATH,
            test_size=float(test_size),
            random_state=int(rs),
            n_estimators=int(n_estimators),
            max_depth=None if max_depth is None else int(max_depth),
            cv=None,
        )
        metrics = train_fn(cfg)
        st.success("Training complete.")
        c1, c2, c3 = st.columns(3)
        c1.metric("MAE", f"£{metrics['mae']:,.0f}")
        c2.metric("RMSE", f"£{metrics['rmse']:,.0f}")
        c3.metric("R²", f"{metrics['r2']:.3f}")
        if os.path.exists(TEST_PREDS_PATH):
            st.info("Test predictions saved. Head to the Report tab to visualize.")


def main():
    st.set_page_config(page_title="London House Prices", layout="wide")
    st.sidebar.title("London House Price Prediction")
    st.sidebar.caption("Interactive dashboard")
    page = st.sidebar.radio(
        "Navigate",
        (
            "Report (Test Set)",
            "Evaluate Labeled CSV",
            "Predict Unlabeled CSV",
            "Generate + Train",
        ),
    )

    if page == "Report (Test Set)":
        page_report()
    elif page == "Evaluate Labeled CSV":
        page_evaluate()
    elif page == "Predict Unlabeled CSV":
        page_predict()
    elif page == "Generate + Train":
        page_generate_train()


if __name__ == "__main__":
    main()

