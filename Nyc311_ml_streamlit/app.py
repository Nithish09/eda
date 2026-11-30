from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path
from typing import Optional

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/nyc311_streamlit_mpl_cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nyc311_features as nf  # 41-predictor models from final_combined_models.ipynb (section 14g)


st.set_page_config(
    page_title="NYC 311 Heating ML Dashboard",
    page_icon="🏙️",
    layout="wide",
)

APP_DIR = Path(__file__).resolve().parent
NOTEBOOK_DIR = APP_DIR.parent
ARTIFACT_ROOT = NOTEBOOK_DIR / "nyc311_ml_artifacts"
RUN_ROOT = ARTIFACT_ROOT / "hyperparameter_runs"
DATA_PATH = NOTEBOOK_DIR / "data" / "heating_clean_tableau.csv"
HISTORY_PATH = ARTIFACT_ROOT / "request_history.parquet"

NUMERIC_FEATURES = [
    "created_year", "created_month", "created_weekday", "created_hour",
    "month_sin", "month_cos", "weekday_sin", "weekday_cos",
    "hour_sin", "hour_cos", "latitude", "longitude",
    "city_volume_before", "building_same_day_before", "building_prior_365d",
]
CATEGORICAL_FEATURES = [
    "borough", "incident_zip", "community_board", "council_district",
    "police_precinct", "open_data_channel", "problem_detail",
    "additional_details", "street_name", "heat_season", "season",
    "building_history_bucket",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

PALETTE = {
    "blue": "#0072B2", "orange": "#D55E00", "teal": "#009E73",
    "gold": "#E69F00", "purple": "#CC79A7", "navy": "#17324D",
    "gray": "#6B7280", "light_blue": "#56B4E9",
}


@st.cache_data(show_spinner=False)
def load_csv(path_string: str) -> pd.DataFrame:
    path = Path(path_string)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_predictions(paths: tuple[str, ...]) -> pd.DataFrame:
    frames = []
    for path_string in paths:
        try:
            frames.append(pd.read_parquet(path_string))
        except Exception:
            continue
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_eda_sample(path_string: str, sample_rows: int) -> pd.DataFrame:
    path = Path(path_string)
    usecols = [
        "Created Date", "Resolution Hours", "Borough", "Heat Season",
        "Created Month", "Created Year", "Slow Over 72h",
    ]
    if not path.exists():
        return pd.DataFrame()
    pieces = []
    per_chunk = max(1000, sample_rows // 10)
    for index, chunk in enumerate(pd.read_csv(path, usecols=usecols, chunksize=200_000, low_memory=False)):
        if len(chunk) > per_chunk:
            chunk = chunk.sample(per_chunk, random_state=42 + index)
        pieces.append(chunk)
    frame = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=usecols)
    if len(frame) > sample_rows:
        frame = frame.sample(sample_rows, random_state=42)
    frame["Created Date"] = pd.to_datetime(frame["Created Date"], errors="coerce")
    frame["Resolution Hours"] = pd.to_numeric(frame["Resolution Hours"], errors="coerce")
    frame = frame.dropna(subset=["Created Date", "Resolution Hours"])
    frame = frame.loc[frame["Resolution Hours"] >= 0].copy()
    frame["heat_season_label"] = frame["Heat Season"].map({
        True: "HEATING SEASON", False: "OFF-SEASON",
        "True": "HEATING SEASON", "False": "OFF-SEASON",
    }).fillna(frame["Heat Season"].astype(str))
    frame["log_hours"] = np.log1p(frame["Resolution Hours"])
    return frame


@st.cache_resource(show_spinner=False)
def load_bundle(path_string: str):
    import joblib
    return joblib.load(path_string)


def bundle_paths() -> list[Path]:
    return sorted(RUN_ROOT.glob("*.joblib"), reverse=True)


def bundle_label(path: Path) -> str:
    bundle = load_bundle(str(path))
    family = bundle.get("model_family", "Saved model")
    return str(family)


def bundle_family(path: Path) -> str:
    return bundle_label(path)


def latest_bundle_for_family(paths: list[Path], family: str) -> Optional[Path]:
    for path in paths:
        if bundle_family(path) == family:
            return path
    return None


def normalize_category(value) -> str:
    text = "__MISSING__" if pd.isna(value) else str(value).strip().upper()
    return text if text else "__MISSING__"


def history_bucket(value: float) -> str:
    if value <= 0:
        return "0"
    if value <= 4:
        return "1-4"
    if value <= 19:
        return "5-19"
    if value <= 99:
        return "20-99"
    return "100+"


def build_prediction_row(inputs: dict, bundle: dict) -> pd.DataFrame:
    date = pd.Timestamp(inputs["filing_date"])
    hour = int(inputs["filing_hour"])
    month = date.month
    weekday = date.dayofweek
    year = date.year
    prior_365 = float(inputs["building_prior_365d"])
    season_start = year if month >= 10 else year - 1
    row = {
        "created_year": year,
        "created_month": month,
        "created_weekday": weekday,
        "created_hour": hour,
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
        "weekday_sin": np.sin(2 * np.pi * weekday / 7),
        "weekday_cos": np.cos(2 * np.pi * weekday / 7),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "latitude": float(inputs["latitude"]),
        "longitude": float(inputs["longitude"]),
        "city_volume_before": float(inputs["city_volume_before"]),
        "building_same_day_before": float(inputs["building_same_day_before"]),
        "building_prior_365d": prior_365,
        "borough": inputs["borough"],
        "incident_zip": inputs["incident_zip"],
        "community_board": inputs["community_board"],
        "council_district": inputs["council_district"],
        "police_precinct": inputs["police_precinct"],
        "open_data_channel": inputs["open_data_channel"],
        "problem_detail": inputs["problem_detail"],
        "additional_details": inputs["additional_details"],
        "street_name": inputs["street_name"],
        "heat_season": "OFF-SEASON" if month in [6, 7, 8, 9] else "HEATING SEASON",
        "season": f"{season_start}-{(season_start + 1) % 100:02d}",
        "building_history_bucket": history_bucket(prior_365),
    }
    frame = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    rare_levels = bundle.get("rare_levels", {})
    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].map(normalize_category)
        allowed = set(str(x) for x in rare_levels.get(column, set()))
        if allowed:
            frame.loc[~frame[column].isin(allowed), column] = "__RARE__"
    return frame


@st.cache_resource(show_spinner="Loading the request history...")
def load_history(path_string: str) -> "nf.RequestHistory":
    return nf.RequestHistory.from_parquet(path_string)


def predict(bundle: dict, row: pd.DataFrame) -> float:
    if nf.is_41_bundle(bundle):
        return float(nf.predict_hours(bundle, row)[0])
    model = bundle["model"]
    prediction_log = float(model.predict(row[FEATURE_COLUMNS])[0])
    return float(max(np.expm1(prediction_log), 0.0))


def feature_importance(bundle: dict) -> pd.DataFrame:
    if nf.is_41_bundle(bundle):
        return nf.fitted_importance(bundle)
    model = bundle["model"]
    if not hasattr(model, "named_steps"):
        return pd.DataFrame()
    estimator = model.named_steps.get("model")
    preprocessor = model.named_steps.get("preprocess")
    if estimator is None or preprocessor is None:
        return pd.DataFrame()
    try:
        names = list(preprocessor.get_feature_names_out())
    except Exception:
        names = list(FEATURE_COLUMNS)
    values = None
    method = "fitted-model importance"
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        values = np.abs(np.asarray(estimator.coef_, dtype=float).reshape(-1))
        method = "absolute coefficient magnitude"
    elif type(estimator).__name__ == "HistGradientBoostingRegressor" and hasattr(estimator, "_predictors"):
        values = np.zeros(len(names), dtype=float)
        for stage in estimator._predictors:
            for tree in stage:
                nodes = tree.nodes
                split_nodes = nodes[nodes["is_leaf"] == 0]
                for feature_index, gain in zip(split_nodes["feature_idx"], split_nodes["gain"]):
                    if 0 <= int(feature_index) < len(values):
                        values[int(feature_index)] += max(float(gain), 0.0)
        method = "HistGradientBoosting split-gain importance"
    if values is None or len(values) != len(names):
        return pd.DataFrame()
    rows = []
    for name, value in zip(names, values):
        clean = str(name).lower()
        if "__" in clean:
            clean = clean.split("__", 1)[1]
        base = next((feature for feature in FEATURE_COLUMNS if clean == feature or clean.startswith(feature + "_")), clean)
        rows.append({"feature": base, "importance": value, "method": method})
    return (
        pd.DataFrame(rows)
        .groupby(["feature", "method"], as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
    )


def shap_for_row(bundle: dict, row: pd.DataFrame) -> pd.DataFrame:
    if nf.is_41_bundle(bundle):
        values = nf.contributions(bundle, row).iloc[0]
        result = values.rename("shap_value").rename_axis("feature").reset_index()
        return result.assign(abs_shap=lambda d: d["shap_value"].abs()).sort_values("abs_shap", ascending=False)
    import shap
    model = bundle["model"]
    preprocessor = model.named_steps["preprocess"]
    estimator = model.named_steps["model"]
    transformed = preprocessor.transform(row[FEATURE_COLUMNS])
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    if estimator.__class__.__name__ in {"LinearRegression", "Ridge"}:
        values = shap.LinearExplainer(estimator, transformed)(transformed).values
    else:
        values = shap.TreeExplainer(estimator)(transformed).values
    if values.ndim == 3:
        values = values[:, :, 0]
    names = list(preprocessor.get_feature_names_out())
    rows = []
    for name, value in zip(names, values[0]):
        clean = str(name).lower()
        if "__" in clean:
            clean = clean.split("__", 1)[1]
        base = next((feature for feature in FEATURE_COLUMNS if clean == feature or clean.startswith(feature + "_")), clean)
        rows.append({"feature": base, "shap_value": float(value)})
    result = pd.DataFrame(rows).groupby("feature", as_index=False)["shap_value"].sum()
    return result.assign(abs_shap=lambda d: d["shap_value"].abs()).sort_values("abs_shap", ascending=False)


def apply_theme(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Arial", size=13, color=PALETTE["navy"]),
        title_font=dict(size=17),
        hoverlabel=dict(bgcolor="white"),
        margin=dict(l=55, r=25, t=70, b=55),
    )
    return fig


def metric_chart(comparison: pd.DataFrame, metric: str) -> go.Figure:
    plot = comparison.copy()
    plot["display_model"] = plot["model_family"].astype(str)
    plot["split_label"] = plot["split"].astype(str).str.title()
    fig = px.bar(
        plot,
        x="display_model",
        y=metric,
        color="split_label",
        barmode="group",
        color_discrete_map={"Validation": PALETTE["blue"], "Test": PALETTE["orange"]},
        labels={metric: f"{metric.replace('_hours', '')} (hours)", "display_model": "Regression model"},
        title=f"{metric.replace('_hours', '')} comparison: chronological validation vs final test",
        text_auto=".2f",
    )
    fig.update_layout(legend_title_text="Evaluation split", height=420, xaxis_tickangle=-25)
    return fig


def load_cv_results() -> pd.DataFrame:
    family_map = {
        "Linear_Regression": "Linear Regression",
        "Ridge_Regression": "Ridge Regression",
        "Gradient_Boosting": "Gradient Boosting",
        "Random_Forest": "Random Forest",
        "LightGBM": "LightGBM",
        "XGBoost": "XGBoost",
    }
    frames = []
    for path in RUN_ROOT.glob("*_cv_results.csv"):
        frame = load_csv(str(path))
        if frame.empty:
            continue
        family = next((label for token, label in family_map.items() if path.name.startswith(token)), path.stem)
        frame["model_family"] = family
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def latest_prediction_view(predictions: pd.DataFrame, family: str) -> pd.DataFrame:
    view = predictions.loc[predictions["model_family"].eq(family)].copy()
    if view.empty or "run_id" not in view.columns:
        return view
    run_ids = view["run_id"].dropna().astype(str).unique().tolist()
    if run_ids:
        view = view.loc[view["run_id"].astype(str).eq(sorted(run_ids)[-1])].copy()
    return view


def best_test_row(evaluation: pd.DataFrame, family: str) -> pd.Series:
    view = evaluation.loc[(evaluation["model_family"].eq(family)) & (evaluation["split"].eq("test"))]
    return view.iloc[0] if not view.empty else pd.Series(dtype=object)


def render_ml_rich(
    evaluation: pd.DataFrame,
    baseline: pd.DataFrame,
    subgroups: pd.DataFrame,
    cv_results: pd.DataFrame,
    selected_model: str,
    selected_predictions: pd.DataFrame,
    subgroup_dimension: str,
) -> None:
    """Render the complete ML-results section using notebook artifact tables."""
    st.subheader("ML results")
    st.caption(
        "Validation selects the candidate; the chronological final test period is evaluated once after train-plus-validation refitting."
    )
    if evaluation.empty:
        st.warning("No evaluation results were found. Run the notebook's ML sections first.")
        return

    left, right = st.columns(2)
    with left:
        st.plotly_chart(apply_theme(metric_chart(evaluation, "MAE_hours")), width="stretch")
        st.caption("ML visual 1 — Which models minimize typical absolute error?")
    with right:
        st.plotly_chart(apply_theme(metric_chart(evaluation, "RMSE_hours")), width="stretch")
        st.caption("ML visual 2 — Which models are most affected by large misses?")

    selected_test = best_test_row(evaluation, selected_model)
    test_baselines = baseline.loc[baseline["split"].eq("test")].copy() if not baseline.empty else pd.DataFrame()
    if not selected_test.empty and not test_baselines.empty:
        benchmark = test_baselines[["model_family", "MAE_hours", "RMSE_hours"]].copy()
        benchmark = pd.concat([
            benchmark,
            pd.DataFrame([{
                "model_family": selected_model,
                "MAE_hours": float(selected_test["MAE_hours"]),
                "RMSE_hours": float(selected_test["RMSE_hours"]),
            }]),
        ], ignore_index=True)
        fig = px.bar(
            benchmark,
            x="model_family",
            y="MAE_hours",
            color="model_family",
            text_auto=".2f",
            labels={"model_family": "Test benchmark", "MAE_hours": "Final-test MAE (hours)"},
            title="ML visual 3 — Selected model versus filing-time median baselines",
            color_discrete_sequence=[PALETTE["gray"], PALETTE["teal"], PALETTE["gold"], PALETTE["orange"]],
        )
        fig.update_layout(height=410, xaxis_tickangle=-25, showlegend=False)
        st.plotly_chart(apply_theme(fig), width="stretch")
        st.caption("Baselines use only filing-time information: global, heat-season, and filing-month medians.")
        best_baseline = test_baselines.sort_values("MAE_hours").iloc[0]
        delta = float(best_baseline["MAE_hours"]) - float(selected_test["MAE_hours"])
        if delta < 0:
            st.warning(f"The best filing-time baseline still has lower test MAE by {-delta:.2f} hours.")
        else:
            st.success(f"The selected model improves on the best filing-time baseline by {delta:.2f} hours of MAE.")

    selected_cv = cv_results.loc[cv_results["model_family"].eq(selected_model)].copy() if not cv_results.empty else pd.DataFrame()
    if not selected_cv.empty and "mean_test_MAE_hours" in selected_cv.columns:
        cv_plot = selected_cv.copy()
        cv_plot["cv_mae_hours"] = cv_plot["mean_test_MAE_hours"].abs()
        cv_plot = cv_plot.sort_values("cv_mae_hours").head(20).reset_index(drop=True)
        cv_plot["candidate"] = np.arange(1, len(cv_plot) + 1)
        color_col = "param_model__learning_rate" if "param_model__learning_rate" in cv_plot.columns else None
        fig = px.scatter(
            cv_plot,
            x="candidate",
            y="cv_mae_hours",
            color=color_col,
            hover_data=[column for column in [
                "param_model__n_estimators", "param_model__max_depth", "param_model__num_leaves",
                "param_model__learning_rate", "rank_test_MAE_hours",
            ] if column in cv_plot.columns],
            labels={"cv_mae_hours": "Chronological validation MAE (hours)", "candidate": "Candidate ranked by MAE"},
            title=f"ML visual 4 — Hyperparameter candidates for {selected_model}",
        )
        st.plotly_chart(apply_theme(fig), width="stretch")
        st.caption("Lower points are better; candidates are evaluated using the notebook's chronological PredefinedSplit.")

    if selected_predictions.empty:
        st.info("No saved predictions are available for the selected model.")
        return
    test_predictions = selected_predictions.loc[selected_predictions["split"].eq("test")].copy()
    if test_predictions.empty:
        test_predictions = selected_predictions.copy()
    sample = test_predictions.sample(min(12000, len(test_predictions)), random_state=42)
    actual_pred = px.scatter(
        sample,
        x="actual_hours",
        y="predicted_hours",
        color="heat_season",
        color_discrete_map={"HEATING SEASON": PALETTE["orange"], "OFF-SEASON": PALETTE["teal"]},
        labels={"actual_hours": "Actual closure time (hours)", "predicted_hours": "Predicted closure time (hours)"},
        title=f"ML visual 5 — Actual vs predicted closure time ({selected_model})",
        opacity=0.45,
    )
    max_axis = float(max(
        test_predictions["actual_hours"].quantile(0.995),
        test_predictions["predicted_hours"].quantile(0.995),
    ))
    actual_pred.add_trace(go.Scatter(
        x=[0, max_axis], y=[0, max_axis], mode="lines", name="Perfect prediction",
        line=dict(color=PALETTE["gray"], dash="dash"),
    ))
    st.plotly_chart(apply_theme(actual_pred), width="stretch")
    st.caption("ML visual 5 — Are predictions close to the ideal actual = predicted line?")

    ml_left, ml_right = st.columns(2)
    with ml_left:
        fig = px.histogram(
            test_predictions,
            x="residual_hours",
            nbins=80,
            color_discrete_sequence=[PALETTE["purple"]],
            labels={"residual_hours": "Residual (actual − predicted, hours)", "count": "Requests"},
            title="ML visual 6 — Residual distribution",
        )
        fig.add_vline(x=0, line_dash="dash", line_color=PALETTE["gray"])
        st.plotly_chart(apply_theme(fig), width="stretch")
    with ml_right:
        bucket = test_predictions.groupby("duration_bucket", observed=False).agg(
            requests=("actual_hours", "size"),
            MAE_hours=("absolute_error_hours", "mean"),
            median_error_hours=("absolute_error_hours", "median"),
        ).reset_index()
        fig = px.bar(
            bucket,
            x="duration_bucket",
            y="MAE_hours",
            color="duration_bucket",
            text_auto=".1f",
            labels={"duration_bucket": "Actual-duration bucket", "MAE_hours": "Mean absolute error (hours)"},
            title="ML visual 7 — Error by actual-duration bucket",
            hover_data={"requests": ":,", "median_error_hours": ":.2f"},
            color_discrete_sequence=[PALETTE["blue"], PALETTE["teal"], PALETTE["gold"], PALETTE["orange"], PALETTE["purple"]],
        )
        st.plotly_chart(apply_theme(fig), width="stretch")

    subgroup_plot = subgroups.loc[
        subgroups["model_family"].eq(selected_model) & subgroups["dimension"].eq(subgroup_dimension)
    ].sort_values("MAE_hours", ascending=False) if not subgroups.empty else pd.DataFrame()
    if not subgroup_plot.empty:
        fig = px.bar(
            subgroup_plot,
            x="group",
            y="MAE_hours",
            color="RMSE_hours",
            text_auto=".1f",
            color_continuous_scale="Blues",
            labels={"group": subgroup_dimension, "MAE_hours": "MAE (hours)", "RMSE_hours": "RMSE (hours)"},
            title=f"ML visual 8 — Error by {subgroup_dimension.lower()} ({selected_model})",
            hover_data={"requests": ":,", "MedianAE_hours": ":.2f"},
        )
        st.plotly_chart(apply_theme(fig), width="stretch")
        st.caption("The left-side subgroup selector controls this chart.")

    try:
        calibration = (
            test_predictions.assign(
                prediction_decile=pd.qcut(test_predictions["predicted_hours"], 10, duplicates="drop")
            )
            .groupby("prediction_decile", observed=True)
            .agg(
                requests=("actual_hours", "size"),
                actual_median_hours=("actual_hours", "median"),
                predicted_median_hours=("predicted_hours", "median"),
            )
            .reset_index()
        )
        calibration["prediction_decile"] = calibration["prediction_decile"].astype(str)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=calibration["predicted_median_hours"],
            y=calibration["actual_median_hours"],
            mode="lines+markers",
            name="Observed test deciles",
            line=dict(color=PALETTE["blue"], width=3),
            customdata=calibration[["prediction_decile", "requests"]],
            hovertemplate="Predicted median: %{x:.1f} h<br>Actual median: %{y:.1f} h<br>Requests: %{customdata[1]:,}<extra></extra>",
        ))
        calibration_max = float(calibration[["predicted_median_hours", "actual_median_hours"]].max().max())
        fig.add_trace(go.Scatter(
            x=[0, calibration_max], y=[0, calibration_max], mode="lines", name="Perfect calibration",
            line=dict(color=PALETTE["gray"], dash="dash"),
        ))
        fig.update_layout(
            title="ML visual 9 — Calibration by predicted-hours decile",
            xaxis_title="Median predicted closure time (hours)",
            yaxis_title="Median actual closure time (hours)",
            height=440,
        )
        st.plotly_chart(apply_theme(fig), width="stretch")
    except Exception:
        st.info("Calibration could not be computed for this prediction file.")

    st.markdown("**Selected-model evaluation rows**")
    selected_rows = evaluation.loc[evaluation["model_family"].eq(selected_model)].copy()
    columns = ["split", "n_rows", "MAE_hours", "RMSE_hours", "R2_hours", "MedianAE_hours", "Log_RMSE"]
    st.dataframe(selected_rows[[column for column in columns if column in selected_rows.columns]].round(3), width="stretch", hide_index=True)


def render_subgroups_rich(subgroups: pd.DataFrame, selected_model: str, subgroup_dimension: str) -> None:
    st.subheader("Subgroup errors")
    st.caption("The sidebar selector controls borough, heat season, year, workload band, or duration bucket.")
    if subgroups.empty:
        st.info("No subgroup_metrics.csv was found.")
        return
    view = subgroups.loc[
        subgroups["model_family"].eq(selected_model) & subgroups["dimension"].eq(subgroup_dimension)
    ].copy()
    if view.empty:
        st.info(f"No subgroup rows are available for {selected_model} and {subgroup_dimension}.")
        return
    metric = st.selectbox("Subgroup metric", ["MAE_hours", "RMSE_hours", "MedianAE_hours"], key="rich_subgroup_metric")
    fig = px.bar(
        view.sort_values(metric, ascending=False),
        x="group",
        y=metric,
        color=metric,
        text_auto=".2f",
        color_continuous_scale="Blues",
        labels={metric: metric.replace("_", " "), "group": subgroup_dimension},
        title=f"{metric.replace('_', ' ')} by {subgroup_dimension.lower()} — {selected_model}",
        hover_data={"requests": ":,"},
    )
    fig.update_layout(height=460)
    st.plotly_chart(apply_theme(fig), width="stretch")
    st.dataframe(view.round(3), width="stretch", hide_index=True)


def render_explainability_rich(bundle: Optional[dict], selected_model: str, top_k: int) -> None:
    st.subheader("Model explainability")
    st.caption(
        "Explainability is tied to the model selected on the left. "
        "Positive local SHAP values push predicted log-hours longer; negative values push them shorter."
    )
    if bundle is None:
        st.info("No saved model bundle is available for explainability.")
        return

    importance = feature_importance(bundle)
    if importance.empty:
        st.warning(f"No compatible fitted-model importance is available for {selected_model}.")
    else:
        view = importance.head(top_k).sort_values("importance")
        fig = px.bar(
            view,
            x="importance",
            y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale="Blues",
            labels={"importance": "Importance", "feature": "Filing-time feature"},
            title=f"Explainability visual 1 — Global feature importance ({selected_model})",
        )
        fig.update_layout(height=max(420, top_k * 30), coloraxis_showscale=False)
        st.plotly_chart(apply_theme(fig), width="stretch")
        st.caption(f"Method: {importance['method'].iloc[0]}. This is predictive importance, not a causal effect.")

    permutation_path = ARTIFACT_ROOT / "permutation_importance.csv"
    if permutation_path.exists():
        permutation = load_csv(str(permutation_path))
        if "model_family" in permutation.columns:
            permutation = permutation.loc[permutation["model_family"].eq(selected_model)]
        value_column = "importance_mae_increase" if "importance_mae_increase" in permutation.columns else None
        if value_column and not permutation.empty:
            view = permutation.sort_values(value_column).tail(top_k)
            fig = px.bar(
                view,
                x=value_column,
                y="feature",
                orientation="h",
                error_x="importance_std" if "importance_std" in view.columns else None,
                color=value_column,
                color_continuous_scale="Oranges",
                title=f"Explainability visual 2 — Permutation feature importance ({selected_model})",
                labels={value_column: "Increase in held-out MAE (hours)", "feature": "Filing-time feature"},
            )
            fig.update_layout(height=max(420, top_k * 30), coloraxis_showscale=False)
            st.plotly_chart(apply_theme(fig), width="stretch")
            st.caption("A larger MAE increase after shuffling means the feature carries more predictive information.")
    else:
        st.info(
            "No saved held-out permutation-importance CSV is available. "
            "The notebook can export it separately; the dynamic fitted-importance chart above remains available for every saved model."
        )

    st.markdown(f"**Explainability visual 3 — Local SHAP for a representative filing ({selected_model})**")
    if st.button("Calculate local SHAP explanation", key="rich_local_shap"):
        try:
            if nf.is_41_bundle(bundle):
                example = bundle["examples"][0]
                row = load_history(str(HISTORY_PATH)).features(example_request(example))
                st.caption(f"Representative filing: {example_label(example)}")
            else:
                inputs = default_inputs()
                row = build_prediction_row(inputs, bundle)
            local = shap_for_row(bundle, row).head(top_k).sort_values("shap_value")
            fig = px.bar(
                local,
                x="shap_value",
                y="feature",
                orientation="h",
                color="shap_value",
                color_continuous_scale=[[0, PALETTE["teal"]], [0.5, "#D9D9D9"], [1, PALETTE["orange"]]],
                labels={"shap_value": "Local SHAP value (log-hours)", "feature": "Filing-time feature"},
                title="Local SHAP contribution to predicted log-hours",
            )
            fig.update_layout(height=max(420, top_k * 30), coloraxis_showscale=False)
            st.plotly_chart(apply_theme(fig), width="stretch")
        except Exception as error:
            st.warning(f"SHAP could not be calculated for this estimator: {error}")


def example_label(example: dict) -> str:
    return (f"{example['Created Date'][:16]} · {str(example['Borough']).title()} · {example['Incident Address']} · "
            f"actually closed in {example['Resolution Hours']:.0f} h")


def example_request(example: dict) -> pd.DataFrame:
    """One request in the shape RequestHistory.features() expects, from a stored test-period example."""
    request = {column: example.get(column, "MISSING") for column in nf.CATEGORICAL}
    request.update({
        "Created Date": pd.Timestamp(example["Created Date"]),
        "Building ID": nf.building_id(example.get("BBL"), example.get("Incident Address"), example.get("Incident Zip")),
        "Latitude": example.get("Latitude"),
        "Longitude": example.get("Longitude"),
    })
    return pd.DataFrame([request])


def render_predict_41(bundle: dict, selected_model: str, selected_predictions: pd.DataFrame, top_k: int) -> None:
    """Predict tab for the 41-predictor models of final_combined_models.ipynb."""
    if not HISTORY_PATH.exists():
        st.warning(f"The request history file is missing ({HISTORY_PATH}). Run section 14g of final_combined_models.ipynb.")
        return
    history = load_history(str(HISTORY_PATH))
    levels = bundle["levels"]
    examples = bundle.get("examples", [])
    st.info(
        f"{selected_model} uses 41 filing-time predictors. You describe the request; the 21 workload, building-history, "
        f"backlog and recent-speed predictors are counted from the request history as it stood at the filing time "
        f"(history: {history.first:%d %b %Y} to {history.last:%d %b %Y})."
    )

    labels = ["Blank form"] + [example_label(example) for example in examples]
    choice = st.selectbox("Start from a real test-period request (optional)", range(len(labels)),
                          index=1 if examples else 0, format_func=lambda i: labels[i], key="p41_example")
    base = examples[choice - 1] if choice > 0 else {}

    def text_value(column, default=""):
        value = base.get(column, default)
        return "" if value is None or value == "MISSING" or (isinstance(value, float) and np.isnan(value)) else str(value)

    def pick(label, column, default):
        options = [value for value in levels[column][:-1]]          # training levels; the last one is the pooled OTHER
        if "MISSING" not in options:
            options.append("MISSING")
        value = base.get(column, default)
        if value not in options:
            options = [value] + options
        return st.selectbox(label, options, index=options.index(value), key=f"p41_{column}_{choice}")

    def number_value(column):
        value = base.get(column)
        return None if value is None or (isinstance(value, float) and np.isnan(value)) else float(value)

    start = pd.Timestamp(base["Created Date"]) if base else history.last.normalize() + pd.Timedelta(hours=12)
    with st.form(f"p41_form_{choice}"):
        p1, p2, p3 = st.columns(3)
        with p1:
            filing_date = st.date_input("Created date", value=start.date())
            filing_time = st.time_input("Created time", value=start.time().replace(second=0), step=60)
            borough = pick("Borough", "Borough", "BRONX")
            incident_zip = st.text_input("Incident ZIP", value=text_value("Incident Zip", "10458"))
            bbl = st.text_input("BBL (10 digits, optional)", value=text_value("BBL"))
            address = st.text_input("Incident address (used when there is no BBL)", value=text_value("Incident Address"))
        with p2:
            problem_detail = pick("Problem detail", "Problem Detail (formerly Descriptor)", "ENTIRE BUILDING")
            additional_details = pick("Additional details", "Additional Details", "NO HEAT")
            channel = pick("Open-data channel", "Open Data Channel Type", "ONLINE")
            community_board = pick("Community board", "Community Board", "07 BRONX")
            council_district = pick("Council district", "Council District", "15")
            police_precinct = pick("Police precinct", "Police Precinct", "Precinct 52")
        with p3:
            street_name = st.text_input("Street name", value=text_value("Street Name"))
            latitude = st.number_input("Latitude", value=number_value("Latitude"), format="%.5f")
            longitude = st.number_input("Longitude", value=number_value("Longitude"), format="%.5f")
        submitted = st.form_submit_button("Predict closure time", type="primary")

    if not submitted:
        return
    created = pd.Timestamp.combine(filing_date, filing_time)
    building = nf.building_id(bbl, address, incident_zip)
    request = pd.DataFrame([{
        "Created Date": created,
        "Building ID": building,
        "Latitude": np.nan if latitude is None else latitude,
        "Longitude": np.nan if longitude is None else longitude,
        "Borough": borough,
        "Incident Zip": nf.normalise_zip(incident_zip),
        "Community Board": community_board,
        "Council District": council_district,
        "Police Precinct": police_precinct,
        "Open Data Channel Type": channel,
        "Problem Detail (formerly Descriptor)": problem_detail,
        "Additional Details": additional_details,
        "BBL": nf.normalise_bbl(bbl),
        "Street Name": " ".join(street_name.upper().split()) or "MISSING",
    }])
    features = history.features(request)
    hours = float(nf.predict_hours(bundle, features)[0])

    if created > history.last or created < history.first:
        st.warning(f"The request history covers {history.first:%d %b %Y} to {history.last:%d %b %Y}. For a request filed outside "
                   f"that range, the workload, backlog and recent-speed predictors are counted only from the history available.")
    if building == "MISSING" or not history.knows_building(building):
        st.caption("This building has no requests in the history, so its track-record predictors are blank; "
                   "the model treats them as missing, as it did in training.")

    test_predictions = selected_predictions.loc[selected_predictions["split"].eq("test")] if not selected_predictions.empty else selected_predictions
    residuals = test_predictions["residual_hours"] if "residual_hours" in test_predictions.columns else pd.Series(dtype=float)
    if residuals.empty:
        interval = "Unavailable"
    else:
        low = max(0.0, hours + float(residuals.quantile(0.10)))
        high = max(low, hours + float(residuals.quantile(0.90)))
        interval = f"{low:.1f}–{high:.1f} h"
    result_cols = st.columns(4)
    result_cols[0].metric("Predicted closure time", f"{hours:.1f} hours")
    result_cols[1].metric("Approx. 80% empirical interval", interval)
    result_cols[2].metric("72-hour flag", "SLOW (>72 h)" if hours > 72 else "UNDER 72 h")
    result_cols[3].metric("Model", selected_model)
    if base:
        st.caption(f"The starting example actually closed in {base['Resolution Hours']:.1f} hours "
                   f"(this applies only if its details were left unchanged).")

    local = shap_for_row(bundle, features).head(top_k).sort_values("shap_value")
    fig = px.bar(
        local,
        x="shap_value",
        y="feature",
        orientation="h",
        color="shap_value",
        color_continuous_scale=[[0, PALETTE["teal"]], [0.5, "#D9D9D9"], [1, PALETTE["orange"]]],
        labels={"shap_value": "Local SHAP value (log-hours)", "feature": "Filing-time feature"},
        title="Local SHAP explanation for this complaint",
    )
    fig.update_layout(height=max(420, top_k * 30), coloraxis_showscale=False)
    st.plotly_chart(apply_theme(fig), width="stretch")

    with st.expander("Show the 41 predictors for this request"):
        source = {column: "request history" for column in nf.HISTORY_FEATURES}
        source.update({column: "calendar" for column in nf.TIME_FEATURES + ["Hours To Business Time", "Is Holiday", "Near Holiday"]})
        display_row = features.T.reset_index()
        display_row.columns = ["feature", "value"]
        display_row["value"] = display_row["value"].astype(str)
        display_row["computed from"] = display_row["feature"].map(source).fillna("your input")
        st.dataframe(display_row, width="stretch", hide_index=True)


def render_predict_rich(
    selected_model: str,
    selected_path: Optional[Path],
    selected_predictions: pd.DataFrame,
    top_k: int,
) -> None:
    st.subheader("Predict closure time for a new complaint")
    if selected_path is None:
        with_bundles = sorted({bundle_family(path) for path in bundle_paths()})
        if with_bundles:
            st.warning(f"No saved model bundle for {selected_model}. Pick one of these models in the sidebar to predict: "
                       f"{', '.join(with_bundles)}.")
        else:
            st.warning("No saved model bundle was found. Run the notebook's ML sections first.")
        return
    bundle = load_bundle(str(selected_path))
    if nf.is_41_bundle(bundle):
        render_predict_41(bundle, selected_model, selected_predictions, top_k)
        return
    st.info(
        "Use only information available when the complaint is filed. "
        "Street Name and Additional Details are hidden because they are not required user inputs; "
        "the saved model receives its trained missing-value sentinel internally."
    )
    with st.form("rich_prediction_form"):
        p1, p2, p3 = st.columns(3)
        with p1:
            filing_date = st.date_input("Created date", value=date(2025, 1, 15))
            filing_hour = st.slider("Created hour", 0, 23, 12, key="rich_filing_hour")
            borough = st.selectbox("Borough", ["BRONX", "BROOKLYN", "MANHATTAN", "QUEENS", "STATEN ISLAND"])
            incident_zip = st.text_input("Incident ZIP", value="10458")
        with p2:
            problem_detail = st.text_input("Problem detail", value="NO HEAT")
            open_data_channel = st.selectbox("Open-data channel", ["ONLINE", "PHONE", "MOBILE"], index=1)
            community_board = st.text_input("Community board", value="07 BRONX")
            council_district = st.text_input("Council district", value="15")
        with p3:
            police_precinct = st.text_input("Police precinct", value="48")
            latitude = st.number_input("Latitude", value=40.88, format="%.5f")
            longitude = st.number_input("Longitude", value=-73.88, format="%.5f")
            city_volume_before = st.number_input("Requests already filed today", min_value=0.0, value=500.0, step=10.0)
        q1, q2 = st.columns(2)
        with q1:
            building_same_day_before = st.number_input("Same-building requests already filed today", min_value=0.0, value=0.0, step=1.0)
        with q2:
            building_prior_365d = st.number_input("Same-building requests in prior 365 days", min_value=0.0, value=3.0, step=1.0)
        submitted = st.form_submit_button("Predict closure time", type="primary")

    if not submitted:
        return
    inputs = {
        "filing_date": filing_date,
        "filing_hour": filing_hour,
        "borough": borough,
        "incident_zip": incident_zip,
        "community_board": community_board,
        "council_district": council_district,
        "police_precinct": police_precinct,
        "open_data_channel": open_data_channel,
        "problem_detail": problem_detail,
        "additional_details": "",
        "street_name": "",
        "latitude": latitude,
        "longitude": longitude,
        "city_volume_before": city_volume_before,
        "building_same_day_before": building_same_day_before,
        "building_prior_365d": building_prior_365d,
    }
    row = build_prediction_row(inputs, bundle)
    hours = predict(bundle, row)
    residuals = selected_predictions["residual_hours"] if "residual_hours" in selected_predictions.columns else pd.Series(dtype=float)
    if residuals.empty:
        interval = "Unavailable"
    else:
        low = max(0.0, hours + float(residuals.quantile(0.10)))
        high = max(low, hours + float(residuals.quantile(0.90)))
        interval = f"{low:.1f}–{high:.1f} h"
    result_cols = st.columns(4)
    result_cols[0].metric("Predicted closure time", f"{hours:.1f} hours")
    result_cols[1].metric("Approx. 80% empirical interval", interval)
    result_cols[2].metric("72-hour flag", "SLOW (>72 h)" if hours > 72 else "UNDER 72 h")
    result_cols[3].metric("Model", selected_model)
    st.success("Prediction generated from filing-time inputs only.")
    try:
        local = shap_for_row(bundle, row).head(top_k).sort_values("shap_value")
        fig = px.bar(
            local,
            x="shap_value",
            y="feature",
            orientation="h",
            color="shap_value",
            color_continuous_scale=[[0, PALETTE["teal"]], [0.5, "#D9D9D9"], [1, PALETTE["orange"]]],
            labels={"shap_value": "Local SHAP value (log-hours)", "feature": "Filing-time feature"},
            title="Local SHAP explanation for this complaint",
        )
        fig.update_layout(height=max(420, top_k * 30), coloraxis_showscale=False)
        st.plotly_chart(apply_theme(fig), width="stretch")
    except Exception as error:
        st.warning(f"The prediction was generated, but local SHAP could not be computed: {error}")
    with st.expander("Show filing-time feature row"):
        display_row = row.T.reset_index()
        display_row.columns = ["feature", "value"]
        display_row["value"] = display_row["value"].astype(str)
        st.dataframe(display_row, width="stretch", hide_index=True)


def main_rich() -> None:
    """Main dashboard using the notebook artifacts and the richer layout."""
    evaluation = load_csv(str(RUN_ROOT / "evaluation_results.csv"))
    if evaluation.empty:
        evaluation = load_csv(str(ARTIFACT_ROOT / "model_comparison.csv"))
    baseline = load_csv(str(ARTIFACT_ROOT / "baseline_results.csv"))
    subgroups = load_csv(str(ARTIFACT_ROOT / "subgroup_metrics.csv"))
    cv_results = load_cv_results()
    prediction_paths = tuple(str(path) for path in RUN_ROOT.glob("*_predictions.parquet"))
    predictions = load_predictions(prediction_paths)
    paths = bundle_paths()

    bundle_families = [bundle_family(path) for path in paths]
    evaluation_families = evaluation["model_family"].dropna().astype(str).tolist() if not evaluation.empty else []
    # Every evaluated model is listed once; models with a saved bundle also get the Predict and fitted-importance views.
    available_models = list(dict.fromkeys(evaluation_families + bundle_families))
    if not available_models:
        available_models = evaluation_families
    if not available_models:
        available_models = ["No saved model"]

    default_model = available_models[0]
    test_rows = evaluation.loc[evaluation["split"].eq("test")] if not evaluation.empty else pd.DataFrame()
    if not test_rows.empty:
        for family in test_rows.sort_values("MAE_hours")["model_family"].astype(str):
            if family in available_models:
                default_model = family
                break

    with st.sidebar:
        st.header("Dashboard controls")
        selected_model = st.selectbox(
            "Model",
            available_models,
            index=available_models.index(default_model) if default_model in available_models else 0,
        )
        subgroup_dimension = st.selectbox(
            "Subgroup error view",
            ["Borough", "Heat season", "Year", "Workload band", "Duration bucket"],
        )
        top_k = st.slider("Top features to display", min_value=5, max_value=20, value=10, step=1)
        use_log_axis = st.checkbox("Use log1p scale for EDA distribution", value=True)
        sample_rows = st.slider("EDA sample rows", 5_000, 80_000, 30_000, step=5_000)
        st.caption("Notebook-backed dashboard; models are not retrained inside Streamlit.")

    selected_path = latest_bundle_for_family(paths, selected_model)
    selected_bundle = load_bundle(str(selected_path)) if selected_path else None
    selected_predictions = latest_prediction_view(predictions, selected_model) if not predictions.empty else pd.DataFrame()
    selected_test = best_test_row(evaluation, selected_model) if not evaluation.empty else pd.Series(dtype=object)
    frame = load_eda_sample(str(DATA_PATH), sample_rows)

    st.title("NYC 311 Heating Complaint Closure-Time Prediction")
    st.subheader("Can we predict how long a heating complaint takes to close at the moment it is filed?")
    st.markdown(
        "This dashboard combines filing-time EDA with leakage-aware regression. "
        "The target is log1p(Resolution Hours) and displayed errors are converted back to hours."
    )

    cards = st.columns(5)
    cards[0].metric("Selected model", selected_model)
    if selected_test.empty:
        cards[1].metric("Final-test MAE", "Unavailable")
        cards[2].metric("Final-test RMSE", "Unavailable")
    else:
        cards[1].metric("Final-test MAE", f"{float(selected_test['MAE_hours']):.2f} h")
        cards[2].metric("Final-test RMSE", f"{float(selected_test['RMSE_hours']):.2f} h")
    test_baselines = baseline.loc[baseline["split"].eq("test")] if not baseline.empty else pd.DataFrame()
    if not selected_test.empty and not test_baselines.empty:
        best_baseline = test_baselines.sort_values("MAE_hours").iloc[0]
        delta = float(best_baseline["MAE_hours"]) - float(selected_test["MAE_hours"])
        cards[3].metric("MAE vs best baseline", f"{delta:+.2f} h")
    else:
        cards[3].metric("MAE vs best baseline", "Unavailable")
    test_n = int(selected_test["n_rows"]) if not selected_test.empty and "n_rows" in selected_test else 0
    cards[4].metric("Final-test requests", f"{test_n:,}")
    test_dates = selected_predictions.loc[selected_predictions["split"].eq("test"), "created_dt"] if not selected_predictions.empty else pd.Series(dtype="datetime64[ns]")
    if not test_dates.empty:
        st.caption(f"Chronological final-test period: {pd.to_datetime(test_dates).min().date()}–{pd.to_datetime(test_dates).max().date()}")

    tabs = st.tabs(["EDA", "ML results", "Subgroups", "Explainability", "Predict"])
    with tabs[0]:
        render_eda(frame)
    with tabs[1]:
        render_ml_rich(evaluation, baseline, subgroups, cv_results, selected_model, selected_predictions, subgroup_dimension)
    with tabs[2]:
        render_subgroups_rich(subgroups, selected_model, subgroup_dimension)
    with tabs[3]:
        render_explainability_rich(selected_bundle, selected_model, top_k)
    with tabs[4]:
        render_predict_rich(selected_model, selected_path, selected_predictions, top_k)

    with st.expander("Data and model audit"):
        st.write({
            "evaluation_rows": len(evaluation),
            "baseline_rows": len(baseline),
            "subgroup_rows": len(subgroups),
            "prediction_rows": len(predictions),
            "saved_bundles": len(paths),
            "target": "Resolution Hours",
            "target_transform": "log1p during fitting; expm1 for displayed hours",
            "split": "70% chronological train / 15% validation / 15% final test",
            "available_models": available_models,
        })
        st.caption("All displayed model metrics are read from notebook artifacts. The final test period is not refit by the app.")


def render_eda(frame: pd.DataFrame) -> None:
    st.subheader("EDA context")
    if frame.empty:
        st.warning("No EDA data was loaded. Check the cleaned-table path in the sidebar.")
        return
    st.caption(f"Sampled {len(frame):,} rows from the notebook's cleaned heating table.")
    left, right = st.columns(2)
    with left:
        fig = px.histogram(frame, x="log_hours", nbins=70, labels={"log_hours": "log1p(closure hours)", "count": "Requests"}, title="Closure-time distribution")
        fig.update_layout(height=380)
        st.plotly_chart(fig, width="stretch")
        st.caption("Answers: how skewed is closure time, and how large is the long right tail?")
    with right:
        grouped = frame.groupby(["Borough", "heat_season_label"], as_index=False)["Resolution Hours"].median()
        fig = px.bar(grouped, x="Borough", y="Resolution Hours", color="heat_season_label", barmode="group", labels={"Resolution Hours": "Median closure time (hours)"}, title="Median closure time by borough and season")
        fig.update_layout(height=380)
        st.plotly_chart(fig, width="stretch")
        st.caption("Answers: does geography and heat-season context relate to typical closure time?")
    monthly = frame.set_index("Created Date").resample("MS")["Resolution Hours"].median().reset_index()
    fig = px.line(monthly, x="Created Date", y="Resolution Hours", markers=True, labels={"Resolution Hours": "Median closure time (hours)", "Created Date": "Filing month"}, title="Median closure time over filing time")
    fig.update_layout(height=360)
    st.plotly_chart(fig, width="stretch")


def render_ml(evaluation: pd.DataFrame, baseline: pd.DataFrame) -> None:
    st.subheader("ML results")
    if evaluation.empty:
        st.warning("No evaluation_results.csv was found.")
        return
    selected_split = st.selectbox("Evaluation split", sorted(evaluation["split"].unique()))
    metric = st.selectbox("Metric", ["MAE_hours", "RMSE_hours", "MedianAE_hours", "R2_hours", "Log_RMSE"])
    view = evaluation.loc[evaluation["split"].eq(selected_split)].sort_values(metric)
    if view.empty:
        st.info("No rows are available for this split.")
        return
    best = view.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected run", str(best["run_id"]))
    c2.metric("Model", str(best["model_family"]))
    c3.metric("MAE", f"{best['MAE_hours']:.2f} h")
    c4.metric("RMSE", f"{best['RMSE_hours']:.2f} h")
    fig = px.bar(view, x=metric, y="run_id", color="model_family", orientation="h", text_auto=".3f", title=f"{metric} — {selected_split}")
    fig.update_layout(height=max(360, len(view) * 45))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(view[["run_id", "model_family", "n_rows", "MAE_hours", "RMSE_hours", "R2_hours", "MedianAE_hours", "Log_RMSE"]].round(3), width="stretch", hide_index=True)

    if not baseline.empty:
        st.markdown("**Baseline comparison**")
        base_view = baseline.loc[baseline["split"].eq(selected_split)].copy()
        if not base_view.empty:
            combined = pd.concat([
                view.assign(model_family=view["model_family"] + " (ML)"),
                base_view.assign(run_id=base_view["model_family"], model_family=base_view["model_family"] + " (baseline)"),
            ], ignore_index=True)
            fig = px.bar(combined.sort_values("MAE_hours"), x="MAE_hours", y="model_family", color="model_family", orientation="h", text_auto=".2f", title="MAE versus median baselines")
            fig.update_layout(height=max(360, len(combined) * 42), showlegend=False)
            st.plotly_chart(fig, width="stretch")


def render_subgroups(subgroups: pd.DataFrame) -> None:
    st.subheader("Subgroup errors")
    if subgroups.empty:
        st.info("No subgroup_metrics.csv was found.")
        return
    dimension = st.selectbox("Group by", sorted(subgroups["dimension"].unique()))
    metric = st.selectbox("Subgroup metric", ["MAE_hours", "RMSE_hours", "MedianAE_hours"])
    view = subgroups.loc[subgroups["dimension"].eq(dimension)].copy()
    if view.empty:
        st.info("No subgroup rows are available for this dimension.")
        return
    fig = px.bar(view, x="group", y=metric, color="model_family", barmode="group", text_auto=".2f", labels={metric: metric.replace("_", " ")}, title=f"{metric} by {dimension.lower()}")
    fig.update_layout(height=430)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(view.round(3), width="stretch", hide_index=True)


def render_explainability(paths: list[Path], selected_path: Optional[Path]) -> None:
    st.subheader("Model explainability")
    permutation_path = ARTIFACT_ROOT / "permutation_importance.csv"
    if permutation_path.exists():
        importance = pd.read_csv(permutation_path)
        value_column = "importance_mae_increase" if "importance_mae_increase" in importance.columns else importance.columns[-1]
        fig = px.bar(importance.sort_values(value_column).tail(20), x=value_column, y="feature", orientation="h", color=value_column, title="Permutation importance")
        fig.update_layout(height=560)
        st.plotly_chart(fig, width="stretch")
    elif selected_path is not None:
        bundle = load_bundle(str(selected_path))
        importance = feature_importance(bundle)
        if importance.empty:
            st.info("The selected estimator does not expose compatible fitted-model importance.")
        else:
            st.caption("No saved permutation-importance artifact was found; this chart uses fitted-model feature importance from the saved estimator.")
            fig = px.bar(importance.head(20).sort_values("importance"), x="importance", y="feature", orientation="h", title="Fitted-model feature importance")
            fig.update_layout(height=560)
            st.plotly_chart(fig, width="stretch")
    else:
        st.info("No saved model bundle is available for explainability.")

    if selected_path is not None:
        st.markdown("**Local SHAP explanation for a representative filing**")
        if st.button("Calculate SHAP explanation", key="calculate_shap"):
            try:
                bundle = load_bundle(str(selected_path))
                inputs = default_inputs()
                row = build_prediction_row(inputs, bundle)
                local = shap_for_row(bundle, row).head(15).sort_values("shap_value")
                fig = px.bar(local, x="shap_value", y="feature", orientation="h", color="shap_value", color_continuous_scale="RdBu", title="Local SHAP contribution to predicted log-hours")
                fig.update_layout(height=520)
                st.plotly_chart(fig, width="stretch")
            except Exception as error:
                st.error(f"SHAP could not be calculated for this estimator: {error}")


def default_inputs() -> dict:
    return {
        "filing_date": pd.Timestamp("2025-01-15").date(), "filing_hour": 12,
        "borough": "BRONX", "incident_zip": "10001", "community_board": "01",
        "council_district": "3", "police_precinct": "13", "open_data_channel": "PHONE",
        "problem_detail": "HEAT", "additional_details": "APARTMENT", "street_name": "",
        "latitude": 40.75, "longitude": -73.99, "city_volume_before": 25,
        "building_same_day_before": 0, "building_prior_365d": 3,
    }


def render_predict(selected_path: Optional[Path]) -> None:
    st.subheader("Predict closure time for a new complaint")
    if selected_path is None:
        st.warning("No saved model bundle was found. Run Section 18 of the notebook with RUN_MODEL=True first.")
        return
    bundle = load_bundle(str(selected_path))
    defaults = default_inputs()
    c1, c2, c3 = st.columns(3)
    with c1:
        filing_date = st.date_input("Filing date", value=defaults["filing_date"])
        filing_hour = st.slider("Filing hour", 0, 23, defaults["filing_hour"])
        borough = st.selectbox("Borough", ["BRONX", "BROOKLYN", "MANHATTAN", "QUEENS", "STATEN ISLAND"], index=0)
        incident_zip = st.text_input("Incident ZIP", value=defaults["incident_zip"])
    with c2:
        community_board = st.text_input("Community board", value=defaults["community_board"])
        council_district = st.text_input("Council district", value=defaults["council_district"])
        police_precinct = st.text_input("Police precinct", value=defaults["police_precinct"])
        open_data_channel = st.selectbox("Open-data channel", ["ONLINE", "PHONE", "MOBILE"], index=1)
    with c3:
        problem_detail = st.selectbox("Problem detail", ["HEAT", "HOT WATER"], index=0)
        additional_details = st.text_input("Additional details", value=defaults["additional_details"])
        street_name = st.text_input("Street name", value="")
        latitude = st.number_input("Latitude", value=defaults["latitude"], format="%.5f")
        longitude = st.number_input("Longitude", value=defaults["longitude"], format="%.5f")
    d1, d2, d3 = st.columns(3)
    with d1:
        city_volume_before = st.number_input("City requests already filed today", min_value=0.0, value=25.0)
    with d2:
        building_same_day_before = st.number_input("Earlier requests at this building today", min_value=0.0, value=0.0)
    with d3:
        building_prior_365d = st.number_input("Earlier building requests in prior 365 days", min_value=0.0, value=3.0)
    if st.button("Predict closure time", type="primary"):
        inputs = {
            "filing_date": filing_date, "filing_hour": filing_hour, "borough": borough,
            "incident_zip": incident_zip, "community_board": community_board,
            "council_district": council_district, "police_precinct": police_precinct,
            "open_data_channel": open_data_channel, "problem_detail": problem_detail,
            "additional_details": additional_details, "street_name": street_name,
            "latitude": latitude, "longitude": longitude,
            "city_volume_before": city_volume_before,
            "building_same_day_before": building_same_day_before,
            "building_prior_365d": building_prior_365d,
        }
        row = build_prediction_row(inputs, bundle)
        hours = predict(bundle, row)
        c1, c2 = st.columns(2)
        c1.metric("Predicted closure time", f"{hours:.1f} hours")
        c2.metric("Approximate days", f"{hours / 24:.1f}")
        st.success("Prediction generated from filing-time inputs only.")
        with st.expander("Show filing-time feature row"):
            st.dataframe(row.T.rename(columns={0: "value"}), width="stretch")


def main() -> None:
    st.title("NYC 311 Heating Complaint Closure-Time ML Dashboard")
    st.caption("Dashboard powered by nyc311_eda_ml.ipynb artifacts")
    st.sidebar.header("Dashboard controls")
    st.sidebar.caption(f"Artifact folder: {ARTIFACT_ROOT}")
    sample_rows = st.sidebar.slider("EDA sample rows", 5_000, 80_000, 30_000, step=5_000)

    evaluation = load_csv(str(RUN_ROOT / "evaluation_results.csv"))
    baseline = load_csv(str(ARTIFACT_ROOT / "baseline_results.csv"))
    subgroups = load_csv(str(ARTIFACT_ROOT / "subgroup_metrics.csv"))
    prediction_paths = tuple(str(path) for path in RUN_ROOT.glob("*_predictions.parquet"))
    predictions = load_predictions(prediction_paths)
    paths = bundle_paths()

    if paths:
        labels = [bundle_label(path) for path in paths]
        selected_label = st.sidebar.selectbox("Saved model", labels)
        selected_path = paths[labels.index(selected_label)]
    else:
        selected_path = None
        st.sidebar.warning("No saved model bundles found")

    data_path = st.sidebar.text_input("Clean EDA data path", value=str(DATA_PATH))
    frame = load_eda_sample(data_path, sample_rows)

    tabs = st.tabs(["EDA", "ML results", "Subgroups", "Explainability", "Predict"])
    with tabs[0]:
        render_eda(frame)
    with tabs[1]:
        render_ml(evaluation, baseline)
    with tabs[2]:
        render_subgroups(subgroups)
    with tabs[3]:
        render_explainability(paths, selected_path)
    with tabs[4]:
        render_predict(selected_path)

    with st.expander("Data and model audit"):
        st.write({
            "evaluation_rows": len(evaluation),
            "baseline_rows": len(baseline),
            "subgroup_rows": len(subgroups),
            "prediction_rows": len(predictions),
            "saved_bundles": len(paths),
            "target": "Resolution Hours",
            "target_transform": "log1p during fitting; expm1 for displayed hours",
            "split": "70% chronological train / 15% validation / 15% final test",
        })
        st.caption("All displayed model metrics are read from the notebook's saved artifacts. The final test period is not refit by the app.")


if __name__ == "__main__":
    main_rich()
