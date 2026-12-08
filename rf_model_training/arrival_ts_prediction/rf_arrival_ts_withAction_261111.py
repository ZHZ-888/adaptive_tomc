"""
rf_arrival_ts_withAction_261111.py
Train and compare action-aware platoon tail-arrival models.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split


# %% Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = (PROJECT_ROOT / "data" / "features"
             / "df_rf_arrival_ts_homoHV_seed21-50_avp123_261111.csv")
MODEL_DIR = PROJECT_ROOT / "saved_models"
FIGURE_DIR = PROJECT_ROOT / "figures"

TEST_SIZE = 0.2
SPLIT_RANDOM_STATE = 42
SAVE_MODELS = False
SAVE_FIGURES = False
SHOW_FIGURES = True

MODEL_ABBREVIATIONS = {
    "Random Forest": "RF",
    "Gradient Boosted Trees": "HGBT",
}


# %% Data preparation
def process_data(data_path=DATA_PATH):
    """Load the dataset and prepare the two candidate prediction targets."""
    df = pd.read_csv(data_path)
    required_cols = {
        "platoon_type",
        "action_start_ts",
        "target_head_ts",
        "actual_tail_ts",
        "head_to_tail_duration",
        *FULL_FEATURE_COLS[1:],
    }
    missing_cols = required_cols.difference(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    df = df.copy()
    df["platoon_size"] = df["platoon_type"].astype(str).str.len()
    # Actual duration from action start to tail arrival at MS.
    df["actual_tail_dur"] = df["actual_tail_ts"] - df["action_start_ts"]
    return df


def prepare_train_test_data(df, feature_cols, target_col):
    """Create one shared train-test split for all candidate models."""
    required_cols = set(feature_cols) | {target_col}
    missing_cols = required_cols.difference(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=SPLIT_RANDOM_STATE)

    # NumPy input avoids pandas compatibility warnings from older sklearn versions.
    x_train = train_df[feature_cols].to_numpy(dtype=float)
    x_test = test_df[feature_cols].to_numpy(dtype=float)
    y_train = train_df[target_col].to_numpy(dtype=float)
    y_test = test_df[target_col].to_numpy(dtype=float)
    return x_train, x_test, y_train, y_test, test_df


# %% Model training and evaluation
def build_models():
    """Return the candidate regression models used in the comparison."""
    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=800, random_state=42, n_jobs=-1),
        "Gradient Boosted Trees": HistGradientBoostingRegressor(
            learning_rate=0.08, max_iter=300, random_state=42),
    }
    return models


def evaluate_predictions(y_true, y_pred):
    """Calculate the common regression metrics."""
    mse = mean_squared_error(y_true, y_pred)
    metrics = {
        "MSE": mse,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mse),
        "MAPE": mean_absolute_percentage_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }
    return metrics


def train_and_evaluate_models(models, x_train, x_test, y_train, y_test):
    """Fit every candidate model and retain predictions and metrics."""
    results = {}
    for model_name, model in models.items():
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
        results[model_name] = {
            "model": model,
            "y_pred": y_pred,
            "metrics": evaluate_predictions(y_test, y_pred),
        }
    return results


def print_model_comparison(results):
    """Print the evaluation metrics of all candidate models."""
    rows = []
    for model_name, result in results.items():
        row = {"Model": model_name, **result["metrics"]}
        rows.append(row)

    comparison = pd.DataFrame(rows).set_index("Model")
    print("\nModel comparison:")
    print(comparison.round(4))
    return comparison


def get_feature_importance(model, x_test, y_test, feature_cols):
    """Use native RF importance or permutation importance for other models."""
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    else:
        permutation = permutation_importance(
            model, x_test, y_test, n_repeats=10,
            random_state=42, n_jobs=-1)
        importance = permutation.importances_mean

    importance_df = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": importance,
    })
    return importance_df.sort_values("Importance", ascending=False)


def print_feature_importance(results, x_test, y_test, feature_cols):
    """Print feature importance for each trained model."""
    for model_name, result in results.items():
        importance_df = get_feature_importance(
            result["model"], x_test, y_test, feature_cols)
        print(f"\n{model_name} feature importance:")
        print(importance_df.to_string(index=False))


# %% Simple user-defined prediction test
def build_example_data():
    """Create two identical platoons with zero and eight seconds of yielding."""
    example_data = pd.DataFrame([
        {
            "platoon_size": 10,
            "leader_to_pv_dis": 25.0,
            "leader_speed": 24.0,
            "leader_left_dis": 250.0,
            "est_head_dur": 10.4,
            "yield_dur": 0.0,
        },
        {
            "platoon_size": 10,
            "leader_to_pv_dis": 25.0,
            "leader_speed": 24.0,
            "leader_left_dis": 250.0,
            "est_head_dur": 10.4,
            "yield_dur": 8.0,
        },
    ], columns=FULL_FEATURE_COLS)
    return example_data


def run_example_predictions(results, feature_cols):
    """Run a transparent sanity check on the trained models."""
    example_data = build_example_data()
    example_features = example_data[feature_cols].to_numpy(dtype=float)
    output = example_data.copy()
    for model_name, result in results.items():
        output[f"{model_name} prediction"] = result["model"].predict(
            example_features)

    print("\nUser-defined prediction test:")
    print(output.round(3).to_string(index=False))
    return output


# %% Cross-target comparison
def convert_to_tail_arrival_ts(target_col, y_pred, test_df):
    """Convert predictions from either target into tail-arrival timestamps."""
    if target_col == "actual_tail_dur":
        reference_ts = test_df["action_start_ts"].to_numpy(dtype=float)
    elif target_col == "head_to_tail_duration":
        reference_ts = test_df["target_head_ts"].to_numpy(dtype=float)
    else:
        raise ValueError(f"Unsupported target for conversion: {target_col}")

    pred_tail_ts = reference_ts + np.asarray(y_pred)
    return pred_tail_ts


def evaluate_tail_arrival_predictions(actual_tail_ts, pred_tail_ts):
    """Calculate common tail-arrival errors for cross-target comparison."""
    errors = np.asarray(pred_tail_ts) - np.asarray(actual_tail_ts)
    absolute_errors = np.abs(errors)
    tail_metrics = {
        "MAE": np.mean(absolute_errors),
        "RMSE": np.sqrt(np.mean(errors ** 2)),
        "P95_AE": np.percentile(absolute_errors, 95),
    }
    return tail_metrics


def print_tail_arrival_comparison(results, target_col, test_df):
    """Evaluate all models using the same final tail-arrival timestamp."""
    actual_tail_ts = test_df["actual_tail_ts"].to_numpy(dtype=float)
    rows = []

    for model_name, result in results.items():
        pred_tail_ts = convert_to_tail_arrival_ts(
            target_col, result["y_pred"], test_df)
        tail_metrics = evaluate_tail_arrival_predictions(
            actual_tail_ts, pred_tail_ts)
        result["pred_tail_ts"] = pred_tail_ts
        result["tail_metrics"] = tail_metrics
        rows.append({"Model": model_name, **tail_metrics})

    comparison = pd.DataFrame(rows).set_index("Model")
    print("\nTail-arrival comparison:")
    print(comparison.round(4))
    return comparison


# %% Plotting
def plot_predictions(model_name, y_test, y_pred, metrics,
                     save_figure=SAVE_FIGURES, show_figure=SHOW_FIGURES):
    """Plot predicted against actual target values for one model."""
    fig, ax = plt.subplots(figsize=(5, 4), dpi=600)

    metric_text = (f"{'RMSE':<4}: {metrics['RMSE']:.3f} s\n"
                   f"{'MAE':<4}: {metrics['MAE']:.3f} s\n"
                   f"{'R²':<4}: {metrics['R2']:.3f}")
    ax.text(0.95, 0.05, metric_text, transform=ax.transAxes,
            fontsize=10, fontfamily="monospace",
            horizontalalignment="right", verticalalignment="bottom")

    ax.scatter(y_pred, y_test, s=25, edgecolor="blue",
               facecolor="none", label="Prediction")

    coefficients = np.polyfit(y_pred, y_test, 1)
    fit_line = np.poly1d(coefficients)
    min_value = min(float(np.min(y_pred)), float(np.min(y_test)))
    max_value = max(float(np.max(y_pred)), float(np.max(y_test)))
    x_fit = np.linspace(min_value, max_value, 600)
    ax.plot(x_fit, fit_line(x_fit), "r", label="Linear fit")

    ax.set_xlim(0, 55)
    ax.set_ylim(0, 55)
    ticks = [0, 10, 20, 30, 40, 50, 55]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.margins(0.05)
    ax.set_title(MODEL_ABBREVIATIONS[model_name], fontweight="normal")
    ax.set_xlabel("Predicted value (s)")
    ax.set_ylabel("True value (s)")
    ax.legend()
    fig.tight_layout()

    if save_figure:
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        file_name = MODEL_ABBREVIATIONS[model_name].lower() + "_arrival_times.pdf"
        fig.savefig(FIGURE_DIR / file_name, format="pdf",
                    bbox_inches="tight")
    if show_figure:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_all_models(results, y_test):
    """Create the same diagnostic plot for every trained model."""
    figures = {}
    for model_name, result in results.items():
        figures[model_name] = plot_predictions(
            model_name, y_test, result["y_pred"], result["metrics"])
    return figures


# %% Model persistence
def save_models(results, model_file_name=None):
    """Save trained models using a custom or default filename."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_files = {
        "Random Forest": "rf_arrival_ts_with_action_261111.pkl",
        "Gradient Boosted Trees": "hgb_arrival_ts_with_action_261111.pkl",
    }

    if model_file_name is not None and len(results) != 1:
        raise ValueError("A custom filename requires exactly one selected model.")
    if model_file_name is not None and not model_file_name.endswith(".pkl"):
        model_file_name += ".pkl"

    for model_name, result in results.items():
        file_name = model_file_name or model_files[model_name]
        model_path = MODEL_DIR / file_name
        joblib.dump(result["model"], model_path)
        print(f"Saved {model_name}: {model_path}")


def main(model_name="Random Forest", feature_cols=None,
         target_col="head_to_tail_duration",
         evaluate_tail_arrival=True, save_model=False,
         model_file_name=None):
    """Run one model, feature, and target configuration."""
    if feature_cols is None:
        feature_cols = FULL_FEATURE_COLS.copy()

    df = process_data()
    x_train, x_test, y_train, y_test, test_df = prepare_train_test_data(
        df, feature_cols, target_col)

    print(f"\nModel: {model_name}")
    print(f"Target: {target_col}")
    print(f"Features: {feature_cols}")

    all_models = build_models()
    selected_models = {
        model_name: all_models[model_name]
    }

    results = train_and_evaluate_models(
        selected_models, x_train, x_test, y_train, y_test)

    target_comparison = print_model_comparison(results)
    print_feature_importance(results, x_test, y_test, feature_cols)
    run_example_predictions(results, feature_cols)
    plot_all_models(results, y_test)

    tail_comparison = None
    if evaluate_tail_arrival:
        tail_comparison = print_tail_arrival_comparison(
            results, target_col, test_df)

    if save_model:
        save_models(results, model_file_name)

    experiment_output = {
        "results": results,
        "target_comparison": target_comparison,
        "tail_comparison": tail_comparison,
        "test_df": test_df,
    }
    return experiment_output


if __name__ == "__main__":
    FULL_FEATURE_COLS = [
        "platoon_size",
        "leader_to_pv_dis",
        "leader_speed",
        "leader_left_dis",
        # "est_head_dur",
        "yield_dur",]
    main(
        model_name="Gradient Boosted Trees", # Gradient Boosted Trees (HGBT)/Random Forest(RF)
        feature_cols=FULL_FEATURE_COLS,
        target_col="actual_tail_dur", # actual_tail_dur/head_to_tail_duration
        evaluate_tail_arrival=True,
        save_model=True,
        model_file_name="hgbt_arrival_ts_261113.pkl",
    )
