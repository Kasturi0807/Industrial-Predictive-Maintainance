from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = (
    PROJECT_DIR
    / "datasets"
    / "factory_sensors"
    / "sensor_readings.csv"
)
MODEL_PATH = PROJECT_DIR / "python" / "failure_model.joblib"

FEATURES = [
    "vibration_mm_s",
    "bearing_temp_c",
    "motor_current_a",
    "discharge_pressure_bar",
    "rotor_speed_rpm",
]
TARGET = "failure_next_24h"
GAP_HOURS = 24


def select_threshold(y_true, probabilities):
    """
    Select an operating threshold on validation data only.
    Primary goal: maximize F1, balancing precision and recall.
    Tie-breaker: prefer the higher threshold (fewer false alarms).
    """
    candidates = np.arange(0.01, 0.501, 0.01)
    results = []

    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).ravel()
        precision = precision_score(
            y_true, predictions, zero_division=0
        )
        recall = recall_score(y_true, predictions, zero_division=0)
        f1 = f1_score(y_true, predictions, zero_division=0)
        results.append({
            "threshold": float(threshold),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "false_alarms": int(fp),
            "missed_failures": int(fn),
        })

    # Max F1; if tied, choose higher threshold to reduce false alarms.
    best = max(results, key=lambda row: (row["f1"], row["threshold"]))
    return best, results


def main():
    df = pd.read_csv(CSV_PATH)
    df["recorded_at"] = pd.to_datetime(df["recorded_at"], errors="raise")

    df[TARGET] = (
        df[TARGET].astype(str).str.strip().str.lower()
        .map({"true": 1, "false": 0})
    )

    df = df.dropna(subset=FEATURES + [TARGET, "recorded_at"]).copy()
    df[TARGET] = df[TARGET].astype(int)
    df = df.sort_values(["recorded_at", "asset_id"]).reset_index(drop=True)

    # Split by distinct timestamps so readings at the same time do not
    # cross the train/validation/test boundaries. Leave 24-hour gaps because
    # the target describes failures within the next 24 hours.
    times = np.sort(df["recorded_at"].unique())
    train_boundary = pd.Timestamp(times[int(len(times) * 0.70)])
    validation_boundary = pd.Timestamp(times[int(len(times) * 0.80)])

    train_df = df[
        df["recorded_at"] < train_boundary - pd.Timedelta(hours=GAP_HOURS)
    ]
    validation_df = df[
        (df["recorded_at"] >= train_boundary + pd.Timedelta(hours=GAP_HOURS))
        & (df["recorded_at"] < validation_boundary - pd.Timedelta(hours=GAP_HOURS))
    ]
    test_df = df[
        df["recorded_at"] >= validation_boundary + pd.Timedelta(hours=GAP_HOURS)
    ]

    for name, part in [
        ("training", train_df),
        ("validation", validation_df),
        ("test", test_df),
    ]:
        if part.empty or part[TARGET].nunique() < 2:
            raise ValueError(
                f"{name} split is empty or contains only one target class."
            )

    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    X_validation, y_validation = (
        validation_df[FEATURES], validation_df[TARGET]
    )
    X_test, y_test = test_df[FEATURES], test_df[TARGET]

    # Keep Random Forest; tune complexity and class balancing.
    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=12,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    print("Training Random Forest...")
    model.fit(X_train, y_train)

    validation_probabilities = model.predict_proba(X_validation)[:, 1]
    best, threshold_results = select_threshold(
        y_validation, validation_probabilities
    )
    threshold = best["threshold"]

    # Evaluate once on the untouched later test period.
    test_probabilities = model.predict_proba(X_test)[:, 1]
    test_predictions = (test_probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_test, test_predictions, labels=[0, 1]
    ).ravel()

    print("\n========== RANDOM FOREST RESULTS ==========")
    print("Usable rows:", len(df))
    print("Training rows:", len(train_df))
    print("Validation rows:", len(validation_df))
    print("Test rows:", len(test_df))
    print("Training dates:", train_df["recorded_at"].min(), "to",
          train_df["recorded_at"].max())
    print("Validation dates:", validation_df["recorded_at"].min(), "to",
          validation_df["recorded_at"].max())
    print("Test dates:", test_df["recorded_at"].min(), "to",
          test_df["recorded_at"].max())
    print(f"Selected threshold (validation only): {threshold:.2f} "
          f"({threshold * 100:.1f}%)")
    print("Validation selection metrics:", best)
    print("\nTest accuracy:", round(accuracy_score(y_test, test_predictions), 4))
    print("Test balanced accuracy:",
          round(balanced_accuracy_score(y_test, test_predictions), 4))
    print("Test precision:",
          round(precision_score(y_test, test_predictions, zero_division=0), 4))
    print("Test recall:",
          round(recall_score(y_test, test_predictions, zero_division=0), 4))
    print("Test F1:", round(f1_score(y_test, test_predictions, zero_division=0), 4))
    print("Test average precision:",
          round(average_precision_score(y_test, test_probabilities), 4))
    print("Confusion matrix (rows=actual [no failure, failure], "
          "columns=predicted [no failure, failure]):")
    print(np.array([[tn, fp], [fn, tp]]))
    print(f"True negatives={tn}, false alarms={fp}, "
          f"missed failures={fn}, detected failures={tp}")
    print("\nClassification report:")
    print(classification_report(
        y_test,
        test_predictions,
        labels=[0, 1],
        target_names=["No failure", "Failure"],
        zero_division=0,
    ))

    # Refit the same selected Random Forest configuration on all usable
    # rows for the deployed model. The threshold remains validation-selected.
    final_model = RandomForestClassifier(
        n_estimators=400,
        max_depth=12,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    final_model.fit(df[FEATURES], df[TARGET])

    joblib.dump(
        {
            "model": final_model,
            "features": FEATURES,
            "default_threshold": threshold,
            "model_type": "RandomForestClassifier",
        },
        MODEL_PATH,
    )

    print("\nFinal Random Forest saved to:", MODEL_PATH)
    print(f"Recommended dashboard threshold: {threshold * 100:.1f}%")
    print("Training completed.")


if __name__ == "__main__":
    main()
