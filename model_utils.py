"""Model training, evaluation and account-level diagnostics for Bot Detector."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, make_scorer, matthews_corrcoef,
    precision_score, precision_recall_curve, recall_score, roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NUMERIC_FEATURES = [
    "followers_count", "friends_count", "statuses_count", "favourites_count",
    "average_tweets_per_day", "account_age_days",
]
BOOLEAN_FEATURES = ["default_profile", "default_profile_image", "geo_enabled", "verified"]
FEATURES = NUMERIC_FEATURES + BOOLEAN_FEATURES
TARGET = "account_type"
FEATURE_LABELS = {
    "followers_count": "Количество подписчиков",
    "friends_count": "Количество подписок",
    "statuses_count": "Количество публикаций",
    "favourites_count": "Количество отметок «Нравится»",
    "average_tweets_per_day": "Среднее число публикаций в день",
    "account_age_days": "Возраст аккаунта (дни)",
    "default_profile": "Стандартное оформление профиля",
    "default_profile_image": "Стандартное изображение профиля",
    "geo_enabled": "Включена геолокация",
    "verified": "Подтверждённый аккаунт",
}
BOOL_MAP = {
    True: 1, False: 0, 1: 1, 0: 0, "true": 1, "false": 0,
    "1": 1, "0": 0, "yes": 1, "no": 0, "да": 1, "нет": 0,
}


@dataclass
class TrainingResults:
    metrics: pd.DataFrame
    confusion_matrices: dict[str, np.ndarray]
    models: dict[str, Pipeline]
    feature_importance: pd.DataFrame
    roc_curves: dict[str, pd.DataFrame]
    pr_curves: dict[str, pd.DataFrame]
    row_count: int
    class_counts: pd.Series


def _to_bool_numeric(series: pd.Series) -> pd.Series:
    def convert(value: Any) -> float:
        if pd.isna(value):
            return np.nan
        key = value.strip().lower() if isinstance(value, str) else value
        return float(BOOL_MAP[key]) if key in BOOL_MAP else np.nan

    return series.map(convert).astype(float)


def prepare_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURES + [TARGET] if c not in raw.columns]
    if missing:
        raise ValueError("В датасете отсутствуют необходимые столбцы: " + ", ".join(missing))

    data = raw[FEATURES + [TARGET]].copy()
    for column in NUMERIC_FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    for column in BOOLEAN_FEATURES:
        data[column] = _to_bool_numeric(data[column])
    data[TARGET] = data[TARGET].astype(str).str.strip().str.lower()
    data = data[data[TARGET].isin(["bot", "human"])].drop_duplicates().copy()

    if data.empty or data[TARGET].nunique() != 2:
        raise ValueError("Для обучения нужны данные обоих классов: bot и human.")
    return data


def _make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(steps=numeric_steps), NUMERIC_FEATURES),
            (
                "boolean",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent"))]),
                BOOLEAN_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _build_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline([
            ("preprocessor", _make_preprocessor(True)),
            ("classifier", LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=42
            )),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", _make_preprocessor(False)),
            ("classifier", RandomForestClassifier(
                n_estimators=200, max_depth=16, min_samples_leaf=2,
                class_weight="balanced_subsample", n_jobs=-1, random_state=42,
            )),
        ]),
    }


def _bot_scores(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    classes = list(model.named_steps["classifier"].classes_)
    if "bot" not in classes:
        raise ValueError("Обученная модель не содержит класс bot.")
    return model.predict_proba(X)[:, classes.index("bot")]


def train_and_evaluate(raw: pd.DataFrame) -> TrainingResults:
    """Evaluate on a stratified holdout set, then fit final models on all rows."""
    data = prepare_dataset(raw)
    X, y = data[FEATURES], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models: dict[str, Pipeline] = {}
    rows: list[dict[str, Any]] = []
    matrices: dict[str, np.ndarray] = {}
    roc_curves: dict[str, pd.DataFrame] = {}
    pr_curves: dict[str, pd.DataFrame] = {}
    holdout_models: dict[str, Pipeline] = {}
    y_test_binary = (y_test == "bot").astype(int)

    for name, model in _build_models().items():
        model.fit(X_train, y_train)
        probabilities = _bot_scores(model, X_test)
        predictions = np.where(probabilities >= 0.5, "bot", "human")

        rows.append({
            "Модель": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Balanced accuracy": balanced_accuracy_score(y_test, predictions),
            "Precision (bot)": precision_score(
                y_test, predictions, pos_label="bot", zero_division=0
            ),
            "Recall (bot)": recall_score(
                y_test, predictions, pos_label="bot", zero_division=0
            ),
            "F1-score (bot)": f1_score(
                y_test, predictions, pos_label="bot", zero_division=0
            ),
            "ROC-AUC (bot)": roc_auc_score(y_test_binary, probabilities),
            "Average precision (bot)": average_precision_score(
                y_test_binary, probabilities
            ),
            "MCC": matthews_corrcoef(y_test, predictions),
        })
        matrices[name] = confusion_matrix(y_test, predictions, labels=["human", "bot"])

        fpr, tpr, _ = roc_curve(y_test_binary, probabilities)
        roc_curves[name] = pd.DataFrame({"FPR": fpr, "TPR": tpr})
        precision, recall, _ = precision_recall_curve(y_test_binary, probabilities)
        pr_curves[name] = pd.DataFrame({"Recall": recall, "Precision": precision})
        holdout_models[name] = model

    # Measure permutation importance on unseen test rows rather than training rows.
    rf_holdout = holdout_models["Random Forest"]
    scorer = make_scorer(f1_score, pos_label="bot", zero_division=0)
    permutation = permutation_importance(
        rf_holdout, X_test, y_test, scoring=scorer,
        n_repeats=5, random_state=42, n_jobs=1,
    )
    importance = pd.DataFrame({
        "Признак": [FEATURE_LABELS[column] for column in FEATURES],
        "Важность": permutation.importances_mean,
        "Разброс": permutation.importances_std,
    }).sort_values("Важность", ascending=False, ignore_index=True)

    # Final models used by the app are refitted on all available labeled records.
    for name in holdout_models:
        final_model = _build_models()[name]
        final_model.fit(X, y)
        models[name] = final_model

    return TrainingResults(
        metrics=pd.DataFrame(rows).sort_values(
            "F1-score (bot)", ascending=False, ignore_index=True
        ),
        confusion_matrices=matrices,
        models=models,
        feature_importance=importance,
        roc_curves=roc_curves,
        pr_curves=pr_curves,
        row_count=len(data),
        class_counts=y.value_counts(),
    )


def normalise_prediction_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in FEATURES if column not in frame.columns]
    if missing:
        raise ValueError("В CSV не хватает столбцов: " + ", ".join(missing))

    result = frame[FEATURES].copy()
    for column in NUMERIC_FEATURES:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    for column in BOOLEAN_FEATURES:
        result[column] = _to_bool_numeric(result[column])
    return result


def predict_accounts(
    model: Pipeline, frame: pd.DataFrame, threshold: float = 0.5
) -> pd.DataFrame:
    """Classify rows using a configurable bot-score threshold from 0 to 1."""
    if not 0 <= threshold <= 1:
        raise ValueError("Порог должен находиться в диапазоне от 0 до 1.")

    X = normalise_prediction_frame(frame)
    scores = _bot_scores(model, X)
    labels = np.where(scores >= threshold, "Бот", "Человек")
    return pd.DataFrame({
        "Результат модели": labels,
        "Оценка модели для класса bot, %": np.round(scores * 100, 1),
    }, index=frame.index)


def explain_prediction(
    model: Pipeline, frame: pd.DataFrame, reference_data: pd.DataFrame
) -> pd.DataFrame:
    """Show one-feature-at-a-time sensitivity relative to typical dataset values.

    This is an exploratory what-if analysis, not a causal explanation or an additive
    SHAP decomposition. Correlated features can make substitutions unrealistic.
    """
    X = normalise_prediction_frame(frame)
    reference = normalise_prediction_frame(reference_data)
    if len(X) != 1:
        raise ValueError("Для объяснения нужно передать ровно один аккаунт.")
    if reference.empty:
        raise ValueError("Для сравнения нужна непустая выборка.")

    original_score = float(_bot_scores(model, X)[0])
    rows: list[dict[str, Any]] = []

    for column in FEATURES:
        values = reference[column].dropna()
        if values.empty:
            typical_value = 0.0
        elif column in NUMERIC_FEATURES:
            typical_value = float(values.median())
        else:
            mode = values.mode(dropna=True)
            typical_value = float(mode.iloc[0]) if not mode.empty else 0.0

        changed = X.astype(float).copy()
        changed.loc[:, column] = float(typical_value)
        alternative_score = float(_bot_scores(model, changed)[0])
        rows.append({
            "Признак": FEATURE_LABELS[column],
            "Значение аккаунта": X.iloc[0][column],
            "Типичное значение": typical_value,
            "Изменение оценки, п.п.": (original_score - alternative_score) * 100,
        })

    return pd.DataFrame(rows).sort_values(
        "Изменение оценки, п.п.",
        key=lambda values: values.abs(),
        ascending=False,
        ignore_index=True,
    ).round({"Изменение оценки, п.п.": 2})
