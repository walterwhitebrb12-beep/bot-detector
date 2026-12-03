"""Model training and prediction utilities for Bot Detector."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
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
    for c in NUMERIC_FEATURES:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    for c in BOOLEAN_FEATURES:
        data[c] = _to_bool_numeric(data[c])
    data[TARGET] = data[TARGET].astype(str).str.strip().str.lower()
    data = data[data[TARGET].isin(["bot", "human"])].drop_duplicates().copy()
    if data.empty or data[TARGET].nunique() != 2:
        raise ValueError("Для обучения нужны данные обоих классов: bot и human.")
    return data

def _make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(transformers=[
        ("numeric", Pipeline(steps=numeric_steps), NUMERIC_FEATURES),
        ("boolean", Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent"))]), BOOLEAN_FEATURES),
    ], remainder="drop", verbose_feature_names_out=False)

def _build_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline([
            ("preprocessor", _make_preprocessor(True)),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", _make_preprocessor(False)),
            ("classifier", RandomForestClassifier(
                n_estimators=200, max_depth=16, min_samples_leaf=2,
                class_weight="balanced_subsample", n_jobs=-1, random_state=42,
            )),
        ]),
    }

def train_and_evaluate(raw: pd.DataFrame) -> TrainingResults:
    data = prepare_dataset(raw)
    X, y = data[FEATURES], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y,
    )
    models, rows, matrices = {}, [], {}
    for name, model in _build_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({
            "Модель": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision (bot)": precision_score(y_test, pred, pos_label="bot", zero_division=0),
            "Recall (bot)": recall_score(y_test, pred, pos_label="bot", zero_division=0),
            "F1-score (bot)": f1_score(y_test, pred, pos_label="bot", zero_division=0),
        })
        matrices[name] = confusion_matrix(y_test, pred, labels=["human", "bot"])
        final_model = _build_models()[name]
        final_model.fit(X, y)
        models[name] = final_model
    rf = models["Random Forest"].named_steps["classifier"]
    importance = pd.DataFrame({
        "Признак": [FEATURE_LABELS[c] for c in FEATURES],
        "Важность": rf.feature_importances_,
    }).sort_values("Важность", ascending=False, ignore_index=True)
    return TrainingResults(
        metrics=pd.DataFrame(rows).sort_values("F1-score (bot)", ascending=False, ignore_index=True),
        confusion_matrices=matrices, models=models, feature_importance=importance,
        row_count=len(data), class_counts=y.value_counts(),
    )

def normalise_prediction_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURES if c not in frame.columns]
    if missing:
        raise ValueError("В CSV не хватает столбцов: " + ", ".join(missing))
    result = frame[FEATURES].copy()
    for c in NUMERIC_FEATURES:
        result[c] = pd.to_numeric(result[c], errors="coerce")
    for c in BOOLEAN_FEATURES:
        result[c] = _to_bool_numeric(result[c])
    return result

def predict_accounts(model: Pipeline, frame: pd.DataFrame) -> pd.DataFrame:
    X = normalise_prediction_frame(frame)
    labels, probabilities = model.predict(X), model.predict_proba(X)
    classes = list(model.named_steps["classifier"].classes_)
    bot_index = classes.index("bot")
    return pd.DataFrame({
        "Результат модели": ["Бот" if label == "bot" else "Человек" for label in labels],
        "Оценка модели для класса bot, %": np.round(probabilities[:, bot_index] * 100, 1),
    }, index=frame.index)
