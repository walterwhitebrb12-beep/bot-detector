import pandas as pd

from model_utils import FEATURES, predict_accounts, train_and_evaluate


def make_demo_data(n=120):
    rows = []
    for i in range(n):
        bot = i % 2 == 0
        rows.append({
            "followers_count": (30 + i) if bot else (400 + i),
            "friends_count": (1200 + i) if bot else (300 + i),
            "statuses_count": (5000 + i) if bot else (600 + i),
            "favourites_count": (20 + i) if bot else (700 + i),
            "average_tweets_per_day": (18.0 + i / 100) if bot else (0.8 + i / 100),
            "account_age_days": (300 + i) if bot else (1800 + i),
            "default_profile": bot,
            "default_profile_image": bot,
            "geo_enabled": not bot,
            "verified": False,
            "account_type": "bot" if bot else "human",
        })
    return pd.DataFrame(rows)


def test_training_produces_metrics_and_models():
    result = train_and_evaluate(make_demo_data())
    assert set(result.models) == {"Logistic Regression", "Random Forest"}
    assert len(result.metrics) == 2
    assert result.row_count == 120


def test_prediction_returns_class_and_score():
    result = train_and_evaluate(make_demo_data())
    account = pd.DataFrame([{feature: make_demo_data().iloc[0][feature] for feature in FEATURES}])
    output = predict_accounts(result.models["Random Forest"], account)
    assert output.iloc[0]["Результат модели"] in {"Бот", "Человек"}
    assert 0 <= output.iloc[0]["Оценка модели для класса bot, %"] <= 100


def test_prediction_accepts_string_boolean_values():
    from model_utils import normalise_prediction_frame

    row = {feature: 0 for feature in FEATURES}
    for key in ["default_profile", "default_profile_image", "geo_enabled", "verified"]:
        row[key] = "false"
    normalised = normalise_prediction_frame(pd.DataFrame([row]))
    assert float(normalised.iloc[0]["verified"]) == 0.0


def test_prediction_rejects_csv_without_required_columns():
    import pytest
    from model_utils import normalise_prediction_frame

    with pytest.raises(ValueError, match="не хватает столбцов"):
        normalise_prediction_frame(pd.DataFrame([{"followers_count": 12}]))
