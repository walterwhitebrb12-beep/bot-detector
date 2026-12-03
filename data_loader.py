"""Load the public Twitter bot/human dataset or a local copy."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import requests

DATA_URL = (
    "https://huggingface.co/datasets/airt-ml/twitter-human-bots/resolve/main/"
    "twitter_human_bots_dataset.csv?download=true"
)
LOCAL_DATA = Path(__file__).parent / "data" / "twitter_human_bots_dataset.csv"
REQUIRED_COLUMNS = {
    "followers_count",
    "friends_count",
    "statuses_count",
    "favourites_count",
    "average_tweets_per_day",
    "account_age_days",
    "default_profile",
    "default_profile_image",
    "geo_enabled",
    "verified",
    "account_type",
}


def _validate_columns(data: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing:
        raise ValueError(
            "В файле датасета отсутствуют обязательные столбцы: " + ", ".join(missing)
        )
    return data


def load_dataset() -> pd.DataFrame:
    """Prefer the local CSV; otherwise download the published CSV from Hugging Face."""
    if LOCAL_DATA.exists():
        return _validate_columns(pd.read_csv(LOCAL_DATA))

    response = requests.get(
        DATA_URL,
        timeout=(15, 120),
        headers={"User-Agent": "BotDetector-Educational-Project/1.0"},
    )
    response.raise_for_status()
    data = pd.read_csv(BytesIO(response.content))
    return _validate_columns(data)
