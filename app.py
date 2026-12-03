from __future__ import annotations

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from data_loader import load_dataset
from model_utils import (
    FEATURES, FEATURE_LABELS, explain_prediction,
    predict_accounts, train_and_evaluate,
)

st.set_page_config(page_title="Bot Detector", page_icon="🤖", layout="wide")
st.markdown("""
<style>
.stApp{background:#0b1020;color:#edf4ff}
[data-testid="stSidebar"]{background:#10192b}
.bd-hero{padding:28px;border-radius:20px;background:linear-gradient(120deg,#1c3050,#11383c);border:1px solid #456078;margin-bottom:20px}
.bd-hero h1{font-size:48px;color:#f4f8ff;margin:0}.bd-hero span{color:#6ee7c1}
.bd-hero p{color:#c5d2e5;font-size:17px}
</style>
""", unsafe_allow_html=True)
st.markdown(
    '<div class="bd-hero"><h1>Bot <span>Detector</span></h1>'
    '<p>Учебный инструмент для анализа исторических аккаунтов Twitter с помощью машинного обучения.</p></div>',
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_data():
    return load_dataset()


@st.cache_resource(show_spinner="Обучаем и оцениваем модели...")
def get_models(data):
    return train_and_evaluate(data)


try:
    with st.spinner("Загружаем датасет..."):
        data = get_data()
except Exception:
    st.warning("Не удалось автоматически загрузить датасет с Hugging Face.")
    st.caption("Загрузите CSV исходного набора airt-ml/twitter-human-bots с колонкой account_type.")
    uploaded_training = st.file_uploader("CSV для обучения", type=["csv"], key="training_csv")
    if uploaded_training is None:
        st.stop()
    try:
        data = pd.read_csv(uploaded_training)
    except Exception as exc:
        st.error(f"Не удалось прочитать CSV: {exc}")
        st.stop()

try:
    results = get_models(data)
except Exception as exc:
    st.error(f"Не удалось обучить модели: {exc}")
    st.stop()

with st.sidebar:
    st.title("🤖 Bot Detector")
    model_name = st.selectbox("Модель", list(results.models))
    threshold_percent = st.slider(
        "Порог классификации ботом, %",
        min_value=10, max_value=90, value=50, step=5,
        help="Аккаунт будет отмечен как бот, если оценка модели не ниже выбранного порога.",
    )
    threshold = threshold_percent / 100
    st.caption(f"Подготовлено записей: {results.row_count:,}".replace(",", " "))
    st.caption("Изменение порога влияет на баланс между пропущенными ботами и ложными срабатываниями.")
model = results.models[model_name]

tab_one, tab_batch, tab_quality, tab_about = st.tabs([
    "Проверка аккаунта", "Пакетный анализ", "Качество моделей", "О проекте"
])

with tab_one:
    st.subheader("Проверка одного аккаунта")
    st.write("Введите характеристики профиля. Примерные значения можно изменить.")
    with st.form("single_account"):
        left, right = st.columns(2)
        with left:
            followers = st.number_input("Количество подписчиков", min_value=0, value=100)
            friends = st.number_input("Количество подписок", min_value=0, value=150)
            statuses = st.number_input("Количество публикаций", min_value=0, value=500)
            favourites = st.number_input("Количество отметок «Нравится»", min_value=0, value=250)
            average = st.number_input("Среднее число публикаций в день", min_value=0.0, value=0.5)
        with right:
            age = st.number_input("Возраст аккаунта (дни)", min_value=1, value=1000)
            default_profile = st.selectbox("Стандартное оформление профиля", ["Нет", "Да"]) == "Да"
            default_avatar = st.selectbox("Стандартное изображение профиля", ["Нет", "Да"]) == "Да"
            geo = st.selectbox("Включена геолокация", ["Нет", "Да"]) == "Да"
            verified = st.selectbox("Подтверждённый аккаунт", ["Нет", "Да"]) == "Да"
        submitted = st.form_submit_button("Проанализировать аккаунт", type="primary")

    if submitted:
        row = pd.DataFrame([{
            "followers_count": followers,
            "friends_count": friends,
            "statuses_count": statuses,
            "favourites_count": favourites,
            "average_tweets_per_day": average,
            "account_age_days": age,
            "default_profile": default_profile,
            "default_profile_image": default_avatar,
            "geo_enabled": geo,
            "verified": verified,
        }], columns=FEATURES)
        try:
            result = predict_accounts(model, row, threshold=threshold).iloc[0]
            score = float(result["Оценка модели для класса bot, %"])
            c1, c2 = st.columns(2)
            c1.metric("Результат модели", result["Результат модели"])
            c2.metric("Оценка для класса «бот»", f"{score:.1f}%")
            st.caption(f"Применённый порог классификации: {threshold_percent}%.")

            st.markdown("#### Какие признаки повлияли на оценку?")
            explanation = explain_prediction(model, row, data)
            st.caption(
                "Показано, как меняется оценка модели, если по одному заменить признак "
                "на типичное значение из датасета. Положительное влияние повышает оценку "
                "бота относительно такого сравнения; отрицательное — снижает. "
                "Это анализ чувствительности, а не доказательство причинности."
            )
            st.dataframe(explanation, use_container_width=True, hide_index=True)
            st.bar_chart(
                explanation.set_index("Признак")[["Изменение оценки, п.п."]],
                horizontal=True,
            )
            st.info(
                "Оценка модели не является гарантированной вероятностью. "
                "Модель может ошибаться, особенно на современных аккаунтах."
            )
        except Exception as exc:
            st.error(f"Не удалось проанализировать аккаунт: {exc}")

with tab_batch:
    st.subheader("Анализ нескольких аккаунтов")
    template = pd.DataFrame([{
        "followers_count": 100,
        "friends_count": 150,
        "statuses_count": 500,
        "favourites_count": 250,
        "average_tweets_per_day": 0.5,
        "account_age_days": 1000,
        "default_profile": False,
        "default_profile_image": False,
        "geo_enabled": False,
        "verified": False,
    }], columns=FEATURES)
    st.download_button(
        "Скачать шаблон CSV",
        template.to_csv(index=False).encode("utf-8-sig"),
        "bot_detector_template.csv",
        "text/csv",
    )
    uploaded_accounts = st.file_uploader(
        "Загрузить CSV с характеристиками аккаунтов", type=["csv"], key="batch_csv"
    )
    if uploaded_accounts:
        try:
            incoming = pd.read_csv(uploaded_accounts)
            predictions = predict_accounts(model, incoming, threshold=threshold)
            output = incoming.copy()
            output["Результат модели"] = predictions["Результат модели"]
            output["Оценка модели для класса bot, %"] = predictions[
                "Оценка модели для класса bot, %"
            ]

            bot_count = int((output["Результат модели"] == "Бот").sum())
            human_count = len(output) - bot_count
            average_score = float(output["Оценка модели для класса bot, %"].mean())
            m1, m2, m3 = st.columns(3)
            m1.metric("Обработано аккаунтов", f"{len(output):,}".replace(",", " "))
            m2.metric("Классифицировано как боты", bot_count)
            m3.metric("Средняя оценка бота", f"{average_score:.1f}%")

            view = st.selectbox(
                "Какие результаты показать?", ["Все аккаунты", "Только боты", "Только люди"]
            )
            if view == "Только боты":
                shown = output[output["Результат модели"] == "Бот"]
            elif view == "Только люди":
                shown = output[output["Результат модели"] == "Человек"]
            else:
                shown = output
            st.caption(f"Порог классификации: {threshold_percent}%. Боты: {bot_count}; люди: {human_count}.")
            st.dataframe(
                shown.sort_values("Оценка модели для класса bot, %", ascending=False),
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Скачать полный отчёт CSV",
                output.to_csv(index=False).encode("utf-8-sig"),
                "bot_detector_results.csv",
                "text/csv",
            )
        except Exception as exc:
            st.error(f"Не удалось обработать файл: {exc}")

with tab_quality:
    st.subheader("Сравнение алгоритмов")
    st.write(
        "Метрики рассчитаны на отложенной тестовой части данных (20%), "
        "до обучения финальных моделей на всей выборке."
    )
    st.dataframe(results.metrics.round(3), use_container_width=True, hide_index=True)
    st.caption(
        "ROC-AUC оценивает разделение классов при разных порогах; Average precision "
        "суммирует качество Precision–Recall; Balanced accuracy учитывает оба класса; "
        "MCC — сбалансированная метрика, учитывающая все четыре ячейки матрицы ошибок."
    )

    roc_col, pr_col = st.columns(2)
    with roc_col:
        st.markdown("**ROC-кривые**")
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor("#0b1020")
        ax.set_facecolor("#111a2d")
        for name, curve in results.roc_curves.items():
            ax.plot(curve["FPR"], curve["TPR"], linewidth=2, label=name)
        ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Случайный классификатор")
        ax.set_xlabel("Доля ложноположительных результатов")
        ax.set_ylabel("Доля найденных ботов")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
        ax.tick_params(colors="#dce7f5")
        ax.xaxis.label.set_color("#dce7f5")
        ax.yaxis.label.set_color("#dce7f5")
        for spine in ax.spines.values():
            spine.set_color("#52647a")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with pr_col:
        st.markdown("**Precision–Recall-кривые**")
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor("#0b1020")
        ax.set_facecolor("#111a2d")
        for name, curve in results.pr_curves.items():
            ax.plot(curve["Recall"], curve["Precision"], linewidth=2, label=name)
        ax.set_xlabel("Полнота")
        ax.set_ylabel("Точность")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
        ax.tick_params(colors="#dce7f5")
        ax.xaxis.label.set_color("#dce7f5")
        ax.yaxis.label.set_color("#dce7f5")
        for spine in ax.spines.values():
            spine.set_color("#52647a")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    counts = results.class_counts.rename(index={"human": "Человек", "bot": "Бот"})
    st.markdown("**Распределение классов в наборе данных**")
    st.bar_chart(counts)

    st.markdown("**Важность признаков Random Forest**")
    st.caption(
        "Это перестановочная важность на тестовой выборке: она показывает, насколько "
        "ухудшается F1-score ботов при перемешивании одного признака. Чем выше значение, "
        "тем сильнее модель зависит от этого признака в данном эксперименте."
    )
    st.bar_chart(
        results.feature_importance.set_index("Признак")[["Важность"]],
        horizontal=True,
    )
    st.dataframe(results.feature_importance.round(4), use_container_width=True, hide_index=True)

    st.markdown(f"**Матрица ошибок · {model_name}**")
    st.dataframe(
        pd.DataFrame(
            results.confusion_matrices[model_name],
            index=["Фактически: человек", "Фактически: бот"],
            columns=["Предсказано: человек", "Предсказано: бот"],
        ),
        use_container_width=True,
    )

with tab_about:
    st.subheader("О проекте")
    st.write(
        "Приложение сравнивает Logistic Regression и Random Forest для бинарной "
        "классификации аккаунтов. Доступны настройка порога, пакетный анализ и "
        "диагностическое объяснение отдельного предсказания."
    )
    st.markdown("**Используемые признаки**")
    st.write(", ".join(FEATURE_LABELS.values()))
    st.markdown(
        "**Источник данных:** [Hugging Face — airt-ml/twitter-human-bots]"
        "(https://huggingface.co/datasets/airt-ml/twitter-human-bots). "
        "На странице набора указана лицензия CC BY-SA 3.0."
    )
    st.warning(
        "Это учебный эксперимент на исторических данных Twitter. Качество на современных "
        "аккаунтах и других социальных сетях не гарантируется. Анализ чувствительности "
        "не доказывает причинную связь, а предсказание не доказывает, что пользователь "
        "является ботом. Результат не должен быть единственным основанием для блокировки аккаунта."
    )
