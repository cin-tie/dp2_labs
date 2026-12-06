
"""Лабораторная работа №8. Интеллектуальный анализ данных с помощью LLM."""

import os
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from dotenv import load_dotenv

from utils.notebook import render_notebook


# ---------------------------------------------------------------------------
# Конфигурация приложения и пути
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Лабораторная работа №8",
    page_icon="🤖",
    layout="wide",
)

RANDOM_STATE = 42

# pages/lab8.py -> корневая папка проекта
BASE_DIR = Path(__file__).resolve().parent.parent

LAB8_DIR = BASE_DIR / "labs" / "lab8"
PART1_DIR = LAB8_DIR / "part1"
PART2_DIR = LAB8_DIR / "part2"
PART3_DIR = LAB8_DIR / "part3"

PART1_DATA_DIR = PART1_DIR / "datasets"
RESULTS_DIR = PART2_DIR / "results"

# Настройки Cloudflare Workers AI
load_dotenv(BASE_DIR / ".env")

CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")

CLOUDFLARE_MODEL = os.getenv(
    "CLOUDFLARE_MODEL",
    "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
)


# ---------------------------------------------------------------------------
# Навигация по лабораторной работе
# ---------------------------------------------------------------------------

PARTS = {
    "Часть 1. Работа с наборами данных": (
        PART1_DIR,
        "lab8_part1_data.ipynb",
    ),
    "Часть 2. Использование LLM для анализа данных": (
        PART2_DIR,
        "lab8_part2_llm.ipynb",
    ),
    "Часть 3. Оценка эффективности работы ассистента": (
        PART3_DIR,
        "lab8_part3.ipynb",
    ),
}

PART4 = "Часть 4. Интеллектуальный дашборд AI Data Companion"


def find_notebook(directory, preferred_name):
    """Ищет ноутбук по имени, затем проверяет наличие других .ipynb."""
    preferred = directory / preferred_name

    if preferred.exists():
        return preferred

    if directory.exists():
        notebooks = sorted(directory.glob("*.ipynb"))

        if notebooks:
            return notebooks[0]

    return None


# ---------------------------------------------------------------------------
# Загрузка CSV
# ---------------------------------------------------------------------------

def read_csv_safe(path):
    """Читает CSV, пробуя несколько распространённых кодировок."""
    for encoding in (
        "utf-8-sig",
        "utf-8",
        "cp1251",
        "cp1252",
        "latin-1",
    ):
        try:
            return pd.read_csv(
                path,
                encoding=encoding,
                sep=None,
                engine="python",
            )
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue

    raise ValueError(f"Не удалось прочитать файл: {path}")


@st.cache_data(show_spinner=False)
def read_uploaded_csv(file_bytes):
    """Читает загруженный пользователем CSV-файл."""
    for encoding in (
        "utf-8-sig",
        "utf-8",
        "cp1251",
        "cp1252",
        "latin-1",
    ):
        try:
            return pd.read_csv(
                BytesIO(file_bytes),
                encoding=encoding,
                sep=None,
                engine="python",
            )
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue

    raise ValueError(
        "Не удалось прочитать CSV-файл. "
        "Проверьте кодировку и разделитель столбцов."
    )


def get_builtin_datasets():
    """Возвращает доступные учебные датасеты."""
    candidates = {
        "Полный датасет": (
            PART1_DATA_DIR / "customer_feedback_satisfaction.csv"
        ),
        "Выборка из 100 строк": (
            PART1_DATA_DIR / "sample_100.csv"
        ),
    }

    return {
        name: path
        for name, path in candidates.items()
        if path.exists()
    }


# ---------------------------------------------------------------------------
# Определение типов признаков
# ---------------------------------------------------------------------------

def is_identifier_column(column):
    """Проверяет, является ли столбец техническим идентификатором."""
    name = str(column).strip().lower()

    return (
        name == "id"
        or name.endswith("_id")
        or name.endswith("id")
        or name in {"номер", "идентификатор"}
    )


def get_column_groups(df):
    """Разделяет столбцы на числовые и категориальные."""
    numeric_columns = [
        column
        for column in df.select_dtypes(include=np.number).columns
        if not is_identifier_column(column)
    ]

    categorical_columns = [
        column
        for column in df.columns
        if (
            pd.api.types.is_object_dtype(df[column])
            or isinstance(df[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(df[column])
        )
    ]

    return numeric_columns, categorical_columns


# ---------------------------------------------------------------------------
# Подготовка метрик для AI-аналитика
# ---------------------------------------------------------------------------

def json_safe(value):
    """Преобразует значения pandas и numpy в JSON-совместимый формат."""
    if isinstance(value, dict):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        if not np.isfinite(value):
            return None

        return float(value)

    if isinstance(value, (np.bool_, bool)):
        return bool(value)

    if pd.isna(value):
        return None

    return value


def build_analysis_metrics(df):
    """
    Формирует агрегированные метрики таблицы.

    В AI отправляются статистические показатели, а не исходные строки.
    """
    numeric_columns, categorical_columns = get_column_groups(df)

    # Общая информация
    dataset_info = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
    }

    # Пропущенные значения
    missing = df.isna().sum()

    missing_values = {
        str(column): {
            "count": int(missing[column]),
            "percent": round(
                float(missing[column] / max(len(df), 1) * 100),
                2,
            ),
        }
        for column in df.columns
        if missing[column] > 0
    }

    # Описательная статистика
    numeric_description = {}

    if numeric_columns:
        description = df[numeric_columns].describe().T

        for column in description.index:
            numeric_description[str(column)] = {
                key: json_safe(value)
                for key, value in description.loc[column].to_dict().items()
            }

    # Распределения категориальных признаков
    categorical_summary = {}

    for column in categorical_columns[:20]:
        counts = (
            df[column]
            .astype("string")
            .fillna("Пропуск")
            .value_counts()
            .head(8)
        )

        categorical_summary[str(column)] = {
            str(key): int(value)
            for key, value in counts.items()
        }

    # Корреляции числовых признаков
    correlation_pairs = []

    if len(numeric_columns) >= 2:
        corr = df[numeric_columns].corr(numeric_only=True)

        for i, first in enumerate(numeric_columns):
            for second in numeric_columns[i + 1:]:
                value = corr.loc[first, second]

                if pd.notna(value):
                    correlation_pairs.append({
                        "first": str(first),
                        "second": str(second),
                        "correlation": round(float(value), 4),
                    })

        correlation_pairs.sort(
            key=lambda item: abs(item["correlation"]),
            reverse=True,
        )

    # Сравнение удовлетворённости по категориям
    satisfaction_groups = {}

    if "SatisfactionScore" in df.columns:
        target = pd.to_numeric(
            df["SatisfactionScore"],
            errors="coerce",
        )

        for column in categorical_columns[:8]:
            grouped = (
                pd.DataFrame({
                    "group": (
                        df[column]
                        .astype("string")
                        .fillna("Пропуск")
                    ),
                    "score": target,
                })
                .groupby("group")["score"]
                .agg(["mean", "count"])
                .sort_values("mean", ascending=False)
                .head(8)
            )

            satisfaction_groups[str(column)] = [
                {
                    "group": str(index),
                    "mean_satisfaction": round(float(row["mean"]), 3),
                    "count": int(row["count"]),
                }
                for index, row in grouped.iterrows()
                if pd.notna(row["mean"])
            ]

    # Итоговая структура метрик
    return {
        "dataset": dataset_info,
        "missing_values": missing_values,
        "numeric_description": numeric_description,
        "categorical_distributions": categorical_summary,
        "strongest_correlations": correlation_pairs[:12],
        "satisfaction_by_categories": satisfaction_groups,
    }


# ---------------------------------------------------------------------------
# Интеграция с Cloudflare Workers AI
# ---------------------------------------------------------------------------

def ask_ai_analyst(metrics):
    """Отправляет агрегированные метрики в Cloudflare Workers AI."""

    if not CLOUDFLARE_ACCOUNT_ID or not CLOUDFLARE_API_TOKEN:
        raise RuntimeError(
            "Не заданы CLOUDFLARE_ACCOUNT_ID и "
            "CLOUDFLARE_API_TOKEN. Добавьте их в файл .env."
        )

    api_url = (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{CLOUDFLARE_ACCOUNT_ID}/ai/run/{CLOUDFLARE_MODEL}"
    )

    system_prompt = """
Ты — опытный аналитик данных и бизнес-аналитик.

Отвечай на русском языке, структурированно и понятным языком.

Правила:
1. Используй только сведения из переданных метрик.
2. Не выдумывай числа, столбцы и закономерности.
3. Разделяй корреляцию и причинно-следственную связь.
4. Если данных недостаточно, прямо укажи это.
5. Объясняй практическое значение наблюдений.
6. Предлагай конкретные и выполнимые рекомендации.
7. Учитывай размер выборки и пропуски.
"""

    user_prompt = f"""
Проанализируй таблицу и подготовь отчёт для руководителя.

Метрики набора данных:
{json.dumps(metrics, ensure_ascii=False, indent=2)}

Сформируй ответ в Markdown со следующими разделами:

## 1. Общая оценка данных
Опиши размер таблицы, состав признаков, пропуски и дубликаты.

## 2. Основные аналитические инсайты
Выдели 3–5 наиболее важных наблюдений на основе статистики,
распределений, категориальных частот и корреляций.

## 3. Интерпретация зависимостей
Объясни, что можно понять из статистических зависимостей.
Не утверждай, что видел графики: опирайся на переданные метрики.

## 4. Проблемы и ограничения
Укажи потенциальные проблемы качества данных и ограничения анализа.

## 5. Рекомендации для бизнеса
Предложи 3–5 конкретных действий, связанных с наблюдениями.

## 6. Итоговый вывод
Сформулируй краткий итог анализа.
"""

    response = requests.post(
        api_url,
        headers={
            "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
            "Content-Type": "application/json",
        },
        json={
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "max_tokens": 1800,
            "temperature": 0.3,
        },
        timeout=120,
    )

    if not response.ok:
        raise RuntimeError(
            f"Cloudflare AI вернул ошибку HTTP "
            f"{response.status_code}: {response.text[:1000]}"
        )

    result = response.json()

    if not result.get("success", False):
        raise RuntimeError(
            "Cloudflare AI не выполнил запрос: "
            + str(result.get("errors", result))
        )

    answer = result.get("result", {}).get("response")

    if not answer:
        raise RuntimeError("Модель вернула пустой ответ.")

    return answer


# ---------------------------------------------------------------------------
# Отображение информации о датасете
# ---------------------------------------------------------------------------

def render_dataset_overview(df, source_name):
    """Показывает таблицу, структуру и описательную статистику."""

    st.markdown(f"#### Источник данных: `{source_name}`")

    missing_total = int(df.isna().sum().sum())
    duplicate_total = int(df.duplicated().sum())

    columns = st.columns(4)

    columns[0].metric("Количество строк", f"{df.shape[0]:,}".replace(",", " "))
    columns[1].metric("Количество столбцов", df.shape[1])
    columns[2].metric("Пропуски", missing_total)
    columns[3].metric("Дубликаты", duplicate_total)

    tab_data, tab_info, tab_stats = st.tabs([
        "Таблица данных",
        "Структура данных",
        "Описательная статистика",
    ])

    with tab_data:
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            height=420,
        )

    with tab_info:
        info_df = pd.DataFrame({
            "Столбец": df.columns,
            "Тип данных": [
                str(dtype)
                for dtype in df.dtypes
            ],
            "Непустые значения": [
                int(df[column].notna().sum())
                for column in df.columns
            ],
            "Пропуски": [
                int(df[column].isna().sum())
                for column in df.columns
            ],
            "Уникальные значения": [
                int(df[column].nunique())
                for column in df.columns
            ],
        })

        st.dataframe(
            info_df,
            use_container_width=True,
            hide_index=True,
        )

        missing_df = (
            df.isna()
            .sum()
            .rename("Количество пропусков")
            .to_frame()
        )

        missing_df["Доля пропусков, %"] = (
            missing_df["Количество пропусков"]
            / max(len(df), 1)
            * 100
        ).round(2)

        st.markdown("**Пропущенные значения по столбцам**")

        st.dataframe(
            missing_df,
            use_container_width=True,
        )

    with tab_stats:
        numeric_columns, _ = get_column_groups(df)

        if numeric_columns:
            st.dataframe(
                df[numeric_columns].describe().T.round(3),
                use_container_width=True,
            )
        else:
            st.info(
                "В таблице нет числовых столбцов "
                "для описательной статистики."
            )


# ---------------------------------------------------------------------------
# Интерактивные графики
# ---------------------------------------------------------------------------

def render_charts(df):
    """Строит графики для числовых и категориальных признаков."""

    st.subheader("Визуальный анализ")

    numeric_columns, categorical_columns = get_column_groups(df)

    if not numeric_columns and not categorical_columns:
        st.info("Не удалось определить признаки для визуализации.")
        return

    # Гистограмма числового признака
    if numeric_columns:
        st.markdown("##### Распределение числового признака")

        selected_numeric = st.selectbox(
            "Выберите числовой столбец",
            numeric_columns,
            key="lab8_hist_column",
        )

        histogram = px.histogram(
            df,
            x=selected_numeric,
            nbins=30,
            title=f"Распределение признака «{selected_numeric}»",
            labels={
                selected_numeric: selected_numeric,
                "count": "Количество",
            },
        )

        histogram.update_layout(
            height=420,
            yaxis_title="Количество",
        )

        st.plotly_chart(
            histogram,
            use_container_width=True,
        )

    # Столбчатая диаграмма категориального признака
    if categorical_columns:
        st.markdown("##### Распределение категориального признака")

        selected_category = st.selectbox(
            "Выберите категориальный столбец",
            categorical_columns,
            key="lab8_category_column",
        )

        category_counts = (
            df[selected_category]
            .astype("string")
            .fillna("Пропуск")
            .value_counts()
            .head(15)
            .sort_values()
        )

        category_fig = px.bar(
            x=category_counts.values,
            y=category_counts.index.astype(str),
            orientation="h",
            title=f"Частота значений: «{selected_category}»",
            labels={
                "x": "Количество",
                "y": selected_category,
            },
        )

        category_fig.update_layout(height=450)

        st.plotly_chart(
            category_fig,
            use_container_width=True,
        )

    # Корреляционная матрица
    if len(numeric_columns) >= 2:
        st.markdown("##### Корреляционная матрица")

        corr = df[numeric_columns].corr(numeric_only=True)

        corr_fig = px.imshow(
            corr,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Корреляции между числовыми признаками",
        )

        corr_fig.update_layout(
            height=max(450, 45 * len(numeric_columns)),
        )

        st.plotly_chart(
            corr_fig,
            use_container_width=True,
        )

    # Диаграмма рассеяния
    if len(numeric_columns) >= 2:
        st.markdown("##### Зависимость между числовыми признаками")

        scatter_columns = st.columns(2)

        x_column = scatter_columns[0].selectbox(
            "Признак по оси X",
            numeric_columns,
            key="lab8_scatter_x",
        )

        y_column = scatter_columns[1].selectbox(
            "Признак по оси Y",
            numeric_columns,
            index=1,
            key="lab8_scatter_y",
        )

        color_options = ["Не использовать"] + categorical_columns

        color_by = st.selectbox(
            "Раскрасить точки по категории",
            color_options,
            key="lab8_scatter_color",
        )

        plot_df = df

        # Ограничиваем число отображаемых точек
        # для сохранения производительности приложения.
        if len(plot_df) > 5000:
            plot_df = plot_df.sample(
                5000,
                random_state=RANDOM_STATE,
            )

        scatter_fig = px.scatter(
            plot_df,
            x=x_column,
            y=y_column,
            color=(
                None
                if color_by == "Не использовать"
                else color_by
            ),
            opacity=0.65,
            title=f"Зависимость «{y_column}» от «{x_column}»",
        )

        scatter_fig.update_layout(height=480)

        st.plotly_chart(
            scatter_fig,
            use_container_width=True,
        )

    # Сравнение среднего значения по категориям
    if numeric_columns and categorical_columns:
        st.markdown("##### Сравнение показателя по категориям")

        group_columns = st.columns(2)

        group_category = group_columns[0].selectbox(
            "Группировать по",
            categorical_columns,
            key="lab8_group_category",
        )

        group_metric = group_columns[1].selectbox(
            "Числовой показатель",
            numeric_columns,
            key="lab8_group_metric",
        )

        grouped = (
            df.groupby(group_category, dropna=False)[group_metric]
            .agg(["mean", "count"])
            .sort_values("mean", ascending=False)
            .head(15)
            .reset_index()
        )

        grouped[group_category] = (
            grouped[group_category]
            .astype("string")
            .fillna("Пропуск")
        )

        group_fig = px.bar(
            grouped,
            x=group_category,
            y="mean",
            hover_data={
                "count": True,
                "mean": ":.3f",
            },
            title=(
                f"Среднее значение «{group_metric}» "
                f"по группам «{group_category}»"
            ),
            labels={
                group_category: group_category,
                "mean": f"Среднее значение {group_metric}",
                "count": "Количество объектов",
            },
        )

        group_fig.update_layout(
            height=450,
            xaxis_tickangle=-30,
        )

        st.plotly_chart(
            group_fig,
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Часть 4. Интеллектуальный дашборд AI Data Companion
# ---------------------------------------------------------------------------

def render_part4():
    """Отображает интерактивный дашборд и AI-аналитика."""

    st.subheader("AI Data Companion")

    st.caption(
        "Интерактивная панель для загрузки CSV, "
        "исследования данных и получения рекомендаций от AI-аналитика."
    )

    # Настройки источника данных
    with st.sidebar:
        st.divider()
        st.subheader("Источник данных")

        uploaded_file = st.file_uploader(
            "Загрузите CSV-файл",
            type=["csv"],
            help="Можно загрузить собственный CSV-файл.",
            key="lab8_csv_uploader",
        )

        builtin_datasets = get_builtin_datasets()

        selected_builtin = None

        if uploaded_file is None and builtin_datasets:
            selected_builtin = st.selectbox(
                "Или используйте учебный датасет",
                list(builtin_datasets.keys()),
                key="lab8_builtin_dataset",
            )

    # Загрузка выбранного датасета
    try:
        if uploaded_file is not None:
            df = read_uploaded_csv(uploaded_file.getvalue())
            source_name = uploaded_file.name

        elif selected_builtin is not None:
            dataset_path = builtin_datasets[selected_builtin]
            df = read_csv_safe(dataset_path)
            source_name = dataset_path.name

        else:
            st.info(
                "Загрузите CSV-файл в боковой панели, "
                "чтобы начать анализ."
            )
            return

    except Exception as exc:
        st.error(f"Ошибка загрузки данных: {exc}")
        return

    if df.empty:
        st.warning("Загруженный CSV-файл не содержит строк.")
        return

    if len(df.columns) == 0:
        st.warning("В файле не обнаружены столбцы.")
        return

    # Информация о таблице
    render_dataset_overview(df, source_name)

    st.divider()

    # Графики
    render_charts(df)

    st.divider()

    # AI-аналитик
    st.subheader("AI-аналитик")

    st.write(
        "AI-аналитик получает агрегированные метрики таблицы: "
        "описательную статистику, распределения, пропуски и корреляции. "
        "Исходные строки таблицы не отправляются."
    )

    button_col, info_col = st.columns([1, 2])

    with button_col:
        ask_button = st.button(
            "🤖 Спросить AI-аналитика",
            type="primary",
            use_container_width=True,
        )

    with info_col:
        st.caption(
            "Модель сформирует аналитические инсайты, "
            "интерпретацию статистики и практические рекомендации."
        )

    # При смене источника удаляем старый AI-ответ.
    if st.session_state.get("lab8_ai_source") != source_name:
        st.session_state.pop("lab8_ai_answer", None)
        st.session_state["lab8_ai_source"] = source_name

    if ask_button:
        try:
            metrics = build_analysis_metrics(df)

            with st.spinner(
                "AI-аналитик изучает метрики таблицы..."
            ):
                answer = ask_ai_analyst(metrics)

            st.session_state["lab8_ai_answer"] = answer
            st.session_state["lab8_ai_source"] = source_name

        except requests.Timeout:
            st.error(
                "Время ожидания ответа Cloudflare AI истекло. "
                "Попробуйте повторить запрос."
            )

        except requests.RequestException as exc:
            st.error(f"Ошибка соединения с Cloudflare AI: {exc}")

        except Exception as exc:
            st.error(f"Не удалось получить AI-анализ: {exc}")

    # Отображение ответа модели
    ai_answer = st.session_state.get("lab8_ai_answer")

    if (
        ai_answer
        and st.session_state.get("lab8_ai_source") == source_name
    ):
        st.markdown("### Результат AI-анализа")
        st.markdown(ai_answer)


# ---------------------------------------------------------------------------
# Главная страница лабораторной работы
# ---------------------------------------------------------------------------

st.title("Лабораторная работа №8")

st.markdown(
    "### Интеллектуальный анализ данных с использованием LLM"
)

st.markdown(
    """
**Цель работы:** изучение возможностей больших языковых моделей
для интеллектуального анализа табличных данных, генерации новых
признаков, интерпретации статистических зависимостей и подготовки
аналитических отчётов для принятия бизнес-решений.
"""
)

st.divider()

with st.sidebar:
    st.header("Навигация")

    part = st.selectbox(
        "Часть работы",
        [*PARTS.keys(), PART4],
        key="lab8_part_navigation",
    )


# Выбор отображаемой части
if part == PART4:
    render_part4()

else:
    notebook_dir, preferred_name = PARTS[part]

    notebook_path = find_notebook(
        notebook_dir,
        preferred_name,
    )

    st.subheader(part)

    if notebook_path is not None:
        render_notebook(notebook_path)

    else:
        st.error(
            f"Ноутбук для выбранной части не найден.\n\n"
            f"Ожидаемая папка: `{notebook_dir}`\n"
            f"Ожидаемое имя: `{preferred_name}`"
        )

