"""Лабораторная работа №7. Методы снижения размерности данных."""

from pathlib import Path
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils.notebook import render_notebook

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent.parent
LAB7_DIR = BASE_DIR / "labs" / "lab7"
DATASETS_DIR = LAB7_DIR / "part1" / "datasets"
RESULTS_DIR = LAB7_DIR / "part2" / "results"

# ---------------------------------------------------------------------------
# Загрузка и предобработка (один и тот же код во всех частях ЛР7)
# ---------------------------------------------------------------------------
TARGET_APP = "Sales_Category"
NUM_APP = ["Selling_Price", "Cost_Price", "Discount_Percentage", "Quantity_Sold", "Total_Sales",
           "Stock_Availability", "Customer_Age", "Purchase_Frequency", "Store_Rating", "Return_Rate"]
LABEL_TW = "language_tw"


def read_csv_safe(path):
    """В бренд-названиях встречаются нестандартные символы (Levi's), поэтому пробуем несколько кодировок."""
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Не удалось прочитать {path}")


def find_file(directory, include=(), exclude=()):
    files = [f for f in sorted(Path(directory).glob("*.csv"))
             if not any(x in f.name.lower() for x in exclude)]
    preferred = [f for f in files if any(x in f.name.lower() for x in include)]
    found = preferred or files
    if not found:
        raise FileNotFoundError(f"В папке {directory} не найден подходящий CSV-файл")
    return found[0]


def load_raw_apparel(directory):
    return read_csv_safe(find_file(directory, include=("apparel", "fashion", "sales"), exclude=("twitch",)))


def load_raw_twitch(directory):
    return read_csv_safe(find_file(directory, include=("twitch",)))


def prepare_apparel(raw):
    """Очистка аномалий -> (X: числа + one-hot, y: Sales_Category, df: очищенная таблица для подписей)."""
    df = raw.drop_duplicates().reset_index(drop=True)
    num_cols = [c for c in NUM_APP if c in df.columns]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    cat_cols = [c for c in df.columns if c not in num_cols and c != TARGET_APP]

    # 1) физически невозможные значения -> пропуск (отрицательные цены/продажи/возраст и т.п.)
    df[num_cols] = df[num_cols].where(df[num_cols] >= 0)
    if "Customer_Age" in df:
        df.loc[~df["Customer_Age"].between(10, 100), "Customer_Age"] = np.nan
    if "Discount_Percentage" in df:
        df.loc[df["Discount_Percentage"] > 100, "Discount_Percentage"] = np.nan

    # 2) строки без целевой метки нельзя использовать для раскраски и классификации
    df = df.dropna(subset=[TARGET_APP]).reset_index(drop=True)

    # 3) пропуски: медиана (числа) и мода (категории)
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    for c in cat_cols:
        df[c] = df[c].fillna(df[c].mode().iloc[0]).astype(str)

    # 4) экстремальные выбросы: винзоризация по 1-му и 99-му перцентилям
    low, high = df[num_cols].quantile(0.01), df[num_cols].quantile(0.99)
    df[num_cols] = df[num_cols].clip(lower=low, upper=high, axis=1)

    X = pd.concat([df[num_cols], pd.get_dummies(df[cat_cols], dtype=float)], axis=1)
    X = X.loc[:, X.std() > 0]
    return X, df[TARGET_APP].astype(str), df


def prepare_twitch(raw):
    """30 стримеров, ~115 числовых признаков -> (X, y: язык канала, df)."""
    df = raw.drop_duplicates().reset_index(drop=True)
    X = df.select_dtypes("number").copy()
    X = X.fillna(X.median())
    X = X.loc[:, X.std() > 0]
    # сильно скошенные неотрицательные счётчики (подписчики, просмотры) -> log1p
    skewed = [c for c in X.columns if X[c].nunique() > 2 and X[c].skew() > 2 and X[c].min() >= 0]
    X[skewed] = np.log1p(X[skewed])
    return X, df[LABEL_TW].astype(str), df


def scale(X):
    """Обязательное масштабирование StandardScaler (среднее 0, std 1)."""
    return pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns, index=X.index)


def stratified_sample(y, n, seed=RANDOM_STATE):
    """Индексы стратифицированной подвыборки (t-SNE и UMAP на 100 000 объектов слишком долгие)."""
    if n >= len(y):
        return np.arange(len(y))
    idx, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
    return np.sort(idx)


# ---------------------------------------------------------------------------
# Методы снижения размерности и метрики качества проекции
# ---------------------------------------------------------------------------
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier


def run_pca(X, n_components=2):
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    return pca.fit_transform(X), pca


def run_tsne(X, perplexity=30, n_components=2):
    tsne = TSNE(n_components=n_components, perplexity=perplexity, init="pca",
                learning_rate="auto", random_state=RANDOM_STATE)
    return tsne.fit_transform(np.asarray(X)), tsne


def run_umap(X, n_neighbors=15, min_dist=0.1, n_components=2, metric="euclidean"):
    import umap  # pip install umap-learn
    reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist,
                        metric=metric, random_state=RANDOM_STATE)
    return reducer.fit_transform(np.asarray(X)), reducer


def embedding_quality(X, Z, y):
    """Trustworthiness: сохранены ли соседи; Silhouette и kNN-accuracy: насколько разделены классы в проекции."""
    X, Z = np.asarray(X), np.asarray(Z)
    k = max(1, min(10, len(X) // 2 - 1))
    res = {"Trustworthiness": trustworthiness(X, Z, n_neighbors=k)}
    labels = pd.factorize(pd.Series(np.asarray(y)))[0]
    if len(set(labels)) > 1:
        res["Silhouette (классы)"] = silhouette_score(Z, labels)
        if len(Z) <= 100:   # мало объектов -> leave-one-out
            cv, knn = LeaveOneOut(), KNeighborsClassifier(n_neighbors=3)
        else:
            cv, knn = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE), KNeighborsClassifier(n_neighbors=5)
        res["kNN accuracy"] = cross_val_score(knn, Z, labels, cv=cv).mean()
    return res


DATASET_LABELS = {"apparel": "Apparel Sales (≈100 000 объектов, подвыборка)", "twitch": "Twitchers (30 стримеров)"}
HOVER_DEFAULT = {
    "apparel": ["Product_Category", "Brand", "Product_Name", "Gender", "Season", "Selling_Price",
                "Discount_Percentage", "Total_Sales", "Sales_Category"],
    "twitch": ["language_tw", "followers_twi", "followers_insta", "subs_yt", "total_h_stream_tw", "female_flag"],
}
HOVER_NAME = {"apparel": "Brand", "twitch": "id"}
TARGET = {"apparel": TARGET_APP, "twitch": LABEL_TW}

PARTS = {
    "Часть 1. Работа с наборами данных": LAB7_DIR / "part1" / "lab7_part1_datasets.ipynb",
    "Часть 2. Моделирование и визуализация": LAB7_DIR / "part2" / "lab7_part2_embeddings.ipynb",
    "Часть 3. Влияние на качество моделирования": LAB7_DIR / "part3" / "lab7_part3_validation.ipynb",
}
PART4 = "Часть 4. Интерактивный эмбеддинг-визуализатор"

st.title("Лабораторная работа №7")
st.markdown("### Методы снижения размерности данных")
st.markdown(
    """
    **Цель работы:** Изучение математических подходов и практическое применение методов снижения
    размерности признакового пространства, освоение техник борьбы с «проклятием размерности»,
    визуализация многомерных данных на плоскости, а также оценка влияния компрессии признаков
    на качество последующего моделирования.
    """
)
st.divider()

with st.sidebar:
    st.header("Навигация")
    part = st.selectbox("Часть работы", [*PARTS, PART4])


@st.cache_resource(show_spinner="Загрузка и предобработка данных...")
def get_dataset(key):
    if key == "apparel":
        X, y, df = prepare_apparel(load_raw_apparel(DATASETS_DIR))
    else:
        X, y, df = prepare_twitch(load_raw_twitch(DATASETS_DIR))
    return scale(X), y, df


@st.cache_data(show_spinner=False)
def get_pca_curve(key):
    Xs, _, _ = get_dataset(key)
    evr = PCA(random_state=RANDOM_STATE).fit(Xs).explained_variance_ratio_
    return np.cumsum(evr), evr


@st.cache_data(show_spinner="Вычисление проекции...")
def compute_embedding(key, n, method, dim, params_items):
    Xs, y, _ = get_dataset(key)
    idx = stratified_sample(y, n)
    Xv, yv = Xs.iloc[idx].to_numpy(), y.iloc[idx].to_numpy()
    p = dict(params_items)
    extra = {}
    t0 = time.perf_counter()
    if method == "PCA":
        Z, model = run_pca(Xv, dim)
        extra["Объяснённая дисперсия"] = float(model.explained_variance_ratio_.sum())
        extra["evr"] = [float(v) for v in model.explained_variance_ratio_]
    elif method == "t-SNE":
        Z, model = run_tsne(Xv, p["perplexity"], dim)
        extra["KL-divergence"] = float(model.kl_divergence_)
    else:
        Z, _ = run_umap(Xv, p["n_neighbors"], p["min_dist"], dim, p["metric"])
    elapsed = time.perf_counter() - t0
    return Z, idx, extra, embedding_quality(Xv, Z, yv), elapsed


def render_part4():
    st.subheader("Интерактивный эмбеддинг-визуализатор")
    st.caption("Выберите датасет и метод, меняйте параметры — проекция пересчитывается. "
               "Наведите курсор на точку, чтобы увидеть информацию об объекте.")

    with st.sidebar:
        st.divider()
        st.subheader("Параметры")
        key = st.selectbox("Датасет", list(DATASET_LABELS), format_func=DATASET_LABELS.get)
        method = st.selectbox("Метод", ["PCA", "t-SNE", "UMAP"])
        dim = 3 if st.radio("Размерность проекции", ["2D", "3D"], horizontal=True) == "3D" else 2

        _, y, df = get_dataset(key)
        if key == "apparel":
            n = st.select_slider("Объектов в подвыборке", [500, 1000, 2000, 3000, 4000], value=2000)
            if method == "t-SNE" and n >= 3000:
                st.warning("t-SNE на таком объёме считается десятки секунд.")
        else:
            n = len(y)

        params = {}
        if method == "PCA":
            st.caption(f"Проецируем на {dim} главные компоненты.")
        elif method == "t-SNE":
            params["perplexity"] = st.slider("perplexity", 2, min(100, n - 1), min(30, max(2, n // 6)),
                                             help="Эффективное число соседей. Должно быть меньше числа объектов.")
        else:
            params["n_neighbors"] = st.slider("n_neighbors", 2, min(100, n - 1), min(15, n - 1),
                                              help="Малые значения — локальные детали, большие — глобальная структура.")
            params["min_dist"] = st.slider("min_dist", 0.0, 0.99, 0.1, 0.01,
                                           help="0 — плотные кластеры, ближе к 1 — точки рассредоточены.")
            params["metric"] = st.selectbox("Метрика", ["euclidean", "manhattan", "cosine"])

        st.subheader("Отображение")
        target = TARGET[key]
        cat_opts = [c for c in df.columns if df[c].nunique() <= 15]
        color_by = st.selectbox("Цвет точек", list(dict.fromkeys([target, *cat_opts, *df.select_dtypes("number").columns])))
        hover_default = [c for c in HOVER_DEFAULT[key] if c in df.columns]
        hover_cols = st.multiselect("Что показывать при наведении", list(df.columns), default=hover_default)
        point_size = st.slider("Размер точек", 2, 14, 5 if key == "apparel" else 10)

    try:
        Z, idx, extra, quality, elapsed = compute_embedding(key, n, method, dim, tuple(sorted(params.items())))
    except ImportError:
        st.error("Для UMAP установите библиотеку: `pip install umap-learn`.")
        return
    except Exception as exc:  # неверное сочетание параметров и т.п.
        st.error(f"Не удалось построить проекцию: {exc}")
        return

    st.markdown(f"**{DATASET_LABELS[key]}** · метод **{method}** · объектов: {len(Z)} · время: {elapsed:.2f} с")

    cols = st.columns(4)
    cols[0].metric("Trustworthiness", f"{quality['Trustworthiness']:.3f}", help="Сохранение ближайших соседей (0…1)")
    cols[1].metric("Silhouette (классы)", f"{quality.get('Silhouette (классы)', float('nan')):.3f}",
                   help=f"Разделение классов «{target}» в проекции")
    cols[2].metric("kNN accuracy", f"{quality.get('kNN accuracy', float('nan')):.3f}", help="kNN по координатам проекции")
    if method == "PCA":
        cols[3].metric("Объяснённая дисперсия", f"{extra['Объяснённая дисперсия']:.1%}")
    elif method == "t-SNE":
        cols[3].metric("KL-divergence", f"{extra['KL-divergence']:.3f}")

    axis = [f"Dim {i + 1}" for i in range(dim)]
    if method == "PCA":
        axis = [f"PC{i + 1} ({v:.1%})" for i, v in enumerate(extra["evr"])]

    plot_df = df.iloc[idx].reset_index(drop=True).copy()
    for i, a in enumerate(axis):
        plot_df[a] = Z[:, i]
    if color_by in cat_opts or color_by == target:
        plot_df[color_by] = plot_df[color_by].astype(str)
    hover = {c: True for c in hover_cols if c not in axis}
    hover.update({a: ":.2f" for a in axis})

    common = dict(color=color_by, hover_name=HOVER_NAME[key] if HOVER_NAME[key] in plot_df else None, hover_data=hover)
    if dim == 3:
        fig = px.scatter_3d(plot_df, x=axis[0], y=axis[1], z=axis[2], **common)
        fig.update_traces(marker=dict(size=max(2, point_size // 2), opacity=0.8))
        fig.update_layout(height=700)
    else:
        fig = px.scatter(plot_df, x=axis[0], y=axis[1], **common)
        fig.update_traces(marker=dict(size=point_size, opacity=0.8))
        fig.update_layout(height=650)
    st.plotly_chart(fig, use_container_width=True)

    tab_pca, tab_ref = st.tabs(["Объяснённая дисперсия (PCA)", "Результаты экспериментов (часть 2)"])
    with tab_pca:
        cum, evr = get_pca_curve(key)
        n85, n95 = int(np.searchsorted(cum, 0.85) + 1), int(np.searchsorted(cum, 0.95) + 1)
        k = np.arange(1, len(cum) + 1)
        f2 = go.Figure()
        f2.add_bar(x=k, y=evr, name="Доля компоненты", opacity=0.5)
        f2.add_scatter(x=k, y=cum, mode="lines+markers", name="Накопленная доля")
        f2.add_hline(y=0.85, line_dash="dash", line_color="orange")
        f2.add_hline(y=0.95, line_dash="dash", line_color="green")
        f2.update_layout(xaxis_title="Число компонент", yaxis_title="Explained Variance Ratio", height=420)
        st.plotly_chart(f2, use_container_width=True)
        st.write(f"Для 85 % дисперсии нужно **{n85}** компонент, для 95 % — **{n95}** (из {Xs_cols(key)} признаков).")
    with tab_ref:
        path = RESULTS_DIR / "embedding_metrics_final.csv"
        if path.exists():
            st.dataframe(pd.read_csv(path).round(3), hide_index=True, width="stretch")
        else:
            st.info("Файл с результатами части 2 не найден. Выполните ноутбук части 2.")


def Xs_cols(key):
    return get_dataset(key)[0].shape[1]


if part == PART4:
    render_part4()
else:
    notebook_path = PARTS[part]
    st.subheader(part)
    if notebook_path.exists():
        render_notebook(notebook_path)
    else:
        st.error(f"Файл лабораторной работы не найден: {notebook_path}")
