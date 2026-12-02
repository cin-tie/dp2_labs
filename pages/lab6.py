"""Лабораторная работа №6. Методы автоматической кластеризации данных."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from scipy.spatial.distance import pdist
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from utils.notebook import render_notebook, render_fig


# ============================================================
# 1. КОНСТАНТЫ И НАСТРОЙКИ
# ============================================================

RANDOM_STATE = 42

sns.set_theme(style="whitegrid")

DATASETS = {
    "CC_GENERAL (кредитные карты)": "CC_GENERAL.csv",
    "Ship_Performance (суда)": "Ship_Performance_Dataset.csv",
}

BASE_DIR = Path(__file__).resolve().parent.parent
LAB6_DIR = BASE_DIR / "labs" / "lab6"
DATASETS_DIR = LAB6_DIR / "part1" / "datasets"


# ============================================================
# 2. ЗАГРУЗКА И ПРЕДОБРАБОТКА ДАННЫХ
# ============================================================


def load_and_scale(datasets_dir: Path, filename: str):
    """Загрузка, предобработка и масштабирование данных."""

    df = pd.read_csv(Path(datasets_dir) / filename)

    if filename == "CC_GENERAL.csv":
        df = df.drop(columns="CUST_ID")
        df = df.fillna(df.median())

        skewed = [c for c in df.columns if df[c].skew() > 2 and df[c].min() >= 0]

        df[skewed] = np.log1p(df[skewed])

    else:
        df = df.select_dtypes("number")

    X = StandardScaler().fit_transform(df)

    return X, list(df.columns)


def project_pca(X, n_components: int):
    """Снижение размерности с помощью PCA."""

    return PCA(n_components=n_components, random_state=RANDOM_STATE).fit_transform(X)


# ============================================================
# 3. АЛГОРИТМЫ КЛАСТЕРИЗАЦИИ
# ============================================================


def run_kmeans(X, k: int):
    """Кластеризация методом K-Means."""

    model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)

    return model.fit_predict(X)


def run_dbscan(X, eps: float, min_samples: int):
    """Кластеризация методом DBSCAN."""

    model = DBSCAN(eps=eps, min_samples=min_samples)

    return model.fit_predict(X)


def run_agglomerative(X, k: int, linkage: str = "ward"):
    """Иерархическая агломеративная кластеризация."""

    model = AgglomerativeClustering(n_clusters=k, linkage=linkage)

    return model.fit_predict(X)


# ============================================================
# 4. ОЦЕНКА КАЧЕСТВА КЛАСТЕРИЗАЦИИ
# ============================================================


def evaluate(X, labels, silhouette_sample: int = 4000) -> dict:
    """
    Расчет внутренних метрик кластеризации.

    Шум DBSCAN (метка -1) не учитывается при расчете
    внутрикластерного и межкластерного расстояний,
    а также коэффициента силуэта.
    """

    labels = np.asarray(labels)

    mask = labels != -1

    ids = sorted(set(labels[mask]))

    n_clusters = len(ids)

    result = {
        "Кластеров": n_clusters,
        "Шум, %": round(100 * (~mask).mean(), 1),
        "Inertia": np.nan,
        "Межкл. расстояние": np.nan,
        "Silhouette": np.nan,
    }

    if n_clusters == 0:
        return result

    centers = np.array([X[labels == i].mean(axis=0) for i in ids])

    # Внутрикластерное расстояние
    result["Inertia"] = round(
        float(sum(((X[labels == i] - c) ** 2).sum() for i, c in zip(ids, centers))), 1
    )

    if n_clusters > 1:
        # Межкластерное расстояние
        result["Межкл. расстояние"] = round(float(pdist(centers).mean()), 3)

        # Коэффициент силуэта
        Xm = X[mask]
        lm = labels[mask]

        # Silhouette определен только при количестве
        # меток от 2 до числа объектов минус 1
        if n_clusters < len(Xm):
            size = silhouette_sample if len(Xm) > silhouette_sample else None

            result["Silhouette"] = round(
                float(
                    silhouette_score(
                        Xm, lm, sample_size=size, random_state=RANDOM_STATE
                    )
                ),
                3,
            )

    return result


# ============================================================
# 5. КЭШИРОВАНИЕ ДАННЫХ И КЛАСТЕРИЗАЦИИ
# ============================================================


@st.cache_data
def get_data(filename: str):
    """Загрузка данных, масштабирование и PCA."""

    X, features = load_and_scale(DATASETS_DIR, filename)

    return X, features, project_pca(X, 3)


@st.cache_data(show_spinner="Кластеризация...")
def cluster(filename: str, algo: str, p1, p2, linkage: str):

    X, _, _ = get_data(filename)

    if algo == "K-Means":
        labels = run_kmeans(X, p1)

    elif algo == "DBSCAN":
        labels = run_dbscan(X, p1, p2)

    else:
        labels = run_agglomerative(X, p1, linkage)

    return labels, evaluate(X, labels)


# ============================================================
# 6. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ
# ============================================================


def draw(X_pca, labels, dim: str):
    """Построение двумерного или трехмерного графика кластеров."""

    palette = sns.color_palette("tab10", 10)

    fig = plt.figure(figsize=(8, 6))

    if dim == "3D":
        ax = fig.add_subplot(111, projection="3d")
    else:
        ax = fig.add_subplot(111)

    for lab in sorted(set(labels)):
        m = labels == lab

        if lab == -1:
            color = "lightgray"
            name = "шум"
            alpha = 0.4

        else:
            color = palette[lab % 10]
            name = f"кластер {lab}"
            alpha = 0.7

        coords = [X_pca[m, i] for i in range(3 if dim == "3D" else 2)]

        ax.scatter(*coords, s=8, color=color, label=name, alpha=alpha)

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")

    if dim == "3D":
        ax.set_zlabel("PC3")

    ax.legend(markerscale=2, fontsize=8)

    return fig


# ============================================================
# 7. ИНТЕРФЕЙС STREAMLIT
# ============================================================

st.title("Лабораторная работа №6")

st.markdown("### Методы автоматической кластеризации данных")

st.markdown(
    """
    **Цель работы:** Практическое освоение алгоритмов обучения
    без учителя на задаче кластеризации, изучение геометрических
    и плотностных подходов к группировке данных, освоение метрик
    валидации кластеров, а также интерактивный анализ структуры
    признакового пространства.
    """
)

st.divider()


# ============================================================
# 8. НАВИГАЦИЯ
# ============================================================

PARTS = {
    "Часть 1. Работа с наборами данных": LAB6_DIR
    / "part1"
    / "lab6_part1_datasets.ipynb",
    "Часть 2. Моделирование и визуализация": LAB6_DIR
    / "part2"
    / "lab6_part2_clustering_visualization.ipynb",
    "Часть 3. Оценка качества кластеризации": LAB6_DIR
    / "part3"
    / "lab6_part3_validation.ipynb",
}

with st.sidebar:
    st.header("Навигация")

    part = st.selectbox(
        "Часть работы", [*PARTS.keys(), "Часть 4. Интерактивный визуализатор"]
    )

# ============================================================
# 9. ЧАСТИ 1–3. ОТОБРАЖЕНИЕ NOTEBOOK
# ============================================================

if part in PARTS:
    notebook_path = PARTS[part]

    st.subheader(part)

    if notebook_path.exists():
        render_notebook(notebook_path)

    else:
        st.error(f"Файл лабораторной работы не найден: {notebook_path}")


# ============================================================
# 10. ЧАСТЬ 4. ИНТЕРАКТИВНЫЙ ВИЗУАЛИЗАТОР
# ============================================================

else:
    st.subheader("Интерактивный визуализатор кластеров")

    # Здесь оставь весь существующий код
    # интерактивного визуализатора без изменений.
    with st.sidebar:
        st.header("Параметры")

        # Выбор датасета
        dataset_name = st.selectbox("Датасет", list(DATASETS))

        # Выбор алгоритма
        algo = st.selectbox(
            "Алгоритм", ["K-Means", "DBSCAN", "Agglomerative Clustering"]
        )

        # Выбор размерности
        dim = st.radio("Проекция (PCA)", ["2D", "3D"], horizontal=True)

        p1, p2, linkage = None, None, "ward"

        # Настройка K-Means
        if algo == "K-Means":
            p1 = st.slider("Число кластеров k", 2, 12, 3)

        # Настройка DBSCAN
        elif algo == "DBSCAN":
            p1 = st.slider("eps", 0.5, 6.0, 2.0, 0.1)

            p2 = st.slider("min_samples", 2, 60, 20)

        # Настройка Agglomerative Clustering
        else:
            p1 = st.slider("Число кластеров k", 2, 12, 3)

            linkage = st.selectbox("Linkage", ["ward", "complete", "average", "single"])

    # ========================================================
    # 11. ВЫПОЛНЕНИЕ КЛАСТЕРИЗАЦИИ
    # ========================================================

    filename = DATASETS[dataset_name]

    X, features, X_pca = get_data(filename)

    labels, metrics = cluster(filename, algo, p1, p2, linkage)

    # ========================================================
    # 12. ОТОБРАЖЕНИЕ МЕТРИК
    # ========================================================

    c1, c2, c3, c4 = st.columns(4)

    sil = metrics["Silhouette"]

    c1.metric("Silhouette", "—" if np.isnan(sil) else f"{sil:.3f}")

    c2.metric("Кластеров", metrics["Кластеров"])

    c3.metric("Шум, %", metrics["Шум, %"])

    c4.metric(
        "Inertia", "—" if np.isnan(metrics["Inertia"]) else f"{metrics['Inertia']:,.0f}"
    )

    if metrics["Кластеров"] < 2:
        st.info(
            "Найдено меньше двух кластеров — силуэт не определён. Измените параметры."
        )

    # ========================================================
    # 13. ГРАФИК КЛАСТЕРИЗАЦИИ
    # ========================================================

    st.markdown("### Визуализация кластеров")

    fig = draw(X_pca, labels, dim)

    render_fig(fig)

    plt.close(fig)

    # ========================================================
    # 14. РАЗМЕРЫ КЛАСТЕРОВ И МЕТРИКИ
    # ========================================================

    left, right = st.columns(2)

    with left:
        st.markdown("**Размеры кластеров**")

        sizes = pd.Series(labels).value_counts().sort_index()

        sizes.index = ["шум" if i == -1 else f"кластер {i}" for i in sizes.index]

        st.dataframe(sizes.rename("Объектов"))

    with right:
        st.markdown("**Метрики**")

        st.dataframe(pd.Series(metrics, name="Значение").astype(str))

    # ========================================================
    # 15. ИНФОРМАЦИЯ О МОДЕЛИ
    # ========================================================

    st.divider()

    st.markdown("### Информация о модели")

    st.write(f"**Выбранный датасет:** {dataset_name}")

    st.write(f"**Алгоритм:** {algo}")

    st.write(f"**Количество объектов:** {X.shape[0]}")

    st.write(f"**Количество признаков:** {X.shape[1]}")

    st.write(f"**Количество признаков после PCA:** 3")

    st.caption(
        f"Кластеризация выполняется в полном масштабированном "
        f"пространстве ({X.shape[1]} признаков); PCA используется "
        "только для отображения. Силуэт считается без шума; "
        "для больших выборок — по подвыборке 4000 точек."
    )
