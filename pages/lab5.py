from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

from utils.notebook import render_notebook, render_fig

BASE_DIR = Path(__file__).resolve().parent.parent
LAB4_DIR = BASE_DIR / "labs" / "lab4"
LAB5_DIR = BASE_DIR / "labs" / "lab5"
DATASETS_DIR = LAB4_DIR / "part1" / "datasets"
LAB4_MODELS = LAB4_DIR / "part2" / "models"
LAB5_MODELS = LAB5_DIR / "part2" / "models"
PART3_RESULTS = LAB5_DIR / "part3" / "results"

RANDOM_STATE = 42  # как в ноутбуках: одинаковое разбиение train/test
CLASSIC_NAMES = {"knn": "kNN", "tree": "Decision Tree", "svm": "SVM", "mlp": "MLP"}
ENSEMBLE_NAMES = {"rf": "Random Forest", "bag": "Bagging (Tree)", "xgb": "XGBoost",
                  "lgbm": "LightGBM", "cat": "CatBoost", "stack": "Stacking"}
DATASET_LABELS = {
    "smoking": "Body signal of smoking (бинарная)",
    "drug": "Drug classification (5 классов)",
}
TARGET_NAMES = {"smoking": ["не курит (0)", "курит (1)"]}
GROUP_COLORS = {"Классика (ЛР4)": "#9ecae1", "Ансамбль (ЛР5)": "#e6550d"}
METRICS = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)", "ROC-AUC"]

st.title("Лабораторная работа №5")
st.markdown("### Ансамблевые методы классификации")

st.markdown(
    """
    **Цель работы:** Изучение принципов построения и работы ансамблей моделей машинного
    обучения, практическое освоение техник бэггинга, бустинга и стэкинга с использованием
    специализированных библиотек, а также проведение сравнительного анализа ансамблевых
    моделей с классическими подходами.
    """
)

st.divider()

PARTS = {
    "Часть 1. Данные и преемственность": ("part1", "lab5_part1_data.ipynb"),
    "Часть 2. Бэггинг, бустинг, стэкинг": ("part2", "lab5_part2_ensembles.ipynb"),
    "Часть 3. Оценка качества": ("part3", "lab5_part3_evaluation.ipynb"),
    "Часть 4. Бенчмарк «Классика vs Ансамбли»": None,
}


# ---------------------------------------------------------------------------
# Данные и модели. Тот же код, что в ноутбуках (одинаковое разбиение с ЛР4).
# ---------------------------------------------------------------------------
def load_dataset(key):
    if key == "smoking":
        df = pd.read_csv(DATASETS_DIR / "smoking.csv").drop(columns=["ID", "oral"])
        df = df.drop_duplicates().reset_index(drop=True)
        return df.drop(columns="smoking"), df["smoking"].astype(int)
    df = pd.read_csv(DATASETS_DIR / "drug200.csv")
    return df.drop(columns="Drug"), df["Drug"].astype(str)


@st.cache_data(show_spinner=False)
def get_test(key):
    X, y = load_dataset(key)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    return X_test, y_test


def subsample_stratified(X, y, n):
    if n >= len(X):
        return X, y
    X_sub, _, y_sub, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=RANDOM_STATE)
    return X_sub, y_sub


@st.cache_resource(show_spinner=False)
def load_model(group, key, name):
    folder = LAB4_MODELS if group == "classic" else LAB5_MODELS
    path = folder / f"{key}_{name}.joblib"
    return joblib.load(path) if path.exists() else None


def available_models(key):
    """Список (id, группа, подпись) моделей, у которых есть сохранённый файл."""
    items = []
    for name, label in CLASSIC_NAMES.items():
        if (LAB4_MODELS / f"{key}_{name}.joblib").exists():
            items.append((f"classic:{name}", "Классика (ЛР4)", label))
    for name, label in ENSEMBLE_NAMES.items():
        if (LAB5_MODELS / f"{key}_{name}.joblib").exists():
            items.append((f"ens:{name}", "Ансамбль (ЛР5)", label))
    return items


def predict_labels(model, X, key, is_ensemble, classes):
    """Ансамбли ЛР5 обучены на целочисленных метках — возвращаем их к исходным."""
    pred = model.predict(X)
    if is_ensemble and key == "drug":
        return np.array(classes)[np.asarray(pred).astype(int)]
    return np.asarray(pred)


def positive_score(model, X):
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)
        except Exception:  # SVC без probability=True
            pass
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


@st.cache_data(show_spinner=False)
def evaluate(key, model_id, n_test):
    """Метрики, матрица ошибок и ROC-кривая одной модели на подмножестве теста."""
    group, name = model_id.split(":")
    is_ensemble = group == "ens"
    X_test, y_test = get_test(key)
    X_sub, y_sub = subsample_stratified(X_test, y_test, n_test)
    classes = sorted(y_test.unique())

    model = load_model(group, key, name)
    y_pred = predict_labels(model, X_sub, key, is_ensemble, classes)

    res = {
        "Accuracy": accuracy_score(y_sub, y_pred),
        "Precision (macro)": precision_score(y_sub, y_pred, average="macro", zero_division=0),
        "Recall (macro)": recall_score(y_sub, y_pred, average="macro", zero_division=0),
        "F1 (macro)": f1_score(y_sub, y_pred, average="macro", zero_division=0),
    }
    roc = None
    score = positive_score(model, X_sub)
    if score is not None:
        try:
            if key == "smoking":
                s = score[:, 1] if score.ndim == 2 else score
                res["ROC-AUC"] = roc_auc_score(y_sub, s)
                fpr, tpr, _ = roc_curve(y_sub, s)
                roc = (fpr, tpr)
            elif score.ndim == 2 and score.shape[1] == len(classes):
                res["ROC-AUC"] = roc_auc_score(y_sub, score, multi_class="ovr", average="macro",
                                               labels=classes)
        except ValueError:
            pass
    return {
        "metrics": res,
        "roc": roc,
        "cm": confusion_matrix(y_sub, y_pred, labels=classes),
        "labels": classes,
        "report": classification_report(y_sub, y_pred, labels=classes,
                                        target_names=TARGET_NAMES.get(key, [str(c) for c in classes]),
                                        output_dict=True, zero_division=0),
        "n_test": len(X_sub),
    }


@st.cache_data(show_spinner=False)
def get_reference(key):
    """Сводная таблица из части 3 (если ноутбук уже выполнен)."""
    path = PART3_RESULTS / f"comparison_{key}.csv"
    return pd.read_csv(path, index_col=0) if path.exists() else None


# ---------------------------------------------------------------------------
# Графики
# ---------------------------------------------------------------------------
def plot_roc(results, groups):
    fig, ax = plt.subplots(figsize=(7, 5.4))
    for label, res in results.items():
        if res["roc"] is None:
            continue
        fpr, tpr = res["roc"]
        auc = res["metrics"].get("ROC-AUC", np.nan)
        ax.plot(fpr, tpr, lw=2, ls="--" if groups[label] == "Классика (ЛР4)" else "-",
                label=f"{label} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls=":")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC-кривые (пунктир — классика, сплошная — ансамбли)")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig


def plot_metric_bars(table, groups, metric):
    data = table[metric].dropna().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 5.4))
    colors = [GROUP_COLORS[groups[m]] for m in data.index]
    ax.bar(data.index, data.values, color=colors)
    for i, v in enumerate(data.values):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    lo = max(0.0, data.min() - 0.1)
    ax.set_ylim(lo, min(1.02, data.max() + 0.05))
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} на тесте")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLORS.values()]
    ax.legend(handles, GROUP_COLORS.keys(), loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig


def plot_confusion(cm, key, normalize):
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ticks = TARGET_NAMES.get(key, [str(c) for c in range(len(cm))])
    if normalize:
        data = cm / cm.sum(axis=1, keepdims=True)
        annot = np.array([[f"{cm[i, j]}\n({data[i, j]:.0%})" for j in range(len(cm))] for i in range(len(cm))])
    else:
        data, annot = cm, cm
    sns.heatmap(data, annot=annot, fmt="" if normalize else "d", cmap="Blues", cbar=False,
                xticklabels=ticks, yticklabels=ticks, linewidths=0.5, linecolor="white", ax=ax)
    ax.set_xlabel("Предсказано")
    ax.set_ylabel("Истинный класс")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Часть 4
# ---------------------------------------------------------------------------
def render_part4():
    st.subheader("Бенчмарк «Классика vs Ансамбли»")
    st.caption(
        "Отметьте галочками модели ЛР4 и ЛР5, которые нужно сравнить. Метрики считаются "
        "на выбранном подмножестве тестовой выборки, кривые и столбцы строятся на одном полотне."
    )

    with st.sidebar:
        st.divider()
        st.subheader("Бенчмарк")
        key = st.selectbox("Датасет", list(DATASET_LABELS), format_func=DATASET_LABELS.get, key="lab5_dataset")

        items = available_models(key)
        if not items:
            st.warning("Сохранённые модели не найдены. Выполните ноутбуки ЛР4 (часть 2) и ЛР5 (часть 2).")
            return

        X_test, _ = get_test(key)
        n_full = len(X_test)
        if n_full > 500:
            options = [n for n in (500, 1000, 2000, 5000) if n < n_full] + [n_full]
        else:
            options = [n for n in (20, 30) if n < n_full] + [n_full]
        n_test = st.select_slider("Размер тестового подмножества", options, value=n_full, key="lab5_ntest")

        selected = []
        for group in ("Классика (ЛР4)", "Ансамбль (ЛР5)"):
            st.markdown(f"**{group}**")
            for model_id, g, label in items:
                if g == group and st.checkbox(label, value=True, key=f"lab5_{key}_{model_id}"):
                    selected.append((model_id, g, label))

        normalize = st.toggle("Матрица в долях (%) по строкам", value=True, key="lab5_norm")

    if len(selected) < 1:
        st.info("Отметьте хотя бы одну модель.")
        return

    with st.spinner("Оценка моделей..."):
        results = {label: evaluate(key, model_id, n_test) for model_id, _, label in selected}
    groups = {label: g for _, g, label in selected}

    table = pd.DataFrame({label: res["metrics"] for label, res in results.items()}).T
    table = table.reindex(columns=[m for m in METRICS if m in table.columns])

    n_used = next(iter(results.values()))["n_test"]
    st.markdown(f"**{DATASET_LABELS[key]}** · моделей: {len(selected)} · объектов в тесте: {n_used}")
    if key == "drug" and n_used <= 40:
        st.caption("В тесте Drug200 всего 40 объектов — разница в одну ошибку это 2.5 п.п., "
                   "устойчивость оценки см. в части 3 (повторная кросс-валидация).")

    metric = st.radio("Метрика для столбчатой диаграммы", list(table.columns),
                      index=list(table.columns).index("F1 (macro)"), horizontal=True, key="lab5_metric")

    left, right = st.columns(2)
    with left:
        fig = plot_metric_bars(table, groups, metric)
        render_fig(fig)
        plt.close(fig)
    with right:
        if key == "smoking" and any(r["roc"] is not None for r in results.values()):
            fig = plot_roc(results, groups)
            render_fig(fig)
            plt.close(fig)
        else:
            st.info("ROC-кривая строится для бинарной задачи (Smoking). "
                    "Для Drug200 сравнение — по столбчатым диаграммам и ROC-AUC (OvR).")

    st.markdown("#### Таблица метрик")
    show = table.copy()
    show.insert(0, "Группа", [groups[m] for m in show.index])
    st.dataframe(
        show.style.format({m: "{:.4f}" for m in table.columns}, na_rep="")
        .highlight_max(axis=0, color="#c6efce", subset=list(table.columns)),
        width="stretch",
    )

    st.markdown("#### Матрицы неточностей")
    cols = st.columns(3)
    for i, (label, res) in enumerate(results.items()):
        with cols[i % 3]:
            st.markdown(f"**{label}**")
            fig = plot_confusion(res["cm"], key, normalize)
            render_fig(fig)
            plt.close(fig)

    ref = get_reference(key)
    with st.expander("Сводная таблица из ноутбука части 3 (весь тест)"):
        if ref is None:
            st.info("Файл с результатами части 3 не найден. Выполните ноутбук части 3.")
        else:
            st.dataframe(ref.style.format("{:.4f}", na_rep="", subset=ref.select_dtypes("number").columns),
                         width="stretch")


# ---------------------------------------------------------------------------
# Навигация
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Навигация")
    part = st.selectbox("Часть работы", list(PARTS))

if PARTS[part] is None:
    render_part4()
else:
    folder, notebook = PARTS[part]
    notebook_path = LAB5_DIR / folder / notebook
    if notebook_path.exists():
        render_notebook(notebook_path)
    else:
        st.warning("Notebook не найден")
