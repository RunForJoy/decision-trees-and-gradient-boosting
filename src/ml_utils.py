# стандартная библиотека Python
import os
import pickle
import time

# сторонние библиотеки
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def date_trisect(df, date_column, validation_date, test_date):
    """Split data into 3 parts with parameters validation_date and test_date, return train, validation and test samples split by input params."""

    if date_column not in df.columns:
        raise ValueError(f"Поле '{date_column}' отсутствует в датафрейме")

    if not pd.api.types.is_datetime64_any_dtype(df[date_column]):
        raise ValueError(
            f"Поле '{date_column}' должно иметь тип данных datetime. Пожалуйста, предобработайте её перед вызовом."
        )

    try:
        validation_date_dt = pd.to_datetime(validation_date)
        test_date_dt = pd.to_datetime(test_date)
    except (ValueError, TypeError) as err:
        raise ValueError("Передайте корректные даты разделения") from err

    if validation_date_dt >= test_date_dt:
        raise ValueError(
            "Дата выборки валидации должна быть меньше даты тестовой выборки"
        )

    train_date_mask = df[date_column] < validation_date_dt
    val_date_mask = (df[date_column] >= validation_date_dt) & (
        df[date_column] < test_date_dt
    )
    test_date_mask = df[date_column] >= test_date_dt

    train_sample = df[train_date_mask].reset_index(drop=True)
    val_sample = df[val_date_mask].reset_index(drop=True)
    test_sample = df[test_date_mask].reset_index(drop=True)

    # расчет процентных долей каждой выборки от общего объема данных
    total_len = len(df)
    train_share = len(train_sample) / total_len
    val_share = len(val_sample) / total_len
    test_share = len(test_sample) / total_len

    # генерация жесткой ошибки, если доля хотя бы одной из трех выборок падает ниже критического порога в 5%
    if train_share < 0.05 or val_share < 0.05 or test_share < 0.05:
        raise ValueError(
            f"Критическая ошибка: дисбаланс выборок. "
            f"Доля трейн: {train_share:.1%} ({len(train_sample)} строк), "
            f"доля вал: {val_share:.1%} ({len(val_sample)} строк), "
            f"доля тест: {test_share:.1%} ({len(test_sample)} строк). "
            f"Минимально допустимый порог для каждой из трех выборок — 5%."
        )

    # вывод предупреждения в консоль, если хотя бы одна из выборок находится в пограничной зоне от 5% до 10%
    if train_share < 0.10 or val_share < 0.10 or test_share < 0.10:
        print(
            f"Предупреждение: сильный дисбаланс выборок. "
            f"Доля трейн: {train_share:.1%} ({len(train_sample)} строк), "
            f"доля вал: {val_share:.1%} ({len(val_sample)} строк), "
            f"доля тест: {test_share:.1%} ({len(test_sample)} строк)."
        )

    return train_sample, val_sample, test_sample


def save_metrics_checkpoint(
    metrics_df, preds_dict=None, models_dict=None, folder="checkpoints"
):
    if not os.path.exists(folder):
        os.makedirs(folder)

    # сохраняю итоговую таблицу метрик в текстовый формат csv
    metrics_df.to_csv(os.path.join(folder, "model_metrics.csv"), index=False)

    # сохраняю словарь с предсказаниями в бинарный файл
    if preds_dict is not None:
        with open(os.path.join(folder, "models_preds.pkl"), "wb") as f:
            pickle.dump(preds_dict, f)

    # сохраняю словарь самих обученных моделей в отдельный файл
    if models_dict is not None:
        with open(os.path.join(folder, "trained_models.pkl"), "wb") as f:
            pickle.dump(models_dict, f)

    print(f"""Все файлы сохранены в папку '{folder}. 
    Метрики моделей сохраены под именем 'model_metrics.csv'
    Вероятности (кл.1) сохраенены под именем 'models_preds.pkl'
    Обученные модели сохраенены под именем 'trained_models.pkl'""")


import matplotlib.pyplot as plt


def plot_models_roc_curves(
    y_true: np.ndarray,
    models_preds: dict[str, np.ndarray],
) -> None:
    """Строит ROC-кривые для сравнения нескольких моделей на одном графике (matplotlib).

    Args:
        y_true: Массив истинных бинарных меток классов (0 и 1).
        models_preds: Словарь вида {'Название модели': массив_вероятностей}.
    """
    y_true = np.asarray(y_true)
    fig, ax = plt.subplots(figsize=(6.5, 6.5))

    # диагональ случайного классификатора (baseline)
    diag = np.array((0, 1))
    ax.plot(
        diag,
        diag,
        color="gray",
        linewidth=1.8,
        linestyle="--",
        label="Random Guess (AUC = 0.5000 | Gini = 0.0000)",
        zorder=2,
    )

    # построение ROC-кривых и расчёт метрик для каждой модели
    for model_name, preds_proba in models_preds.items():
        fpr, tpr, _ = roc_curve(y_true, preds_proba)
        auc_score = float(roc_auc_score(y_true, preds_proba))
        gini_score = 2 * auc_score - 1

        ax.plot(
            fpr,
            tpr,
            linewidth=2.2,
            label=f"{model_name} (AUC = {auc_score:.4f} | Gini = {gini_score:.4f})",
            zorder=3,
        )

    # оформление осей, сетки и заголовка
    ax.set_title("Сравнение ROC-кривых моделей классификации", fontsize=13, pad=14)
    ax.set_xlabel("FPR (False Positive Rate)", fontsize=11, labelpad=10)
    ax.set_ylabel("TPR (True Positive Rate)", fontsize=11, labelpad=10)

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")

    ax.grid(True, color="#e6e6e6", linewidth=0.8, zorder=1)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.tick_params(length=0, pad=6)

    # вынос легенды под график по центру (как в исходном макете)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        fontsize=9.5,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=1.0,
    )

    plt.tight_layout()
    plt.show()


def highlight_best_metrics(df):
    """Подсвечивает лучшую модель по качеству на валидации и самую быструю по времени обучения.
    Применяется к сводной таблице comparison_df через df.style.apply(..., axis=None).
    Ожидает наличие столбцов 'Gini (Valid)' и 'Время обучения (сек)':
    - зеленым цветом выделяются максимальные показатели ROC AUC (Valid) и Gini (Valid);
    - синим цветом выделяется минимальное время обучения."""
    styles = pd.DataFrame("", index=df.index, columns=df.columns)
    best_model_name = df["Gini (Valid)"].idxmax()
    fastest_model_name = df["Время обучения (сек)"].idxmin()

    styles.loc[best_model_name, ["ROC AUC (Valid)", "Gini (Valid)"]] = (
        "background-color: #d1fae5; font-weight: bold; color: #065f46"
    )
    styles.loc[fastest_model_name, "Время обучения (сек)"] = (
        "background-color: #dbeafe; font-weight: bold; color: #1e3a8a"
    )
    return styles


def evaluate_boosting_model(name, model, X_tr, y_tr, X_val, y_val):
    start_time = time.perf_counter()
    model.fit(X_tr, y_tr)
    fit_time = time.perf_counter() - start_time

    roc_train = float(roc_auc_score(y_tr, model.predict_proba(X_tr)[:, 1]))
    roc_valid = float(roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]))

    gini_train = 2 * roc_train - 1
    gini_valid = 2 * roc_valid - 1

    return {
        "Модель": name,
        "Время обучения (сек)": round(fit_time, 3),
        "ROC AUC (Train)": round(roc_train, 4),
        "Gini (Train)": round(gini_train, 4),
        "ROC AUC (Valid)": round(roc_valid, 4),
        "Gini (Valid)": round(gini_valid, 4),
        "Разрыв Gini (Train - Valid)": round(gini_train - gini_valid, 4),
    }
