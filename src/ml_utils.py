# стандартная библиотека Python
import os
import pickle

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


def highlight_family_winners(df):
    # извлекаю базовое имя семейства моделей для внутренней группировки
    families = df["Алгоритм"].str.split(r"_|\s\(").str[0]

    # нахожу максимальный балл джини внутри каждого семейства
    max_gini = df.groupby(families)["Gini Score"].transform("max")
    is_winner = df["Gini Score"] == max_gini

    # создаю матрицу стилей такого же размера, как исходная таблица
    styles = pd.DataFrame("", index=df.index, columns=df.columns)
    styles.loc[is_winner, :] = (
        "background-color: rgba(46, 204, 113, 0.2); font-weight: bold;"
    )
    return styles
