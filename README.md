# Decision Trees & Ensembles: From Scratch to Gradient Boosting

[English](#english) | [Русский](#русский)

---

## English

An end-to-end Machine Learning project in Python 3 implementing Decision Trees and Ensemble Learning algorithms from scratch using NumPy and Pandas, followed by a benchmark and architectural analysis of industrial Gradient Boosting frameworks (CatBoost, LightGBM, XGBoost) on the Kaggle [Don't Get Kicked](https://kaggle.com) binary classification task (predicting whether a used car purchased at auction is a "lemon" / bad buy).

* **Target variable:** `IsBadBuy` (1 - bad buy, 0 - good buy).
* **Evaluation metrics:** Gini (`2 * ROC AUC - 1`) / ROC AUC.
* **Models:** Custom `DecisionTreeClassifier`, `DecisionTreeRegressor`, `ExtraTreeClassifier`, `RandomForestClassifier`, `ExtraTreesClassifier`, `GBDTClassifier`, and industrial `CatBoost`, `LightGBM`, `XGBoost`.

### Tech Stack & Tools
* **Custom ML (From Scratch):** NumPy, Pandas (`Node`, CART trees, Bagging, Randomized Trees, GBDT)
* **Gradient Boosting & Encoding:** CatBoost, LightGBM, XGBoost, scikit-learn, category_encoders
* **Environment & Data:** Python 3.12, Jupyter Notebook, Kaggle API

### Project Structure
* `docs/DEVLOG.md` - Development & Profiling Log: Iterative refactoring from naive tree loops to vectorized prefix-sum splits (`np.cumsum`) and \(O(N)\) algorithmic speedups.
* `src/ml_5.ipynb` - Main Research Notebook:
  * Chronological data splitting (`PurchDate`) to prevent future data leakage and evaluate temporal drift.
  * Custom CART trees with static impurity methods (`Gini Impurity` and `MSE` / standard deviation) and `max_features` subsampling.
  * Bagging and randomized ensembles (`RandomForestClassifier` with bootstrap sampling and `ExtraTreesClassifier` with \(O(N)\) random split thresholds).
  * Custom `GBDTClassifier` trained incrementally on binary cross-entropy negative gradients (\(y_i - p_i\)) using vectorized regression trees.
  * Industrial GBDT comparison (`XGBoost` `gbtree` vs `DART`, `LightGBM` Leaf-wise, and `CatBoost` with `Ordered Target Encoding` via `cat_features`) and final hold-out test evaluation.
* `src/ml_utils.py` - Modular Utilities: Reusable functions for chronological splitting (`date_trisect`), unified model evaluation (`evaluate_boosting_model`), table highlighting, and experiment checkpoints.
* `src/download_competition_data.py` - Automated dataset download and extraction script via Kaggle API.
* `datasets/` - Dataset directory (excluded via `.gitignore`).

### Key Results (Gini = 2 * ROC AUC - 1)
* **Best Custom Ensemble (Valid):** `GBDTClassifier` (50 trees, depth=3, vectorized split) - **Gini = 0.4713** (**ROC AUC = 0.7357**, training time: **7.632 s**), outperforming `ExtraTreesClassifier` (**0.4682**, **1.857 s**) and `RandomForestClassifier` (**0.4620**).
* **Best Industrial Model (Valid):** `CatBoost (cat_features)` - **Gini = 0.4925** (**ROC AUC = 0.7462**), outperforming `CatBoost (CountEncoder)` (**0.4910**), `XGBoost (gbtree)` (**0.4897**), `XGBoost (DART)` (**0.4888**), and `LightGBM` (**0.4855**, fastest at **0.318 s**).
* **Final Hold-Out Evaluation (`CatBoost (cat_features)`):**
  * **Train:** ROC AUC = 0.7895 | Gini = 0.5790
  * **Valid:** ROC AUC = 0.7462 | Gini = 0.4925
  * **Test:** ROC AUC = **0.7554** | Gini = **0.5107** (no overfitting, strong generalization across time).

### Setup & Usage

#### 1. Clone the repository and set up the virtual environment
```bash
git clone https://github.com<your-username>/<repo-name>.git
cd <repo-name>
python3 -m venv .venv
source .venv/bin/activate  # For WSL/Linux
pip install -r requirements.txt
```

#### 2. Configure Kaggle API for data download
The official Kaggle API is used to automatically download the competition dataset. Before running the script, configure your personal API token locally:
1. Sign up on [Kaggle](https://kaggle.com) and accept the competition rules on the [Don't Get Kicked](https://kaggle.com) page (click **Join Competition** under the Data tab).
2. Go to `Kaggle -> Settings -> API` and click **Create New Token** to generate your personal `API Token`.
3. Save the token to your local machine:

**For Linux / WSL (Ubuntu):**
```bash
mkdir -p ~/.kaggle && echo "YOUR_TOKEN" > ~/.kaggle/access_token && chmod 600 ~/.kaggle/access_token
```

**For Windows (PowerShell):**
```powershell
New-Item -ItemType Directory -Force -Path "$HOME\.kaggle"
"YOUR_TOKEN" | Out-File -FilePath "$HOME\.kaggle\access_token" -Encoding ascii
```

#### 3. Download the dataset and run the notebook
Run the download script from the project root:
```bash
python3 src/download_competition_data.py
```
The data will be automatically downloaded and extracted into `./datasets/`. Then open `src/ml_5.ipynb` in Jupyter Notebook / Jupyter Lab or VS Code and run the cells sequentially.

---

## Русский

Проект по машинному обучению на Python 3, охватывающий реализацию решающих деревьев и ансамблевых алгоритмов с нуля на NumPy и Pandas, а также сравнительный бенчмарк и архитектурный разбор промышленных библиотек градиентного бустинга (CatBoost, LightGBM, XGBoost) на задаче бинарной классификации Kaggle [Don't Get Kicked](https://kaggle.com) (прогнозирование того, окажется ли б/у автомобиль, купленный на аукционе, «лимоном» — некачественной машиной, приносящей убытки).

* **Целевая переменная:** `IsBadBuy` (1 - плохая покупка, 0 - хорошая).
* **Метрики качества:** Gini (`2 * ROC AUC - 1`) / ROC AUC.
* **Модели:** кастомные `DecisionTreeClassifier`, `DecisionTreeRegressor`, `ExtraTreeClassifier`, `RandomForestClassifier`, `ExtraTreesClassifier`, `GBDTClassifier` и промышленные `CatBoost`, `LightGBM`, `XGBoost`.

### Стек и инструменты
* **Реализация ML с нуля:** NumPy, Pandas (`Node`, деревья CART, бэггинг, сверхслучайные деревья, GBDT)
* **Градиентный бустинг и кодирование:** CatBoost, LightGBM, XGBoost, scikit-learn, category_encoders
* **Среда разработки и данные:** Python 3.12, Jupyter Notebook, Kaggle API

### Структура проекта
* `docs/DEVLOG.md` - Журнал разработки и профилирования: итеративный рефакторинг от наивного перебора порогов к векторизации через префиксные суммы (`np.cumsum`) и алгоритмическому ускорению за \(O(N)\).
* `src/ml_5.ipynb` - Основной исследовательский ноутбук:
  * Строгий хронологический сплит по дате покупки (`PurchDate`) для исключения утечки данных из будущего и оценки временного сдвига признаков.
  * Кастомные деревья CART со статическими методами расчёта неоднородности (`Gini Impurity` и `MSE` / стандартное отклонение) и выбором случайного подпространства признаков (`max_features`).
  * Бэггинг и случайные ансамбли (`RandomForestClassifier` с бутстрэп-выборками и `ExtraTreesClassifier` со случайными порогами сплита за \(O(N)\)).
  * Кастомный градиентный бустинг `GBDTClassifier` с пошаговым обучением на антиградиентах бинарной кросс-энтропии (\(y_i - p_i\)) на базе векторизованных деревьев регрессии.
  * Сравнение промышленных библиотек (`XGBoost` `gbtree` против `DART`, `LightGBM` Leaf-wise и `CatBoost` с `Ordered Target Encoding` через `cat_features`) и финальная оценка на отложенной тестовой выборке.
* `src/ml_utils.py` - Вспомогательный модуль: функции хронологического сплита (`date_trisect`), единой оценки моделей (`evaluate_boosting_model`), подсветки метрик и сохранения чекпойнтов.
* `src/download_competition_data.py` - Скрипт автоматической загрузки и распаковки данных через Kaggle API.
* `datasets/` - Папка с датасетами (добавлена в `.gitignore`).

### Ключевые результаты (Gini = 2 * ROC AUC - 1)
* **Лучший кастомный ансамбль (Valid):** `GBDTClassifier` (50 деревьев, depth=3, векторизованный сплит) - **Gini = 0.4713** (**ROC AUC = 0.7357**, время обучения: **7.632 сек**), превзойдя `ExtraTreesClassifier` (**0.4682**, **1.857 сек**) и `RandomForestClassifier` (**0.4620**).
* **Лучшая промышленная модель (Valid):** `CatBoost (cat_features)` - **Gini = 0.4925** (**ROC AUC = 0.7462**), обойдя `CatBoost (CountEncoder)` (**0.4910**), `XGBoost (gbtree)` (**0.4897**), `XGBoost (DART)` (**0.4888**) и `LightGBM` (**0.4855**, лидер по скорости - **0.318 сек**).
* **Финальная оценка на отложенной выборке (`CatBoost (cat_features)`):**
  * **Train:** ROC AUC = 0.7895 | Gini = 0.5790
  * **Valid:** ROC AUC = 0.7462 | Gini = 0.4925
  * **Test:** ROC AUC = **0.7554** | Gini = **0.5107** (переобучения нет, высокая обобщающая способность).

### Инструкция по запуску и настройке

#### 1. Клонирование репозитория и окружение
```bash
git clone https://github.com<your-username>/<repo-name>.git
cd <repo-name>
python3 -m venv .venv
source .venv/bin/activate  # Для WSL/Linux
pip install -r requirements.txt
```

#### 2. Настройка Kaggle API для загрузки данных
Для автоматического скачивания датасета проекта используется официальный Kaggle API. Так как персональные токены доступа нельзя выкладывать в публичный репозиторий, перед запуском скрипта выполните настройку на своём компьютере:
1. Зарегистрируйтесь на [Kaggle](https://kaggle.com) и примите правила соревнования на странице [Don't Get Kicked](https://kaggle.com) (нажмите **Join Competition** во вкладке Data).
2. Перейдите в настройки своего профиля `Kaggle -> Settings -> API` и нажмите **Create New Token**. На экране появится ваш личный ключ (`API Token`).
3. Сохраните полученный токен в вашу систему:

**Для пользователей Linux / WSL (Ubuntu):**
```bash
mkdir -p ~/.kaggle && echo "ВАШ_ТОКЕН" > ~/.kaggle/access_token && chmod 600 ~/.kaggle/access_token
```

**Для пользователей Windows (PowerShell):**
```powershell
New-Item -ItemType Directory -Force -Path "$HOME\.kaggle"
"ВАШ_ТОКЕН" | Out-File -FilePath "$HOME\.kaggle\access_token" -Encoding ascii
```

#### 3. Загрузка датасета и запуск ноутбука
После настройки токена запустите скрипт из корня проекта для автоматического скачивания и распаковки данных:
```bash
python3 src/download_competition_data.py
```
