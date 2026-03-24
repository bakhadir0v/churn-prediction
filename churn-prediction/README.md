# Customer Churn Prediction Pipeline

An end-to-end machine learning pipeline for predicting customer churn, built with Python, Scikit-learn, XGBoost, and Azure ML. Automated retraining is handled via GitHub Actions CI/CD.

## Results

| Metric | Value |
|---|---|
| Models trained | Logistic Regression, Random Forest, XGBoost |
| Training records | 50,000+ |
| Best AUC-ROC | 0.84 |
| Threshold selection | Optimised for F1 on validation set |

---

## Project Structure

```
churn-prediction/
├── data/
│   ├── raw/                        # Raw input CSV (not committed)
│   └── processed/                  # Cleaned & feature-engineered output
├── src/
│   ├── preprocess.py               # Data cleaning, feature engineering, splitting
│   ├── train.py                    # Model training & hyperparameter tuning
│   ├── evaluate.py                 # Metrics, PR/ROC curves, report generation
│   └── register.py                 # Azure ML model registration with quality gate
├── pipelines/
│   └── azure_ml_pipeline.py        # End-to-end Azure ML pipeline definition
├── .github/
│   └── workflows/
│       ├── ci.yml                  # Lint + test on every PR
│       ├── retrain.yml             # Scheduled/data-triggered retraining
│       └── publish_pipeline.yml    # Publish REST endpoint on version tag
├── tests/
│   ├── test_preprocess.py
│   ├── test_train.py
│   └── test_evaluate.py
├── notebooks/
│   └── eda.ipynb                   # Exploratory data analysis
├── models/                         # Saved model artifacts (not committed)
├── reports/                        # Evaluation JSON reports (not committed)
├── config.yaml                     # Central configuration
└── requirements.txt
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add your data

Place your raw CSV at `data/raw/churn_data.csv`. The pipeline expects these columns:

| Column | Type | Description |
|---|---|---|
| `customer_id` | string | Unique identifier (dropped before training) |
| `tenure` | int | Months as a customer |
| `monthly_charges` | float | Current monthly bill |
| `total_charges` | float | Lifetime spend |
| `num_products` | int | Number of active products |
| `num_support_calls` | int | Support interactions |
| `gender` | string | Male / Female |
| `contract_type` | string | Month-to-month / One year / Two year |
| `payment_method` | string | Credit card / Bank transfer / Electronic check |
| `internet_service` | string | DSL / Fiber optic / No |
| `churn` | int | Target — 1 = churned, 0 = retained |

### 3. Run the full pipeline locally

```bash
python pipelines/azure_ml_pipeline.py --dry-run
```

Or run each phase individually:

```bash
python src/preprocess.py   # Phase 1 — clean & split data
python src/train.py        # Phase 2 — tune & select best model
python src/evaluate.py     # Phase 3 — metrics & report
python src/register.py     # Phase 4 — register to Azure ML
```

### 4. Run tests

```bash
pytest tests/ -v
```

---

## Pipeline Phases

### Phase 1 — Preprocessing (`src/preprocess.py`)
- Drops ID columns, handles missing values (median/mode fill)
- Engineers features: `tenure_group`, `avg_monthly_spend`, `support_call_rate`
- Label-encodes categoricals, StandardScaler on numerics
- Stratified 70 / 15 / 15 train / val / test split

### Phase 2 — Training (`src/train.py`)
- Trains Logistic Regression, Random Forest, and XGBoost
- `RandomizedSearchCV` with 5-fold stratified CV per model
- Selects best model by validation AUC-ROC
- Saves winner to `models/<name>.pkl`
- Logs all params and metrics to Azure ML experiment

### Phase 3 — Evaluation (`src/evaluate.py`)
- Finds optimal classification threshold on val set (F1, recall, or precision — configurable)
- Computes AUC-ROC, precision, recall, F1, and confusion matrix on test set for all models
- Saves full PR curve and ROC curve data to `reports/evaluation_report.json`

### Phase 4 — Registration (`src/register.py`)
- Quality gate: skips registration if AUC-ROC < `min_auc_to_register` (default 0.75)
- Registers winning model to Azure ML Model Registry with metric tags

---

## Azure ML Setup

### Required secrets (GitHub → Settings → Secrets)

| Secret | Description |
|---|---|
| `AZURE_CREDENTIALS` | JSON output of `az ad sp create-for-rbac` |
| `AZURE_SUBSCRIPTION_ID` | Azure subscription ID |
| `AZURE_RESOURCE_GROUP` | Resource group containing the AML workspace |
| `AZURE_ML_WORKSPACE` | AML workspace name |

### Create a service principal

```bash
az ad sp create-for-rbac \
  --name churn-pipeline-sp \
  --role contributor \
  --scopes /subscriptions/<subscription-id>/resourceGroups/<resource-group> \
  --sdk-auth
```

Paste the JSON output as the `AZURE_CREDENTIALS` secret.

### Submit to Azure ML

```bash
python pipelines/azure_ml_pipeline.py
```

### Publish as a REST endpoint

```bash
python pipelines/azure_ml_pipeline.py --publish
# or push a version tag:
git tag v1.0.0 && git push origin v1.0.0
```

---

## CI/CD Workflows

| Workflow | Trigger | What it does |
|---|---|---|
| `ci.yml` | PR or push to `main`/`dev` | Lint (`flake8`) + unit tests (`pytest`) |
| `retrain.yml` | Weekly (Sun 02:00 UTC), new data in `data/raw/`, or manual | Submits full AML pipeline; opens GitHub issue on failure |
| `publish_pipeline.yml` | Version tag (`v*.*.*`) or manual | Publishes pipeline as an AML REST endpoint |

---

## Configuration

All behaviour is controlled by `config.yaml`. Key settings:

```yaml
evaluation:
  threshold_strategy: f1      # f1 | recall | precision

model:
  n_iter: 20                  # RandomizedSearchCV iterations per model
  cv_folds: 5

azure_ml:
  min_auc_to_register: 0.75   # Quality gate for model registration
```

---

## Tech Stack

- **Python 3.11**
- **Pandas** — data manipulation
- **Scikit-learn** — preprocessing, Logistic Regression, Random Forest, model selection
- **XGBoost** — gradient boosting classifier
- **Azure ML SDK** — pipeline orchestration, experiment tracking, model registry
- **GitHub Actions** — CI/CD, scheduled retraining
