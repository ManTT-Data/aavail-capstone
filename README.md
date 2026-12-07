# AAVAIL Revenue Forecasting – IBM AI Enterprise Workflow Capstone

End-to-end enterprise AI workflow for forecasting **next 30-day revenue** at **AAVAIL** (globally and across the top 10 revenue-generating country markets), built for **Course 6 – AI Workflow: AI in Production** of the *IBM AI Enterprise Workflow Specialization* on Coursera.

---

## Key Capabilities & Peer-Review Highlights

| Rubric / Workflow Component | Implementation | Verification Command |
| :--- | :--- | :--- |
| **Automated Data Ingestion** | [`data_ingestion.py`](./data_ingestion.py) (`fetch_data`, `convert_to_ts`, `fetch_ts`) reconciles inconsistent JSON column names (`StreamID`, `TimesViewed`, `total_price`), cleans alphanumeric invoice IDs, and builds contiguous daily time-series tables. | `python data_ingestion.py` |
| **Exploratory Data Analysis** | [`notebooks/eda.ipynb`](./notebooks/eda.ipynb) documents business hypotheses, Pareto country concentration, Q4 seasonality, feature correlations, model comparison, and drift visuals. | Open [`notebooks/eda.ipynb`](./notebooks/eda.ipynb) |
| **Time-Series Feature Engineering** | [`feature_engineering.py`](./feature_engineering.py) (`engineer_features`) builds 7/14/28/70-day lagged revenue sums, YoY 30-day seasonality (`previous_year`), and rolling 30-day engagement metrics (`recent_invoices`, `recent_views`, `recent_streams`). | `python -m unittest unittests/test_model.py` |
| **Model Comparison & Training** | [`model.py`](./model.py) & [`model_train.py`](./model_train.py) benchmark Ridge, Gradient Boosting, Extra Trees, and Random Forest pipelines (`StandardScaler` + `GridSearchCV`) and serialize per-country `.joblib` artifacts. | `python model_train.py --compare` |
| **Test vs. Production Isolation** | `test=True` (`mode="test"`) strictly isolates unit-test artifacts (`models/test-*.joblib`, `logs/train-test.log`, `logs/predict-test.log`) so tests never overwrite live production models (`models/sl-*.joblib`) or monthly production logs (`logs/train-YYYY-MM.log`, `logs/predict-YYYY-MM.log`). | `python -m unittest unittests/test_logging.py` |
| **Flask REST API** | [`app.py`](./app.py) serves `/health`, `/train`, `/predict` (GET & POST), `/logs`, and `/logs/<filename>`. | `python app.py` |
| **API, Model & Logging Unit Tests** | [`unittests/test_api.py`](./unittests/test_api.py), [`unittests/test_model.py`](./unittests/test_model.py), [`unittests/test_logging.py`](./unittests/test_logging.py) — all runnable via a single script [`run-tests.py`](./run-tests.py). | `python run-tests.py` |
| **Post-Production Monitoring** | [`monitoring.py`](./monitoring.py) evaluates deployed models against operational `data/cs-production` invoices (`2019-08` – `2019-12`), tracks RMSE/MAE/MAPE, and performs Kolmogorov–Smirnov covariate drift checks. | `python monitoring.py --country all` |
| **Docker Containerization** | [`Dockerfile`](./Dockerfile) bundles the API, pre-trained models, datasets, and unit tests under Python 3.11 + Gunicorn on port `8080`. | `docker build -t aavail-capstone .` |

---

## Repository Structure

```text
aavail-capstone/
├── README.md
├── data/
│   ├── cs-train/                  # Historical training invoices (2017-11 to 2019-07)
│   └── cs-production/             # Operational production invoices (2019-08 to 2019-12)
├── notebooks/
│   └── eda.ipynb                  # Executed EDA, model comparison & monitoring notebook
├── app.py                         # Flask REST API (/health, /train, /predict, /logs)
├── model.py                       # Core model training, loading, comparison & inference
├── model_train.py                 # CLI entrypoint for model comparison & training
├── data_ingestion.py              # Multi-file JSON ingestion & daily TS aggregation
├── feature_engineering.py         # Lagged revenue, YoY & rolling engagement features
├── cslib.py                       # IBM solution-guidance compatibility facade
├── logger.py                      # Isolated test/production CSV event logging
├── monitoring.py                  # Post-production RMSE/MAPE & KS feature drift monitor
├── run-tests.py                   # Single-script runner for all unit tests
├── models/                        # Serialized production models (sl-<country>-0_1.joblib)
├── logs/                          # Production training & prediction CSV logs
├── reports/                       # Generated EDA, model benchmark & monitoring plots
├── unittests/
│   ├── __init__.py
│   ├── test_api.py                # Unit tests for Flask API endpoints
│   ├── test_model.py              # Unit tests for ingestion, features & model pipeline
│   └── test_logging.py            # Unit tests for logging & test/prod isolation
├── requirements.txt
├── Dockerfile
├── .dockerignore
└── .gitignore
```

---

## Visual Summary of Results

### 1. Exploratory Data Analysis (`cs-train`)
Top 10 countries capture **>97%** of AAVAIL's cumulative revenue, led by the United Kingdom, EIRE, Germany, and France, with pronounced Q4 holiday seasonality:

![Top 10 AAVAIL Markets by Revenue](reports/eda_revenue_by_country.png)

![Daily and Monthly Revenue Trends](reports/eda_revenue_trends.png)

### 2. Candidate Model Architecture Comparison
Tree-based ensemble regressors (`Extra Trees` and `Random Forest`) substantially outperform linear `Ridge Regression` by capturing non-linear seasonal transitions across lagged revenue and engagement windows:

![Candidate Model Comparison](reports/model_comparison.png)

### 3. Post-Production Performance & Drift Monitoring (`cs-production`)
Evaluating `sl-all-0_1.joblib` on incoming operational data (`2019-08` through `2019-12`) tracks actual 30-day forward revenue closely and monitors residuals within $\pm 2\sigma$ alert bounds alongside Kolmogorov–Smirnov feature drift tests:

![Post-Production Monitoring](reports/production_monitoring.png)

---

## Quickstart & Usage

### 1. Local Environment Setup
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run All Unit Tests (Single Script)
All API, Model, and Logging unit tests run in isolated temporary directories and `test=True` mode so production models and logs remain untouched:
```bash
python run-tests.py
```
*(You can also run `pytest` directly.)*

### 3. Train Models & Run Post-Production Monitoring
```bash
# Compare candidate architectures and train all 11 production models
python model_train.py --compare

# Evaluate production performance & feature drift on cs-production
python monitoring.py --country all
```

### 4. Start the Flask API Locally
```bash
python app.py
```
The API listens on `http://localhost:8080`. Example queries:

```bash
# 1. Health check & available country models
curl http://localhost:8080/health

# 2. Forecast 30-day global revenue starting 2019-08-15 (POST)
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"country": "all", "year": "2019", "month": "08", "day": "15"}'

# 3. Forecast 30-day United Kingdom revenue via GET query parameters
curl "http://localhost:8080/predict?country=united_kingdom&year=2019&month=09&day=01"

# 4. Trigger isolated test-mode training via API
curl -X POST http://localhost:8080/train \
  -H "Content-Type: application/json" \
  -d '{"mode": "test"}'

# 5. List and inspect log files
curl http://localhost:8080/logs
```

---

## Docker Deployment

### Build the Container Image
```bash
docker build -t aavail-capstone .
```

### Run the Unit Test Suite Inside Docker
```bash
docker run --rm aavail-capstone python run-tests.py
```

### Run the Production API Container
```bash
docker run -d --name aavail-api -p 8080:8080 aavail-capstone
curl http://localhost:8080/health
```
