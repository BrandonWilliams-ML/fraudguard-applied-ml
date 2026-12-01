# FraudGuard --- Explainable Credit Card Fraud Detection API

[![FraudGuard
Tests](https://github.com/BrandonWilliams-ML/fraudguard-applied-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/BrandonWilliams-ML/fraudguard-applied-ml/actions/workflows/tests.yml)

FraudGuard is an applied machine learning project that detects
potentially fraudulent credit card transactions and provides
interpretable model predictions through a REST API.

The system combines XGBoost classification, SHAP explanations, FastAPI
inference, MLflow experiment tracking, and optional local LLM-assisted
investigation reports.

**Research and educational use only. Model predictions are not proof of
fraud and should not be used as the sole basis for consequential
decisions.**

## Features

-   **Fraud detection:** XGBoost binary classification with
    class-imbalance handling.
-   **Temporal evaluation:** Chronological train, validation, and test
    splits.
-   **Threshold optimization:** Decision threshold selected using
    validation-set F2 score.
-   **Explainability:** SHAP feature contributions for individual
    predictions.
-   **Investigation reports:** Deterministic reports with optional
    Ollama integration.
-   **REST API:** FastAPI endpoints for health checks and transaction
    predictions.
-   **Experiment tracking:** MLflow with a SQLite backend.
-   **Automated testing:** Pytest suite and GitHub Actions CI.

## System Architecture

### Model Training Pipeline

The training pipeline validates and chronologically splits the dataset,
trains an XGBoost classifier, selects a classification threshold using
validation F2, and evaluates the final model on held-out test data.

``` mermaid
flowchart TD
    A["Credit Card Dataset"] --> B["Data Loading and Validation"]
    B --> C["Chronological Sorting by Time"]
    C --> D["70 / 15 / 15 Data Split"]

    D --> E["Training Set"]
    D --> F["Validation Set"]
    D --> G["Test Set"]
    E --> H["XGBoost Model Training"]
    H --> I["Validation Predictions"]
    F --> I

    I --> J["F2-Based Threshold Selection"]
    J --> K["Final Test Evaluation"]
    G --> K

    K --> L["Evaluation Metrics"]
    H --> M["Trained Model"]
    J --> N["Selected Threshold"]

    M --> O["Joblib Model Artifact"]
    N --> O
    L --> O

    H --> P["MLflow Experiment Tracking"]
    J --> P
    K --> P
    O --> P
```

### Prediction and Explainability Pipeline

The FastAPI prediction endpoint validates transaction input, loads the
saved model artifact, calculates fraud probability, generates SHAP
explanations, and returns a structured investigation response.

``` mermaid
flowchart TD
    A["Transaction JSON Request"] --> B["FastAPI /predict"]
    B --> C["Pydantic Input Validation"]
    C --> D["Feature Dictionary"]
    D --> E["Load Cached Model Artifact"]
    E --> F["Feature Schema Validation"]
    F --> G["XGBoost predict_proba"]

    G --> H["Fraud Probability"]
    H --> I["Apply Saved Classification Threshold"]
    I --> J["Fraud Prediction"]

    D --> K["SHAP TreeExplainer"]
    E --> K
    K --> L["Top 5 Feature Contributions"]

    J --> M["Investigation Report"]
    L --> M

    H --> N["Risk Level Assignment"]

    N --> O["JSON API Response"]
    M --> O
    J --> O
    L --> O
```

## Technology Stack

  Component             Technology
  --------------------- -----------------------
  Language              Python 3.12
  Machine learning      XGBoost, scikit-learn
  Explainability        SHAP
  Data processing       pandas, NumPy
  API                   FastAPI, Pydantic
  Experiment tracking   MLflow
  Optional LLM          Ollama
  Testing               pytest
  Deployment            Docker
  CI/CD                 GitHub Actions

## Dataset

This project uses the [Credit Card Fraud Detection
dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

The dataset contains transactions made by European cardholders in
September 2013. Features include:

-   `Time`: Seconds elapsed between each transaction and the first
    transaction.
-   `V1`--`V28`: Anonymized PCA-transformed transaction features.
-   `Amount`: Transaction amount.
-   `Class`: Target label (`0` = legitimate, `1` = fraud).

Download `creditcard.csv` and place it in the `data/` directory:

``` text
data/creditcard.csv
```

The dataset and generated model artifacts are excluded from version
control.

## Project Structure

``` text
fraudguard-applied-ml/
├── app/
│   ├── config.py
│   ├── explain.py
│   ├── main.py
│   ├── model.py
│   ├── report.py
│   ├── schemas.py
│   └── train.py
├── artifacts/
│   └── model.joblib
├── data/
│   └── creditcard.csv
├── docs/
│   └── images/
│       ├── fraudguard-api-overview.png
│       ├── fraudguard-prediction-response.png
│       └── fraudguard-prediction-summary.png
├── scripts/
├── tests/
│   ├── test_api.py
│   ├── test_explain.py
│   ├── test_model_integration.py
│   └── test_report.py
├── .github/
│   └── workflows/
│       └── tests.yml
├── .env.example
├── .gitignore
├── Dockerfile
├── README.md
└── requirements.txt
```

**Note:** `data/creditcard.csv` and `artifacts/model.joblib` are
generated or downloaded locally and are not committed to the repository.
The `docs/images/` screenshots are intended to be committed.

## Installation

### Requirements

-   Python 3.12
-   pip
-   Git
-   Kaggle credit card fraud dataset

### Clone the repository

``` bash
git clone https://github.com/BrandonWilliams-ML/fraudguard-applied-ml.git
cd fraudguard-applied-ml
```

### Create and activate a virtual environment

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Add the dataset

Place the downloaded `creditcard.csv` file in:

``` text
data/creditcard.csv
```

## Model Training

Train the model from the project root:

``` bash
python -m app.train
```

The training pipeline:

1.  Loads and validates the dataset.
2.  Uses chronological 70/15/15 train, validation, and test splits.
3.  Trains an XGBoost classifier with class-imbalance handling.
4.  Selects a classification threshold using validation F2.
5.  Evaluates the selected model on the held-out test set.
6.  Logs experiment parameters and metrics to MLflow.
7.  Saves the trained model artifact.

The trained model is saved to:

``` text
artifacts/model.joblib
```

MLflow uses a SQLite tracking database by default:

``` text
mlflow.db
```

### Evaluation Results

Results from the recorded training run:

  Metric                 Test Result
  -------------------- -------------
  PR-AUC                      0.7643
  ROC-AUC                     0.9839
  Precision                   0.7647
  Recall                      0.7500
  F1 Score                    0.7573
  F2 Score                    0.7529
  Selected Threshold            0.59

Test set confusion matrix:

                        Predicted Legitimate   Predicted Fraud
  ------------------- ---------------------- -----------------
  Actual Legitimate                   42,658                12
  Actual Fraud                            13                39

The test set contains 42,722 transactions, including 52 fraudulent
transactions. PR-AUC and fraud-class precision and recall are emphasized
because accuracy alone can be misleading with highly imbalanced data.

## Experiment Tracking

Start the MLflow UI:

``` bash
mlflow ui \
  --backend-store-uri sqlite:///mlflow.db \
  --host 127.0.0.1 \
  --port 5000
```

Open:

``` text
http://127.0.0.1:5000
```

The experiment is named:

``` text
fraudguard-credit-card-fraud
```

## Run the API

Start the FastAPI server:

``` bash
uvicorn app.main:app --reload
```

API documentation:

``` text
http://127.0.0.1:8000/docs
```

### Endpoints

  -----------------------------------------------------------------------
  Method                  Endpoint                Description
  ----------------------- ----------------------- -----------------------
  GET                     `/health`               Checks model
                                                  availability

  POST                    `/predict`              Predicts transaction
                                                  fraud probability and
                                                  returns explanations
  -----------------------------------------------------------------------

### Prediction Input

The `/predict` endpoint expects all 30 model features:

-   `Time`
-   `V1` through `V28`
-   `Amount`

The target column `Class` must not be included.

Example request structure:

``` json
{
  "Time": 1000.0,
  "V1": 0.1,
  "V2": 0.1,
  "V3": 0.1,
  "V4": 0.1,
  "V5": 0.1,
  "V6": 0.1,
  "V7": 0.1,
  "V8": 0.1,
  "V9": 0.1,
  "V10": 0.1,
  "V11": 0.1,
  "V12": 0.1,
  "V13": 0.1,
  "V14": 0.1,
  "V15": 0.1,
  "V16": 0.1,
  "V17": 0.1,
  "V18": 0.1,
  "V19": 0.1,
  "V20": 0.1,
  "V21": 0.1,
  "V22": 0.1,
  "V23": 0.1,
  "V24": 0.1,
  "V25": 0.1,
  "V26": 0.1,
  "V27": 0.1,
  "V28": 0.1,
  "Amount": 25.0
}
```

### Prediction Response

The API returns:

-   Fraud probability
-   Configured classification threshold
-   Binary fraud prediction
-   Risk level
-   Top SHAP feature contributions
-   Investigation report
-   Research-use disclaimer

Risk levels are assigned separately from the model's classification
threshold:

  Risk Level   Probability
  ------------ ------------------
  Low          Below 30%
  Medium       30% to below 80%
  High         80% or higher

## API Demonstration

FraudGuard exposes its trained model through an interactive FastAPI
application. The Swagger interface allows users to inspect endpoints,
submit transaction features, and review prediction results.

### Swagger UI

The interactive API documentation exposes the health-check and
prediction endpoints.

![FraudGuard Swagger API
overview](docs/images/fraudguard-api-overview.png)

### Example Prediction

A real transaction from the credit-card dataset was submitted to
`POST /predict`.

**Observed response:**

  Output                                Result
  -------------------------- -----------------
  HTTP status                              200
  Fraud probability                     0.043%
  Classification threshold                 59%
  Fraud prediction             0 (Not flagged)
  Risk level                               Low

![FraudGuard prediction
summary](docs/images/fraudguard-prediction-summary.png)

The API also returns local SHAP feature contributions and an
investigation report explaining the model's output.

![FraudGuard prediction response and investigation
report](docs/images/fraudguard-prediction-response.png)

**Interpretation:** The model assigned this transaction a fraud
probability of approximately 0.043%, below its selected classification
threshold of 59%. The five largest local SHAP contributions decreased
the model's fraud score.

These explanations describe model behavior, not causation. Predictions
are research outputs, are not proof of fraud, and should not be used as
the sole basis for consequential decisions.

## Explainability

FraudGuard uses SHAP TreeExplainer to calculate local feature
contributions for each transaction.

The API returns the five features with the largest absolute SHAP
contributions, including:

-   Feature name
-   Original feature value
-   SHAP contribution
-   Contribution direction

Positive contributions increase the model's fraud score; negative
contributions decrease it.

SHAP values explain model behavior and do not establish causation.

## Investigation Reports

The application generates deterministic investigation reports using the
model prediction and SHAP contributions.

Optional LLM-assisted reporting is available through Ollama. The LLM
receives structured prediction evidence and instructions to avoid
unsupported claims and recommend human review.

The deterministic report remains the fallback when LLM integration is
disabled, unavailable, or returns an empty response.

### Optional Ollama Configuration

The application supports these environment variables:

  Variable            Default
  ------------------- --------------------------
  `ENABLE_LLM`        `false`
  `OLLAMA_BASE_URL`   `http://localhost:11434`
  `OLLAMA_MODEL`      `llama3.2`

To enable LLM reporting, install Ollama, pull the configured model, and
set:

``` bash
export ENABLE_LLM=true
```

For example:

``` bash
ollama pull llama3.2
```

The API can run without Ollama.

## Testing

Run the test suite:

``` bash
python -m pytest -v
```

The tests cover:

-   Input schema validation
-   API health checks
-   Prediction endpoint behavior
-   Invalid and missing inputs
-   Error handling
-   Fraud prediction and risk-level thresholds
-   SHAP contribution ranking and output shapes
-   Deterministic investigation reports
-   Ollama success and fallback behavior
-   Saved-model integration

GitHub Actions runs the test suite on pushes and pull requests targeting
`main`. The saved-model integration test skips when the model artifact
is not available in the CI environment.

## Docker

FraudGuard has been built and tested in a Docker container using Python
3.12. The image includes the application code and the trained model
artifact.

### Prerequisites

-   Docker Engine
-   Trained model artifact at `artifacts/model.joblib`

The model artifact is generated by the training pipeline and is not
committed to Git. Make sure it exists locally before building the image.

### Build the image

From the project root:

``` bash
docker build -t fraudguard-api:1.0.0 .
```

The `.dockerignore` file excludes the dataset, virtual environment, Git
history, tests, and documentation from the Docker build context.

### Run the container

``` bash
docker run --rm -d \
  --name fraudguard-api \
  -p 8000:8000 \
  fraudguard-api:1.0.0
```

### Verify the API

Check the health endpoint:

``` bash
curl http://127.0.0.1:8000/health
```

Expected response:

``` json
{
  "status": "ok",
  "model_loaded": true
}
```

Open the interactive API documentation:

``` text
http://127.0.0.1:8000/docs
```

Use `POST /predict` to submit a transaction and inspect its fraud
probability, risk level, SHAP explanations, and investigation report.

### Stop the container

``` bash
docker stop fraudguard-api
```

## Limitations

-   The dataset is historical and does not represent all modern fraud
    patterns.
-   Transaction features are anonymized and PCA-transformed.
-   Model performance may change across datasets and production
    environments.
-   Classification thresholds require validation against operational
    requirements.
-   SHAP explanations describe model contributions, not causal
    relationships.
-   Optional LLM-generated reports may contain errors and require human
    review.
-   This project is not validated for production financial
    decision-making.

## Disclaimer

FraudGuard is an educational and research project. Predictions and
generated reports are informational outputs, not proof of fraud, and
must not be used as the sole basis for blocking transactions,
restricting accounts, or taking action against customers.
