# StayWise | Predicting Airbnb Listing Prices

**Machine learning regression • AWS S3 • MLflow**

## 1. Project overview

StayWise wants to help vacation-rental hosts choose competitive nightly prices. This project predicts the advertised nightly price (USD) using New York City Airbnb listings from 2019. It compares a median baseline and three regression algorithms, tracks their experiments in MLflow, and registers the selected model with the `champion` alias.

The provided `AB_NYC_2019_data.csv` contains 48,895 listings and 16 fields. The accompanying data dictionary describes the columns. There is no explicit amenity list, occupancy or booking revenue in this data, so the model cannot directly use amenities or establish the revenue-maximizing price. It estimates comparable historical listing prices.

## 2. Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data.py             # S3 upload and retrieval with boto3
│   ├── preprocess.py       # Cleaning and reusable feature pipeline
│   ├── train.py            # Reproducible training, evaluation, MLflow and registry
│   └── predict.py          # New-listing prediction using the champion
├── tests/
│   └── test_pipeline.py    # Automated preprocessing tests
├── reports/                # Actual metrics, audit and figures
└── docs/screenshots/       # Actual MLflow interface captures
```

The raw dataset, credentials, MLflow database and bulky model artifacts are not committed. Download the original course dataset from your course materials and keep it in a local `data/` folder.

## 3. Setup and running the project

Install Python 3.12 and open a terminal in the repository root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Use the activation line for your own operating system.

### AWS S3 (required for the final assignment)

1. Sign in to the AWS Console. In Amazon S3, create a uniquely named general-purpose bucket in your chosen region. Keep **Block all public access** enabled; retain default encryption.
2. Install the AWS CLI v2 and authenticate using your organization's approved method. For example, with configured AWS IAM Identity Center use `aws configure sso` followed by `aws sso login`. For an approved AWS IAM access key use `aws configure` locally. Do not commit secrets or share them in a screenshot. The credentials should allow `s3:PutObject` and `s3:GetObject` for the intended object prefix.
3. Put your course CSV in `data/AB_NYC_2019_data.csv`. Replace `YOUR-BUCKET` everywhere below with your actual bucket name. If using a named profile, set `AWS_PROFILE` in your shell.

```bash
python -m src.data --local-file data/AB_NYC_2019_data.csv --s3-uri s3://YOUR-BUCKET/airbnb/raw_data/listings.csv
python -m src.train --source s3://YOUR-BUCKET/airbnb/raw_data/listings.csv
```

The upload command verifies the object's size. The training command retrieves the data using `boto3.get_object`. The program uses the normal AWS credential chain; no secrets are hard-coded. AWS service requests and storage may incur charges.

For development only (without cloud credentials):

```bash
python -m src.train --source data/AB_NYC_2019_data.csv
```

This has the same cleaning, modelling and tracking steps, but reads the local file rather than S3. The supplied evaluation reports and screenshots are from a real local-CSV run of the supplied dataset; the AWS upload/retrieval still needs to be run in an authorized AWS account.

### MLflow interface and prediction

The training process creates a local SQLite MLflow backend, logs each model, and registers the winner as `StayWiseAirbnbPrice`. Run the following command from the repository root in a separate terminal:

```bash
python -m mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open **http://127.0.0.1:5000**. Select the experiment **StayWise-Airbnb-Price-Prediction**. In the Models section, open **StayWiseAirbnbPrice** and confirm the champion alias.

```bash
python -m src.predict
```

The prediction script supplies a sample new listing with no reviews; you can change the inputs to explore different properties.

## 4. Methodology

1. **Load and audit:** Read the original CSV, check the schema and record a dataset fingerprint and missing-value counts.
2. **Clean:** Drop duplicate listing IDs and invalid/nonpositive target prices. Exclude names and IDs from predictors.
3. **Split:** Randomly allocate 60% train, 20% validation, and 20% final test (seed 42). Remove prices above the training-only 99th percentile from the fitting data while retaining every valid validation/test price.
4. **Feature engineering:** Calculate distance to Times Square, historical review recency, review presence, availability ratio and logarithms of skewed booking/review/host counts. Missing review rates are set to zero only for listings with zero reviews.
5. **Preprocess:** Fit median imputation, missing indicators, numeric scaling, and one-hot encoding only on fitting rows. Categorical unknowns are handled gracefully.
6. **Model and select:** Compare four models with identical data splits. Select the lowest validation MAE (USD per night). Use test data once for the chosen model.
7. **Track and register:** Log model hyperparameters, split information, MAE, RMSE, R², diagnostics and the fitted pipeline for each MLflow run. Register the best logged model, assign `champion`, reload it, and verify matching predictions.

### Metrics

- **MAE:** Typical magnitude of absolute pricing error in USD per night; lower is better.
- **RMSE:** Penalizes large errors more strongly; lower is better.
- **R²:** Proportion of variance explained relative to a mean-price baseline; higher is better, and negative is possible.
- **MAE under training P99:** Supplementary metric for listings below the training outlier threshold.

![Dataset overview](reports/dataset_overview.png)

## 5. Results

### Data audit

| Item | Actual count/value |
|---|---:|
| Raw listings | 48,895 |
| Rows missing last review and monthly review rate | 10,052 each |
| Duplicate IDs | 0 |
| Nonpositive prices removed | 11 |
| Valid listings | 48,884 |
| Training rows before tail exclusion | 29,330 |
| Training rows above training price P99 | 294 |
| Training rows used | 29,036 |
| Validation rows | 9,777 |
| Final test rows | 9,777 |
| Training price 99th percentile | $797.84 |

### Validation model comparison

| Model | MAE (USD) ↓ | RMSE (USD) ↓ | R² ↑ |
|---|---:|---:|---:|
| **Histogram Gradient Boosting** | **56.81** | **194.49** | **0.1741** |
| Random Forest | 56.87 | 194.88 | 0.1708 |
| Ridge Regression | 62.05 | 198.40 | 0.1406 |
| Median Baseline | 82.62 | 218.89 | -0.0462 |

![Model comparison](reports/model_comparison.png)

The selected model is **Histogram Gradient Boosting**, with validation MAE of $56.81, approximately 31.2% lower than the median baseline. Selection is based only on validation metrics, before examining the final test set.

### Held-out test results (champion only)

| Metric | Result |
|---|---:|
| MAE | $55.56 |
| RMSE | $171.04 |
| R² | 0.1997 |
| MAE for listings within training P99 | $44.57 |

![Test diagnostics](reports/best_model_test.png)

The registered model's predictions were verified after reloading the champion alias. The included sample Brooklyn listing without reviews predicted $297.66 per night. This is an example, not a guaranteed rate.

## 6. Key insights and observations

- Room type and location are important descriptive pricing factors: the dataset overview shows variation in median nightly price across room types. The effect is descriptive rather than proof of causation.
- The raw target is strongly right-skewed, with a median of $106 and a maximum of $10,000. Results are sensitive to unusually expensive listings; RMSE remains much larger than MAE even after trimming training outliers.
- Both tree-based models outperform linear ridge regression and the baseline on validation MAE. The difference between the two tree models is small, so additional cross-validation would be useful before production.
- The selected model explains about 20% of held-out price variance. It is a useful baseline, not a production-ready pricing engine.
- Review counts and availability are historical snapshot features. For a brand-new listing, use zero reviews and an appropriate availability value. The model has not been separately optimized for cold-start listings.
- This is a 2019 NYC dataset. It cannot account for current inflation, seasonality, amenities absent from the file, local restrictions, booking demand or prices in other markets. Validate on more recent data and evaluate price fairness and market-specific performance before deployment.

## 7. MLflow evidence

Experiment name: **StayWise-Airbnb-Price-Prediction**

Registered model: **StayWiseAirbnbPrice**, version 1, alias `champion`.

The reports under `reports/` contain model metrics, plots and the verified registry result. All six unit tests passed, including mocked S3 upload and retrieval tests. These mock tests verify code behavior, not access to a live AWS bucket.

### Experiment runs

![MLflow runs](docs/screenshots/experiment_runs.png)

### Best-model run metrics

![MLflow metrics](docs/screenshots/best_run_metrics.png)

### Model registry

![MLflow model registry](docs/screenshots/model_registry.png)

These are screenshots captured from MLflow 3.8.1 after the actual local training run, not mock-ups. After training from your S3 URI, replace them with screenshots from that run to demonstrate the cloud workflow explicitly. If first-time MLflow UI initialization temporarily reports an artifact request error, reload the page after the backend finishes initializing; the registered champion was successfully loaded through the Python API.

## 8. GitHub submission

After completing the authorized AWS run and updating the screenshots, publish this source repository. Do **not** upload the local data directory, AWS secrets or MLflow working folders.

Using Git and GitHub CLI from the project folder:

```bash
git init -b main
git add .
git status
git commit -m "Build StayWise Airbnb price prediction pipeline"
gh auth login
gh repo create staywise-airbnb-pricing --private --source=. --remote=origin --push
```

Choose repository visibility in accordance with the course's instructions. If private, grant your instructor the required access. Submit the URL displayed by GitHub, rather than the ZIP file. Alternatively, create a repository in GitHub and push the code using the instructions supplied there. Never include access keys or raw listing data.

## 9. References

- Supplied course files: AB_NYC_2019_data.csv and Ab Nyc2019 Data_Dictionary.docx.
- [MLflow Tracking and Model Registry](https://mlflow.org/docs/latest/ml/model-registry/)
- [Boto3 S3 client documentation](https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/s3.html)
- [Scikit-learn documentation](https://scikit-learn.org/stable/)
