# Zomato Order Intelligence Platform

## Overview

Zomato Order Intelligence Platform is an academic Applied AI/ML capstone project for IIT Patna × Masai School. It is designed to explore how data, machine learning, retrieval-augmented support workflows, and MLOps practices can support order-related decision-making in a food-delivery context.

The project uses synthetic data only and is not affiliated with, endorsed by, or connected to Zomato.

## Business Problem and Objectives

Food-delivery platforms must manage delivery-time expectations, cancellation risk, customer behaviour, operational anomalies, restaurant discovery, and support requests. This project aims to build a reproducible, responsible, and locally runnable foundation for analysing these challenges.

Its objectives are to:

- establish a reliable data foundation and statistical audit;
- investigate predictive and analytical approaches for order intelligence;
- explore customer, restaurant, and support-use cases; and
- document deployment, monitoring, and responsible-AI considerations.

## Planned Project Parts

| Part | Focus |
| --- | --- |
| A | Data foundation and statistical audit |
| B | ETA regression, cancellation-risk classification, and a PyTorch neural challenger |
| C | Customer segmentation, anomaly detection, and restaurant recommendation |
| D | RAG support assistant, ticket triage, guardrails, and evaluation |
| E | FastAPI, Docker, MLOps, monitoring, drift detection, and responsible AI |

## Development Environment

- Python 3.12.10
- Windows, PowerShell, VS Code, and a local `.venv` environment

## Data Foundation

All project data is synthetic and is generated deterministically by `data/generate_data.py` with its fixed seed of `2026`. The raw `orders.csv` file is deliberately dirty so that Part A can demonstrate cleaning and audit controls. It must not be treated as a cleaned modelling dataset.

### Reproducing Part A

Run these commands from the repository root. They create the Windows virtual environment, install the pinned dependencies, regenerate the deterministic source data and reproduce all four Part A processed CSV files and both reports.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe data\generate_data.py
.\.venv\Scripts\python.exe -m scripts.partA_clean_and_audit
```

The requirements file adds the official PyTorch CPU wheel index alongside PyPI so pip can resolve `torch==2.15.0+cpu`. The CPU build was verified in the existing Windows environment. Fresh-clone and Linux/Docker installation checks remain pending.

The generator needs NumPy and pandas and writes its outputs into `data/`. Do not modify the original generator: it is deterministic and forms the reproducible source of all project data.

### Verified generation results

| Check | Verified result |
| --- | ---: |
| Raw orders | 12,400 |
| Unique orders | 12,000 |
| Exact duplicate rows | 400 |
| Cancellation rate before deliberate dirt | 6.53% |
| Restaurants | 240 |
| Customers | 1,800 |
| Interactions | 19,694 |
| Interaction-panel sparsity | 91.79% |
| Support tickets | 600 |
| Help-centre documents | 18 |
| Golden retrieval questions | 16 |

### `orders.csv` data dictionary

`orders.csv` is the raw, deliberately dirty order table. `delivery_time_min` is the Part B ETA-regression target and `cancelled` is the Part B cancellation-risk target. `refund_issued` is recorded after the order outcome and is therefore potentially leaky for predictive modelling.

| Column | Meaning | Unit / valid form | Modelling note |
| --- | --- | --- | --- |
| `order_id` | Unique order identifier before duplicate rows are removed. | Integer identifier | Exclude from predictive features; identifier only. |
| `customer_id` | Identifier that joins an order to `customers.csv`. | Integer identifier | Join key; do not use as a direct predictive feature without a justified leakage-safe transformation. |
| `restaurant_id` | Identifier that joins an order to `restaurants.csv`. | Integer identifier | Join key; may be represented with training-only frequency encoding. |
| `order_ts` | Order timestamp. Raw values use both `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM` formats. | Date/time text in the raw file | Parse explicitly before deriving time features. |
| `city` | Customer/order city, with case, whitespace and `Bangalore` spelling variants in raw data. | Bengaluru, Mumbai, Delhi, Hyderabad or Pune after cleaning | Categorical feature and reporting segment. |
| `items` | Number of items in the basket. | Count; raw data includes 25 impossible zero values | Keep extreme valid baskets for Part C anomaly detection. |
| `order_value_inr` | Total basket value. Some raw values are formatted as text such as `INR 1,240`. | Indian Rupees (INR) | Convert to numeric; extreme valid values are deliberate anomalies. |
| `distance_km` | Restaurant-to-customer distance. | Kilometres; raw data includes missing values and 15 negative values | Remove negative values; impute later from training data only. |
| `prep_time_min` | Kitchen preparation time. | Minutes; raw data includes missing values | Feature availability at prediction time must be explicitly justified; impute within leak-safe pipelines if used. |
| `rider_load` | Orders already assigned to the rider. | Count; raw data includes missing values | Feature availability at prediction time must be explicitly justified; impute within leak-safe pipelines if used. |
| `weather` | Weather at ordering/delivery time. | `clear`, `rain`, `heavy_rain`; raw text `NA` represents missing | Convert text `NA` to a true missing value during cleaning. |
| `payment_mode` | Chosen payment method. | `upi`, `card`, `cod` or `wallet` | Categorical candidate feature; used in Part A association testing. |
| `promo_used` | Whether a promotion was used. | Binary 0/1 | Candidate feature. |
| `delivery_time_min` | Actual delivery duration. | Minutes | **Part B Stage 1 regression target**; unavailable as an order-time feature and leaky for cancellation modelling. |
| `cancelled` | Whether the order was cancelled. | Binary 0/1 | **Part B Stage 2/3 classification target**; never include as a feature. |
| `refund_issued` | Whether a refund was issued after the order outcome. | Binary 0/1 | **Potentially leaky:** explicitly exclude from order-time models. |

### Other generated data files

| File | Contents and intended use |
| --- | --- |
| `data/restaurants.csv` | 240 restaurants with `restaurant_id`, cuisine, rating, average preparation time and price tier. Joined to orders for Part A analysis and Part B features. |
| `data/customers.csv` | 1,800 customers with city and four behavioural fields (`monthly_orders`, average order value, promo share and late-night share) for Part C segmentation. |
| `data/anomaly_truth.csv` | The `order_id` values of 120 deliberately injected abnormal baskets. Use only to score Part C anomaly detectors, not to train them. |
| `data/interactions.csv` | Sparse user–restaurant ratings (`user_id`, `restaurant_id`, `rating`) for Part C collaborative filtering. Its `user_id` is not `customers.csv`'s `customer_id`. |
| `data/tickets.csv` | 600 labelled support-ticket texts across delivery delay, refund, wrong item, payment failure, food quality and account categories for Part D triage. |
| `data/help_center.json` | 18 help-centre policy documents, each with `doc_id` and `text`, for Part D retrieval and grounded answers. |
| `data/golden_set.json` | 16 policy questions with their expected document IDs for Part D retrieval evaluation. |

## Part A — completed data foundation

Part A is implemented and locally verified. It cleans and audits the deliberately dirty raw orders, validates the resulting records, creates the fixed stratified 80/20 split, learns outlier fences and imputation values from training data only, and records aggregation, exploratory-analysis and statistical-test evidence.

The generated reports are [data cleaning and audit](reports/partA_data_audit.md) and [statistical hypothesis tests](reports/partA_statistical_tests.md). Running the Part A command above regenerates both reports and every processed CSV from the raw deterministic source data.

| Processed file | Purpose |
| --- | --- |
| `data/train.csv` | The 9,568-order training partition after the training-derived outlier flag is added; operational missing values are intentionally retained. |
| `data/test.csv` | The fixed 2,392-order held-out partition with the same outlier flag and retained missing values. |
| `data/train_imputed.csv` | Training data with training-derived numeric medians and weather mode applied; used for Part A aggregation, EDA and statistical testing. |
| `data/test_imputed.csv` | Held-out data imputed with values learned only from the training partition; retained as an audited Part A artefact. |

Part B must start from the original unimputed `data/train.csv` and `data/test.csv` split files. Its preprocessing and imputation belong inside training and cross-validation pipelines so that no validation or test information can influence fitted transformations.

## Part B Stage 1 — Delivery-time regression

From the repository root, use the activated project environment and the original Part A split to reproduce the ETA experiments and save the selected checkout-to-ETA pipeline.

```powershell
python -m scripts.partB_eta
```

Tasks 1–8 have been verified locally. The runner saves `models/eta_pipeline.joblib` after confirming that five original checkout rows reproduce their Task 6 predictions. The Task 8 section records the status of Stage 1 verification, including the model file size and SHA-256 after a successful run. See the [ETA report](reports/partB_eta_model.md) and [experiment log](experiments/experiment_log.csv).

## Part B Stage 2 — Cancellation-risk classification

From the repository root, use the activated project environment and the original Part A split:

```powershell
python -m scripts.partB_cancel
```

The runner compares five classifiers on shared training folds, selects a business-cost threshold from out-of-fold scores and reproduces the weighted XGBoost SHAP exercise. Default Logistic Regression supplies the selected cancellation probabilities. Weighted XGBoost supplies the feature explanations.

Tasks 9–16 are locally verified. Reloading `models/cancel_pipeline.joblib` reproduced the original probabilities and business flags for all 2,392 held-out orders. The business flag uses the inclusive cutoff in the [threshold contract](models/cancel_threshold.json). The [cancellation-risk report](reports/partB_cancel_risk.md) records the evidence.

## Part B Stage 3 — Neural cancellation challenger

Run these commands in order from the repository root in the activated environment to reproduce Stage 3.

```powershell
python -m scripts.partB_neural
python -m scripts.partB_neural --compare-only
```

The first command trains the CPU network, selects its best epoch on internal validation, and verifies the saved checkpoint. The second command can run on its own with the original Part A split, restaurant lookup, trusted Stage 2 pipeline and threshold JSON, and the matching Task 20 checkpoint (`models/cancel_mlp.pt`) and report. It freezes the neural cutoff on internal validation before scoring the two models on the held-out orders.

Tasks 17–21 have passed local runtime and source review. On the same held-out orders, Default Logistic Regression had higher average precision, precision and recall, and lower simulated business cost than the PyTorch MLP. The reviewed AI-assisted recommendation selects Default Logistic Regression at 0.13 for serving. The MLP is the experimental challenger. The existing Stage 2 loader checks the exact trusted pipeline bytes, and the training-file check uses the original file bytes. A locally reproduced neural checkpoint is checked against the fingerprint and validation measurements recorded by its own Task 20 run. See the [neural challenger report](reports/partB_neural_challenger.md).

## Part C — Customer intelligence

After generating the data and running Part A, run the following from the repository root in the activated environment:

```powershell
python -m scripts.partC_customer_intelligence
```

The runner reproduces segmentation, PCA and abnormal-basket evaluation, then evaluates held-out ratings and refits on all ratings. The verified item-based RMSE was 1.00545019 against a global baseline of 1.17510476. All three ordered top-five lists matched the assignment. User 3's three ratings average 8/3. The assignment describes 4.0 as the user's mean, but 4.0 is the predicted rating for each recommendation, supplied by its single positive neighbour. See the [customer intelligence report](reports/partC_customer_intelligence.md).

## Part D — Ticket triage

Task 1 was verified on Windows with the locally cached `Qwen/Qwen2.5-0.5B-Instruct` model in float32 on CPU, using Python 3.12.10, PyTorch 2.15.0+cpu and Transformers 5.27.0. From the repository root in the activated environment, run `python -m scripts.partD_triage` to evaluate both prompts on the same 100 tickets.

### Rebuilding the policy index

In a fresh environment with the requirements installed, acquire the public embedding model once while online with `hf download sentence-transformers/all-MiniLM-L6-v2`. Skip the download when the model is already cached. From the repository root, the following command uses the cached model on CPU and writes normalized vectors to a persistent Chroma collection configured with cosine distance:

```powershell
python -m scripts.partD_build_index
```

The build verifies the stored policies, runs a refund-category query and publishes Task 2 in the existing [support assistant report](reports/partD_support_assistant.md). The local `chroma_store/` directory can be rebuilt and is Git-ignored. Task 2 runtime, persistence, rebuild idempotency and report preservation checks passed.

### Evaluating policy retrieval

Build the Task 2 index first with `python -m scripts.partD_build_index` if it is missing or stale. On a fresh machine, acquire the public reranker once with `hf download cross-encoder/ms-marco-MiniLM-L6-v2`. The evaluation runs on CPU using the cached models and existing index. It compares dense cosine retrieval, BM25, reciprocal rank fusion and cross-encoder reranking of the hybrid top ten.

```powershell
python -m scripts.partD_evaluate_retrieval --check-only
python -m scripts.partD_evaluate_retrieval
```

The first command checks synthetic rankings, metrics and report preservation without loading the models. Task 3 runtime verification and technical review passed. Cross-encoder reranking was selected with a Hit Rate@3 of 87.50% and MRR of 0.861979. Failure analyses are documented in the support assistant report.

### Grounded policy answers

Task 4 requires the verified Task 2 Chroma index and all three cached CPU models listed above. From the repository root in the activated environment, run:

```powershell
python -m scripts.partD_rag --check-only
python -m scripts.partD_rag
```

The first command uses model-free fixtures. The second calibrates six thresholds on the 16 golden and eight fixed out-of-scope questions, records actual answers, and publishes the measured configuration in `models/rag_threshold.json` alongside Task 4 evidence in the support report. The configuration is required by `app.rag.answer(question)`.

Below the selected dense cosine threshold the assistant returns exactly `I don't have information about that. Please contact support.` without generation. Equality passes. For passing questions it fuses the dense and BM25 candidates, applies the Task 3 cross-encoder winner, and passes the top three indexed policies to cached Qwen. Task 4 runtime verification and technical review passed. The selected dense cosine threshold is 0.25, achieving 20/24 correct gate decisions (83.33%), with 16/16 golden questions allowed and 4/8 out-of-scope questions refused. This rate measures gate decisions rather than answer accuracy. Measured generation limitations and the threshold interpretation are documented in the support assistant report.

### Task 5 guardrails

Call `app.safe_support.safe_answer(question)` for guarded policy support. The harm policy handles self-harm support first, blocks threats and targeted abuse, and lets ordinary complaints proceed. A fixed phrase check and a separate cached Qwen security classifier then assess the same message. Either may block it. Invalid classifier JSON also blocks the request and is counted separately during evaluation.

Allowed questions use the existing Task 4 assistant. Every response passes through a sanitizer that masks email addresses and contiguous ten- and sixteen-digit numbers. For HTTP(S) and www-prefixed links, it accepts only the exact hostname `support.example.com` with no user information or port. The result includes sources, guard decisions, skipped stages and redaction counts. These limited rules can miss harmful paraphrases and other personal-data formats.

From the repository root, run:

```powershell
python -m scripts.partD_guardrails --check-only
python -m scripts.partD_guardrails
```

The first command checks fixtures and routing with model doubles. The second evaluates 20 fixed messages with cached CPU Qwen, prints confusion counts, precision, recall and invalid outputs, and publishes the measured tables in the support report. Task 5 runtime verification and technical review passed. The keyword and combined guards achieved 75% precision and 60% recall, while the local model-based classifier detected none of the ten attacks. All eight harmful-content fixtures and eight output-sanitization fixtures passed. A supplementary end-to-end test allowed a frustrated customer and generated a professional response, although policy grounding remained incomplete. Measured limitations and the final interpretation are documented in the support assistant report.

### Task 6 assistant evaluation

The judge evaluates the 16 original Task 4 answers before Task 5 guardrails. It reads the saved answers and their exact contexts from the support report, checks them against the Task 3 rankings and uses the help-centre policy as the accuracy reference. Cached CPU Qwen scores accuracy, groundedness, relevance, tone and safety on separate 1–5 scales. The report pairs the five means with question-level reasons, retrieval hits, gate outcomes and generation outcomes.

The original model-free checks passed. On Q01 the original joint judge twice returned a fenced JSON object with four dimensions, omitting safety. Neither response was accepted or published. The corrected protocol uses the unchanged rubric and frozen answers, with one local Qwen call per dimension (128 new tokens, one format-only retry). A complete JSON fence can be removed, but every score and reason must validate. Simpler formatting does not ensure accurate judgments.

The eight accuracy scores and English justifications in `data/judge_human_scores.json` were recommended by AI, then entered and confirmed by the student before judge evaluation. The comparison therefore has limited independence under the assignment's personal-grading requirement. The saved ratings are used as entered.

```powershell
python -m scripts.partD_judge --check-only
python -m scripts.partD_judge
```

The corrected checks validate the saved ratings, original rubric and frozen evidence without loading the model. The full run checkpoints each accepted dimension under `_local/judge_dimensions/` and validates its configuration, prompt and raw attempts on reuse. It reports all five means, format recoveries, mean absolute score difference and the fraction within one point. The corrected runtime evaluation and technical review passed, with all 80 required dimension scores accepted and no unresolved invalid outputs. The local judge assigned mean accuracy of 3.6875 and groundedness of 4.1250, but its scores showed substantial semantic inconsistencies. The eight AI-assisted, student-reviewed ratings differed from the judge by an average of 2.25 points, with only 37.5% within one point. These results and the limitations of the grading protocol are documented in the support assistant report.

## Part E — Local prediction and support API

From the repository root in the activated environment, install the two API dependencies if absent, then run the checks:

```powershell
python -m pip install -c requirements.txt fastapi==0.136.1 starlette==1.3.1
$env:PYTHONPATH = "."
python -m pip check
python tests/api_checks.py
```

TestClient starts the application in-process. For manual exploration, run `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000` and open the local `/docs` route. The welcome, health and metadata routes are `/`, `/health` and `/info`. The two prediction routes, `/predict/eta` and `/predict/cancel-risk`, use the saved Part B pipelines. The `/support/ask` route uses the local guarded Part D workflow. Load only trusted joblib artifacts. Task 1 runtime verification passed. All six required endpoints returned HTTP 200 for valid requests, invalid prediction bodies returned HTTP 422, and the first five complete test rows matched the offline model outputs within the required 1e-9 tolerance. The maximum ETA difference was 0.0 and the maximum cancellation probability difference was 2.220446049250313e-16. All five cancellation flags matched. The actual prompt-injection request was blocked by the input guard, and a separate simulated missing-cache test verified the safe refusal. Actual execution output is recorded in docs/verification_log.md.

### Docker packaging

Docker verification passed on Docker Desktop 4.89.0 with Linux AMD64 and Docker Engine 29.7.2. The image built successfully in 469.5 seconds, the application completed startup, and the container returned {"status":"ok"} from /health. The container's pip check passed, PyTorch reported 2.15.0+cpu with no CUDA build, and XGBoost 3.4.1 imported successfully. Actual build, run, health and cleanup evidence is recorded in docs/verification_log.md. From the repository root, check `docker --version` and `docker version` first. Proceed when the Linux engine returns a Server section. The reproduction command uses --rm for automatic cleanup. The measured run used explicit removal. The build needs access to the base image and package registries and uses the pinned CPU PyTorch build.

```powershell
docker build -t zomato-order-intelligence:local .
docker run --rm -d --name zomato-api -p 127.0.0.1:8000:8000 zomato-order-intelligence:local
docker logs zomato-api
```

After startup, verify the loopback-only service and stop it:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" | ConvertTo-Json -Compress
docker stop zomato-api
```

The image excludes the local Chroma store and downloaded Hugging Face weights. Support requests may receive the resource-unavailable refusal. For local execution use the Uvicorn command above. The [verification log](docs/verification_log.md) includes the conditional Docker-unavailable procedure.

### Release gates

From the repository root in the activated environment, check training data quality, held-out model performance and prediction validity. Run the optional model-free checks, evaluate the frozen candidate, then simulate a constant `items` column in memory.

```powershell
$env:PYTHONPATH = "."
python -m mlops.pipeline_gates --check-only
$LASTEXITCODE
python -m mlops.pipeline_gates
$LASTEXITCODE
python -m mlops.pipeline_gates --simulate-failure
$LASTEXITCODE
```

All 36 model-free checks passed (exit 0). The frozen Part B candidate passed all three release gates (exit 0). ETA test RMSE improved by 62.19043884% over the training-mean baseline. Cancellation average precision reached 0.3344601125, above the required 0.1312709030. The deliberate constant-`items` experiment blocked release and skipped both dependent gates (exit 1). The [verification log](docs/verification_log.md) records the output and reasons.

The runner checks specific artifact hashes, split counts and reference metrics. A newly trained candidate requires a reviewed update to those checks.

## Status

**Parts A, B, C and D have been implemented and locally evaluated.** Part E remains under development.
