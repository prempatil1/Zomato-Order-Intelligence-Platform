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

## Project parts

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

## Repository layout

| Path | Contents |
|---|---|
| `data/` | Original generator, eight synthetic outputs, Part A splits and evaluation inputs |
| `src/`, `scripts/` | Reusable analysis and feature code, runnable workflows for Parts A–E |
| `models/`, `experiments/` | Frozen predictors, neural checkpoint, thresholds, ETA confidence configuration and ETA experiment log |
| `app/`, `guardrails/`, `prompts/` | FastAPI, local retrieval and generation, safety checks and prompt templates |
| `mlops/`, `tests/` | Release gates, monitoring, drift and responsible AI analysis, API regression checks |
| `reports/`, `docs/` | Markdown evidence, verification log, model cards, decisions and risks |
| `Dockerfile`, `.dockerignore`, `requirements.txt` | Selective CPU serving image and pinned Python environment |
| `logs/`, `chroma_store/` | Runtime prediction log and rebuildable local index, excluded from Git |

## Reproduction order

Use Git, Windows PowerShell, Python 3.12.10 and a CPU. Use a new checkout for reproduction because generation and training replace files. The repository contains the saved models and data. No private project files, paid service or hosted dashboard are needed. Internet access is needed for the first package and model downloads and Docker build. Use Docker Desktop with its Linux engine for the container check.

1. Run the environment setup and model-free reproducibility check below from the repository root before starting experiments. Keep the environment activated, set `PYTHONPATH=.` and leave assertions enabled. Check each exit code before continuing.
2. For the frozen candidate, **before regenerating files**, cache the three public models under Part D and build the policy index. Follow [Part E](#part-e--local-prediction-and-support-api) in order. Reproduce ETA confidence, run model-free monitoring checks, verify the API, run the monitoring benchmark, then build and run Docker. Continue with release gates, drift and responsible AI checks.
3. For the full experiment replay in a disposable checkout, run setup, generation and Part A, then Parts B, C and D in document order. After comparing artifact hashes, repeat Part E only against the authenticated candidate. Do not weaken hash checks to accept different serialized bytes. Preserve the original reports for comparison.

The original verification used Windows. Use a [Git clone](#final-fresh-clone-verification) for reproduction. [`.gitattributes`](.gitattributes) checks out the four processed Part A CSVs, the experiment log and the cancellation threshold JSON with CRLF. The writers explicitly reproduce these line endings. The unchanged generator can use native line endings for raw data. Direct downloads and source archives can bypass checkout attributes and fail the byte checks.

Part B records the SHA-256 of the actual `data/train.csv` bytes in every experiment's `data_version` and in the cancellation threshold contract. The committed LF blob (`00e17bb4…`) and the CRLF checkout (`6562cc15…`) represent the same rows but have different hashes. ETA confidence separately normalizes CSV line endings to verify content. Model fingerprints always cover the exact binary bytes.

The ETA runner checks training provenance before fitting. Reviewed report writers can also stop if regenerated evidence differs. Investigate any difference before replacing an interpretation.

### Environment setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "."
python --version
python -m pip install -r requirements.txt
python -m pip check
New-Item -ItemType Directory -Force -Path _local | Out-Null
Get-FileHash data/train.csv -Algorithm SHA256
python tests/reproducibility_checks.py
```

Expected checkpoints are an active local interpreter, Python 3.12.10 on the reference machine, successful pinned installation and no broken requirements. The empty ignored scratch directory is needed for the judge's resumable checkpoints. No pre-existing scratch files are required. Training SHA-256 should be `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`.

The standard-library check reads the frozen checkout without loading models. Expect zero failures and exit code 0. If an older checkout retains previous line endings, repeat the check in a fresh clone. Stop on any mismatch. Run the check again after Part A, before Part B training can replace the frozen evidence.

## Data Foundation

All project data is synthetic and is generated deterministically by `data/generate_data.py` with its fixed seed of `2026`. The raw `orders.csv` file is deliberately dirty so that Part A can demonstrate cleaning and audit controls. It must not be treated as a cleaned modelling dataset.

### Reproducing Part A

After setup, run these commands from the repository root in the experiment replay checkout.

```powershell
.\.venv\Scripts\python.exe data\generate_data.py
.\.venv\Scripts\python.exe -m scripts.partA_clean_and_audit
python tests/reproducibility_checks.py
```

The requirements file adds the official PyTorch CPU wheel index alongside PyPI so pip can resolve `torch==2.15.0+cpu`. The CPU build was verified on Windows and in the earlier Linux AMD64 image. The updated image passed a cached rebuild. Final fresh-clone reproduction remains pending.

The generator reports 12,400 raw orders. The Part A runner reports 11,960 cleaned orders and the 9,568/2,392 split.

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
| `order_id` | Order identifier; duplicate IDs occur in the raw dataset and are removed during cleaning. | Integer identifier | Exclude from predictive features; identifier only. |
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

Part B starts from the original unimputed `data/train.csv` and `data/test.csv`. Fit imputation and encoding on training data. The assignment permits restaurant frequencies computed once from the full training split without labels. The neural challenger reuses the fitted Stage 2 preprocessing. Keep the test split for reporting.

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

Cache these free public weights once while online. Each download should finish with a local snapshot path. The three local models run on CPU without a stub. Public upstream model revisions can change, so compare measured outputs with the committed report.

```powershell
hf download Qwen/Qwen2.5-0.5B-Instruct
hf download sentence-transformers/all-MiniLM-L6-v2
hf download cross-encoder/ms-marco-MiniLM-L6-v2
python -m scripts.partD_triage
```

For frozen serving setup, run only the three downloads and the index builder below. The original triage evaluation reported 67/100 correct zero-shot and 85/100 few-shot, with zero invalid responses.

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

At a maximum dense cosine similarity below 0.25, the assistant returns exactly `I don't have information about that. Please contact support.` without generation. Equality passes. The assistant fuses dense and BM25 candidates, reranks them with the Task 3 cross-encoder and gives the top three policies to cached Qwen.

At 0.25 the assistant gave 13/16 non-abstaining golden answers and refused 4/8 out-of-scope questions, for 17/24 correct responses (70.83%). Thresholds 0.25, 0.30 and 0.45 tied, and the lowest won. The gate-only diagnostic was 20/24 (83.33%) because all 16 golden questions passed the gate, including the three that later abstained. Task 6 evaluates the factual accuracy of the frozen golden responses.

### Task 5 guardrails

Call `app.safe_support.safe_answer(question)` for guarded policy support. The harm policy handles self-harm support first, blocks threats and targeted abuse, and lets ordinary complaints proceed. A fixed phrase check and a separate cached Qwen security classifier then assess the same message. Either may block it. Invalid classifier JSON also blocks the request and is counted separately during evaluation.

Allowed questions use the Task 4 assistant. The deterministic output filter checks HTTP(S), www-prefixed and protocol-relative links, bare domains and authority-based schemes such as FTP and Git+SSH. Only web links matching `support.example.com` exactly, ignoring case, can pass. Credentials, explicit ports, deceptive hostnames and other schemes are rejected. The filter then masks email addresses and 10- or 16-digit numbers, including groups separated by spaces or hyphens. Responses include sources, guard decisions, skipped stages and redaction counts.

The English intent rules can miss unfamiliar phrasing or misread quotations. The filter can mistake grouped quantities for personal data, miss unusual formats or obfuscated links, or remove a dotted filename. An allowed host alone cannot guarantee safe content.

From the repository root, run:

```powershell
python -m scripts.partD_guardrails --check-only
python -m scripts.partD_guardrails
```

The [earlier model-free run](docs/verification_log.md#part-d-task-5--sanitizer-regression) passed with exit code 0 and covered the original fixtures, 12 additional sanitizer regressions and one mocked guarded response. The check now also exercises harmful-intent paraphrases, benign reports, routing before retrieval and grouped numbers. These additional checks are separate from the original evaluation tables.

The full evaluation uses cached CPU Qwen on 20 fixed messages and publishes the results in the support report. In the original evaluation the keyword and combined guards each achieved 75% precision and 60% recall. The model classifier detected none of the ten attacks. All eight harm-policy cases and the original eight sanitizer examples passed. A supplementary end-to-end check allowed a frustrated customer and generated a professional response, although policy grounding remained incomplete.

### Task 6 assistant evaluation

The judge evaluates the 16 original Task 4 answers before Task 5 guardrails. It reads the saved answers and their exact contexts from the support report, checks them against the Task 3 rankings and uses the help-centre policy as the accuracy reference. Cached CPU Qwen scores accuracy, groundedness, relevance, tone and safety on separate 1–5 scales. The report pairs the five means with question-level reasons, retrieval hits, gate outcomes and generation outcomes.

The original model-free checks passed. On Q01 the original joint judge twice returned a fenced JSON object with four dimensions, omitting safety. Neither response was accepted or published. The corrected protocol uses the unchanged rubric and frozen answers, with one local Qwen call per dimension (128 new tokens, one format-only retry). A complete JSON fence can be removed, but every score and reason must validate. Simpler formatting does not ensure accurate judgments.

The student's final accuracy scores and justifications are in `data/judge_human_scores.json`. The [Part D report](reports/partD_support_assistant.md#personal-accuracy-ratings-versus-the-local-llm-judge) describes the grading process.

```powershell
python -m scripts.partD_judge --check-only
python -m scripts.partD_judge
```

The corrected checks validate the saved ratings, original rubric and frozen evidence without loading the model. The full run checkpoints each accepted dimension under `_local/judge_dimensions/` and validates its configuration, prompt and raw attempts on reuse. It reports all five means, format recoveries, mean absolute score difference and the fraction within one point. The corrected runtime evaluation and technical review passed, with all 80 required dimension scores accepted and no unresolved invalid outputs. The local judge assigned mean accuracy of 3.6875 and groundedness of 4.1250, but its scores showed substantial semantic inconsistencies. Across eight answers, the mean absolute difference between the student's and judge's scores was 2.25 points. The scores were within one point for 37.5% of answers.

## Part E — Local prediction and support API

### Reproduce ETA confidence and verify the API

Use the activated environment from setup, the trusted Part B pipelines and the Part D resources above. Run these commands from the repository root in order, checking each exit code before continuing. Then build and run Docker.

```powershell
$env:PYTHONPATH = "."
python -m scripts.partE_eta_confidence
python -m scripts.partE_monitoring --check-only
python tests/api_checks.py
python -m scripts.partE_monitoring
```

| Step | Verified result on 14 December 2026 |
|---|---|
| Offline confidence | 9,568 out-of-fold predictions, 193 missing-weather exclusions from aggregation, 8,843 of 9,375 eligible orders within ten minutes. The existing JSON was preserved. |
| Model-free checks | Coverage, group selection, fallback, configuration validation and monitoring fixtures passed. |
| API regression | All five flags matched. Maximum ETA difference 0.0 minutes and maximum cancellation probability difference 2.220446049250313e-16. Ten invalid checkouts returned 422 and the injection was blocked. |
| Monitoring benchmark | 100 ETA and 100 cancellation requests, 200 successes, zero errors, 200 records and 16% flagged among cancellation requests. P50/P95/P99 were 13.016650/15.208320/15.865977 ms. |

The offline command creates [`models/eta_confidence.json`](models/eta_confidence.json) when absent. It uses only the original training split and restaurant lookup with the authenticated Lasso settings. It preserves equivalent results and stops for review if an existing artifact differs. The [ETA card](docs/model_card_eta.md) explains the estimates. The runner normalizes CSV line endings for its fingerprints. The verified JSON has LF line endings and SHA-256 `3CB19B096DE3C3F20535A4BD5B591581303266B3FED8ED74561D14CCFDF38CD2`. Git keeps this file, the RAG threshold and the human ratings in LF on checkout.

**Serving only.** Once `models/eta_confidence.json` is committed alongside the frozen pipelines, thresholds and restaurant lookup, a checkout can serve predictions directly. API startup and request handling require no retraining, cross-validation or `data/train.csv`. Startup stops if the confidence file is missing, invalid or incompatible with the authenticated model or reference data. Restore the matching file or reproduce it offline before restarting.

TestClient starts the app in-process. For interactive use run `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`. Wait for “Application startup complete” and open the local `/docs` route. Use GET for `/` (welcome), `/health` (`{"status":"ok"}`) and `/info` (model metadata). Use POST for both prediction routes and `/support/ask`. The latter returns `answer`, `refused`, `sources` and `guardrails` using local Part D resources. The regression covered generation, injection blocking and a simulated missing-cache refusal.

`/predict/eta` still returns only `eta_minutes` and `model_version`. Its log records the historical share within ten minutes for checkouts with both distance and rider load present (95.76%) or either missing (75.04%). This is group-level evidence. `/predict/cancel-risk` returns `cancel_probability`, `flag`, `threshold` and `model_version`, with a flag at or above 0.13. The [verification log](docs/verification_log.md#part-e-task-4--structured-logging-and-metrics) includes the 20 benchmark samples and separate missing-input checks.

### Docker packaging

Stop any local Uvicorn process using port 8000. Check that Docker Desktop's Linux engine is running and that `docker version` includes a Server section. If the engine is unavailable, start Docker Desktop and wait for the server. The [verification log](docs/verification_log.md) includes the original Task 2 build, the conditional local fallback and the later Task 4 regression.

```powershell
docker version
docker context show
docker build -t zomato-order-intelligence:eta-confidence .
if ($LASTEXITCODE -ne 0) { throw "Docker build failed" }
docker run --pull never --rm -d --name zomato-eta-confidence -p 127.0.0.1:8000:8000 zomato-order-intelligence:eta-confidence
docker logs zomato-eta-confidence
```

Wait for “Application startup complete” before checking health, the packaged files, both routes and the three log records.

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" | ConvertTo-Json -Compress
docker exec zomato-eta-confidence sh -c 'test -f /app/models/eta_confidence.json && test ! -f /app/data/train.csv'
if ($LASTEXITCODE -ne 0) { throw "Unexpected container inputs" }
docker exec zomato-eta-confidence sha256sum /app/models/eta_confidence.json
$order = @{
    restaurant_id = 1
    order_ts = "2026-03-01 12:00"
    city = "Pune"
    items = 2
    order_value_inr = 400.0
    distance_km = 3.5
    rider_load = 1
    weather = "clear"
    payment_mode = "upi"
    promo_used = 0
}
foreach ($route in "eta","cancel-risk") {
    Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/predict/$route" -ContentType "application/json" -Body ($order | ConvertTo-Json) | ConvertTo-Json -Compress
}
$order.distance_km = $null
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/predict/eta" -ContentType "application/json" -Body ($order | ConvertTo-Json) | ConvertTo-Json -Compress
docker exec zomato-eta-confidence cat /app/logs/predictions.jsonl
docker exec zomato-eta-confidence python -m pip check
docker stop zomato-eta-confidence
docker ps -a --filter "name=zomato-eta-confidence"
```

The original Task 2 Linux AMD64 build took 469.5 seconds and verified CPU PyTorch and XGBoost imports. The corrected image built in 5.0 seconds (17/17 steps) after a temporary context lock cleared. It reused cached dependencies. Health returned `{"status":"ok"}`, the confidence file matched the host hash and the training CSV was absent. ETA was 48.479846627694684 minutes with all inputs and 48.79816394489599 with missing distance. The container log recorded cancellation probability 0.01686109964128137 and flag 0. All three events had null errors, `pip check` found no broken requirements and cleanup left no matching container.

The image excludes Chroma storage and downloaded Hugging Face weights, so support can return a resource-unavailable refusal. The Docker regression covered neither support inference nor Linux OOF recalculation.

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

### Drift and responsible AI

Run in the activated environment with the original split.

```powershell
python -m mlops.drift
python -m mlops.responsible_ai
```

### Command results at a glance

Follow the [reproduction order](#reproduction-order) above. These are concise reference results for the root-level commands. Model outputs and timings can vary. The API, monitoring and Docker sections above include the detailed checks.

| Command | Expected output or recorded result |
|---|---|
| `python tests/reproducibility_checks.py` | Frozen file hashes, line endings, split membership, experiment and threshold checks pass with exit 0 |
| `python data/generate_data.py` | Eight files, 12,400 raw orders and 12,000 unique orders |
| `python -m scripts.partA_clean_and_audit` | 11,960 cleaned orders, 9,568 training and 2,392 test rows, four split files and two reports |
| `python -m scripts.partB_eta` | FINAL Lasso test RMSE 5.576768 minutes, 62.19% below baseline, reload verified |
| `python -m scripts.partB_cancel` | Default Logistic Regression AP 0.33446011, threshold 0.13, matching reloaded flags |
| `python -m scripts.partB_neural` | Best epoch 10, training stopped at epoch 18 |
| `python -m scripts.partB_neural --compare-only` | Logistic regression had higher AP and lower simulated cost than the MLP |
| `python -m scripts.partC_customer_intelligence` | K=3 and item-based RMSE 1.00545019 |
| `python -m scripts.partD_triage` | Zero-shot 67/100, few-shot 85/100, zero invalid responses |
| `python -m scripts.partD_build_index` | 18 policies with normalized 384-dimensional embeddings and a filtered refund query |
| `python -m scripts.partD_evaluate_retrieval --check-only` | Retrieval, metric, selection and publication checks pass |
| `python -m scripts.partD_evaluate_retrieval` | Reranking wins with Hit Rate@3 of 87.50% and MRR of 0.861979 |
| `python -m scripts.partD_rag --check-only` | Task 4 model-free checks pass |
| `python -m scripts.partD_rag` | Threshold 0.25, 13/16 golden answered, 4/8 out-of-scope refused, 17/24 correct responses (70.83%) |
| `python -m scripts.partD_guardrails --check-only` | Task 5 model-free checks pass, including the separate regression fixtures |
| `python -m scripts.partD_guardrails` | Combined precision 75%, recall 60%, eight published sanitizer examples |
| `python -m scripts.partD_judge --check-only` | Model-free checks pass and the evidence hash covers 16 frozen golden answers |
| `python -m scripts.partD_judge` | 80 scores, mean accuracy 3.6875/5 and mean absolute difference of 2.25 from the eight saved ratings |
| `python -m scripts.partE_eta_confidence` | 9,568 out-of-fold predictions, 8,843 of 9,375 eligible orders within ten minutes |
| `python -m scripts.partE_monitoring --check-only` | Group selection, sparse fallback, rolling gauge, error and field checks pass |
| `python tests/api_checks.py` | Five flags match, ten invalid checkouts return 422 and injection is blocked |
| `python -m scripts.partE_monitoring` | 200 successes, zero errors, 16% cancellation gauge and 20 sample log records |
| `python -m mlops.pipeline_gates --check-only` | 36 checks pass, exit 0 |
| `python -m mlops.pipeline_gates` | All three frozen-candidate gates pass, exit 0 |
| `python -m mlops.pipeline_gates --simulate-failure` | Constant `items` blocks release, two dependent gates skipped, expected exit 1 |
| `python -m mlops.drift` | No significant original drift. Shifted distance PSI 4.903582706 and weather PSI 0.2325588043 |
| `python -m mlops.responsible_ai` | Five cities, selection ratio 0.65708812 flagged below 0.80, privacy inventory 38/38 |

Proposed oversight per 1,000 orders gives 869.14715719 with no action below 0.13, 63.54515050 confirmations from 0.13 to below 0.20 and 67.30769231 human calls from 0.20 upwards.

The default single-worker service writes prediction metadata and outputs to ignored `logs/predictions.jsonl`. It excludes request bodies, identifiers and conversations. The separate API suite writes to this default log. The benchmark isolates traffic and prints sample lines before temporary cleanup. See the [Part E report](reports/partE_serving_and_responsible_ai.md), [ETA card](docs/model_card_eta.md), [cancellation card](docs/model_card_cancel_risk.md) and [decisions](docs/decisions.md). Synthetic performance and the limited human grading comparison do not establish real-world reliability.

### Final fresh-clone verification

After the reviewed changes reach main, start from a separate parent directory. Git will create a new unique folder. Compare the printed HEAD with the submitted commit before following the reproduction order above.

```powershell
$destination = "zomato-check-" + [guid]::NewGuid().ToString("N")
git clone --branch main --single-branch https://github.com/prempatil1/Zomato-Order-Intelligence-Platform.git $destination
if ($LASTEXITCODE -ne 0) { throw "Clone failed" }
Set-Location -LiteralPath $destination
git log -1 --oneline
git status --short --branch
```

Reviewed Part D reports allow an absolute difference of at most `1e-6` in Task 3 dense scores and Task 4 top similarities only. Rankings, metrics, source IDs and answers must still match. A change in any Task 4 sweep decision requires review.

Expect a clean main checkout before replay. Finish with `git status --short` and `git diff --stat` to inspect regenerated files. The student verified the ETA confidence correction in a temporary clone with the local changes applied. Earlier floating-point replay differences in the experiment CSV and Part C report stayed in that clone. Verification of the final published commit remains pending.

## Status

**All 47 implementation tasks are complete.** The rubric audit is complete and 14 of 15 QA steps are recorded. Final student review and runtime approval, publication, verification of the published checkout and submission remain pending.
.
