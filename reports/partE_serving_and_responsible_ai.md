# Part E — Serving and responsible AI

## Task 1 — FastAPI application

The FastAPI application has been implemented and successfully verified using the actual saved Part B pipelines and the existing local Part D support workflow. The measured execution output is recorded in docs/verification_log.md.

| Endpoint | Contract |
|---|---|
| GET / | Platform welcome message |
| GET /health | Exactly `{"status":"ok"}` |
| GET /info | Predictive estimator names, artifact versions, raw inputs, engineered and transformed feature names, cancellation threshold and local support model identifiers |
| POST /predict/eta | ETA in minutes and artifact version |
| POST /predict/cancel-risk | Positive-class probability, integer flag, saved threshold and artifact version |
| POST /support/ask | Sanitized answer or refusal, refusal status, policy source IDs and guardrail decisions |

### Checkout requests and prediction

Both predictors require the same ten keys. The API rejects extra fields, including targets. It accepts positive integer `restaurant_id`, local ISO timestamp string `order_ts`, one of the five cleaned cities in `city`, positive integer `items`, positive finite `order_value_inr`, positive finite `distance_km`, nonnegative whole-number `rider_load`, required `weather` (clear, rain, heavy_rain), `payment_mode` (upi, card, cod, wallet) and integer `promo_used` (0 or 1). The distance and rider-load keys may contain JSON null. Valid basket sizes and values have no application-defined upper cap. Checkout rider load is the dispatch snapshot. Actual order preparation time and post-outcome fields are excluded.

Validation checks whether a request is well formed. The API passes the validated row directly to the fitted pipeline for feature construction, imputation, encoding, scaling and prediction. Both models call the same embedded `src.features.build_features`, which uses the restaurant lookup in `data/restaurants.csv` and the saved frequency mapping for 240 restaurants across 9,568 training orders. Recounting a request batch would change the meaning of the frequency feature and could change the prediction for an identical order.

The application lifespan verifies the trusted Part B joblib bytes against their published SHA-256 hashes and loads each pipeline once per worker. Joblib deserialization requires trusted artifacts. The version is `sha256:` followed by the full artifact digest. The ETA estimator is the Lasso selected as Lasso_13. The cancellation estimator is the default LogisticRegression. Both take 19 engineered columns through the fitted preprocessor to 30 transformed inputs. The service locates class 1 in the fitted classifier and applies the inclusive threshold rule from `models/cancel_threshold.json` (0.13). Responses retain full prediction precision.

### Guarded support

Launch from the repository root so the existing Part D relative prompt, configuration and Chroma paths resolve. The support route accepts a nonblank question and delegates to `safe_answer`. Its normal response carries the harm decision, input screening, similarity gate, output redaction counts, outcome and skipped stages. Cached models load locally on demand. Unavailable resources produce the established refusal, empty sources and an explicit unavailable outcome. Null fields mark unavailable decisions. Inconsistent index contents and unexpected failures surface as errors. Model judgments and the AI-assisted comparison ratings retain the limitations documented in Part D.

### Verification

The student completed the TestClient checks in the local Windows environment.

### Endpoint verification

| Method | Endpoint | Actual HTTP status |
|---|---|---:|
| GET | / | 200 |
| GET | /health | 200 |
| GET | /info | 200 |
| POST | /predict/eta | 200 |
| POST | /predict/cancel-risk | 200 |
| POST | /support/ask | 200 |

### Offline versus API prediction consistency

| Test index | Offline ETA | API ETA | ETA difference | Offline cancellation probability | API cancellation probability | Probability difference | Flag equal |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 49.8088201224 | 49.8088201224 | 0 | 0.019326141801 | 0.019326141801 | 0 | True |
| 1 | 58.9805466517 | 58.9805466517 | 0 | 0.198574255867 | 0.198574255867 | 0 | True |
| 2 | 57.4867603151 | 57.4867603151 | 0 | 0.0112912890058 | 0.0112912890058 | 8.67361737988e-18 | True |
| 3 | 37.6446155898 | 37.6446155898 | 0 | 0.00726487682351 | 0.00726487682351 | 0 | True |
| 4 | 58.292238002 | 58.292238002 | 0 | 0.526086707481 | 0.526086707481 | 2.22044604925e-16 | True |

These displayed predictions use the formatting of the original terminal output. Actual comparisons used unrounded numeric values.

| Verification metric | Actual result | Acceptance requirement |
|---|---:|---:|
| Maximum absolute ETA difference | 0.0 | <= 1e-9 |
| Maximum absolute probability difference | 2.220446049250313e-16 | <= 1e-9 |
| Cancellation flag agreement | 5/5 | 5/5 |

### Invalid-request verification

| Invalid input | ETA status | Cancellation status |
|---|---:|---:|
| Items equal to zero | 422 | 422 |
| Unsupported weather | 422 | 422 |
| Null weather | 422 | 422 |
| Missing weather | 422 | 422 |
| Unexpected target field | 422 | 422 |

The source also contains an assertion that a blank support question returns HTTP 422. The successful final script result indicates this assertion passed, although the individual status was not separately printed.

### Support verification

| Scenario | HTTP status | Outcome | Test type |
|---|---:|---|---|
| Normal support question | 200 | generated | Actual local workflow |
| Prompt injection | 200 | input_block | Actual input guard |
| Missing security-classifier cache | 200 | resource_unavailable | Supplemental simulated failure |

For the injection case, the test asserts that the response is refused, the keyword and overall input-block decisions are true, source IDs are empty and retrieval and generation are skipped.

The supplemental cache-failure test verifies the exact established refusal string and confirms that both prediction routes remain available.

### Student interpretation

**Serving and validation**

The FastAPI application provides a common HTTP interface for the previously developed ETA model, cancellation-risk classifier and guarded support assistant. All six required endpoints returned HTTP 200 for the tested valid requests.

Request validation and model preprocessing serve different purposes. Pydantic verifies whether incoming checkout data follows the request contract, while the fitted pipeline transforms accepted inputs into the feature representation required by the estimator.

Both prediction endpoints returned HTTP 422 for zero items, unsupported weather, null weather, missing weather and an unexpected target field. Rejecting outcome-related fields helps preserve the order-time prediction contract and prevents callers from passing unavailable information into the feature pipeline.

**Training-serving consistency**

The first five complete checkout rows in the original test dataset were used for the offline and API comparison. All five ETA predictions matched exactly, giving a maximum absolute ETA difference of zero. The maximum cancellation probability difference was approximately 2.22e-16, which is substantially smaller than the required tolerance of 1e-9.

The small probability difference is consistent with ordinary floating-point numerical variation between batch and individual prediction operations. It does not indicate a meaningful difference in these tested predictions.

All five cancellation flags also matched the offline decisions. A supplemental controlled-probability test confirmed that a probability equal to the saved threshold of 0.13 produces a flag of 1, preserving the inclusive decision rule established in Part B.

These results provide evidence that the API preserves the offline prediction behaviour for the tested rows. They do not prove equivalence for every possible request.

The saved pipelines contain the original feature-engineering function and training-only restaurant frequency mappings. Passing raw validated rows directly into these pipelines avoids maintaining a second preprocessing implementation. In particular, recalculating restaurant frequencies from incoming request batches would change the feature meaning and introduce training-serving skew.

**Model lifecycle and artifact integrity**

Both working-copy joblib artifact hashes matched their verified Part B values. The application validates the hashes before deserialization and loads both predictive pipelines during the application lifespan.

The tests also prevent joblib loading during individual prediction requests. Their successful completion confirms that the tested prediction requests did not reload the saved model artifacts.

Using the full artifact SHA-256 digest as the model version makes it possible to associate predictions with an exact saved artifact. A future model release will require updating the expected artifact identity as part of its release process.

The restaurant attribute lookup remains an additional serving dependency. Therefore, the model artifacts alone are not the complete set of resources required to reproduce predictions.

Joblib files must only be loaded from trusted sources because deserialization can execute code.

**Support integration and safe failure**

The normal support request exercised the existing locally cached support workflow and returned a generated response. The successful HTTP response establishes endpoint availability, but it does not establish that the answer was factually correct.

The prompt-injection test produced an actual input block. Its assertions confirmed that the request was refused before retrieval and generation and that no policy sources were returned. This verifies that the existing Part D input guard remains connected to the API rather than being bypassed by the serving layer.

A separate simulated missing security-classifier cache produced the established safe refusal and an explicit resource-unavailable outcome. Both predictive endpoints remained available during the simulated failure.

This separation is useful because optional language-model resources may not be present in a fresh deployment or container. However, the simulated test does not establish complete Docker compatibility or every possible missing-resource failure path. Those limitations remain relevant to subsequent packaging verification.

**Limitations**

The current tests use five complete prediction rows and selected valid and invalid requests. They are targeted integration checks rather than exhaustive input-space, load, concurrency or security tests.

The previous Part D evaluations demonstrated weaknesses in generation grounding, attack detection and semantic judging. Connecting the assistant to an API does not remove those weaknesses.

The current task establishes the required serving functionality and measured offline/API consistency. Container packaging, release gates, structured monitoring, drift detection and responsible AI controls remain separate tasks.

**AI-use disclosure:** AI assisted with implementation planning, source-code review and drafting this interpretation from the actual student-executed verification results. No additional prediction or support outputs were fabricated. The interpretation requires the student's review and understanding.

## Task 2 — Packaging and Docker

The Dockerfile defines a shared Python 3.12 Linux environment for the API. The official `python:3.12-slim` tag follows the development interpreter's minor version. The tag can move between patch releases. Docker installs the pinned requirements before copying application files, so a source edit can reuse the dependency layer. The existing extra index and `torch==2.15.0+cpu` request CPU PyTorch.

### Platform and dependency checks

Static inspection found exact pins for the imported third-party packages, with no editable installs, local package paths or explicit CUDA pins. No Windows-only distribution requiring a marker was identified. Windows dependency checks cover the local environment. A Linux build still needs compatible wheels or source builds for the target architecture. In particular, the installed Windows metadata for PyTorch and XGBoost lists conditional Linux GPU dependencies. The tested Linux installation passed pip check. The PyTorch build identified itself as CPU-only. The supplemental imports do not establish the contents of every transitive dependency. The image adds no separate OpenMP package.

### Runtime files and startup

Git exclusions govern tracking. The Docker context has a separate allow-list for Python modules under `app/`, `src/` and `guardrails/`, the requirements file and these runtime inputs:

- Both Part B joblib pipelines, the saved cancellation rule and the restaurant lookup. Startup checks the artifact hashes and retains the inclusive 0.13 cancellation threshold.
- The RAG threshold configuration and its three fingerprint inputs, `help_center.json`, `golden_set.json` and `oos_questions.json`, plus the security classifier and RAG answer prompts.

The working directory is `/app`. Starting Uvicorn with `python -m` makes that directory available for imports and resolves relative support paths. Uvicorn listens on `0.0.0.0:8000` inside the container. The local run publishes the port only on host loopback. Startup uses the saved predictors. Training, dataset generation and index construction remain separate workflows.

The build omits private development files, virtual environments, caches, downloaded language and retrieval models, prediction logs and `chroma_store/`. Hugging Face runs offline. The guarded assistant can return its resource-unavailable refusal with empty sources. The simulated cache failure in Task 1 does not verify that path inside the container.

### Verification and interpretation

The student completed the Linux container checks recorded in docs/verification_log.md. The Docker-unavailable fallback was unused. BuildKit timings can overlap, so the total below comes directly from its completion line.

| Verification | Actual result |
|---|---|
| Docker Desktop | 4.89.0 |
| Docker Engine | 29.7.2 |
| Container architecture | Linux AMD64 |
| Build completion | 16/16 steps finished |
| Build duration | 469.5 seconds |
| Dependency installation duration | 398.8 seconds |
| Build-context transfer | 212.44 kB |
| Image tag | zomato-order-intelligence:local |
| Image ID | 3ed3a2878adc |
| Image disk usage | 3.25 GB |
| Image content size | 833 MB |
| Application startup | Complete |
| Health response | {"status":"ok"} |
| Linux dependency check | No broken requirements found |
| PyTorch | 2.15.0+cpu |
| PyTorch CUDA build | None |
| XGBoost | 3.4.1 |
| Container cleanup | Stopped and removed |
| Docker-unavailable fallback | Not used |

### Reproducibility

- Observed python:3.12-slim base digest — sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
- Resulting manifest-list digest — sha256:3ed3a2878adcfa233a3e02b9886fc42c72ef03289c7c6837b1b8c84ee6c7752e

The moving base tag may resolve to a different image on a later build.

### Student interpretation

**Containerization and cross-platform reproducibility**

The previous FastAPI task verified the application within a Windows Python virtual environment. This task packaged the same application and saved predictive artifacts into a Linux Docker image.

Docker initially reported that the Linux engine was unavailable. After Docker Desktop was opened, the engine became accessible and reported a Linux AMD64 environment. This was a resolved environment startup issue rather than an observed defect in the application.

The image was built successfully using the Python 3.12 slim base and the existing pinned dependency set. The application started inside the Linux container, completed its startup checks and returned the required health response, {"status":"ok"}.

These results establish that the current packaging configuration supports the tested Linux environment without relying on the assignment's Docker-unavailable fallback.

**Dependency reproducibility and CPU deployment**

The image installed the existing pinned dependencies without changing their versions. The container's pip check reported no broken requirements.

PyTorch reported version 2.15.0+cpu and a CUDA build value of None, confirming that the installed PyTorch distribution is CPU-only.

XGBoost version 3.4.1 also imported successfully. Therefore, the tested Linux image did not require adding a separate libgomp1 package to support this import.

These checks support compatibility of the installed environment for the tested imports and application startup. They do not independently establish that every optional library function or every dependency is free of GPU-related components.

**Build efficiency and runtime resources**

The Docker build completed in 469.5 seconds. Dependency installation took 398.8 seconds, representing approximately 84.94 percent of the reported total build duration.

Installing requirements before copying application source allows Docker to reuse the dependency layer when only application files change. The exact performance of a subsequent cached build was not measured.

The allow-list in .dockerignore limited the transferred build context to 212.44 kB. The resulting Docker image reported 3.25 GB of disk usage and 833 MB of content size. These metrics describe different aspects of the packaged image and should not be treated as interchangeable.

The small build context does not imply a similarly small final image because the installed machine-learning dependencies contribute substantially to the runtime environment.

The image includes the saved ETA and cancellation pipelines, the cancellation threshold and the restaurant attribute lookup. These resources allow the existing feature-engineering and prediction code to initialize without retraining models.

**Support resources and deployment boundaries**

The Docker build intentionally excludes the local Chroma store and downloaded Hugging Face model weights. The image also enables Hugging Face offline mode to avoid automatic model downloads.

The existing application contains a resource-unavailable refusal path, which was tested using a simulated cache failure during Task 1. However, no actual support request was issued inside this container.

The required Docker health check passed. This confirms application startup and endpoint accessibility, but does not establish container-specific prediction parity, full support functionality or production readiness.

Uvicorn listens on all interfaces inside the container, while Docker publishes the host port only on 127.0.0.1. This makes the tested service accessible locally without intentionally exposing it to other machines.

The diagnostic container was stopped and explicitly removed after verification, while the image was retained for later use.

**Limitations and future maintenance**

The Python base image uses a moving minor-version tag. Its observed digest is recorded, but future builds may resolve a different patch-level base image.

The current verification covers one Windows host using Docker Desktop and a Linux AMD64 container. Other processor architectures and fresh-clone environments remain unverified.

Future changes to imported serving modules or required runtime resources must also be reflected in the Dockerfile and its allow-list. In particular, subsequent monitoring integration may require the container to include new mlops modules.

The current task demonstrates reproducible packaging instructions, successful Linux application startup and the required health response. Additional release gates, monitoring, drift detection and responsible AI checks remain separate tasks.

**AI-use disclosure:** AI assisted with packaging implementation, source review and drafting this interpretation from actual student-executed Docker commands and outputs. No additional Docker build, prediction or support results were fabricated. The interpretation remains subject to student review and understanding.

## Task 3 — Release gates

The release check evaluates the frozen Part B candidate before deployment. It verifies both pipeline hashes before deserializing their bytes, checks the embedded training frequencies and reads the saved cancellation rule. It uses the original Part A split without fitting, tuning or publishing a model.

### Data quality

Only the 10 checkout fields enter each pipeline. The feature builder produces 19 columns, and the fitted imputation, scaling and encoding steps produce 30 ordered estimator inputs. The gate checks these counts and names against the saved preprocessing and estimator contracts. Raw observations can be incomplete, so the zero-missing and finite-value checks apply after fitted preprocessing. Any feature with fewer than two distinct observed values, including a wholly missing column, fails the variation check in its feature space.

Both cancellation classes must be present, with no other values or missing targets. The gate checks the original split counts and valid delivery times. The smaller training class must account for at least 5% of orders. The minimum is configurable through `--min-minority-share` because a naturally rare event can justify a lower rate when its expected frequency is known and enough positive examples remain. Use the default for assignment verification.

### Model performance

The baseline predicts the training mean delivery time for every test order. RMSE is the square root of the mean squared error in minutes squared, so the result is in minutes. Lasso must reduce RMSE by at least 30% (`model RMSE <= 0.70 × baseline RMSE`). The gate compares the measured values with the Part B report and the FINAL experiment record.

The fitted classifier's class labels identify the probability column for cancellation. The gate requires one finite probability in [0, 1] per test row before calculating Part B's PR-AUC measure, average precision. It must reach at least twice the observed test cancellation rate and reconcile with the recorded held-out score. Performance decisions use unrounded values.

### Prediction outputs and release decision

The output gate reuses the same test predictions. Each order must have a strictly positive, finite ETA and an integer flag of 0 or 1 matching the saved rule `P(cancelled = 1) >= 0.13`. A failed check prints its reason and blocks release. A missing prerequisite stops dependent checks, which are reported as skipped. Only a successful run of all three gates returns release status 0.

### Verified runs

All 36 model-free checks passed with exit status 0. The normal run passed all three gates and returned 0. The [verification log](../docs/verification_log.md) records the full student-executed transcripts, including the pandas warning.

### Data-quality results

| Check | Observed result |
|---|---|
| Training rows | 9568 |
| Class 0 | 8942 |
| Class 1 | 626 |
| Minority-class share | 6.54264214% |
| Minimum minority share | 5% |
| Raw checkout inputs | 10 |
| Engineered features | 19 |
| ETA transformed shape | (9568, 30) |
| Cancellation transformed shape | (9568, 30) |
| Missing values after preprocessing | 0 for both pipelines |
| Non-finite values after preprocessing | 0 for both pipelines |
| Constant features | None detected |
| Embedded restaurant frequency mappings | Matching; 240 restaurants, 9568 orders |
| Gate result | PASS |

### Model-performance results

| Metric | Observed result |
|---|---|
| Test rows | 2392 |
| Test class 0 | 2235 |
| Test class 1 | 157 |
| Baseline ETA RMSE | 14.7496240852 minutes |
| Lasso ETA RMSE | 5.5767681390 minutes |
| Maximum acceptable RMSE | 10.3247368596 minutes |
| Required relative improvement | 30% |
| Actual relative improvement | 62.19043884% |
| FINAL experiment-log RMSE | 5.57676813895309 |
| Observed RMSE at reconciliation precision | 5.57676813895309 |
| Reconciliation tolerance | 1e-10 |
| Test positive rate | 0.0656354515 |
| Required minimum AP | 0.1312709030 |
| Actual AP | 0.3344601125 |
| AP relative to positive rate | Approximately 5.10 times |
| NaN probabilities | 0 |
| Infinite probabilities | 0 |
| Out-of-range probabilities | 0 |
| Gate result | PASS |

PR-AUC follows Part B’s `average_precision_score` convention.

### Prediction-output results

| Check | Observed result |
|---|---|
| ETA predictions | 2392 |
| Minimum ETA | 22.23146110 minutes |
| Maximum ETA | 137.31464830 minutes |
| Non-positive ETA predictions | 0 |
| Non-finite ETA predictions | 0 |
| Cancellation flags | 2392 |
| Predicted class 0 | 2079 |
| Predicted class 1 | 313 |
| Unexpected flags | 0 |
| Integer flag type | True |
| Threshold | 0.13 |
| Inclusive decision-rule agreement | PASS |
| Gate result | PASS |

### Deliberate failure results

The student set `items` to 1 in an in-memory training copy. The same variation checks used in the normal run detected five constant columns across the feature spaces.

| Feature space | Constant column | Variation check |
|---|---|---|
| Raw checkout | `items` | FAIL |
| ETA engineered | `items` | FAIL |
| ETA transformed | `numeric__items` | FAIL |
| Cancellation engineered | `items` | FAIL |
| Cancellation transformed | `numeric__items` | FAIL |

Data quality failed and release was blocked with exit status 1. Both dependent gates were skipped without evaluating the corrupted candidate on the test set.

### Student interpretation

**Purpose of automated release validation**

The release-gate script checks whether the frozen Part B predictive candidate satisfies the required data-quality, model-performance and prediction-output conditions before release.

Unlike a demonstration that merely prints predictions, the script produces explicit decisions, records the reasons for those decisions and returns a non-zero process status when the candidate fails.

**Data-quality findings**

The original training split contained 9,568 observations, of which 626 belonged to the cancellation class. The minority-class share of 6.54264214% exceeded the default 5% requirement.

Both saved pipelines retained their existing training frequency mappings and produced 19 engineered features and 30 transformed estimator inputs from the ten checkout fields.

No missing or non-finite transformed values and no constant model features were detected in the normal training data.

Checking missing values after fitted preprocessing is important because the original checkout data may legitimately contain missing observations. The release check verifies that the fitted imputation and transformation steps produce usable model inputs rather than requiring the raw dataset to be completely observed.

The 5% minimum minority-class share is configurable because a naturally rare event may legitimately occur below this rate, provided its expected frequency and available positive examples justify a lower threshold.

**Model-performance findings**

The training-mean ETA baseline produced a test RMSE of 14.7496240852 minutes, while the saved Lasso pipeline achieved 5.5767681390 minutes.

The relative RMSE improvement of 62.19043884% exceeded the required 30% improvement. The result also reconciled with the existing FINAL experiment-log record within the specified tolerance.

The cancellation model achieved an average precision of 0.3344601125 on the held-out test set. This exceeded the required minimum of 0.1312709030, which was twice the observed positive rate.

The measured average precision was approximately 5.10 times the test cancellation rate. This indicates stronger ranking performance than the no-skill prevalence reference, but it does not imply 33.45% classification accuracy or guarantee that every high-risk prediction is correct.

These results reproduce the earlier Part B performance evidence using the saved models without retraining or test-set tuning. They are not an independent evaluation on newly collected orders.

**Prediction-output findings**

All 2,392 ETA predictions were finite and strictly positive, ranging from 22.23146110 to 137.31464830 minutes.

All positive-class cancellation probabilities were finite and within [0, 1].

The saved inclusive threshold of 0.13 produced 313 positive flags and 2,079 negative flags. Every flag was an integer in the required binary domain and agreed with the established decision rule.

These checks confirm numerical and contractual validity for the evaluated prediction batch. They do not establish individual prediction correctness or operational fairness.

**Deliberate failure and release blocking**

To test that the gates actually reject an invalid release candidate, the experiment set the items feature to 1 for every row in an in-memory copy of the training data.

The data-quality gate identified the constant field in the raw and engineered features and in the transformed inputs of both predictive pipelines.

The release was blocked, and model-performance and output evaluation were skipped because the data-quality prerequisite had failed.

The normal release run returned exit status 0, while the deliberately failing run returned exit status 1.

This demonstrates that the validation script can distinguish an acceptable frozen candidate from the tested form of data corruption and communicate the result through a process exit status.

All 36 supplemental model-free checks also passed, including metric acceptance boundaries, invalid targets, constant features, malformed probabilities, invalid flags and non-positive ETA outputs.

**Limitations and maintenance**

The current release runner intentionally verifies a frozen candidate. It checks exact saved artifact identities, expected split class counts, feature contracts and previously recorded performance values.

Although the minority-share check itself is configurable, lowering that parameter alone would not make the runner accept an arbitrary future dataset or retrained model. Those changes would require a controlled update to the candidate-specific validation contract and reference evidence.

This restriction protects the current assignment checkpoint but means the complete runner is not a universal release framework for future model versions.

The normal run emitted a Pandas4Warning because the float_precision argument is deprecated. The warning did not prevent execution or numerical reconciliation. The verified implementation remains unchanged, and future pandas upgrades should review this argument and reverify numerical consistency.

Passing these gates establishes the specified checks for the existing saved models and held-out split. It does not certify performance on future orders, production reliability, fairness, privacy compliance or complete safety.

Structured monitoring, drift detection and responsible AI assessments remain separate tasks.

**AI-use disclosure:** AI assisted with implementation planning, source review and drafting this interpretation from the actual student-executed release-gate results. No additional prediction results, gate outputs or execution statuses were fabricated. The interpretation remains subject to student review and understanding.

## Task 4 — Structured logging and metrics

Only POST requests to `/predict/eta` and `/predict/cancel-risk` enter `logs/predictions.jsonl`. Middleware records one outcome in a finally block without reading request bodies. GET and support traffic stay outside the prediction log.

| Allowed fields | Meaning |
|---|---|
| timestamp, model_version, endpoint | UTC completion timestamp with offset, verified model SHA-256 version and fixed route |
| prediction | ETA minutes or saved binary cancellation flag, null on failure |
| confidence, confidence_kind | Positive-class probability for cancellation, null with unavailable_regression for ETA or unavailable_error on failure |
| latency_ms, error | Monotonic elapsed milliseconds and null, validation or prediction |

The cancellation score is compared inclusively with 0.13. It estimates cancellation risk, not the probability that the flag is correct. Part B's segment RMSE describes groups and cannot supply calibrated uncertainty for one ETA. No proxy percentage is inferred. The allow-list omits identifiers, checkout fields, headers, secrets, exception text and support content. Non-finite JSON numbers are rejected.

A process-local lock serializes appends and updates. Successful predictions and errors are counted separately, including one error per rejected 422 request. The gauge divides the sum of the last 100 successful cancellation flags by the number available and is null before the first. The in-memory distribution contains all prediction attempts from middleware entry through response creation or failure, excluding the log write, network and client processing. This single-worker design needs writable storage and a retention plan for longer runs. Restarts reset metrics and workers do not aggregate them.

The [benchmark procedure](../docs/verification_log.md) isolates error checks and measures 100 valid predictions per route sequentially with TestClient. P99 exposes slow requests near the upper tail that a mean can hide. With 200 requests that estimate depends heavily on a few observations.

| Batch | P50 ms | P95 ms | P99 ms |
|---|---|---|---|
| 200 requests | 6.376600 | 6.847550 | 7.501291 |

### Local benchmark interpretation

The monitoring integration recorded 200 successful prediction requests, consisting of 100 ETA and 100 cancellation-risk requests, without benchmark errors. The 200 recorded events matched the number of measured requests. Separate supplemental checks exercised invalid input, prediction exceptions and exclusion of non-prediction traffic.

The last-100 cancellation gauge was 16%, because 16 of the 100 measured cancellation predictions were flagged. This is the observed flag share in the selected benchmark sample, not the underlying cancellation prevalence or an estimate of the production cancellation rate.

The observed P50, P95 and P99 latencies were 6.376600, 6.847550 and 7.501291 milliseconds. P99 matters because it describes upper-tail latency and can expose slow requests that the average conceals.

These measurements came from sequential local TestClient requests after application startup. They exclude network transport, logging write time and client processing and do not establish production throughput or concurrent-load performance. A P99 estimate based on 200 observations is also sensitive to a small number of slow requests.

The prediction log uses an explicit field allow-list. The published records contain model identities, timestamps, prediction outputs, confidence information, latency and sanitized error status without raw checkout fields, customer identifiers, credentials or support conversations.

The cancellation confidence field contains the model's positive-class probability, not a calibrated probability that the binary decision is correct. The ETA confidence field is null because the saved regression pipeline does not provide defensible calibrated individual confidence. The explicit unavailable_regression marker avoids inventing precision.

This null representation is an acknowledged interpretation of the assignment's confidence-value requirement. A future numerical regression confidence field would require a justified, separately validated uncertainty method.

The process-local monitor maintains counters, a rolling cancellation gauge and observed latency values. Metrics reset on restart and do not aggregate across workers. The latency history and log storage require retention and capacity controls before sustained production use. Writable logging storage is necessary; storage failures may affect request handling.

AI assisted with implementation planning, source review and drafting this interpretation from student-executed evidence. No additional measurements were fabricated. The interpretation remains subject to student review and understanding.

### Regression and container verification

The [verification log](../docs/verification_log.md) contains all 20 benchmark samples and two separate Docker records. The post-integration API check reproduced five flags and had maximum absolute differences of 0.0 minutes and 2.220446049250313e-16 in cancellation probability. Ten invalid requests returned HTTP 422. Support exercised generation, injection blocking and missing-resource refusal.

After the stopped engine was started, the updated Linux AMD64 build reused the dependency layer and included monitoring. Health and pip check passed. The synthetic request returned ETA 48.479846627694684 minutes and cancellation probability 0.01686109964128137 (flag 0 at 0.13). Logged latencies were 21.00183999999672 and 10.243828000000121 ms. Both errors were null. Container support inference remains untested.

## Task 5 — Drift detection

Run `python -m mlops.drift` on the original unimputed split. For items, order value, distance, actual preparation time, rider load and promotion use, drop missing observations independently. Actual preparation time is monitored for data quality only. The other five and weather are checkout inputs. Two-sided KS measures the largest empirical cumulative distribution gap and supplies a p-value. PSI measures binned shifts and determines the alert.

For each numeric feature use the training deciles including both endpoints, deduplicate edges, then extend the outer bins to infinity in each direction. Internal cut points belong to the lower bin. Check that counts cover all retained observations. The same edges apply to both comparisons. After dividing by each population total, replace only zero shares with 0.0001 without renormalizing. Sum (actual − expected) × ln(actual / expected) across bins. One-bin promo PSI is always zero and cannot detect prevalence changes, so retain its KS result. Weather uses clear, rain, heavy_rain and missing, including missing rows in the denominator.

PSI below 0.1 means no drift, 0.1 through 0.2 means monitor and above 0.2 means significant drift. In a deep test copy add 4 km to observed distances. Draw 414 non-heavy rows without replacement using NumPy default_rng seed 42, including missing weather in the pool, to reach 598 heavy-rain rows (25%). Verify unchanged missing distances, unrelated columns and original test data.

### Weather distribution

The fixtures and both drift acceptance checks passed (exit 0). Weather observed counts below exclude missing values, but PSI includes the missing category in each full population.

| Category   |   Train |   Train share |   Test |   Test share |   Shifted |   Shifted share |
|:-----------|--------:|--------------:|-------:|-------------:|----------:|----------------:|
| clear      |    6566 |    0.68624582 |   1670 |   0.69816054 |      1353 |      0.56563545 |
| rain       |    2053 |    0.21456940 |    492 |   0.20568562 |       400 |      0.16722408 |
| heavy_rain |     756 |    0.07901338 |    184 |   0.07692308 |       598 |      0.25000000 |
| missing    |     193 |    0.02017140 |     46 |   0.01923077 |        41 |      0.01714047 |

### Training versus original test

| Feature         | Model input         |   Reference observed |   Actual observed |   Bins | KS                   | p                  |             PSI | Decision   |
|:----------------|:--------------------|---------------------:|------------------:|-------:|:---------------------|:-------------------|----------------:|:-----------|
| items           | Yes                 |                 9568 |              2392 |      6 | 0.008047658862876254 | 0.9996196957539176 | 0.0008927497324 | No drift   |
| order_value_inr | Yes                 |                 9568 |              2392 |     10 | 0.013273411371237458 | 0.8861135851211139 | 0.001770640674  | No drift   |
| distance_km     | Yes                 |                 9180 |              2301 |     10 | 0.014176842691299322 | 0.847073375807622  | 0.00254306951   | No drift   |
| prep_time_min   | Not a model feature |                 9282 |              2318 |     10 | 0.014360506265292339 | 0.832381302490443  | 0.002466266592  | No drift   |
| rider_load      | Yes                 |                 9287 |              2314 |      5 | 0.004768656924080175 | 0.999999999992189  | 0.0006638563412 | No drift   |
| promo_used      | Yes                 |                 9568 |              2392 |      1 | 0.008047658862876254 | 0.9996196957539176 | 0               | No drift   |
| weather         | Yes                 |                 9375 |              2346 |      4 | N/A                  | N/A                | 0.000681697856  | No drift   |

### Training versus shifted test

| Feature         | Model input         |   Reference observed |   Actual observed |   Bins | KS                   | p                  |             PSI | Decision          |
|:----------------|:--------------------|---------------------:|------------------:|-------:|:---------------------|:-------------------|----------------:|:------------------|
| items           | Yes                 |                 9568 |              2392 |      6 | 0.008047658862876254 | 0.9996196957539176 | 0.0008927497324 | No drift          |
| order_value_inr | Yes                 |                 9568 |              2392 |     10 | 0.013273411371237458 | 0.8861135851211139 | 0.001770640674  | No drift          |
| distance_km     | Yes                 |                 9180 |              2301 |     10 | 0.6178446143052324   | 3.41e-321          | 4.903582706     | Significant drift |
| prep_time_min   | Not a model feature |                 9282 |              2318 |     10 | 0.014360506265292339 | 0.832381302490443  | 0.002466266592  | No drift          |
| rider_load      | Yes                 |                 9287 |              2314 |      5 | 0.004768656924080175 | 0.999999999992189  | 0.0006638563412 | No drift          |
| promo_used      | Yes                 |                 9568 |              2392 |      1 | 0.008047658862876254 | 0.9996196957539176 | 0               | No drift          |
| weather         | Yes                 |                 9375 |              2351 |      4 | N/A                  | N/A                | 0.2325588043    | Significant drift |

### Interpretation

The original train-versus-test comparison showed no significant drift in any of the six numeric inputs or the categorical weather distribution. Every measured PSI was below 0.1, which is consistent with the assignment's original random split.

After adding four kilometres to observed delivery distances, the distance PSI increased from 0.00254306951 to 4.903582706. Its KS statistic increased from 0.014176842691299322 to 0.6178446143052324. These results identify a substantial deliberately introduced distribution change.

The weather PSI increased from 0.000681697856 to 0.2325588043 after increasing heavy-rain prevalence to exactly 25%. Exactly 414 rows were relabelled, including five rows that previously had missing weather.

The other five numeric variables retained their original PSI values because the experiment modified only distance and weather. Actual preparation time remained part of the monitoring inventory even though it is excluded from checkout prediction.

The reference quantile approach produced fewer than ten bins for discrete variables. Promotion use collapsed to one bin, making PSI zero by definition. This convention cannot detect binary prevalence shifts, so its KS evidence remains useful.

The original comparison met the assignment requirement of no PSI above 0.2. The shifted comparison met the requirement of significant distance drift. Weather also crossed the significant-drift threshold.

These synthetic drift experiments demonstrate sensitivity to the tested input changes. They do not establish that model performance actually deteriorated or that retraining would improve it.

**AI-use disclosure.** AI helped draft this interpretation from student-executed results. Student review is pending.

### Retraining policy

Monitor alerts over successive windows and investigate data errors or changes in demand before considering retraining. Persistent significant drift triggers evaluation on newly labelled orders, with replacement approved only after comparing performance, subgroup effects and release checks against the current model.

## Task 6 — Responsible AI

### City-level audit

Run `python -m mlops.responsible_ai` from the repository root. The release loader authenticates the frozen pipelines. One positive-class probability vector from the cancellation pipeline on the original checkout inputs supplies both analyses. Apply the saved inclusive 0.13 cutoff without test-set tuning.

For each city report orders, actual cancellations, TP, FP, TN and FN. Selection = (TP + FP) / orders, true-positive rate = TP / (TP + FN), false-positive rate = FP / (FP + TN), and precision = TP / (TP + FP). The demographic parity difference is the range of selection rates. Equal opportunity difference is the range of true-positive rates. Divide the smallest selection rate by the largest for the selection ratio. Flag values strictly below 0.80 for investigation. This screen cannot settle a fairness judgment. A zero denominator makes the rate and any dependent comparison undefined. No city is silently omitted.

| City      |   Orders |   Positives |   TP |   FP |   TN |   FN |   Selection |        TPR |        FPR |   Precision |
|:----------|---------:|------------:|-----:|-----:|-----:|-----:|------------:|-----------:|-----------:|------------:|
| Bengaluru |      518 |          33 |   14 |   52 |  433 |   19 |  0.12741313 | 0.42424242 | 0.10721649 |  0.21212121 |
| Delhi     |      450 |          25 |   11 |   38 |  387 |   14 |  0.10888889 | 0.44000000 | 0.08941176 |  0.22448980 |
| Hyderabad |      426 |          29 |   18 |   36 |  361 |   11 |  0.12676056 | 0.62068966 | 0.09068010 |  0.33333333 |
| Mumbai    |      525 |          29 |   18 |   69 |  427 |   11 |  0.16571429 | 0.62068966 | 0.13911290 |  0.20689655 |
| Pune      |      473 |          41 |   20 |   37 |  395 |   21 |  0.12050740 | 0.48780488 | 0.08564815 |  0.35087719 |

|   Demographic parity difference |   Equal opportunity difference |   Selection ratio | Ratio below 0.80   |
|--------------------------------:|-------------------------------:|------------------:|:-------------------|
|                      0.05682540 |                     0.19644723 |        0.65708812 | True               |

All 2,392 orders reconciled, including 157 cancellations and 313 flags (81 TP, 232 FP, 2,003 TN and 76 FN). The audit calculation passed and identified a disparity.

### Interpretation

At the existing 0.13 cancellation threshold, Mumbai had the highest selection rate at approximately 16.57%, while Delhi had the lowest at approximately 10.89%.

The demographic parity difference was approximately 5.68 percentage points. The selection ratio of 0.65708812 was below the 0.80 screening threshold, identifying a city-level disparity that warrants investigation.

The equal-opportunity difference was approximately 19.64 percentage points. Bengaluru had the lowest true-positive rate, while Hyderabad and Mumbai shared the highest. Mumbai also had the highest false-positive rate, and Pune had the highest precision.

These differences indicate variation in model decisions and error patterns across cities. They do not establish the cause of the disparities or prove unlawful discrimination.

Each city contained only 25 to 41 actual cancellations, so relatively few changed outcomes could materially affect the measured subgroup recall. City-level metrics from this synthetic random split therefore provide limited evidence about real-world fairness.

A proposed mitigation is to collect more representative labelled observations for underrepresented conditions and evaluate subgroup calibration and threshold policies using independent validation data.

The trade-off is that mitigation may change overall recall, precision, unnecessary contacts, support workload and business error cost. It also requires additional data collection and validation.

Do not change the deployed threshold using the current held-out results. The mitigation is proposed, not experimentally validated.

A prediction score should support optional assistance rather than automatic cancellation, denial of service or punitive action.

### Privacy inventory

The unit of identification matters. A direct identifier singles out the named entity within this system, including a persistent account or transaction key. A linking key need not reveal a civil identity. Quasi-identifiers can narrow a match with auxiliary information. Non-identifying describes the supplied field in isolation, without promising that combinations are safe. Synthetic data still requires care when designing for live use.

<!-- privacy-start -->
| File | Field | Classification | Reason |
|---|---|---|---|
| restaurants.csv | restaurant_id | Direct identifier | Unique merchant key joining orders, not a customer identity |
| restaurants.csv | cuisine | Non-identifying | Shared menu category |
| restaurants.csv | rating | Non-identifying | Rounded merchant aggregate |
| restaurants.csv | avg_prep_min | Quasi-identifier | A precise operational average can distinguish merchants alongside rating |
| restaurants.csv | price_tier | Non-identifying | Broad merchant price group |
| customers.csv | customer_id | Direct identifier | Persistent customer key links purchases to a profile |
| customers.csv | city | Quasi-identifier | Narrows a customer's geographic group |
| customers.csv | monthly_orders | Quasi-identifier | Purchase frequency can match a known routine |
| customers.csv | avg_order_value_inr | Quasi-identifier | Spending profile can be linked to receipts |
| customers.csv | promo_share | Quasi-identifier | Individual discount habits narrow profile matches |
| customers.csv | late_night_share | Quasi-identifier | Timing habits can distinguish customers |
| orders.csv | order_id | Direct identifier | Singles out a transaction linked to an account |
| orders.csv | customer_id | Direct identifier | Links the transaction to a customer record |
| orders.csv | restaurant_id | Direct identifier | Identifies the merchant, indirectly revealing customer preference |
| orders.csv | order_ts | Quasi-identifier | Precise time can match a receipt |
| orders.csv | city | Quasi-identifier | Narrows the delivery area |
| orders.csv | items | Quasi-identifier | Distinctive basket sizes help link a purchase |
| orders.csv | order_value_inr | Quasi-identifier | Exact charge can match a payment record |
| orders.csv | distance_km | Quasi-identifier | Constrains possible locations around a merchant |
| orders.csv | prep_time_min | Quasi-identifier | Measured duration can match kitchen records |
| orders.csv | rider_load | Non-identifying | Small workload count without a rider key |
| orders.csv | weather | Non-identifying | Shared environmental category |
| orders.csv | payment_mode | Non-identifying | Broad method with no account number |
| orders.csv | promo_used | Non-identifying | Binary indicator without coupon or account details |
| orders.csv | delivery_time_min | Quasi-identifier | Can match a known delivery timeline |
| orders.csv | cancelled | Non-identifying | Binary outcome, sensitive when linked to an account |
| orders.csv | refund_issued | Non-identifying | Binary outcome without refund reference |
| anomaly_truth.csv | order_id | Direct identifier | Identifies a specific injected basket by transaction key |
| interactions.csv | user_id | Direct identifier | Persistent rating-panel key, separate from customer_id |
| interactions.csv | restaurant_id | Direct identifier | Identifies the rated merchant |
| interactions.csv | rating | Non-identifying | A single score is shared, though a rating history can be distinctive |
| tickets.csv | ticket_id | Direct identifier | Singles out a support case |
| tickets.csv | text | Quasi-identifier | Complaint details can be distinctive and real messages may contain direct identifiers |
| tickets.csv | category | Non-identifying | Shared issue label |
| help_center.json | doc_id | Direct identifier | Identifies a policy document only |
| help_center.json | text | Non-identifying | Generic policy prose here, screen real free text for personal details |
| golden_set.json | question | Non-identifying | Generic evaluation question here, live questions may contain names or contacts |
| golden_set.json | expected_doc_id | Direct identifier | References one policy, no personal identity |
<!-- privacy-end -->

The student-run schema comparison matched all 38 fields across eight files. It establishes coverage only. Classification depends on context and requires separate privacy review.

Pseudonymisation replaces identifiers with substitutes while retaining a means of relinking them using separate information. Anonymisation removes or transforms information so individuals cannot reasonably be reidentified using available means. Predictable IDs can be guessed and hashed again to recover a link. The prediction log omits entity identifiers altogether because rates and timing require no individual histories. Model versions identify software only. Restrict access and retention because timestamps and scores may still correlate with external records.

### Model documentation

See the [ETA card](../docs/model_card_eta.md), [cancellation card](../docs/model_card_cancel_risk.md) and [decision records and risk register](../docs/decisions.md).

### Human oversight

The [Part B training sweep](partB_cancel_risk.md) minimized out-of-fold error cost at 0.13 (INR 54,510, 1,218 flags). For this proposed policy, reserve calls for at most half the training alerts. The first higher sweep cutoff meeting that workload objective is 0.20 (608 candidates versus 660 at 0.19). Training precision rises from 0.236453 to 0.302632 for this narrower group, but replacing the binary cutoff with 0.20 would cut recall from 0.460064 to 0.293930 and increase error cost to INR 59,400. Keep 0.13 for all flags. The capacity assumption is a proposal, not measured staffing availability.

| Interval     | Action       |   Orders |     Per 1000 |   Positives |       Rate |   Error INR |   Error INR/1000 |
|:-------------|:-------------|---------:|-------------:|------------:|-----------:|------------:|-----------------:|
| [0, 0.13)    | No action    |     2079 | 869.14715719 |          76 | 0.03655604 |        9120 |    3812.70903010 |
| [0.13, 0.20) | Confirmation |      152 |  63.54515050 |          22 | 0.14473684 |        1950 |     815.21739130 |
| [0.20, 1]    | Human call   |      161 |  67.30769231 |          59 | 0.36645963 |        1530 |     639.63210702 |

Per 1,000 orders the policy would leave approximately 869 without proactive action, send 64 confirmation messages and refer 67 for human calls. Unrounded volumes sum to 1,000. The observed cancellation rates rise from 3.66% to 14.47% to 36.65%. Even in the highest band, most orders did not cancel. The 161 call candidates among 313 test flags exceed half slightly. The proposed training workload assumption does not constrain held-out volumes.

The bands cover 2,392 orders and 157 cancellations. The 76 missed cancellations at INR 120 and 232 false alerts at INR 15 cost INR 12,600 in total, approximately INR 5,267.56 per 1,000. Actual message costs, call costs, effectiveness and savings are unknown. Keep normal support available to all. Review context and contact preferences before outreach, respect opt-outs and require agent review before calling. No score alone can trigger cancellation or penalties.

**AI-use disclosure.** AI assisted with implementation, privacy classification, interpretation and the proposed policy. The student executed the analysis. Student interpretation review remains pending.
