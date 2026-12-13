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
