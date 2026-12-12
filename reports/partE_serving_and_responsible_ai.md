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
