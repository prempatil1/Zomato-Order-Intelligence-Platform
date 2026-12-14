# Architecture decisions and risk register

## 1. Keep checkout transformations inside each pipeline

**Context.** Validation and serving must use the same available information. Preparation time and refunds are known too late.

**Decision.** Fit preprocessing on training folds and preserve the training restaurant mapping in each deployed pipeline. For the separate ETA confidence calculation, rebuild the mapping within every fitting fold. Load the authenticated pipelines at startup.

**Alternatives considered.** Global imputation before cross-validation could leak information. Reimplementing transformations in FastAPI creates a second path to maintain.

**Consequences.** Reuse simplifies parity checks. Serving still needs the compatible restaurant table and a timely rider workload snapshot. Serialization changes require trust review.

## 2. Select a cost-sensitive confirmation threshold

**Context.** Missing a cancellation costs eight times a false alert under the assignment assumptions.

**Decision.** Use five-fold out-of-fold scores to select 0.13 with an inclusive comparison. Keep default logistic for serving based on the training comparison and subsequent challenger evidence.

**Alternatives considered.** A 0.50 cutoff reduces alerts but misses many cancellations. The neural challenger required a separate checkpoint and did not improve the held-out cost comparison.

**Consequences.** More customers receive flags. The binary error model does not price calls or establish that intervention changes behaviour. Review the costs before deployment.

## 3. Use local support models with retrieval and refusal

**Context.** The support workflow must be reproducible without paid services and should answer from the supplied policies.

**Decision.** Use CPU Qwen, a persistent cosine index, hybrid candidate retrieval, cross-encoder reranking and a dense similarity threshold of 0.25 before generation. Apply input and output guards.

**Alternatives considered.** Dense-only and BM25 retrieval avoid reranking costs. Ungated generation can answer outside the policy corpus.

**Consequences.** Local inference needs cached resources. Missing resources trigger refusal. Retrieval hits, similarity and a local judge cannot guarantee a correct answer.

## 4. Minimize prediction telemetry

**Context.** Operational checks need counts, flags and latency without collecting customer histories.

**Decision.** Log only fixed prediction metadata and outputs, with process-local counters, a rolling gauge and observed latencies.

**Alternatives considered.** Request dumps or stable tokenized IDs would simplify individual tracing but enable linkage.

**Consequences.** No per-customer trace is available. Storage access, retention, rotation and cross-worker aggregation require separate operational controls.

The corrected benchmark matched 200 successful requests to 200 events. The rebuilt container logged three more predictions across both routes. Neither exercise establishes sustained capacity. A storage failure can affect request handling.

## 5. Log empirical ETA coverage by input availability

**Context.** The monitoring requirement calls for numerical confidence. Lasso returns a delivery time, and imputation can conceal how much historical accuracy differs when distance or rider load is missing.

**Decision.** Log the training-only out-of-fold fraction within ten minutes, inclusive, for the original input group. Use overall eligible coverage below 100 observations. Both cutoffs are operational choices. Keep the HTTP response unchanged and store only aggregate evidence in `models/eta_confidence.json`. Startup rejects a missing, invalid or incompatible file. Serving uses the saved values without reading training rows.

**Alternatives considered.** A single rate would hide the 20.72 percentage point gap between complete and missing inputs. Test residuals must stay outside confidence estimation.

**Consequences.** The existing Lasso and cancellation decision rule remain unchanged. The rates describe past group performance and cannot guarantee an individual delivery time. Reproduce and review the configuration with each model or reference change. See the [ETA card](model_card_eta.md) and [verification log](verification_log.md#part-e-task-4--structured-logging-and-metrics).

## Risk register

Qualitative assessments and suggested responsibilities are planning judgments. They are not measured incident rates.

| Risk | Assessment | Impact | Mitigation | Residual limitation | Proposed reviewer |
|---|---|---|---|---|---|
| Input drift | Plausible | Misleading ETAs and scores | Check PSI, KS and new labels | Single-bin promo PSI misses change | ML engineer |
| Misinterpreted ETA confidence | Coverage 95.76% with both inputs, 75.04% with either missing | Overconfident promises | Monitor coverage by input availability on new labelled orders | Training-selected settings and changing input patterns limit generalization | ML engineer |
| False flags | Observed | Unwanted contacts | Respect preferences and require review | Contact effectiveness unknown | Support lead |
| Unequal city outcomes | Observed selection ratio 0.65708812 | Unequal contact burden or missed support | Collect representative labels and validate calibration and error trade-offs | Only 25–41 positives per city, causes uncertain | Model reviewer |
| Synthetic-to-real gap | High uncertainty | Unexpected live errors | Validate prospectively before launch | New conditions can emerge | Data science lead |
| Unsupported policy answers | Observed | Incorrect advice | Ground, refuse and offer escalation | Retrieved text can still be misread | Policy owner |
| Prompt injection | Observed misses | Guard bypass | Layer checks and expand adversarial tests | Novel paraphrases remain | Security reviewer |
| Judge reliability | Observed disagreements | Misleading quality scores | Independent human assessment before reliance | Eight grades were AI-assisted and student-reviewed, limiting independence | Evaluation lead |
| Privacy leakage | Plausible | Linkage or disclosure | Allow-list fields, restrict access and retention | Time and outputs can correlate with other records | Privacy reviewer |
| Missing local resources | Expected in minimal image | Support unavailable | Verify caches and rebuild index locally | Offline image lacks model weights and store | Service operator |
| Telemetry capacity | Grows with traffic | Memory or disk exhaustion | Monitor storage and bound retention before scaling | Current process keeps session latencies | Service operator |
