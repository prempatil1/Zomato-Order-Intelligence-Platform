# Part B Stage 2 — Cancellation-risk classification

## Task 9 — Framing and imbalance diagnostics

At checkout, the operations team needs to decide which orders warrant a proactive confirmation call. This supervised binary classification problem uses the observed outcome `cancelled`. The positive class (1) is a cancelled order and the negative class (0) is a non-cancelled order. The quantity of interest is `P(cancelled = 1 | order-time features)`.

For these synthetic orders, the assignment assigns INR 120 to a missed cancellation (false negative, wasted rider dispatch) and INR 15 to a flag on a non-cancelled order (false positive, a confirmation call).

### Class balance on the original Part A split

Part A allocated 80% of orders to training and 20% to testing, stratified by cancellation with seed 42. Task 9 uses the original unimputed partitions in file order. Held-out labels are used only to describe the split and report the fixed baselines.

| Dataset | Total orders | Non-cancelled orders | Cancelled orders | Non-cancelled proportion | Cancellation proportion |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 9,568 | 8,942 | 626 | 93.4574% | 6.5426% |
| Test | 2,392 | 2,235 | 157 | 93.4365% | 6.5635% |

Cancellation is rare in both partitions. Stratification preserved similar positive proportions.

The training-file SHA-256 `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411` matches the Part A checkpoint. Both partitions contain exactly labels 0 and 1 with no missing targets. Order IDs are present, unique within each partition and disjoint across partitions. The measured sizes and cancellation counts match the checkpoint. Counts cover every order and the two class proportions sum to one in each partition.

### Reporting baselines

The never-cancelled dummy was fitted on training labels alone, with one placeholder zero per order as input. Every held-out prediction was zero. Test accuracy was **93.4365%**. The independent count check gives 2,235 / 2,392 = 93.4365%, agreeing within an absolute tolerance of 1e-12.

The primary evaluation metric is precision–recall AUC, computed throughout Stage 2 as average precision (AP) with `sklearn.metrics.average_precision_score`. AP weights precision by the increase in recall as the score threshold falls. Trapezoidal integration can give a different value.

Every order received the same score, the training cancellation prevalence (0.065426). Training no-skill AP was 0.065426. The primary held-out no-skill AP reference was **0.065635**. With all scores tied, all orders enter together. Each AP equals the positive proportion of its own partition within an absolute tolerance of 1e-12.

### Why precision–recall AUC is the headline metric

The never-cancelled dummy achieves 93.4365% test accuracy while identifying zero cancellations, so accuracy alone rewards predicting the common outcome. ROC-AUC measures ranking quality but does not directly reveal the precision of rare cancellation alerts, while PR-AUC summarizes alert precision across levels of recall for cancelled orders.

Task 9 checks passed.

## Task 10 — Leakage audit with evidence

**Diagnostic test ROC-AUC: 0.997729.** One default logistic regression was fitted on 9,568 original training orders. Its class-1 probabilities ranked 2,392 held-out orders. All probabilities were finite, within [0, 1] and aligned to the Task 9 targets by order ID. The fit completed in 37 solver iterations without a convergence warning.

The diagnostic adds `refund_issued` and `delivery_time_min` to the Stage 1 checkout features. The training pipeline uses median imputation and scaling for numeric inputs, and mode imputation and first-category-dropped one-hot encoding for categorical inputs. The encoder ignores unknown categories. All fitted transformations use only the original training partition. The fitted numeric scaler recorded 9,568 rows.

The synthetic generator gives every cancelled order a refund flag of 1 and draws that flag with 1% probability for other orders. The flag therefore reveals information about the outcome. Actual delivery duration is measured after checkout. An ETA is an estimate available earlier and is outside this experiment. Even a high held-out score with these fields cannot establish checkout performance. This diagnostic is invalid for deployment and excluded from model selection, cross-validation comparisons, threshold selection, persistence, explanations and serving.

### Order-time leakage register

| Column | Decision for cancellation prediction | Reason |
| --- | --- | --- |
| `refund_issued` | Exclude | The refund decision follows the order outcome and the generator uses cancellation to assign it. |
| `delivery_time_min` | Exclude | The actual duration is observed after checkout. An ETA shown at checkout is a separate estimate. |
| `prep_time_min` | Exclude | The kitchen has yet to complete preparation. The static restaurant average `avg_prep_min` is an available historical proxy. |
| `cancelled` | Target only | This is the outcome the classifier must predict. |
| `order_id`, `customer_id` | Exclude | These identify an order or customer. The audit uses order ID only to align rows. |
| `restaurant_id` | Derivation only | Use it for the static restaurant lookup and training-derived order frequency. |
| `order_ts` | Derivation only | Extract the hour, peak-hour indicator and cyclical hour features. |
| `is_value_outlier` | Exclude | Part A created this basket-value flag for its audit. |
| `rider_load` | Retain conditionally | Scoring assumes dispatch can supply the current workload snapshot at checkout. Live availability is unverified. |
| `payment_mode`, `promo_used` | Retain | The customer’s payment and promotion choices are known at checkout. |

### Verified checkout contract

The training-only frequency dictionary covers 240 restaurant IDs and 9,568 orders. These fixed counts are reused for test orders and future requests.

The 19 legitimate engineered columns are `items`, `order_value_inr`, `distance_km`, `rider_load`, `promo_used`, `rating`, `avg_prep_min`, `price_tier`, `hour`, `peak_hour`, `hour_sin`, `hour_cos`, `restaurant_frequency`, `distance_rain_interaction`, `city`, `weather`, `payment_mode`, `cuisine`, `distance_band`. The diagnostic has 21 engineered columns. Only the two post-outcome fields were added. Both legitimate preprocessing selectors exclude them, and every predictor set excludes `cancelled`.

On the first 8 training rows, adding, removing or altering the refund, observed duration and cancellation columns left the legitimate features identical, including order ID alignment. The diagnostic also reproduced every legitimate feature on those rows.

Task 11 will fit the first legitimate logistic regressions using the shared checkout pipeline. In subsequent cross-validation, fit imputation, scaling and encoding inside each training fold.

Task 10 checks passed. Tasks 11–16 remain pending.
