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

Task 11 uses the shared checkout pipeline for the first legitimate logistic regressions. In subsequent cross-validation, fit imputation, scaling and encoding inside each training fold.

Task 10 checks passed.

## Task 11 — Logistic regression

Both checkout pipelines fitted the same 9,568 original training orders. Each uses the shared feature builder, training restaurant counts, median imputation and numeric scaling, and mode imputation with first-category-dropped one-hot encoding. Unknown categories are ignored. Both fitted preprocessors map 19 legitimate inputs to the same 30 named features. Both scalers recorded the full training count. All fitted coefficients and intercepts are finite.

The default model uses `LogisticRegression()`. The second changes only `class_weight="balanced"`. Each class receives a per-order weight of training orders divided by (number of classes × training orders in that class). These weights give each class equal total weight in the training objective. The training rows are identical for both fits.

|   Class label |   Training orders |   Default weight |   Balanced weight |
|--------------:|------------------:|-----------------:|------------------:|
|    0.00000000 |     8942.00000000 |       1.00000000 |        0.53500335 |
|    1.00000000 |      626.00000000 |       1.00000000 |        7.64217252 |

The hand-derived weights match scikit-learn and the weighted class totals agree. Both fits converged without a convergence warning.

### Held-out decisions

All figures below describe the same 2,392 held-out orders at the fixed 0.5 boundary. The two probabilities for each order are finite, lie in [0, 1] and sum to one within 1e-12. An exact tie goes to the first fitted class (0). The reported decisions come from `predict` and agree with the probability rule for every order.

Matrix rows are actual outcomes and columns are decisions. TN counts completed orders left unflagged, FP counts false alerts, FN counts missed cancellations and TP counts detected cancellations.

#### Default logistic regression

| Actual class | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| 0 (non-cancelled) | 2228 | 7 |
| 1 (cancelled) | 144 | 13 |

| Metric    |         Manual |        Library |   Absolute difference |
|:----------|---------------:|---------------:|----------------------:|
| Precision | 0.650000000000 | 0.650000000000 |             0.000e+00 |
| Recall    | 0.082802547771 | 0.082802547771 |             0.000e+00 |
| F1        | 0.146892655367 | 0.146892655367 |             0.000e+00 |

Default manual precision, recall and F1 checks: PASS (rtol=0, atol=1e-12).

#### Balanced logistic regression

| Actual class | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| 0 (non-cancelled) | 1650 | 585 |
| 1 (cancelled) | 43 | 114 |

| Metric    |         Manual |        Library |   Absolute difference |
|:----------|---------------:|---------------:|----------------------:|
| Precision | 0.163090128755 | 0.163090128755 |             0.000e+00 |
| Recall    | 0.726114649682 | 0.726114649682 |             0.000e+00 |
| F1        | 0.266355140187 | 0.266355140187 |             0.000e+00 |

Balanced manual precision, recall and F1 checks: PASS (rtol=0, atol=1e-12).

### Comparison at the fixed threshold

| Model    |   Threshold |          TN |         FP |         FN |         TP |   Precision |   Recall |       F1 |
|:---------|------------:|------------:|-----------:|-----------:|-----------:|------------:|---------:|---------:|
| Default  |    0.500000 | 2228.000000 |   7.000000 | 144.000000 |  13.000000 |    0.650000 | 0.082803 | 0.146893 |
| Balanced |    0.500000 | 1650.000000 | 585.000000 |  43.000000 | 114.000000 |    0.163090 | 0.726115 | 0.266355 |

Relative to the default fit, the balanced fit changed detected cancellations by +101, missed cancellations by -101 and false alerts by +578. Precision changed by -48.69 percentage points and recall by +64.33 percentage points.

Precision is the share of alerts that are cancellations, TP / (TP + FP). Recall is the share of cancellations detected, TP / (TP + FN). F1 combines the two as 2TP / (2TP + FP + FN). A zero denominator gives zero for that metric.

### Predictions for the first five test orders

|   order_id |   Actual cancelled |   Default P(0) |   Default P(1) |   Default Predicted |   Balanced P(0) |   Balanced P(1) |   Balanced Predicted |
|-----------:|-------------------:|---------------:|---------------:|--------------------:|----------------:|----------------:|---------------------:|
|     100376 |                  0 |       0.980674 |       0.019326 |                   0 |        0.810583 |        0.189417 |                    0 |
|     105045 |                  0 |       0.801426 |       0.198574 |                   0 |        0.227132 |        0.772868 |                    1 |
|     105272 |                  0 |       0.988709 |       0.011291 |                   0 |        0.865698 |        0.134302 |                    0 |
|     104708 |                  0 |       0.992735 |       0.007265 |                   0 |        0.907728 |        0.092272 |                    0 |
|     101619 |                  1 |       0.473913 |       0.526087 |                   1 |        0.062895 |        0.937105 |                    1 |

`predict_proba` estimates a probability for each class. `predict` makes one class decision. Weighting can shift the scores and therefore the decisions. Calibration of the weighted probabilities for live cancellation risk has not been established.

The held-out figures serve only for reporting. Task 12 will compare legitimate approaches by mean average precision in stratified five-fold cross-validation on training orders only. The leaky Task 10 diagnostic is ineligible.

Task 11 checks passed. Tasks 12–16 remain pending.
