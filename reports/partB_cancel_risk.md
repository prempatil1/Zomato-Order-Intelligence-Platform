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

Task 11 checks passed.

## Task 12 — Resampling inside the validation loop

All five configurations used the same five shuffled, stratified folds of the original training partition (seed 42). Each order contributed one validation prediction per approach. The only full-training feature statistic is the target-independent restaurant frequency dictionary permitted by the assignment. The shared checkout allowlist and rider workload assumption from Task 10 apply.

### Folds and positive-class weights

|   Fold |   Fit rows |   Fit 0 |   Fit 1 |   Validation rows |   Validation 0 |   Validation 1 |   XGB weight |
|-------:|-----------:|--------:|--------:|------------------:|---------------:|---------------:|-------------:|
|      1 |       7654 |    7153 |     501 |              1914 |           1789 |            125 |  14.27744511 |
|      2 |       7654 |    7153 |     501 |              1914 |           1789 |            125 |  14.27744511 |
|      3 |       7654 |    7154 |     500 |              1914 |           1788 |            126 |  14.30800000 |
|      4 |       7655 |    7154 |     501 |              1913 |           1788 |            125 |  14.27944112 |
|      5 |       7655 |    7154 |     501 |              1913 |           1788 |            125 |  14.27944112 |

Each XGBoost fit used its own fitting-fold ratio shown above. The full-training reference ratio for a subsequent refit is 14.28434505. Balanced logistic regression and the forest learn inverse-frequency weights from each fit's labels.

### Prespecified candidates

| Approach | Configuration (remaining settings use library defaults) |
| --- | --- |
| Default logistic | `LogisticRegression()` |
| Balanced logistic | `LogisticRegression(class_weight="balanced")` |
| SMOTE logistic | `SMOTE {'sampling_strategy': 'auto', 'random_state': 42, 'k_neighbors': 5}, then LogisticRegression()` |
| Balanced random forest | `RandomForestClassifier {'n_estimators': 200, 'max_depth': 8, 'min_samples_leaf': 5, 'class_weight': 'balanced', 'random_state': 42, 'n_jobs': 2}` |
| Weighted XGBoost | `XGBClassifier {'n_estimators': 200, 'max_depth': 3, 'learning_rate': 0.1, 'objective': 'binary:logistic', 'eval_metric': 'logloss', 'tree_method': 'hist', 'device': 'cpu', 'random_state': 42, 'n_jobs': 2}, scale_pos_weight = fitting negatives / positives` |

Each fit starts with the shared feature builder. Fold-fitted numeric medians and categorical modes handle missing values. Logistic fits standardise numeric columns and omit the first one-hot category. Trees use unscaled numeric features and full one-hot encoding. Both ignore unknown categories. Forest depth and leaf size bound complexity. The two tree ensembles use two CPU workers and folds run sequentially. The comparison uses fixed settings throughout.

### SMOTE evidence

The imbalanced-learn pipeline runs FunctionTransformer → ColumnTransformer → SMOTE → LogisticRegression. During fit, the sampler operates on the numeric preprocessor output. The fitted neighbour counts match the original fitting-fold minority counts. The requested additions come from the fitted `sampling_strategy_`; the expected resampled counts are inferred from that strategy. Validation retains the original order IDs, labels and number of predictions.

|   Fold |   Fit 0 |   Fit 1 |   Neighbour fit rows |   Requested synthetic 1 |   Expected fit 0 |   Expected fit 1 |   Validation rows |   Validation 1 |   Predictions |
|-------:|--------:|--------:|---------------------:|------------------------:|-----------------:|-----------------:|------------------:|---------------:|--------------:|
|      1 |    7153 |     501 |                  501 |                    6652 |             7153 |             7153 |              1914 |            125 |          1914 |
|      2 |    7153 |     501 |                  501 |                    6652 |             7153 |             7153 |              1914 |            125 |          1914 |
|      3 |    7154 |     500 |                  500 |                    6654 |             7154 |             7154 |              1914 |            126 |          1914 |
|      4 |    7154 |     501 |                  501 |                    6653 |             7154 |             7154 |              1913 |            125 |          1913 |
|      5 |    7154 |     501 |                  501 |                    6653 |             7154 |             7154 |              1913 |            125 |          1913 |

SMOTE interpolates between nearby minority-class vectors only during training. Fractional one-hot indicators and combinations of derived features can describe orders that could never occur.

### Validation metrics and selection

Precision, recall and F1 use each estimator's class decisions. PR-AUC is average precision (AP) and ROC-AUC uses the same class-1 probabilities. The table reports arithmetic means over folds and the population SD of the five fold AP values (ddof=0).

| Approach               |   Mean Precision |   Mean Recall |    Mean F1 |   Mean PR-AUC (AP) |   AP fold SD |   Mean ROC-AUC |
|:-----------------------|-----------------:|--------------:|-----------:|-------------------:|-------------:|---------------:|
| Default logistic       |       0.51354067 |    0.05108571 | 0.09247509 |         0.26417655 |   0.03557745 |     0.77922052 |
| SMOTE logistic         |       0.15449144 |    0.68695873 | 0.25218948 |         0.25278391 |   0.03046831 |     0.77519864 |
| Balanced logistic      |       0.15251521 |    0.68535873 | 0.24942391 |         0.25247827 |   0.02943602 |     0.77688816 |
| Weighted XGBoost       |       0.17000406 |    0.57676190 | 0.26239492 |         0.25195348 |   0.03090094 |     0.76654963 |
| Balanced random forest |       0.23155093 |    0.41064127 | 0.29566981 |         0.24415806 |   0.02824822 |     0.77144610 |

Average precision by validation fold

| Approach               |          1 |          2 |          3 |          4 |          5 |
|:-----------------------|-----------:|-----------:|-----------:|-----------:|-----------:|
| Default logistic       | 0.31244767 | 0.28813811 | 0.23805251 | 0.27009675 | 0.21214770 |
| SMOTE logistic         | 0.27867450 | 0.28551182 | 0.22332242 | 0.26655243 | 0.20985839 |
| Balanced logistic      | 0.27489433 | 0.28740086 | 0.22594155 | 0.26383317 | 0.21032145 |
| Weighted XGBoost       | 0.27358066 | 0.28999357 | 0.21697349 | 0.26540933 | 0.21381036 |
| Balanced random forest | 0.27166792 | 0.27333792 | 0.22466465 | 0.25115070 | 0.19996911 |

The selected approach is **Default logistic** (`LogisticRegression()`) with mean AP 0.2641765495 and fold SD 0.0355774461. The runner-up is **SMOTE logistic** with mean AP 0.2527839126 and fold SD 0.0304683126.

The absolute gap from the unrounded means is 0.01139263689. Below the winner's SD: yes. Below the runner-up's SD: yes. The numerical advantage is small relative to observed fold variation. Fold variation describes sensitivity to the split and provides no formal significance test. Selection uses the highest unrounded mean AP, with the declared candidate order breaking exact ties. Held-out test data played no role in selection.

Task 12 checks passed.

## Task 13 — Interpretable tree and pruning

Both decision trees use Gini splits, seed 42 and unit observation weights. The unrestricted fit has no depth limit and permits one order per leaf. The pre-pruned fit limits growth to four levels of splits and requires at least 20 orders per leaf. Both configurations were fixed before scoring.

Each checkout pipeline fitted its own median and mode imputers and full one-hot encoder on training orders. Numeric features retain their original scale. The Stage 2 availability decisions still apply, including the conditional rider workload snapshot and historical restaurant preparation-time proxy.

Both models scored all 9,568 training and 2,392 held-out orders in original order. PR-AUC uses average precision on the estimated cancellation probabilities. Training AP is in-sample. Test AP is a held-out reporting figure. The signed gap is training AP minus test AP.

| Tree | Training PR-AUC | Test PR-AUC | Train-test gap | Depth | Leaves | Nodes | Root orders | Features |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unrestricted | 1.00000000 | 0.08185397 | +0.91814603 | 21 | 748 | 1495 | 9,568 | 35 |
| Pre-pruned | 0.21565486 | 0.22275452 | -0.00709966 | 4 | 15 | 29 | 9,568 | 35 |

Pre-pruning changed depth from 21 to 4 and leaf count from 748 to 15. The signed gap decreased (change -0.92524569 AP units). Training AP changed by -0.78434514 and held-out AP by +0.14090055.

### Root-node Gini check

Gini impurity measures the mixture of classes at a node. A pure node has impurity zero. Using all original training labels, the manual value is 1 − (p0² + p1²). The check uses unrounded values, zero relative tolerance and absolute tolerance 1e-9.

| Tree | Class 0 orders | Class 1 orders | p0 | p1 | Manual Gini | Root impurity | Absolute difference | Check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Unrestricted | 8,942 | 626 | 0.9345735786 | 0.0654264214 | 0.122291609574 | 0.122291609574 | 1.110e-16 | PASS |
| Pre-pruned | 8,942 | 626 | 0.9345735786 | 0.0654264214 | 0.122291609574 | 0.122291609574 | 1.110e-16 | PASS |

### Complete pre-pruned rules

Numeric thresholds use each feature's units after imputation. One-hot splits test category indicators. Leaf weights count training orders of classes 0 and 1 respectively. Thresholds are rounded only for display. These rules describe fitted decisions and carry no causal interpretation.

```text
|--- numeric__distance_km <= 8.265000
|   |--- categorical__payment_mode_cod <= 0.500000
|   |   |--- numeric__order_value_inr <= 1073.500000
|   |   |   |--- numeric__rider_load <= 2.500000
|   |   |   |   |--- weights: [3617.000000, 61.000000] class: 0
|   |   |   |--- numeric__rider_load >  2.500000
|   |   |   |   |--- weights: [1564.000000, 82.000000] class: 0
|   |   |--- numeric__order_value_inr >  1073.500000
|   |   |   |--- numeric__rider_load <= 3.500000
|   |   |   |   |--- weights: [1423.000000, 92.000000] class: 0
|   |   |   |--- numeric__rider_load >  3.500000
|   |   |   |   |--- weights: [220.000000, 44.000000] class: 0
|   |--- categorical__payment_mode_cod >  0.500000
|   |   |--- numeric__rider_load <= 4.500000
|   |   |   |--- numeric__order_value_inr <= 1150.000000
|   |   |   |   |--- weights: [1181.000000, 102.000000] class: 0
|   |   |   |--- numeric__order_value_inr >  1150.000000
|   |   |   |   |--- weights: [232.000000, 64.000000] class: 0
|   |   |--- numeric__rider_load >  4.500000
|   |   |   |--- numeric__order_value_inr <= 829.500000
|   |   |   |   |--- weights: [38.000000, 15.000000] class: 0
|   |   |   |--- numeric__order_value_inr >  829.500000
|   |   |   |   |--- weights: [17.000000, 22.000000] class: 1
|--- numeric__distance_km >  8.265000
|   |--- numeric__rider_load <= 2.500000
|   |   |--- categorical__payment_mode_cod <= 0.500000
|   |   |   |--- numeric__order_value_inr <= 1013.500000
|   |   |   |   |--- weights: [285.000000, 22.000000] class: 0
|   |   |   |--- numeric__order_value_inr >  1013.500000
|   |   |   |   |--- weights: [104.000000, 23.000000] class: 0
|   |   |--- categorical__payment_mode_cod >  0.500000
|   |   |   |--- numeric__order_value_inr <= 586.000000
|   |   |   |   |--- weights: [41.000000, 6.000000] class: 0
|   |   |   |--- numeric__order_value_inr >  586.000000
|   |   |   |   |--- weights: [34.000000, 18.000000] class: 0
|   |--- numeric__rider_load >  2.500000
|   |   |--- categorical__weather_heavy_rain <= 0.500000
|   |   |   |--- numeric__order_value_inr <= 290.500000
|   |   |   |   |--- weights: [33.000000, 1.000000] class: 0
|   |   |   |--- numeric__order_value_inr >  290.500000
|   |   |   |   |--- weights: [144.000000, 60.000000] class: 0
|   |   |--- categorical__weather_heavy_rain >  0.500000
|   |   |   |--- weights: [9.000000, 14.000000] class: 1
```

### Example checkout decisions

- When distance km is at most 8.265000 and payment mode differs from cod and order value inr is at most 1073.500000 and rider load is at most 2.500000, the tree leaves the order unflagged. This leaf contains 3,678 training orders.
- When distance km exceeds 8.265000 and rider load exceeds 2.500000 and weather equals heavy rain, the tree flags the order for cancellation risk. This leaf contains 23 training orders.

Task 12's training-CV selection remains **Default logistic**. The trees serve only this interpretability exercise.

Task 13 checks passed.

## Task 14 — Threshold tuning by business cost

For **Default logistic**, each of the 9,568 training orders has one class-1 score from the Task 12 fit that excluded its validation fold. The sweep reuses these five folds (seed 42). Pooled OOF AP is 0.25259443, computed across all training scores. Task 12 ranked models by the arithmetic mean of the five fold AP values.

An order is flagged when its unrounded class-1 probability equals or exceeds the threshold. A missed cancellation costs INR 120 and an unnecessary confirmation costs INR 15. Cost per 1,000 orders equals (120 × FN + 15 × FP) × 1,000 / partition size. Costs calculated from confusion-matrix cells reconcile with the sum of individual order costs.

### Training out-of-fold sweep

|   Threshold |   TN |   FP |   FN |   TP |   Flagged |   Precision |   Recall |       F1 |   Total cost INR |   INR per 1,000 |
|------------:|-----:|-----:|-----:|-----:|----------:|------------:|---------:|---------:|-----------------:|----------------:|
|        0.05 | 5710 | 3232 |  147 |  479 |      3711 |    0.129076 | 0.765176 | 0.220890 |            66120 |         6910.54 |
|        0.06 | 6278 | 2664 |  179 |  447 |      3111 |    0.143684 | 0.714058 | 0.239229 |            61440 |         6421.40 |
|        0.07 | 6706 | 2236 |  205 |  421 |      2657 |    0.158449 | 0.672524 | 0.256473 |            58140 |         6076.51 |
|        0.08 | 7048 | 1894 |  232 |  394 |      2288 |    0.172203 | 0.629393 | 0.270419 |            56250 |         5878.97 |
|        0.09 | 7310 | 1632 |  251 |  375 |      2007 |    0.186846 | 0.599042 | 0.284846 |            54600 |         5706.52 |
|        0.10 | 7539 | 1403 |  280 |  346 |      1749 |    0.197827 | 0.552716 | 0.291368 |            54645 |         5711.22 |
|        0.11 | 7730 | 1212 |  303 |  323 |      1535 |    0.210423 | 0.515974 | 0.298936 |            54540 |         5700.25 |
|        0.12 | 7866 | 1076 |  322 |  304 |      1380 |    0.220290 | 0.485623 | 0.303091 |            54780 |         5725.33 |
|        0.13 | 8012 |  930 |  338 |  288 |      1218 |    0.236453 | 0.460064 | 0.312364 |            54510 |         5697.12 |
|        0.14 | 8116 |  826 |  353 |  273 |      1099 |    0.248408 | 0.436102 | 0.316522 |            54750 |         5722.20 |
|        0.15 | 8198 |  744 |  375 |  251 |       995 |    0.252261 | 0.400958 | 0.309685 |            56160 |         5869.57 |
|        0.16 | 8277 |  665 |  392 |  234 |       899 |    0.260289 | 0.373802 | 0.306885 |            57015 |         5958.93 |
|        0.17 | 8343 |  599 |  402 |  224 |       823 |    0.272175 | 0.357827 | 0.309179 |            57225 |         5980.87 |
|        0.18 | 8406 |  536 |  415 |  211 |       747 |    0.282463 | 0.337061 | 0.307356 |            57840 |         6045.15 |
|        0.19 | 8479 |  463 |  429 |  197 |       660 |    0.298485 | 0.314696 | 0.306376 |            58425 |         6106.29 |
|        0.20 | 8518 |  424 |  442 |  184 |       608 |    0.302632 | 0.293930 | 0.298217 |            59400 |         6208.19 |
|        0.21 | 8569 |  373 |  448 |  178 |       551 |    0.323049 | 0.284345 | 0.302464 |            59355 |         6203.49 |
|        0.22 | 8604 |  338 |  463 |  163 |       501 |    0.325349 | 0.260383 | 0.289264 |            60630 |         6336.75 |
|        0.23 | 8641 |  301 |  471 |  155 |       456 |    0.339912 | 0.247604 | 0.286506 |            61035 |         6379.08 |
|        0.24 | 8674 |  268 |  478 |  148 |       416 |    0.355769 | 0.236422 | 0.284069 |            61380 |         6415.13 |
|        0.25 | 8704 |  238 |  482 |  144 |       382 |    0.376963 | 0.230032 | 0.285714 |            61410 |         6418.27 |
|        0.26 | 8725 |  217 |  487 |  139 |       356 |    0.390449 | 0.222045 | 0.283096 |            61695 |         6448.06 |
|        0.27 | 8749 |  193 |  495 |  131 |       324 |    0.404321 | 0.209265 | 0.275789 |            62295 |         6510.77 |
|        0.28 | 8767 |  175 |  501 |  125 |       300 |    0.416667 | 0.199681 | 0.269978 |            62745 |         6557.80 |
|        0.29 | 8783 |  159 |  506 |  120 |       279 |    0.430108 | 0.191693 | 0.265193 |            63105 |         6595.42 |
|        0.30 | 8792 |  150 |  516 |  110 |       260 |    0.423077 | 0.175719 | 0.248307 |            64170 |         6706.73 |
|        0.31 | 8812 |  130 |  519 |  107 |       237 |    0.451477 | 0.170927 | 0.247972 |            64230 |         6713.00 |
|        0.32 | 8820 |  122 |  524 |  102 |       224 |    0.455357 | 0.162939 | 0.240000 |            64710 |         6763.17 |
|        0.33 | 8830 |  112 |  531 |   95 |       207 |    0.458937 | 0.151757 | 0.228091 |            65400 |         6835.28 |
|        0.34 | 8836 |  106 |  538 |   88 |       194 |    0.453608 | 0.140575 | 0.214634 |            66150 |         6913.67 |
|        0.35 | 8844 |   98 |  546 |   80 |       178 |    0.449438 | 0.127796 | 0.199005 |            66990 |         7001.46 |
|        0.36 | 8851 |   91 |  551 |   75 |       166 |    0.451807 | 0.119808 | 0.189394 |            67485 |         7053.20 |
|        0.37 | 8858 |   84 |  555 |   71 |       155 |    0.458065 | 0.113419 | 0.181818 |            67860 |         7092.39 |
|        0.38 | 8865 |   77 |  560 |   66 |       143 |    0.461538 | 0.105431 | 0.171651 |            68355 |         7144.13 |
|        0.39 | 8869 |   73 |  563 |   63 |       136 |    0.463235 | 0.100639 | 0.165354 |            68655 |         7175.48 |
|        0.40 | 8873 |   69 |  566 |   60 |       129 |    0.465116 | 0.095847 | 0.158940 |            68955 |         7206.84 |
|        0.41 | 8881 |   61 |  568 |   58 |       119 |    0.487395 | 0.092652 | 0.155705 |            69075 |         7219.38 |
|        0.42 | 8885 |   57 |  570 |   56 |       113 |    0.495575 | 0.089457 | 0.151556 |            69255 |         7238.19 |
|        0.43 | 8886 |   56 |  574 |   52 |       108 |    0.481481 | 0.083067 | 0.141689 |            69720 |         7286.79 |
|        0.44 | 8891 |   51 |  576 |   50 |       101 |    0.495050 | 0.079872 | 0.137552 |            69885 |         7304.03 |
|        0.45 | 8895 |   47 |  578 |   48 |        95 |    0.505263 | 0.076677 | 0.133148 |            70065 |         7322.85 |
|        0.46 | 8898 |   44 |  581 |   45 |        89 |    0.505618 | 0.071885 | 0.125874 |            70380 |         7355.77 |
|        0.47 | 8900 |   42 |  585 |   41 |        83 |    0.493976 | 0.065495 | 0.115656 |            70830 |         7402.80 |
|        0.48 | 8904 |   38 |  588 |   38 |        76 |    0.500000 | 0.060703 | 0.108262 |            71130 |         7434.16 |
|        0.49 | 8906 |   36 |  590 |   36 |        72 |    0.500000 | 0.057508 | 0.103152 |            71340 |         7456.10 |
|        0.50 | 8908 |   34 |  594 |   32 |        66 |    0.484848 | 0.051118 | 0.092486 |            71790 |         7503.14 |
|        0.51 | 8910 |   32 |  597 |   29 |        61 |    0.475410 | 0.046326 | 0.084425 |            72120 |         7537.63 |
|        0.52 | 8912 |   30 |  599 |   27 |        57 |    0.473684 | 0.043131 | 0.079063 |            72330 |         7559.57 |
|        0.53 | 8913 |   29 |  601 |   25 |        54 |    0.462963 | 0.039936 | 0.073529 |            72555 |         7583.09 |
|        0.54 | 8917 |   25 |  605 |   21 |        46 |    0.456522 | 0.033546 | 0.062500 |            72975 |         7626.99 |
|        0.55 | 8917 |   25 |  606 |   20 |        45 |    0.444444 | 0.031949 | 0.059613 |            73095 |         7639.53 |
|        0.56 | 8922 |   20 |  608 |   18 |        38 |    0.473684 | 0.028754 | 0.054217 |            73260 |         7656.77 |
|        0.57 | 8924 |   18 |  610 |   16 |        34 |    0.470588 | 0.025559 | 0.048485 |            73470 |         7678.72 |
|        0.58 | 8926 |   16 |  610 |   16 |        32 |    0.500000 | 0.025559 | 0.048632 |            73440 |         7675.59 |
|        0.59 | 8927 |   15 |  611 |   15 |        30 |    0.500000 | 0.023962 | 0.045732 |            73545 |         7686.56 |
|        0.60 | 8928 |   14 |  613 |   13 |        27 |    0.481481 | 0.020767 | 0.039816 |            73770 |         7710.08 |
|        0.61 | 8932 |   10 |  615 |   11 |        21 |    0.523810 | 0.017572 | 0.034003 |            73950 |         7728.89 |
|        0.62 | 8933 |    9 |  615 |   11 |        20 |    0.550000 | 0.017572 | 0.034056 |            73935 |         7727.32 |
|        0.63 | 8934 |    8 |  616 |   10 |        18 |    0.555556 | 0.015974 | 0.031056 |            74040 |         7738.29 |
|        0.64 | 8934 |    8 |  618 |    8 |        16 |    0.500000 | 0.012780 | 0.024922 |            74280 |         7763.38 |
|        0.65 | 8935 |    7 |  618 |    8 |        15 |    0.533333 | 0.012780 | 0.024961 |            74265 |         7761.81 |
|        0.66 | 8935 |    7 |  619 |    7 |        14 |    0.500000 | 0.011182 | 0.021875 |            74385 |         7774.35 |
|        0.67 | 8935 |    7 |  619 |    7 |        14 |    0.500000 | 0.011182 | 0.021875 |            74385 |         7774.35 |
|        0.68 | 8936 |    6 |  620 |    6 |        12 |    0.500000 | 0.009585 | 0.018809 |            74490 |         7785.33 |
|        0.69 | 8937 |    5 |  621 |    5 |        10 |    0.500000 | 0.007987 | 0.015723 |            74595 |         7796.30 |
|        0.70 | 8938 |    4 |  621 |    5 |         9 |    0.555556 | 0.007987 | 0.015748 |            74580 |         7794.73 |
|        0.71 | 8938 |    4 |  622 |    4 |         8 |    0.500000 | 0.006390 | 0.012618 |            74700 |         7807.27 |
|        0.72 | 8938 |    4 |  622 |    4 |         8 |    0.500000 | 0.006390 | 0.012618 |            74700 |         7807.27 |
|        0.73 | 8938 |    4 |  622 |    4 |         8 |    0.500000 | 0.006390 | 0.012618 |            74700 |         7807.27 |
|        0.74 | 8938 |    4 |  622 |    4 |         8 |    0.500000 | 0.006390 | 0.012618 |            74700 |         7807.27 |
|        0.75 | 8939 |    3 |  622 |    4 |         7 |    0.571429 | 0.006390 | 0.012638 |            74685 |         7805.71 |
|        0.76 | 8939 |    3 |  622 |    4 |         7 |    0.571429 | 0.006390 | 0.012638 |            74685 |         7805.71 |
|        0.77 | 8940 |    2 |  622 |    4 |         6 |    0.666667 | 0.006390 | 0.012658 |            74670 |         7804.14 |
|        0.78 | 8941 |    1 |  623 |    3 |         4 |    0.750000 | 0.004792 | 0.009524 |            74775 |         7815.11 |
|        0.79 | 8941 |    1 |  623 |    3 |         4 |    0.750000 | 0.004792 | 0.009524 |            74775 |         7815.11 |
|        0.80 | 8941 |    1 |  623 |    3 |         4 |    0.750000 | 0.004792 | 0.009524 |            74775 |         7815.11 |
|        0.81 | 8941 |    1 |  623 |    3 |         4 |    0.750000 | 0.004792 | 0.009524 |            74775 |         7815.11 |
|        0.82 | 8941 |    1 |  623 |    3 |         4 |    0.750000 | 0.004792 | 0.009524 |            74775 |         7815.11 |
|        0.83 | 8941 |    1 |  623 |    3 |         4 |    0.750000 | 0.004792 | 0.009524 |            74775 |         7815.11 |
|        0.84 | 8941 |    1 |  623 |    3 |         4 |    0.750000 | 0.004792 | 0.009524 |            74775 |         7815.11 |
|        0.85 | 8942 |    0 |  623 |    3 |         3 |    1.000000 | 0.004792 | 0.009539 |            74760 |         7813.55 |
|        0.86 | 8942 |    0 |  623 |    3 |         3 |    1.000000 | 0.004792 | 0.009539 |            74760 |         7813.55 |
|        0.87 | 8942 |    0 |  624 |    2 |         2 |    1.000000 | 0.003195 | 0.006369 |            74880 |         7826.09 |
|        0.88 | 8942 |    0 |  624 |    2 |         2 |    1.000000 | 0.003195 | 0.006369 |            74880 |         7826.09 |
|        0.89 | 8942 |    0 |  624 |    2 |         2 |    1.000000 | 0.003195 | 0.006369 |            74880 |         7826.09 |
|        0.90 | 8942 |    0 |  625 |    1 |         1 |    1.000000 | 0.001597 | 0.003190 |            75000 |         7838.63 |
|        0.91 | 8942 |    0 |  626 |    0 |         0 |    0.000000 | 0.000000 | 0.000000 |            75120 |         7851.17 |
|        0.92 | 8942 |    0 |  626 |    0 |         0 |    0.000000 | 0.000000 | 0.000000 |            75120 |         7851.17 |
|        0.93 | 8942 |    0 |  626 |    0 |         0 |    0.000000 | 0.000000 | 0.000000 |            75120 |         7851.17 |
|        0.94 | 8942 |    0 |  626 |    0 |         0 |    0.000000 | 0.000000 | 0.000000 |            75120 |         7851.17 |
|        0.95 | 8942 |    0 |  626 |    0 |         0 |    0.000000 | 0.000000 | 0.000000 |            75120 |         7851.17 |

The minimum total OOF cost was INR 54,510. Thresholds attaining it: 0.13. The selected threshold is **0.13**. The implementation breaks exact integer-cost ties by taking the highest threshold, which gives the smallest or equal flagged workload among the tied rules.

| Rule     |   Threshold |   TN |   FP |   FN |   TP |   Flagged |   Precision |   Recall |       F1 |   Total cost INR |   INR per 1,000 |
|:---------|------------:|-----:|-----:|-----:|-----:|----------:|------------:|---------:|---------:|-----------------:|----------------:|
| Selected |        0.13 | 8012 |  930 |  338 |  288 |      1218 |    0.236453 | 0.460064 | 0.312364 |            54510 |         5697.12 |
| Fixed    |        0.50 | 8908 |   34 |  594 |   32 |        66 |    0.484848 | 0.051118 | 0.092486 |            71790 |         7503.14 |

OOF cost changed by INR -1,806.02 per 1,000 orders from the fixed 0.50 comparison. The threshold was frozen before the held-out comparison. Held-out data played no role in selection.

### Held-out comparison

Both rules use the same 2,392 indexed Task 11 probabilities from the selected model fitted on all 9,568 training orders.

| Rule     |   Threshold |   TN |   FP |   FN |   TP |   Flagged |   Precision |   Recall |       F1 |   Total cost INR |   INR per 1,000 |
|:---------|------------:|-----:|-----:|-----:|-----:|----------:|------------:|---------:|---------:|-----------------:|----------------:|
| Selected |        0.13 | 2003 |  232 |   76 |   81 |       313 |    0.258786 | 0.515924 | 0.344681 |            12600 |         5267.56 |
| Fixed    |        0.50 | 2228 |    7 |  144 |   13 |        20 |    0.650000 | 0.082803 | 0.146893 |            17385 |         7267.98 |

**Selected rule at 0.13**

| Actual class | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| 0 (non-cancelled) | 2003 | 232 |
| 1 (cancelled) | 76 | 81 |

**Fixed rule at 0.50**

| Actual class | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| 0 (non-cancelled) | 2228 | 7 |
| 1 (cancelled) | 144 | 13 |

Task 11 assigns an exact 0.50 tie to class 0. Task 14 flags it. There were 0 such held-out orders, accounting for 0 additional false alerts and 0 additional detected cancellations relative to Task 11’s verified confusion matrix.

Using the selected rule changed the number of flagged orders by +293, detected cancellations by +68, misses by -68 and false alerts by +225. Precision changed by -39.12 percentage points and recall by +43.31 percentage points. The absolute cost difference was INR 2,000.42 per 1,000 orders (27.52% decrease).

Held-out AP was 0.33446011. Both rules rank orders using the same scores, so changing the decision threshold leaves AP unchanged.

The assignment prices only false negatives and false positives on synthetic orders. Live dispatch, staffing and contact costs may differ. Reusing CV evidence for model and threshold selection can make the minimum observed OOF cost optimistic.

The numeric threshold, inclusive rule, costs and training provenance were saved in `models/cancel_threshold.json`. Reload verification passed and reproduced every held-out flag.

Task 14 checks passed.

## Task 15 — Explanation with SHAP

The explanation model is a separate full-training weighted XGBoost fit (XGBoost 3.4.1, SHAP 0.54.1). Its Task 12 settings are `{'n_estimators': 200, 'max_depth': 3, 'learning_rate': 0.1, 'objective': 'binary:logistic', 'eval_metric': 'logloss', 'tree_method': 'hist', 'device': 'cpu', 'random_state': 42, 'n_jobs': 2, 'scale_pos_weight': 14.284345047923322}`; all other estimator settings use their defaults. The positive-class weight is the ratio of original training negatives to positives.

The shared checkout pipeline produced 9,568 × 35 training and 2,392 × 35 test matrices from 19 engineered features. Median and mode imputation and full one-hot encoding were fitted only on training orders. Numeric inputs are unscaled. Restaurant counts come from training, and rider load assumes a checkout workload snapshot.

Exact Tree SHAP uses the fitted booster's tree-path statistics with raw model output and no held-out background data. The base value is its reference log-odds margin. Each signed attribution adds to that margin. The sigmoid converts the resulting margin into a model probability.

Across all held-out orders the maximum absolute difference between sigmoid(raw margin) and the pipeline's class-1 probability was 7.770615151e-08 (absolute tolerance 1e-7).

### Global importance on training orders

Each magnitude averages the absolute raw-margin contribution over every original training order. Ranking uses full precision, with transformed feature name breaking exact ties. It measures average strength across orders and does not specify a direction.

| Rank | Transformed feature | Meaning | Mean absolute SHAP |
| ---: | --- | --- | ---: |
| 1 | `numeric__rider_load` | current rider workload (orders) | 0.50419146 |
| 2 | `numeric__distance_km` | delivery distance (km) | 0.48945326 |
| 3 | `numeric__order_value_inr` | basket value (INR) | 0.47893944 |
| 4 | `categorical__payment_mode_cod` | payment mode is cod (1 if yes) | 0.42597982 |
| 5 | `numeric__promo_used` | promotion used (1 if yes) | 0.27218580 |

### Local explanations on held-out orders

The median of all held-out XGBoost scores was 0.2573396116. Maximum and minimum scores reserve their orders first, then the closest remaining score to the median is selected. Exact ties use the smallest order ID available. A collision between first-choice IDs occurred: no.

| Risk example | Order ID | Predicted probability | Base value | Sum of all SHAP values | Reconstructed raw margin | Actual raw margin | Absolute difference | Check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Highest | 106784 | 0.9649968743 | -0.0017715960 | +3.3184591104 | +3.3166875144 | +3.3166885376 | 1.023232471e-06 | PASS |
| Median | 104117 | 0.2572911084 | -0.0017715960 | -1.0583235642 | -1.0600951603 | -1.0600959063 | 7.459893823e-07 | PASS |
| Lowest | 104266 | 0.0006894729 | -0.0017715960 | -7.2771180497 | -7.2788896457 | -7.2788934708 | 3.825058229e-06 | PASS |

Maximum absolute raw-margin difference: 3.825058229e-06 (absolute tolerance 1e-4, relative tolerance zero).

#### Highest risk — order 106784

| Transformed feature | Estimator input | Meaning | Signed SHAP | Margin direction |
| --- | --- | --- | ---: | --- |
| `numeric__distance_km` | 10.77 | delivery distance (km) | +1.0120525360 | raised |
| `categorical__payment_mode_cod` | 1 | payment mode is cod (1 if yes) | +0.7226178646 | raised |
| `numeric__rider_load` | 4 | current rider workload (orders) | +0.5354183912 | raised |

All remaining features summed to +1.0483703185 margin units.

For order 106784, a delivery distance (km) of 10.77 raised the score, the payment mode matching cod raised the score, and a current rider workload (orders) of 4 raised the score relative to the explanation model’s baseline.

#### Median risk — order 104117

| Transformed feature | Estimator input | Meaning | Signed SHAP | Margin direction |
| --- | --- | --- | ---: | --- |
| `numeric__distance_km` | 0.4 | delivery distance (km) | -0.9600086212 | lowered |
| `numeric__rider_load` | 1 | current rider workload (orders) | -0.7472060323 | lowered |
| `categorical__payment_mode_cod` | 1 | payment mode is cod (1 if yes) | +0.6994449496 | raised |

All remaining features summed to -0.0505538604 margin units.

For order 104117, a delivery distance (km) of 0.4 lowered the score, a current rider workload (orders) of 1 lowered the score, and the payment mode matching cod raised the score relative to the explanation model’s baseline.

#### Lowest risk — order 104266

| Transformed feature | Estimator input | Meaning | Signed SHAP | Margin direction |
| --- | --- | --- | ---: | --- |
| `numeric__avg_prep_min` | 30.9 | historical restaurant preparation time (minutes) | -1.7817730904 | lowered |
| `numeric__rider_load` | 0 | current rider workload (orders) | -1.4227917194 | lowered |
| `numeric__promo_used` | 1 | promotion used (1 if yes) | -1.1917635202 | lowered |

All remaining features summed to -2.8807897196 margin units.

For order 104266, a historical restaurant preparation time (minutes) of 30.9 lowered the score, a current rider workload (orders) of 0 lowered the score, and a promotion used (1 if yes) of 1 lowered the score relative to the explanation model’s baseline.

These attributions describe the fitted model on synthetic orders. Correlated inputs, derived features, individual one-hot indicators and the tree-path reference can influence how credit is distributed. Class weighting affects the scores, and live calibration has not been established. The explanations provide no causal evidence.

The selected Stage 2 classifier remains **Default logistic** with its verified threshold of 0.13. The explanation booster supplies no deployment decisions.

Task 15 checks passed.

## Task 16 — Final model artefact

**Default logistic** won by highest unrounded mean training-fold average precision. The complete fitted `LogisticRegression` pipeline from Tasks 11 and 14 was saved with joblib compression level 3. Estimator settings: `{"C": 1.0, "class_weight": null, "dual": false, "fit_intercept": true, "intercept_scaling": 1, "l1_ratio": null, "max_iter": 100, "multi_class": "deprecated", "n_jobs": null, "penalty": "l2", "random_state": null, "solver": "lbfgs", "tol": 0.0001, "verbose": 0, "warm_start": false}`.

`models/cancel_pipeline.joblib` contains 3,489 bytes (0.003489 decimal MB). Strictly under 25,000,000 bytes: PASS.

SHA-256 of the published bytes: `0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0`. This fingerprint identifies this file. A different software environment can produce different serialized bytes.

The fitted steps are `features → preprocess → model`. The feature transformer retains frequencies for 240 restaurants from 9,568 original training orders. The linear preprocessor maps 19 engineered columns to 30 transformed features. Fitted class order is `[0, 1]`, with 1 meaning cancelled.

### Reload verification

|   Order ID |   Original P(cancelled=1) |   Reloaded P(cancelled=1) |   Absolute difference |   Original threshold flag |   Reloaded threshold flag |
|-----------:|--------------------------:|--------------------------:|----------------------:|--------------------------:|--------------------------:|
|     100376 |            0.019326141801 |            0.019326141801 |             0.000e+00 |                         0 |                         0 |
|     105045 |            0.198574255867 |            0.198574255867 |             0.000e+00 |                         1 |                         1 |
|     105272 |            0.011291289006 |            0.011291289006 |             0.000e+00 |                         0 |                         0 |
|     104708 |            0.007264876824 |            0.007264876824 |             0.000e+00 |                         0 |                         0 |
|     101619 |            0.526086707481 |            0.526086707481 |             0.000e+00 |                         1 |                         1 |

Maximum absolute difference across both probability columns: 0 for the first five orders and 0 for all 2,392 held-out orders (rtol=0, atol=1e-9). All threshold flags matched Task 14 exactly, including the five-order check. The shared rule also flagged a probability exactly equal to the cutoff.

At the loaded threshold 0.13, the reloaded model reproduced TN 2003, FP 232, FN 76 and TP 81. Cost was INR 12,600 in total and INR 5,267.56 per 1,000 orders. Held-out AP was 0.33446011, 5.096 times the no-skill prevalence of 0.06563545. This comparison supplies the AP reference for the later release gate.

### Inference and fitted preprocessing

Load the trusted pipeline and `models/cancel_threshold.json`. Supply the raw checkout fields `restaurant_id, order_ts, city, items, order_value_inr, distance_km, rider_load, weather, payment_mode, promo_used`. Identify class 1 in `classes_`, take its `predict_proba` column and apply `src.thresholds.cancellation_flags` with the JSON threshold. The production flag includes equality. The classifier’s `predict` method uses its default boundary.

Inference requires the importable `src/features.py` and its repository-relative `data/restaurants.csv` lookup. Use the embedded training counts for every request. The pipeline constructs features, imputes, scales and encodes them. The rider workload assumption from Task 10 applies. Calibration for live orders has not been independently validated.

The neural challenger can reuse `pipeline[:-1].transform(checkout_rows)`. The first five orders produced the same 5 × 30 matrix in fitted feature order before and after reload.

**Never load a model artefact from an untrusted source.** Joblib uses pickle-based serialization and can execute code while loading.

Task 16 checks passed. Part B Stage 2 verification is complete.

Part B Stage 3 remains pending.
