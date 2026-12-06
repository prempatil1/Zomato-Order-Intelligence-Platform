# Part B Stage 1 — Delivery-time regression

## Task 1 — Problem framing and mean baseline

Customers need a reliable delivery estimate when they place an order. This supervised regression task predicts the continuous target `delivery_time_min`, the actual delivery duration in minutes.

The baseline predicts the mean observed duration in the training split for every held-out order. Root mean squared error (RMSE) is the square root of the average squared difference between actual and predicted delivery times. It measures error in minutes and gives larger misses more weight.

| Measure | Value |
| --- | ---: |
| Training orders | 9,568 |
| Test orders | 2,392 |
| Training mean ETA (minutes) | 53.916607 |
| Baseline test RMSE (minutes) | 14.749624 |
| Maximum acceptable final test RMSE (minutes) | 10.324737 |

Success requires at least a 30% reduction in test RMSE on the same orders. The maximum acceptable final RMSE is 0.70 times the unrounded baseline RMSE. The test score is for reporting only. Model selection and tuning use training data exclusively.

## Task 2 — Feature engineering and leakage register

The checkout input consists of restaurant ID, order timestamp, city, item count, basket value, distance, current rider load, weather, payment mode and promotion use. The ETA assumes dispatch can supply the current workload snapshot and that payment and promotion choices are known at checkout. The original item count and basket value retain extreme baskets.

| Feature | Definition at prediction time |
| --- | --- |
| cuisine, rating, avg_prep_min, price_tier | Static restaurant attributes from a many-to-one left join. Average preparation time provides a historical proxy. Price tier is a single ordinal numeric feature. Unknown IDs retain missing lookup attributes for imputation. |
| hour, peak_hour | Local order hour and an indicator for hours 19 through 21 inclusive. |
| hour_sin, hour_cos | Sine and cosine of 2π × hour / 24 encode the daily cycle. |
| restaurant_frequency | Number of training orders for the restaurant, with zero for an unseen ID. |
| distance_rain_interaction | Distance in km multiplied by an indicator for rain or heavy rain. A missing distance or weather produces a missing interaction. |
| distance_band | Short through 3 km, medium above 3 through 6 km, long above 6 km. Missing distance retains a missing band. |

### Leakage register

| Excluded direct feature | Reason |
| --- | --- |
| order_id | Identifies an individual order. |
| customer_id | Customer identifier. |
| restaurant_id | Used only for the static lookup and training frequency. |
| order_ts | Used only to derive hour, peak status and cyclical time. |
| prep_time_min | Actual kitchen duration may become known only after checkout. The static restaurant average is available when the estimate is shown. |
| delivery_time_min | Observed regression target. |
| cancelled | Subsequent order outcome and cancellation-classification target. |
| refund_issued | Recorded after the outcome. |
| is_value_outlier (Part A addition) | Diagnostic flag excluded from the estimator allowlist. |

### Preprocessing and verification

The assignment permits counting restaurant IDs once across the full training partition before cross-validation because the counts use no target values. The pipeline carries that dictionary into each transformation, including validation and serving.

Both configurations impute numeric values with training medians and categorical values with training modes. The linear configuration standardises numeric columns and drops the first one-hot category per field. Keeping every dummy would make their sum equal the intercept column, preventing unique coefficient estimates. Trees retain every category and use unscaled numeric values. Both encoders ignore unknown categories.

Full-training fits here serve only to verify features and matrix rank. Later cross-validation must fit fresh imputers, scalers and encoders inside each training fold. Tasks 3–8 are pending.

Training rows before/after join: 9,568/9,568. Unmatched: 0. Frequency dictionary: 240 IDs, 9,568 orders.

Linear matrix: 9,568 rows × 30 features. All entries finite, including the 5 unseen-category checkout examples.

Linear rank including intercept: 31 (expected 31).

Tree matrix: 9,568 rows × 35 features. All entries finite, including the 5 unseen-category checkout examples.
