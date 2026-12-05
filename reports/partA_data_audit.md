# Part A — Data Cleaning and Initial Audit

> **Status: completed and locally verified.** This report covers cleaning, validation, preprocessing, merging, aggregation, NumPy vectorisation, exploratory analysis and statistical tests. Broader project and fresh-clone submission checks remain pending.

## Cleaning audit (actual computed results)

| stage                                  |   row_count |   missing_cells |
|:---------------------------------------|------------:|----------------:|
| Before cleaning                        |       12400 |            1245 |
| After step 1: remove exact duplicates  |       12000 |            1200 |
| After step 2: standardise strings      |       12000 |            1440 |
| After step 3: correct types            |       12000 |            1440 |
| After step 4: remove impossible values |       11960 |            1437 |

## Reference comparison

The official reference values below are comparison targets only; the audit table above is calculated from the local raw file.

| stage                                  |   row_count |   missing_cells |   official_reference_rows |   official_reference_missing_cells | matches_reference   |
|:---------------------------------------|------------:|----------------:|--------------------------:|-----------------------------------:|:--------------------|
| Before cleaning                        |       12400 |            1245 |                     12400 |                               1245 | True                |
| After step 1: remove exact duplicates  |       12000 |            1200 |                     12000 |                               1200 | True                |
| After step 2: standardise strings      |       12000 |            1440 |                     12000 |                               1440 | True                |
| After step 3: correct types            |       12000 |            1440 |                     12000 |                               1440 | True                |
| After step 4: remove impossible values |       11960 |            1437 |                     11960 |                               1437 | True                |

## Cleaning and preprocessing audit

Outlier flags preserve every row and basket value. Missing-cell totals cover distance, preparation time, rider load and weather.

| stage                                  | subset                 |   row_count |   missing_cells |
|:---------------------------------------|:-----------------------|------------:|----------------:|
| Before cleaning                        | All orders (pre-split) |       12400 |            1245 |
| After step 1: remove exact duplicates  | All orders (pre-split) |       12000 |            1200 |
| After step 2: standardise strings      | All orders (pre-split) |       12000 |            1440 |
| After step 3: correct types            | All orders (pre-split) |       12000 |            1440 |
| After step 4: remove impossible values | All orders (pre-split) |       11960 |            1437 |
| After IQR outlier flagging             | Training               |        9568 |            1148 |
| After IQR outlier flagging             | Test                   |        2392 |             289 |
| After training-only imputation         | Training               |        9568 |               0 |
| After training-only imputation         | Test                   |        2392 |               0 |

## Stratified train-test split

The split uses `test_size=0.2`, `random_state=42` and `stratify=cleaned_orders["cancelled"]`. Order-ID overlap and row-conservation assertions passed before preprocessing.

| subset             |   rows |   cancelled_orders |   cancellation_rate |
|:-------------------|-------:|-------------------:|--------------------:|
| All cleaned orders |  11960 |                783 |           0.0654682 |
| Training           |   9568 |                626 |           0.0654264 |
| Test               |   2392 |                157 |           0.0656355 |

## IQR outlier flagging

All quartiles and fences are calculated from training `order_value_inr` only, then applied unchanged to both subsets.

| source_subset   |   q1 |   q3 |   iqr |   lower_fence |   upper_fence |
|:----------------|-----:|-----:|------:|--------------:|--------------:|
| Training only   |  404 | 1066 |   662 |          -589 |          2059 |

| subset   |   outlier_count |
|:---------|----------------:|
| Training |             124 |
| Test     |              30 |

## Training-only imputation

Numeric medians and the weather mode are calculated from training data only and applied to both subsets. Assertions confirm no missing values remain and that row counts, IDs, targets, flags and originally non-missing values are unchanged.

| column        | training_derived_value   |
|:--------------|:-------------------------|
| distance_km   | 3.56                     |
| prep_time_min | 18.2                     |
| rider_load    | 2.0                      |
| weather       | clear                    |

| subset   |   missing_cells_before_imputation |   missing_cells_after_imputation |
|:---------|----------------------------------:|---------------------------------:|
| Training |                              1148 |                                0 |
| Test     |                               289 |                                0 |

## Merge verification

Both joins are left joins with `validate="many_to_one"`. The customer city is excluded before its join so the order city remains the analysis city.

|   input_training_rows |   rows_after_restaurant_merge |   rows_after_customer_merge |   restaurant_left_only_rows |   customer_left_only_rows | order_ids_unique   | order_city_preserved   |
|----------------------:|------------------------------:|----------------------------:|----------------------------:|--------------------------:|:-------------------|:-----------------------|
|                  9568 |                          9568 |                        9568 |                           0 |                         0 | True               | True                   |

## Pandas city-and-weather aggregation

`cancellation_rate` is a proportion between 0 and 1, not a percentage.

| city      | weather    |   mean_delivery_time_min |   order_count |   cancellation_rate |
|:----------|:-----------|-------------------------:|--------------:|--------------------:|
| Bengaluru | clear      |                  51.683  |          1332 |           0.0593093 |
| Bengaluru | rain       |                  57.9879 |           420 |           0.052381  |
| Bengaluru | heavy_rain |                  65.6164 |           140 |           0.164286  |
| Mumbai    | clear      |                  51.4955 |          1502 |           0.0732357 |
| Mumbai    | rain       |                  58.1499 |           431 |           0.0742459 |
| Mumbai    | heavy_rain |                  64.6113 |           186 |           0.134409  |
| Delhi     | clear      |                  51.3877 |          1304 |           0.0521472 |
| Delhi     | rain       |                  57.2132 |           409 |           0.0464548 |
| Delhi     | heavy_rain |                  64.7141 |           149 |           0.134228  |
| Hyderabad | clear      |                  51.418  |          1249 |           0.0568455 |
| Hyderabad | rain       |                  56.6504 |           365 |           0.0630137 |
| Hyderabad | heavy_rain |                  65.8387 |           119 |           0.117647  |
| Pune      | clear      |                  51.6214 |          1372 |           0.0510204 |
| Pune      | rain       |                  57.2152 |           428 |           0.0560748 |
| Pune      | heavy_rain |                  67.6938 |           162 |           0.160494  |

## Pandas percentage of deliveries above 60 minutes

`delivery_above_60_percentage` is a percentage: orders strictly above 60 minutes divided by total orders in that city, multiplied by 100.

| city      |   orders_above_60 |   city_order_count |   delivery_above_60_percentage |
|:----------|------------------:|-------------------:|-------------------------------:|
| Bengaluru |               573 |               1892 |                        30.2854 |
| Mumbai    |               638 |               2119 |                        30.1085 |
| Delhi     |               572 |               1862 |                        30.7197 |
| Hyderabad |               506 |               1733 |                        29.1979 |
| Pune      |               589 |               1962 |                        30.0204 |

## NumPy vectorised results

| city      |   orders_above_60 |   city_order_count |   delivery_above_60_percentage |
|:----------|------------------:|-------------------:|-------------------------------:|
| Bengaluru |               573 |               1892 |                        30.2854 |
| Mumbai    |               638 |               2119 |                        30.1085 |
| Delhi     |               572 |               1862 |                        30.7197 |
| Hyderabad |               506 |               1733 |                        29.1979 |
| Pune      |               589 |               1962 |                        30.0204 |

| city      |   clear |    rain |   heavy_rain |
|:----------|--------:|--------:|-------------:|
| Bengaluru | 51.683  | 57.9879 |      65.6164 |
| Mumbai    | 51.4955 | 58.1499 |      64.6113 |
| Delhi     | 51.3877 | 57.2132 |      64.7141 |
| Hyderabad | 51.418  | 56.6504 |      65.8387 |
| Pune      | 51.6214 | 57.2152 |      67.6938 |

## Pandas and NumPy numerical agreement

Both comparisons use `atol=1e-6` and `rtol=0`.

| comparison                                |   maximum_absolute_difference |
|:------------------------------------------|------------------------------:|
| Per-city percentage above 60 minutes      |                   0           |
| City-by-weather mean delivery-time matrix |                   1.42109e-14 |

## Exploratory data analysis methodology

Skewness and Pearson correlations below use only the imputed training dataset. Natural logs are calculated in temporary Series and do not overwrite stored columns. The data-quality table separately audits raw/intermediate defects with de-duplicated rows so its affected-row counts are not training EDA statistics.
This is a synthetic capstone dataset. Its descriptive and inferential results document the generated data only and must not be presented as evidence about real customers, restaurants or Zomato operations.

## Skewness and natural-log transformation

Skewness is reported as computed. This automated report does not claim that a log transformation improves skewness unless a later student interpretation is supported by these values.

| feature           |   original_skewness |   natural_log_skewness |
|:------------------|--------------------:|-----------------------:|
| delivery_time_min |             0.71726 |             -0.0892038 |
| order_value_inr   |            10.5778  |              0.667194  |

## Strongest Pearson correlations with delivery time

Features are ranked by absolute coefficient, while `pearson_correlation` retains its signed direction. Correlation is descriptive: it neither proves causation nor establishes model suitability.

| feature       |   pearson_correlation |   absolute_correlation |
|:--------------|----------------------:|-----------------------:|
| distance_km   |              0.782005 |               0.782005 |
| prep_time_min |              0.370282 |               0.370282 |
| rider_load    |              0.19145  |               0.19145  |

## Correlation columns considered and excluded

Post-outcome fields, targets, identifiers and derived diagnostic fields are excluded from the correlation ranking. In particular, `refund_issued` is post-outcome and leaky for predictive modelling.

| column            | status     | rationale                                                             |
|:------------------|:-----------|:----------------------------------------------------------------------|
| items             | considered | Numeric order-time candidate evaluated descriptively.                 |
| order_value_inr   | considered | Numeric order-time candidate evaluated descriptively.                 |
| distance_km       | considered | Numeric order-time candidate evaluated descriptively.                 |
| prep_time_min     | considered | Numeric order-time candidate evaluated descriptively.                 |
| rider_load        | considered | Numeric order-time candidate evaluated descriptively.                 |
| promo_used        | considered | Numeric order-time candidate evaluated descriptively.                 |
| delivery_time_min | excluded   | ETA target being analysed; a target cannot be its own feature.        |
| order_id          | excluded   | Identifier, not an operational measurement.                           |
| customer_id       | excluded   | Identifier, not an operational measurement.                           |
| restaurant_id     | excluded   | Identifier, not an operational measurement.                           |
| order_ts          | excluded   | Timestamp text/datetime; excluded from the numeric Pearson ranking.   |
| city              | excluded   | Categorical city label; excluded from the numeric Pearson ranking.    |
| weather           | excluded   | Categorical weather label; excluded from the numeric Pearson ranking. |
| payment_mode      | excluded   | Categorical payment label; excluded from the numeric Pearson ranking. |
| cancelled         | excluded   | Post-order outcome label and a target in later classification.        |
| refund_issued     | excluded   | Recorded after the order outcome; explicitly post-outcome and leaky.  |
| is_value_outlier  | excluded   | Training-derived diagnostic flag, not an original order feature.      |

## Data-quality assessment

Timeliness uses the official 2026-01-01 through 2026-04-30 23:59 window and reference date `2026-12-05` for the future-timestamp check.

| dimension    | concrete_defect                                                                    |   affected_rows | relevant_cleaning_step                                                                                              | remaining_limitations                                                                |
|:-------------|:-----------------------------------------------------------------------------------|----------------:|:--------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------|
| Accuracy     | Zero-item orders or negative order distances.                                      |              40 | Step 4: remove impossible values.                                                                                   | Valid extreme baskets are intentionally retained for Part C anomaly analysis.        |
| Completeness | Missing numeric operational values or weather recorded as text NA.                 |            1382 | Step 2 converts text NA to missing; Task 4 training-only imputation fills remaining missing values after the split. | Cleaning step 2 standardises missingness; it does not fill missing values.           |
| Consistency  | Two timestamp formats, city spelling/case/space variants, or INR/comma value text. |            4408 | Step 2 standardises city text; Step 3 parses timestamps and converts currency text.                                 | The cleaned fields are standardised; future source variants still need validation.   |
| Timeliness   | Timestamp outside the official window or later than the reference date.            |               0 | Task 3 validation asserts the official timestamp window; no correction is applied.                                  | Reference date checked: 2026-12-05; no violation is expected when the count is zero. |

## Task 8 statistical-test summary

All Task 8 hypotheses, frequency tables, confidence interval, decisions and verification details are in the [statistical tests report](partA_statistical_tests.md). These tests use only `data/train_imputed.csv`; the held-out test set is not used.

| analysis                         | selected_test                   |     p_value | decision          |
|:---------------------------------|:--------------------------------|------------:|:------------------|
| Clear versus rain delivery time  | Two-sided Mann-Whitney U test   | 3.26992e-65 | Reject H0         |
| Delivery time across five cities | Kruskal-Wallis test             | 0.558898    | Fail to reject H0 |
| Payment mode and cancellation    | Chi-square test of independence | 2.91723e-39 | Reject H0         |

## Validation

All required post-cleaning, preprocessing, merge, aggregation, NumPy, Task 7 positivity/data-quality and Task 8 statistical-test assertions passed for this run.
