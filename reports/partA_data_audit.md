# Part A — Data Cleaning and Initial Audit

> **Status: incomplete.** This report covers cleaning steps 1–4, validation, the stratified split, IQR outlier flags and training-only imputation.
> Tasks 5–8 (merges, NumPy analysis, EDA and hypothesis tests) remain pending.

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

| stage                                  | subset             |   row_count |   missing_cells |
|:---------------------------------------|:-------------------|------------:|----------------:|
| Before cleaning                        | All cleaned orders |       12400 |            1245 |
| After step 1: remove exact duplicates  | All cleaned orders |       12000 |            1200 |
| After step 2: standardise strings      | All cleaned orders |       12000 |            1440 |
| After step 3: correct types            | All cleaned orders |       12000 |            1440 |
| After step 4: remove impossible values | All cleaned orders |       11960 |            1437 |
| After IQR outlier flagging             | Training           |        9568 |            1148 |
| After IQR outlier flagging             | Test               |        2392 |             289 |
| After training-only imputation         | Training           |        9568 |               0 |
| After training-only imputation         | Test               |        2392 |               0 |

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

## Validation

All required post-cleaning plain-assert checks and Task 4 split/imputation assertions passed for this run.
