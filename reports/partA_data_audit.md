# Part A — Data Cleaning and Initial Audit

> **Status: incomplete.** This report currently covers only cleaning steps 1–4 and post-cleaning assertions.
> Train/test splitting, outlier flags, imputation, EDA, merges, NumPy analysis and hypothesis tests remain pending.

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

## Validation

All required post-cleaning plain-assert checks passed for this run.
