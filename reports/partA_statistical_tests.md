# Part A — Statistical Hypothesis Tests and Confidence Interval

> **Status: completed and locally verified.** Broader project and fresh-clone submission checks remain pending.
> Every statistic below uses only `data/train_imputed.csv` (9,568 rows). The held-out test set is never read for Task 8.

## Methodology and scope

All hypothesis tests use alpha = 0.05. Shapiro-Wilk uses reproducible, without-replacement 500-row samples from clear and rain groups (`random_state=42`); the selected weather comparison and all other analyses use their stated full training groups. Failing to reject normality does not prove that a group is normal.
The data are synthetic. These results describe the generated training orders only; they do not establish real-world customer behaviour, operational effects or causation.

## 1. Weather normality checks and delivery-time comparison

### Shapiro-Wilk normality checks

| weather   |   sample_size | null_hypothesis                                                                 | alternative_hypothesis                                                              |   shapiro_w_statistic |           p_value |   alpha | decision   |
|:----------|--------------:|:--------------------------------------------------------------------------------|:------------------------------------------------------------------------------------|----------------------:|------------------:|--------:|:-----------|
| clear     |           500 | H0: sampled delivery_time_min values are consistent with a normal distribution. | H1: sampled delivery_time_min values are not consistent with a normal distribution. |        0.965823493156 | 2.17466748616e-09 |    0.05 | Reject H0  |
| rain      |           500 | H0: sampled delivery_time_min values are consistent with a normal distribution. | H1: sampled delivery_time_min values are not consistent with a normal distribution. |        0.982343811918 | 9.23173873697e-06 |    0.05 | Reject H0  |

### Full clear and rain descriptive statistics

| weather   |    n |          mean |   median |   standard_deviation |
|:----------|-----:|--------------:|---------:|---------------------:|
| clear     | 6759 | 51.5229027963 |     49.7 |        13.8556316478 |
| rain      | 2053 | 57.4686799805 |     55.5 |        14.2315270661 |

### Selected weather comparison

| comparison                | selected_test                 | selection_justification                                                                                                              | null_hypothesis                                                       | alternative_hypothesis                                          |   statistic |           p_value |   alpha | decision   | business_sentence                                                                                                                                           |
|:--------------------------|:------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------|:----------------------------------------------------------------|------------:|------------------:|--------:|:-----------|:------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Clear versus rain weather | Two-sided Mann-Whitney U test | At least one 500-row Shapiro-Wilk sample rejects normality at alpha=0.05; therefore the two-sided Mann-Whitney U comparison is used. | H0: clear- and rain-weather delivery-time distributions are the same. | H1: clear- and rain-weather delivery-time distributions differ. |     5216525 | 3.26991704454e-65 |    0.05 | Reject H0  | The data provide evidence that clear- and rain-weather delivery-time ranks or distributions differ; this is not, by itself, a direct test of mean equality. |

The data provide evidence that clear- and rain-weather delivery-time ranks or distributions differ; this is not, by itself, a direct test of mean equality.

A Type I error in this weather comparison would be concluding that clear and rain weather differ when the selected test's null hypothesis is actually true. A Type II error would be failing to detect a clear-versus-rain difference when such a difference truly exists.

## 2. City delivery-time comparison

The selection below follows the Task 8.1 normality evidence as required. Weather-group evidence does not independently establish normality in every city or equal city variances.
No post-hoc city comparison is run here; an omnibus result alone does not identify a specific city pair.

### Full five-city descriptive statistics

| city      |    n |          mean |   median |   standard_deviation |
|:----------|-----:|--------------:|---------:|---------------------:|
| Bengaluru | 1892 | 54.1136363636 |     52.4 |        14.3717050473 |
| Mumbai    | 2119 | 54.0002359604 |     51.9 |        14.7226350224 |
| Delhi     | 1862 | 53.7337271751 |     52   |        14.5451909681 |
| Hyderabad | 1733 | 53.510271206  |     51.5 |        14.4850615327 |
| Pune      | 1962 | 54.168756371  |     52.5 |        14.6363356984 |

### Selected city comparison

| comparison                       | selected_test       | selection_justification                                                                                                                                                                                 | null_hypothesis                                             | alternative_hypothesis                                    |     statistic |        p_value |   alpha | decision          | business_sentence                                                                                                                                          |
|:---------------------------------|:--------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------|:----------------------------------------------------------|--------------:|---------------:|--------:|:------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------|
| Delivery time across five cities | Kruskal-Wallis test | The Task 8.1 weather normality evidence argues against the parametric path, so the requested Kruskal-Wallis path is used. The result concerns ranks or distributions, not a direct test of equal means. | H0: the five city delivery-time distributions are the same. | H1: at least one city delivery-time distribution differs. | 2.99359157567 | 0.558898407036 |    0.05 | Fail to reject H0 | The data do not provide sufficient evidence that the five cities' delivery-time ranks or distributions differ; this is not a direct test of mean equality. |

The data do not provide sufficient evidence that the five cities' delivery-time ranks or distributions differ; this is not a direct test of mean equality.

## 3. Payment mode and cancellation

### Observed frequency table

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

### Expected frequency table under independence

| payment_mode   |              0 |              1 |
|:---------------|---------------:|---------------:|
| card           | 1810.26902174  | 126.730978261  |
| cod            | 1701.85848662  | 119.141513378  |
| upi            | 4577.54138796  | 320.45861204   |
| wallet         |  852.331103679 |  59.6688963211 |

| comparison                    | selected_test                   | null_hypothesis                                 | alternative_hypothesis                         |   chi_square_statistic |   degrees_of_freedom |           p_value |   alpha | decision   |   observed_total |   expected_total |   minimum_expected_frequency | all_expected_frequencies_at_least_5   | business_sentence                                                                                                                                         |
|:------------------------------|:--------------------------------|:------------------------------------------------|:-----------------------------------------------|-----------------------:|---------------------:|------------------:|--------:|:-----------|-----------------:|-----------------:|-----------------------------:|:--------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------|
| Payment mode and cancellation | Chi-square test of independence | H0: payment_mode and cancelled are independent. | H1: payment_mode and cancelled are associated. |          182.224911954 |                    3 | 2.91723251847e-39 |    0.05 | Reject H0  |             9568 |             9568 |                59.6688963211 | True                                  | The data provide evidence of an association between payment mode and cancellation; this association does not prove that payment mode causes cancellation. |

|   minimum_expected_frequency | all_expected_frequencies_at_least_5   | assessment                                       |
|-----------------------------:|:--------------------------------------|:-------------------------------------------------|
|                59.6688963211 | True                                  | The usual expected-frequency check is satisfied. |

The data provide evidence of an association between payment mode and cancellation; this association does not prove that payment mode causes cancellation. The chi-square test does not control for other factors, such as order value and customer behaviour, so an observed association alone cannot establish causation.

## 4. 95% confidence interval for mean delivery time

The interval is calculated exactly as x̄ ± 1.96 × s / √n, with sample standard deviation `ddof=1`.

| confidence_level   |    n |   mean_delivery_time_min |   sample_standard_deviation_ddof_1 |   standard_error |   critical_value |   margin_of_error |   lower_bound |   upper_bound |
|:-------------------|-----:|-------------------------:|-----------------------------------:|-----------------:|-----------------:|------------------:|--------------:|--------------:|
| 95%                | 9568 |            53.9166074415 |                      14.5574767996 |   0.148824873925 |             1.96 |    0.291696752894 | 53.6249106886 | 54.2083041944 |

If this sampling procedure were repeated many times, about 95% of intervals constructed this way would contain the fixed population mean delivery time. This interval does not contain 95% of individual deliveries and does not assign a 95% probability to the already-fixed population mean.

## Automated verification

|   training_rows |   normality_clear_sample_rows |   normality_rain_sample_rows | normality_clear_order_ids_unique   | normality_rain_order_ids_unique   | five_cities_present   |   observed_contingency_total | expected_contingency_total_matches_training_rows   | confidence_interval_valid   |
|----------------:|------------------------------:|-----------------------------:|:-----------------------------------|:----------------------------------|:----------------------|-----------------------------:|:---------------------------------------------------|:----------------------------|
|            9568 |                           500 |                          500 | True                               | True                              | True                  |                         9568 | True                                               | True                        |

The tables are automated numerical evidence. Any further business interpretation should remain the student's own analysis and must not turn association into causation.
