# Part C — Customer intelligence

## Task 1 — Customer segmentation

Compare behavioural groupings of all 1,800 rows in `data/customers.csv` (SHA-256 `0ad46ab8b1cbec815445540cad537edf873f3505e3a3808765f895a40fe04a14`). This descriptive analysis uses the full customer panel. The order-level predictive split is separate.

### Input validation and standardisation

The input had 1,800 unique, non-missing customer IDs. The four features below were numeric, finite, complete and nonconstant. Monthly orders and average basket value were nonnegative, and the two shares were in [0, 1]. IDs tracked file order through assignment. City and identifiers were excluded from all distances.

StandardScaler produced a 1,800 × 4 matrix by subtracting each fitted mean and dividing by the population standard deviation. Thus a one-standard-deviation change has the same scale for rupee values, order counts and shares. Original measurements were retained in customer order for later profiling.

| Feature             |    Fitted mean |   Fitted scale |   Standardised mean |   Standardised population SD |
|:--------------------|---------------:|---------------:|--------------------:|-----------------------------:|
| monthly_orders      |   5.488694444  |   2.900843118  |    -3.365209346e-16 |                            1 |
| avg_order_value_inr | 397.9288222    | 142.9642997    |    -3.059281223e-16 |                            1 |
| promo_share         |   0.2306333333 |   0.1711235389 |     1.184237893e-17 |                            1 |
| late_night_share    |   0.1344388889 |   0.138000067  |    -1.687538997e-16 |                            1 |

### K-Means and distance checks

Each K used the same matrix, k-means++ initialization, 10 starts, seed 42, Lloyd's algorithm, 300 maximum iterations and tolerance 0.0001. WCSS is the sum over customers of squared Euclidean distances to their assigned centroids. The independent sum agreed with fitted inertia (maximum absolute difference 1.137e-13, rtol=1e-10, atol=1e-9). Each fit assigned every customer once, with K nonempty groups and finite centroids.

The Dunn numerator is the smallest distance between customers in different clusters. The denominator is the largest distance between two distinct customers in the same cluster. Both use ordinary Euclidean distance on the standardised features. A singleton has diameter zero. A zero numerator is valid, while a zero maximum diameter leaves the ratio undefined.

For the synthetic groups {0, 2} and {7, 10}, the measured separation was 5, the maximum diameter was 3 and Dunn was 1.66666667. Swapping label names gave identical results.

| K   | WCSS          | Manual WCSS   | Decrease      | Decrease (%)   | Min inter   | Max diameter   | Dunn       | Elbow gap   |
|:----|:--------------|:--------------|:--------------|:---------------|:------------|:---------------|:-----------|:------------|
| 2   | 3587.04251902 | 3587.04251902 | N/A           | N/A            | 1.02762045  | 5.90424524     | 0.17404772 | 0.00000000  |
| 3   | 900.64264658  | 900.64264658  | 2686.39987244 | 74.89177667    | 1.02762045  | 3.07502777     | 0.33418249 | 0.72005370  |
| 4   | 811.79050209  | 811.79050209  | 88.85214449   | 9.86541608     | 0.03333982  | 3.07502777     | 0.01084212 | 0.55048429  |
| 5   | 741.75132606  | 741.75132606  | 70.03917603   | 8.62774027     | 0.03333982  | 2.42125405     | 0.01376965 | 0.37447171  |
| 6   | 702.14866442  | 702.14866442  | 39.60266164   | 5.33907527     | 0.06819559  | 2.42125405     | 0.02816540 | 0.18803506  |
| 7   | 667.21307569  | 667.21307569  | 34.93558873   | 4.97552591     | 0.06819559  | 2.42125405     | 0.02816540 | 0.00000000  |

Decreases compare consecutive tested K values. K=2 has no preceding fit. Selection uses full precision.

### Elbow and selected K

For equally spaced K, the elbow score is the vertical distance from the straight line between the endpoint WCSS values down to the observed WCSS, divided by the observed WCSS span. The largest interior gap was 0.720054 at K=3.

The comparison band was fixed at 0.05 of the WCSS span. If the peak does not exceed that margin, all six choices are eligible. Otherwise, interior choices within that margin of the peak are eligible. The highest unrounded Dunn among them wins, with smaller K breaking an exact Dunn tie.

Eligible K: 3. **Selected K=3**, with WCSS 900.642647 and Dunn 0.33418249.

Moving from K=2 to 3 reduced WCSS by 2686.399872 (74.89%).

Moving on to K=4 gave a further signed reduction of 88.852144 (9.87%).

The selected solution also attains the highest Dunn index in the six fits.

### Limitations and status

WCSS rewards additional centroids. The elbow depends on the tested range and the stated margin. Dunn depends on two extreme point pairs and can be sensitive to overlapping groups or outliers. These synthetic customers describe one panel; segment stability on new customers is unverified.

Task 1 runtime checks passed. The selected fit is used in Task 2.

## Task 2 — Segment profiles and dimensionality reduction

The profiles cover the same 1,800 customers and K=3 fit as Task 1. Customer IDs link each original measurement to its assigned group. City and customer ID play no part in the profiles or PCA.

### Segment profiles and proposed actions

Each feature column gives its group mean. Basket values are in INR, monthly orders are counts per month, and promotion and late-night shares are fractions from 0 to 1.

|   cluster |   Customers |   Panel (%) |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share | Segment                         | Evidence                                                                                                            | Proposed pilot                                |
|----------:|------------:|------------:|-----------------:|----------------------:|--------------:|-------------------:|:--------------------------------|:--------------------------------------------------------------------------------------------------------------------|:----------------------------------------------|
|         0 |         338 |   18.777778 |         5.075976 |            647.267929 |      0.150118 |           0.401598 | Mid-frequency late-night buyers | 5.08 orders/month vs panel 5.49 (rank 2/3, low to high). late_night_share 0.4016 vs panel 0.1344 (+1.94 SD).        | Pilot extended availability at night.         |
|         1 |         842 |   46.777778 |         3.063040 |            280.618480 |      0.100843 |           0.054454 | Occasional small-basket buyers  | 3.06 orders/month vs panel 5.49 (rank 1/3, low to high). avg_order_value_inr 280.6185 vs panel 397.9288 (-0.82 SD). | Test a low-priced side dish at checkout.      |
|         2 |         620 |   34.444444 |         9.007887 |            421.313806 |      0.450790 |           0.097419 | Frequent promotion users        | 9.01 orders/month vs panel 5.49 (rank 3/3, low to high). promo_share 0.4508 vs panel 0.2306 (+1.29 SD).             | Test a targeted voucher with a holdout group. |

The following means across all customers provide a common reference for the three groups.

|   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share |
|-----------------:|----------------------:|--------------:|-------------------:|
|         5.488694 |            397.928822 |      0.230633 |           0.134439 |

The first part of each name ranks the groups by mean monthly orders. The second uses the largest absolute difference from the panel mean among basket value, promotion share and late-night share, measured in panel standard deviations. Its sign indicates the direction. Tied frequency ranks or a gap below 0.05 standard deviations between the two strongest descriptors are flagged for review. Each action is a proposed pilot whose effect needs testing.

### Principal components

Full singular value decomposition of the four standardised customer features gives four perpendicular directions ordered by variance. Each ratio is the fraction of total variance along that direction. The cumulative column adds these fractions in order.

| Component   |   Variance ratio |   Variance (%) |   Cumulative (%) |
|:------------|-----------------:|---------------:|-----------------:|
| PC1         |       0.53410529 |    53.41052932 |      53.41052932 |
| PC2         |       0.40457350 |    40.45734959 |      93.86787891 |
| PC3         |       0.03369914 |     3.36991432 |      97.23779324 |
| PC4         |       0.02762207 |     2.76220676 |     100.00000000 |

PC1 and PC2 together retain 93.867879% of variance. The first cumulative ratio to reach 0.95 at full precision occurs at **3 component(s)**.

### Centroids in the first two components

The fitted PCA projects the three standardised K-Means centroids onto the same axes as the customers. The assignments come from the original four-dimensional fit. Equivalent PCA implementations can reverse an axis sign for every point while preserving the geometry.

|   cluster | Segment                         |         PC1 |         PC2 |
|----------:|:--------------------------------|------------:|------------:|
|         0 | Mid-frequency late-night buyers |  1.43395987 |  2.23046275 |
|         1 | Occasional small-basket buyers  | -1.51057806 |  0.03980723 |
|         2 | Frequent promotion users        |  1.26972305 | -1.27002273 |

### Runtime checks

The selected K, WCSS, Dunn index and both adjacent WCSS reductions matched the verified Task 1 checkpoint (absolute tolerance 1e-7 for the metrics). The 3 nonempty groups accounted for 1,800 customers and 100.00000000% of the panel. All group means were finite, and their customer-count-weighted averages reproduced the panel means. The largest absolute difference between a fitted centroid in original units and its assigned group mean was 1.110e-16 (absolute tolerance 1e-8 for both mean checks).

The input and score matrices each had 1,800 rows and four columns with matching customer IDs. Scores, fitted PCA quantities and all three pairs of centroid coordinates were finite. The component vectors were orthonormal and the four nonnegative variance ratios summed to one (absolute tolerance 1e-10). The variance ordering and 95% crossing checks passed. The largest absolute difference between a projected centroid coordinate and the corresponding mean customer score was 6.661e-16 (absolute tolerance 1e-8). Source data and protected Part A/B artefacts retained their pre-run SHA-256 hashes.

### PCA limitation

PCA favours linear combinations with high variance, which can give little weight to a behaviour that matters for marketing or separates two groups. A two-component view can therefore hide differences in promotion use or late-night ordering that the four-feature segmentation retains.

Task 2 numerical checks passed. The segment names and proposed actions passed technical review.

## Task 3 — Anomaly detection, three methods

The descriptive analysis covers 11,960 unique cleaned orders from the original 9,568-row training and 2,392-row test partitions. It fills missing values on a separate copy using the full-precision median of each feature across both partitions. Part B continues to use its separate, training-only preprocessing. Order IDs align predictions for evaluation. The five rows below identify all detector inputs.

| Feature         |   Missing before |   Median |   Missing after |
|:----------------|-----------------:|---------:|----------------:|
| items           |                0 |     4    |               0 |
| order_value_inr |                0 |   710    |               0 |
| distance_km     |              479 |     3.55 |               0 |
| prep_time_min   |              360 |    18.2  |               0 |
| rider_load      |              359 |     2    |               0 |

All observed inputs survived imputation unchanged, including extreme baskets. The resulting matrix contained only finite values.

### Basket thresholds

The z-score subtracts the mean (INR 1019.227759) and divides by the population standard deviation (INR 2721.371324, ddof=0). Absolute scores above 3 are flagged. The corresponding boundaries were INR -7144.886212 and INR 9183.341730.

Linear interpolation gave Q1 of INR 405.000000 and Q3 of INR 1064.000000. Their difference, the IQR, was INR 659.000000. The fences extend 1.5 IQRs below Q1 and above Q3, to INR -583.500000 and INR 2052.500000. Both rules use unrounded statistics and retain every observation. Boundary probes confirmed that exact endpoints are unflagged and the next representable values outside are flagged.

### Isolation Forest

One forest used 100 trees, contamination 0.01, random_state=42 and n_jobs=2. All other settings used library defaults, including max_samples='auto' (up to 256 orders per tree), max_features=1.0 and bootstrap=False. Random tree splits choose a threshold within a single feature's observed range, so the five features can be used in their original units. The forest flagged 120 orders (1.003344%). The fitted cutoff and score ties determine the realised fraction. Predictions of −1 agreed with negative decision scores, and +1 denoted all remaining orders.

### Ground-truth coverage and comparison

The truth file contained 120 distinct injected order IDs. Of these, 120 were present among the cleaned orders (prevalence 1.003344%). Cleaning excluded 0 injected IDs. Recall uses only the injections present in this evaluation universe.

| Method           |      Flagged |           TP |          FP |         FN |             TN |   Precision |     Recall |         F1 |
|:-----------------|-------------:|-------------:|------------:|-----------:|---------------:|------------:|-----------:|-----------:|
| Z-score          | 120.00000000 | 120.00000000 |  0.00000000 | 0.00000000 | 11840.00000000 |  1.00000000 | 1.00000000 | 1.00000000 |
| IQR              | 156.00000000 | 120.00000000 | 36.00000000 | 0.00000000 | 11804.00000000 |  0.76923077 | 1.00000000 | 0.86956522 |
| Isolation Forest | 120.00000000 | 117.00000000 |  3.00000000 | 3.00000000 | 11837.00000000 |  0.97500000 | 0.97500000 | 0.97500000 |

Precision is TP/(TP+FP), recall is TP/(TP+FN) and F1 is 2TP/(2TP+FP+FN). A zero denominator yields zero. Every confusion table reconciled with the order count, positive count and flagged count. All three rates agreed with scikit-learn within absolute tolerance 1e-12 and zero relative tolerance. A separate reordered-ID example reproduced its known confusion counts and rates.

Highest number of injections detected: Z-score, IQR (120 of 120). Fewest flags on unlabelled orders: Z-score (0). These outcomes measure detection of synthetic abnormal baskets. An unlabelled order is a benchmark negative. The benchmark provides no independent verification of real-world fraud or normal behaviour.

Task 3 numerical checks passed.

## Task 4 — Sensitivity and limits

All three prespecified settings used the same 11,960 orders, imputation and five features. Each forest used 100 trees, seed 42 and two workers. The 0.01 predictions also supply Task 3. Each fitted cutoff determines the realised flagged proportion.

|   Contamination |      Flagged |   Flagged proportion |           TP |           FP |          FN |             TN |   Precision |     Recall |         F1 |
|----------------:|-------------:|---------------------:|-------------:|-------------:|------------:|---------------:|------------:|-----------:|-----------:|
|      0.00500000 |  60.00000000 |           0.00501672 |  60.00000000 |   0.00000000 | 60.00000000 | 11840.00000000 |  1.00000000 | 0.50000000 | 0.66666667 |
|      0.01000000 | 120.00000000 |           0.01003344 | 117.00000000 |   3.00000000 |  3.00000000 | 11837.00000000 |  0.97500000 | 0.97500000 | 0.97500000 |
|      0.02000000 | 240.00000000 |           0.02006689 | 120.00000000 | 120.00000000 |  0.00000000 | 11720.00000000 |  0.50000000 | 1.00000000 | 0.66666667 |

From 0.005 to 0.01, true detections changed by +57 and false alarms by +3. Recall moved from 0.5000 to 0.9750 and precision from 1.0000 to 0.9750. The higher setting dropped 0 previously flagged orders (nested for this pair).

From 0.01 to 0.02, true detections changed by +3 and false alarms by +117. Recall moved from 0.9750 to 1.0000 and precision from 0.9750 to 0.5000. The higher setting dropped 0 previously flagged orders (nested for this pair).

Highest measured forest F1 was 0.97500000 at contamination 0.01. On the same orders, z-score F1 was 1.00000000 and IQR F1 was 0.86956522. Repeated scoring on this synthetic benchmark provides no independent estimate of performance on future orders.

### Part A skewness and masking

Across 9,568 imputed training orders, pandas Series.skew() gave adjusted sample skewness 10.57780076 for basket value and 0.66719356 after the natural log. The raw distribution has a strong right tail. Symmetric z-score limits can fit such data poorly. Many large baskets can raise the mean and standard deviation, moving the upper cutoff outward (here INR 9183.341730) and masking less extreme anomalies. The z-score rule missed 0 labelled injections. This benchmark cannot establish whether less extreme, unlabelled anomalies were masked.

### Deployment recommendation and limitations

Current evidence SHA-256: `34288a786955f1cba8a327ae2e3dd60a9a1eb32ae60cc6224e1bfbe31e34aabe`.

<!-- task4-review reviewed 34288a786955f1cba8a327ae2e3dd60a9a1eb32ae60cc6224e1bfbe31e34aabe -->
I recommend the Z-score rule as the initial detector for this synthetic basket-anomaly scenario. It identified all 120 injected anomalies without false positives (F1 = 1.00), outperforming IQR (0.8696) and Isolation Forest at its best contamination of 0.01 (0.975). However, Z-scores can fail on strongly skewed distributions or when numerous extreme observations inflate the mean and standard deviation, masking less extreme anomalies. Part A confirms strong positive skewness of 10.5778, reduced to 0.667194 after log transformation. The injected anomaly prevalence of approximately 1% and zero missed injections do not establish masking, but cannot exclude it for unlabelled anomalies. Before production deployment, validate on representative new orders and retain Isolation Forest as a multivariate challenger.

*AI-use disclosure. This recommendation was drafted with AI assistance and reviewed by the student.*
<!-- end-task4-review -->

Reviewed recommendation retained.

## Task 5 — Item-based collaborative filtering

The independent rating panel has 3,000 declared users and 80 restaurants. Of 240,000 possible pairs, 19,694 had unique observed ratings (range 1–5) and 220,306 were unrated. Density was 8.205833%. Sparsity, one minus density, was **91.794167%**. The denominator includes users with no ratings. Ratings were never joined to the customer panel.

### Rating-level holdout

The split shuffled rating rows in their original CSV order with test_size=0.20 and seed 42. The two disjoint sets of user-restaurant pairs reconstructed every input rating exactly.

| Partition   |   Ratings |   Users represented |   Restaurants represented |
|:------------|----------:|--------------------:|--------------------------:|
| Full panel  |     19694 |                2996 |                        80 |
| Training    |     15755 |                2991 |                        80 |
| Test        |      3939 |                2170 |                        80 |

The test set contained 5 users absent from training (10 ratings) and 0 restaurants absent from training (0 ratings). The global training mean was 2.93843224.

### How the scores were calculated

Each observed training rating was centred by subtracting that user's mean across observed training ratings. Unrated entries became zero after centering. A separate observation mask keeps a rating equal to the user's mean eligible. Cosine similarity divides the dot product of two centred restaurant columns by the product of their lengths. A zero-length column has zero similarity.

For each target, exclude the target itself and retain up to ten previously rated restaurants with strictly positive similarity. Sort by full-precision similarity descending, then smaller restaurant ID. Add the weighted sum of their centred ratings divided by the sum of absolute weights to the user's fitting mean. With no eligible neighbours use that mean. With no fitting ratings use the global fitting mean. Evaluation uses full-precision, unclipped predictions.

The independent examples passed for observed-only centering, the hand-calculated cosine and weighted score, neighbour eligibility, both fallbacks, zero norms, the ten-neighbour limit, both tie-break rules and exclusion of rated items. Numerical checks used absolute tolerance 1e-12 and zero relative tolerance. Matrix checks covered symmetry, diagonal values and cosine bounds.

### Held-out rating error

| Predictor   |       RMSE |    Minimum |    Maximum |   Outside 1–5 |
|:------------|-----------:|-----------:|-----------:|--------------:|
| Global mean | 1.17510476 | 2.93843224 | 2.93843224 |    0.00000000 |
| Item-based  | 1.00545019 | 1.00000000 | 5.00000000 |    3.00000000 |

RMSE is in rating points. The baseline minus item-based difference was 0.16965457 points (14.4374% relative to baseline). Manual RMSE agreed with scikit-learn. Positive neighbours supplied 3,356 predictions, the user mean supplied 573, and the global mean supplied 10.

The item-based predictor had lower error. Even with 91.79% of pairs unrated, 85.20% of held-out pairs had a usable neighbour. Those overlaps allow predictions to reflect a user's relative likes and dislikes, which a single global rating cannot express.

The assignment gives a global RMSE near 1.175 (observed difference +0.000105) and item RMSE near 1.0. The expected item range 0.85–1.05 and improvement over baseline were met.

### Recommendations after the full-panel refit

After RMSE evaluation, a separate fit recomputed means and similarities from every rating. Every previously rated restaurant, including those rated in the test split, was excluded. All remaining scores were ranked after rounding to six decimals, with smaller IDs first on a tie.

#### User 1

|   user_id |   Rated |   Eligible |   User_mean |   Rank |   restaurant_id |    Score |   Neighbours | Method              |
|----------:|--------:|-----------:|------------:|-------:|----------------:|---------:|-------------:|:--------------------|
|         1 |       7 |         73 |    2.142857 |      1 |              71 | 2.469076 |            5 | Positive neighbours |
|         1 |       7 |         73 |    2.142857 |      2 |              58 | 2.343936 |            5 | Positive neighbours |
|         1 |       7 |         73 |    2.142857 |      3 |              56 | 2.288605 |            5 | Positive neighbours |
|         1 |       7 |         73 |    2.142857 |      4 |              46 | 2.282392 |            5 | Positive neighbours |
|         1 |       7 |         73 |    2.142857 |      5 |               6 | 2.278685 |            5 | Positive neighbours |

Ordered IDs match the assignment.

#### User 2

|   user_id |   Rated |   Eligible |   User_mean |   Rank |   restaurant_id |    Score |   Neighbours | Method              |
|----------:|--------:|-----------:|------------:|-------:|----------------:|---------:|-------------:|:--------------------|
|         2 |       6 |         74 |    3.000000 |      1 |              42 | 4.781524 |            2 | Positive neighbours |
|         2 |       6 |         74 |    3.000000 |      2 |              68 | 4.723649 |            2 | Positive neighbours |
|         2 |       6 |         74 |    3.000000 |      3 |              10 | 4.698831 |            2 | Positive neighbours |
|         2 |       6 |         74 |    3.000000 |      4 |               8 | 4.680101 |            2 | Positive neighbours |
|         2 |       6 |         74 |    3.000000 |      5 |              59 | 4.644614 |            2 | Positive neighbours |

Ordered IDs match the assignment.

#### User 3

|   user_id |   Rated |   Eligible |   User_mean |   Rank |   restaurant_id |    Score |   Neighbours | Method              |
|----------:|--------:|-----------:|------------:|-------:|----------------:|---------:|-------------:|:--------------------|
|         3 |       3 |         77 |    2.666667 |      1 |               1 | 4.000000 |            1 | Positive neighbours |
|         3 |       3 |         77 |    2.666667 |      2 |              11 | 4.000000 |            1 | Positive neighbours |
|         3 |       3 |         77 |    2.666667 |      3 |              12 | 4.000000 |            1 | Positive neighbours |
|         3 |       3 |         77 |    2.666667 |      4 |              13 | 4.000000 |            1 | Positive neighbours |
|         3 |       3 |         77 |    2.666667 |      5 |              14 | 4.000000 |            1 | Positive neighbours |

Ordered IDs match the assignment.

User 3's complete observed rating history:

|   restaurant_id |   rating |
|----------------:|---------:|
|               2 |        2 |
|              28 |        4 |
|              39 |        2 |

The 3 ratings sum to 8. Their arithmetic mean (8/3) agrees with the fitted user mean within 1e-12. User 3's observed mean (2.666667) differs from the stated reference mean (4.0). All five predicted scores match the reference value 4.000000: True. Each prediction uses one positive neighbour. Its similarity cancels from the weighted average, so adding the user's mean back to that neighbour's centred rating gives the neighbour's original rating.

Sparse histories limit neighbour coverage, and a cold-start user receives the same global score for every restaurant. These synthetic preferences and rating errors cannot establish whether customers would choose or enjoy a recommended restaurant.
