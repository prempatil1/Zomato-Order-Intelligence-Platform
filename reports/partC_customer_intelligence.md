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

Task 1 runtime checks passed. Tasks 2–5 remain pending.
