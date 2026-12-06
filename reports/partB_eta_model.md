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
