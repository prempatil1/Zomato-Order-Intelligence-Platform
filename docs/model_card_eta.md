# ETA model card

## Identity and use

The checkout estimator is the fitted Lasso in `models/eta_pipeline.joblib`, SHA-256 `82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189`. POST `/predict/eta` estimates delivery minutes. Use it for planning and customer guidance. Do not promise a deadline or grade couriers from this estimate.

## Evidence and method

The seed-2026 synthetic orders cover January–April 2026 in five Indian cities. Part A removed duplicates and impossible rows and made a cancellation-stratified random split (seed 42). The model uses 9,568 training orders. Evaluation covers 2,392 held-out orders, including cancellations under the synthetic target definition. A random split offers limited evidence about future traffic or other markets.

At checkout the pipeline uses restaurant ID for the static lookup and training frequency, timestamp, city, basket size and value, distance, current rider load, weather, payment mode and promotion. Confirm workload and weather availability at decision time. Actual preparation time, delivery duration, cancellation, refunds and customer/order keys cannot enter predictors. The restaurant preparation average must predate scoring.

Training-fold imputation, scaling and drop-first one-hot encoding produce 30 inputs from 19 engineered columns. Lasso with alpha 0.01778279410038923 won on cross-validation RMSE and was refitted on the training partition. The frozen pipeline retains the training frequencies.

## Held-out performance

Part B FINAL RMSE was 5.576768 minutes, MAE 4.143538 minutes and R² 0.857033. The release check reproduced a 62.19043884% RMSE reduction from the 14.7496240852-minute training-mean baseline on the same split.

| Distance | Orders | RMSE (minutes) |
|---|---:|---:|
| Up to 3 km | 950 | 4.3477 |
| Above 3 through 6 km | 866 | 4.9430 |
| Above 6 km | 485 | 5.9220 |
| Missing | 91 | 14.1678 |

Pune had the highest city RMSE at 6.2460 minutes. Missing distance is especially unreliable despite imputation. Avoid false precision and route disputed delays to support. These group errors provide no calibrated individual confidence. Linear extrapolation can fail on unfamiliar baskets, severe delays or new restaurants. Compare residuals by city and missingness on newly labelled orders to avoid systematically understating waits. Monitor missing inputs, drift, invalid outputs and tail latency.

## Reproduction

See the [ETA report](../reports/partB_eta_model.md), [experiment log](../experiments/experiment_log.csv) and [README](../README.md). Use `python -m mlops.pipeline_gates` for frozen checks and `python -m scripts.partB_eta` only in a separate training workspace.
