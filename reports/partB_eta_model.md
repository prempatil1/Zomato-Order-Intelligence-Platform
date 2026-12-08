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

Full-training fits here serve only to verify features and matrix rank. Later cross-validation must fit fresh imputers, scalers and encoders inside each training fold.

Training rows before/after join: 9,568/9,568. Unmatched: 0. Frequency dictionary: 240 IDs, 9,568 orders.

Linear matrix: 9,568 rows × 30 features. All entries finite, including the 5 unseen-category checkout examples.

Linear rank including intercept: 31 (expected 31).

Tree matrix: 9,568 rows × 35 features. All entries finite, including the 5 unseen-category checkout examples.

## Task 3 — Linear and distance-based models

Ordinary least squares fits an intercept and feature weights on all training orders by minimizing squared ETA errors. The table ranks weights by absolute magnitude. Interpretations hold the other transformed features fixed and describe model predictions.

| Transformed feature             |   Coefficient |   Magnitude | Interpretation                                                                                                 |
|:--------------------------------|--------------:|------------:|:---------------------------------------------------------------------------------------------------------------|
| categorical__weather_heavy_rain |     14.037571 |   14.037571 | Predicted ETA changes by +14.037571 minutes for weather = heavy_rain compared with the omitted category clear. |
| numeric__distance_km            |     11.253523 |   11.253523 | Predicted ETA changes by +11.253523 minutes for a one-training-standard-deviation increase in distance_km.     |
| categorical__weather_rain       |      5.978596 |    5.978596 | Predicted ETA changes by +5.978596 minutes for weather = rain compared with the omitted category clear.        |

KNN predicts by averaging the ETAs of the k nearest training orders. Scaling numeric features limits the influence of their measurement units on distance. Each candidate uses identical shuffled five-fold splits (seed 42). Each fold fits the complete pipeline on four folds and scores the fifth. The table averages the five validation RMSEs in minutes after reversing the sign of the scikit-learn scores.

|   k |   Mean CV RMSE (minutes) |
|----:|-------------------------:|
|   3 |                 8.310616 |
|   5 |                 7.831095 |
|   7 |                 7.661683 |
|   9 |                 7.570920 |
|  11 |                 7.532490 |
|  13 |                 7.528172 |
|  15 |                 7.528605 |
|  17 |                 7.528365 |
|  19 |                 7.541966 |
|  21 |                 7.556003 |
|  23 |                 7.573227 |
|  25 |                 7.585065 |
|  27 |                 7.612296 |
|  29 |                 7.633849 |
|  31 |                 7.650549 |

The lowest unrounded mean CV RMSE selects k = 13 (7.528172 minutes). Exact ties favour the smaller k. The selected KNN was refitted on the full training partition as a candidate.

## Task 4 — Regularisation

Alpha controls the penalty on coefficient size. Ridge penalises squared weights (L2). Lasso penalises absolute weights (L1). ElasticNet mixes both penalties with a fixed L1 ratio of 0.5 so the search varies only the overall strength.

Each family uses nine logarithmically spaced strengths from 0.0001 to 100. Every candidate uses the same five shuffled training folds (seed 42). Within each fold the complete pipeline fits preprocessing and regression on the training portion. The table gives validation RMSE in minutes for each fold, its arithmetic mean and the population standard deviation across folds.

| model      |             alpha |       fold_1 |       fold_2 |       fold_3 |       fold_4 |       fold_5 |    mean_rmse |     std_rmse |
|:-----------|------------------:|-------------:|-------------:|-------------:|-------------:|-------------:|-------------:|-------------:|
| Ridge      |   0.0001          |  5.423073217 |  5.70976877  |  5.380227784 |  5.183938435 |  5.402305443 |  5.41986273  | 0.1682826668 |
| Ridge      |   0.0005623413252 |  5.423072933 |  5.709768698 |  5.380227919 |  5.183938224 |  5.402305779 |  5.419862711 | 0.1682826867 |
| Ridge      |   0.00316227766   |  5.423071335 |  5.709768295 |  5.380228677 |  5.183937041 |  5.402307669 |  5.419862603 | 0.1682827983 |
| Ridge      |   0.0177827941    |  5.423062351 |  5.709766031 |  5.380232943 |  5.183930389 |  5.402318299 |  5.419862003 | 0.1682834262 |
| Ridge      |   0.1             |  5.42301196  |  5.709753415 |  5.380257027 |  5.183893119 |  5.402378148 |  5.419858734 | 0.168286961  |
| Ridge      |   0.5623413252    |  5.422732674 |  5.709686189 |  5.380395429 |  5.183687693 |  5.402716988 |  5.419843795 | 0.1683069603 |
| Ridge      |   3.16227766      |  5.421287926 |  5.709422396 |  5.381265017 |  5.182660619 |  5.404692316 |  5.419865655 | 0.1684230377 |
| Ridge      |  17.7827941       |  5.416626031 |  5.71103575  |  5.388625634 |  5.180399483 |  5.417643936 |  5.422866167 | 0.1691569842 |
| Ridge      | 100               |  5.446278241 |  5.7662398   |  5.465386736 |  5.222819988 |  5.512298521 |  5.482604657 | 0.1734559077 |
| Lasso      |   0.0001          |  5.422919873 |  5.709616073 |  5.380221815 |  5.183756154 |  5.402280886 |  5.41975896  | 0.1682813898 |
| Lasso      |   0.0005623413252 |  5.422228397 |  5.708926147 |  5.380206735 |  5.182941379 |  5.402144342 |  5.4192894   | 0.1682735139 |
| Lasso      |   0.00316227766   |  5.418973329 |  5.706253733 |  5.380114735 |  5.180038233 |  5.401617038 |  5.417399414 | 0.1681777964 |
| Lasso      |   0.0177827941    |  5.410409121 |  5.704519615 |  5.383990598 |  5.175059243 |  5.403431871 |  5.41548209  | 0.1688244608 |
| Lasso      |   0.1             |  5.426369953 |  5.742945417 |  5.442650443 |  5.207788733 |  5.483163502 |  5.46058361  | 0.1706666132 |
| Lasso      |   0.5623413252    |  6.060133261 |  6.362453743 |  6.123102355 |  5.833339489 |  6.169044431 |  6.109614656 | 0.1711243972 |
| Lasso      |   3.16227766      |  8.70554497  |  8.912888625 |  8.763676503 |  8.359401781 |  8.628673085 |  8.674036993 | 0.1828284975 |
| Lasso      |  17.7827941       | 14.30930053  | 14.96053946  | 14.84427145  | 14.24409062  | 14.41729342  | 14.55509909  | 0.2912511457 |
| Lasso      | 100               | 14.30930053  | 14.96053946  | 14.84427145  | 14.24409062  | 14.41729342  | 14.55509909  | 0.2912511457 |
| ElasticNet |   0.0001          |  5.42276417  |  5.709635669 |  5.380338171 |  5.183676116 |  5.402572842 |  5.419797394 | 0.168298545  |
| ElasticNet |   0.0005623413252 |  5.421417259 |  5.709095076 |  5.380901041 |  5.182555344 |  5.403839103 |  5.419561564 | 0.1683727284 |
| ElasticNet |   0.00316227766   |  5.416369337 |  5.708433108 |  5.385400637 |  5.17909157  |  5.412072438 |  5.420273418 | 0.1688213847 |
| ElasticNet |   0.0177827941    |  5.427651316 |  5.74193747  |  5.43626553  |  5.203230142 |  5.476686831 |  5.457154258 | 0.1716200562 |
| ElasticNet |   0.1             |  5.665663026 |  6.023158338 |  5.766219767 |  5.472801441 |  5.808377765 |  5.747244067 | 0.1801112501 |
| ElasticNet |   0.5623413252    |  6.605008752 |  6.991249662 |  6.865778233 |  6.437474943 |  6.764162985 |  6.732734915 | 0.1944276453 |
| ElasticNet |   3.16227766      | 10.48410793  | 10.95314347  | 10.88809399  | 10.33359565  | 10.54731992  | 10.64125219  | 0.2393228682 |
| ElasticNet |  17.7827941       | 14.12013283  | 14.76536817  | 14.64639453  | 14.04396988  | 14.22000473  | 14.35917403  | 0.2909816982 |
| ElasticNet | 100               | 14.30930053  | 14.96053946  | 14.84427145  | 14.24409062  | 14.41729342  | 14.55509909  | 0.2912511457 |

Each family is refitted on all training orders at its lowest unrounded mean RMSE. An exact tie favours the smaller alpha.

| model      |           alpha |   mean_rmse |
|:-----------|----------------:|------------:|
| Lasso      | 0.0177827941    | 5.41548209  |
| ElasticNet | 0.0005623413252 | 5.419561564 |
| Ridge      | 0.5623413252    | 5.419843795 |

Of 30 transformed features, the selected Lasso gives 13 exactly zero coefficients and 17 nonzero coefficients.

| Zeroed feature | Interpretation |
| --- | --- |
| `numeric__items` | This numerical feature contributes zero to the selected linear prediction. |
| `numeric__rating` | This numerical feature contributes zero to the selected linear prediction. |
| `numeric__hour` | This numerical feature contributes zero to the selected linear prediction. |
| `numeric__hour_sin` | This numerical feature contributes zero to the selected linear prediction. |
| `numeric__restaurant_frequency` | This numerical feature contributes zero to the selected linear prediction. |
| `categorical__city_Delhi` | For city, Delhi has the same coefficient contribution as the omitted category Bengaluru, holding other transformed features fixed. |
| `categorical__city_Mumbai` | For city, Mumbai has the same coefficient contribution as the omitted category Bengaluru, holding other transformed features fixed. |
| `categorical__city_Pune` | For city, Pune has the same coefficient contribution as the omitted category Bengaluru, holding other transformed features fixed. |
| `categorical__payment_mode_cod` | For payment_mode, cod has the same coefficient contribution as the omitted category card, holding other transformed features fixed. |
| `categorical__payment_mode_wallet` | For payment_mode, wallet has the same coefficient contribution as the omitted category card, holding other transformed features fixed. |
| `categorical__cuisine_North Indian` | For cuisine, North Indian has the same coefficient contribution as the omitted category Biryani, holding other transformed features fixed. |
| `categorical__cuisine_Pizza` | For cuisine, Pizza has the same coefficient contribution as the omitted category Biryani, holding other transformed features fixed. |
| `categorical__distance_band_short` | For distance_band, short has the same coefficient contribution as the omitted category long, holding other transformed features fixed. |

The L1 penalty has a corner at zero. A range of small improvements in data fit can be outweighed by the penalty for moving a weight away from zero, so the optimum can be exactly zero. The smooth L2 penalty has zero slope at zero and generally shrinks weights gradually.

## Task 5 — Tree ensembles

A seed-42 unstratified 80/20 split of 9,568 training orders supplies 7,654 fitting and 1,914 shared validation orders. Each tree prefix learns its imputations and full one-hot encoding from the fitting rows. Restaurant frequencies come from the original training partition. Task 5 uses training orders exclusively.

The initial forest averages 200 bootstrap trees (minimum leaf size 10, seed 42, all CPU cores). Each tree samples fitting rows with replacement. Each order's out-of-bag (OOB) prediction averages the trees whose samples omitted it. R² measures the fraction of variation explained relative to a mean prediction. OOB R² is 0.836143 and validation R² is 0.834102 (OOB minus validation +0.002041). OOB rows contributed to fitting preprocessing, so the separate validation rows also check generalisation of the preprocessing step.

XGBoost adds trees sequentially to reduce squared error. The initial CPU histogram model uses depth 4, learning rate 0.05 and seed 42. It monitors RMSE on the transformed validation rows with patience 20 and a budget of 1000 rounds. Best iteration 154 (zero-based) uses 155 rounds and gives validation RMSE 5.533089 minutes. Training ran for 175 rounds. Stopped before the budget: True. Validation predictions use the best iteration.

| model         |   validation_r2 |   validation_rmse_min |
|:--------------|----------------:|----------------------:|
| Random Forest |        0.834102 |              5.827720 |
| XGBoost       |        0.850452 |              5.533089 |

### Top five forest features by impurity reduction

Each value is the feature's share of impurity reduction across forest splits.

| feature                            |   impurity_importance |
|:-----------------------------------|----------------------:|
| numeric__distance_km               |              0.693942 |
| numeric__avg_prep_min              |              0.129381 |
| numeric__distance_rain_interaction |              0.057786 |
| numeric__rider_load                |              0.027622 |
| numeric__peak_hour                 |              0.024480 |

### Top five forest features by permutation importance

Each validation column is shuffled individually ten times (seed 42). The mean and standard deviation describe the signed increase in RMSE in minutes across repeats.

| feature                            |   mean_increase_min |   std_min |
|:-----------------------------------|--------------------:|----------:|
| numeric__distance_km               |            9.848384 |  0.139414 |
| numeric__avg_prep_min              |            2.786420 |  0.094853 |
| numeric__distance_rain_interaction |            1.390827 |  0.063517 |
| numeric__peak_hour                 |            0.695954 |  0.048156 |
| numeric__rider_load                |            0.673534 |  0.036194 |

Rankings can differ because impurity importance favours high-cardinality features with many possible splits, while correlated features can substitute for a shuffled column.

## Task 6 — Validation, tuning and experiment tracking

Every ordinary configuration uses the same five shuffled training folds (seed 42). Imputation, encoding and scaling where applicable are fitted inside each fold. The target-free restaurant counts follow the full-training exception in Task 2. Each validation RMSE comes from the shared 7,654/1,914 fitting and validation split.

GridSearchCV exhausts all eight forest combinations in `{'model__n_estimators': [100, 200], 'model__max_depth': [8, None], 'model__min_samples_leaf': [5, 10]}`. RandomizedSearchCV samples 20 distinct XGBoost combinations from `{'model__n_estimators': [100, 150, 200, 300], 'model__max_depth': [2, 3, 4, 5], 'model__learning_rate': [0.03, 0.05, 0.1], 'model__subsample': [0.8, 1.0], 'model__colsample_bytree': [0.8, 1.0]}` with seed 42. Searches run sequential fits with two estimator workers. Early stopping requires a separate evaluation set, so all CV boosters use fixed rounds. The counterpart using Task 5's best round count inherits that validation choice.

Best configuration from each search (RMSE in minutes)

| run_id        | model                 |   cv_rmse_mean |   cv_rmse_std |   val_rmse | params_json                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
|:--------------|:----------------------|---------------:|--------------:|-----------:|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| RF_GRID_06    | RandomForestRegressor |      5.8483229 |    0.16508887 |  5.7939831 | {"estimator": {"bootstrap": true, "ccp_alpha": 0.0, "criterion": "squared_error", "max_depth": null, "max_features": 1.0, "max_leaf_nodes": null, "max_samples": null, "min_impurity_decrease": 0.0, "min_samples_leaf": 5, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "monotonic_cst": null, "n_estimators": 200, "n_jobs": 2, "oob_score": true, "random_state": 42, "verbose": 0, "warm_start": false}, "preprocessing": "tree"}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| XGB_RANDOM_20 | XGBRegressor          |      5.5135404 |    0.19442482 |  5.523009  | {"estimator": {"base_score": null, "booster": null, "callbacks": null, "colsample_bylevel": null, "colsample_bynode": null, "colsample_bytree": 0.8, "device": "cpu", "early_stopping_rounds": null, "enable_categorical": true, "eval_metric": "rmse", "feature_types": null, "feature_weights": null, "gamma": null, "grow_policy": null, "importance_type": null, "interaction_constraints": null, "learning_rate": 0.1, "max_bin": null, "max_cat_threshold": null, "max_cat_to_onehot": null, "max_delta_step": null, "max_depth": 2, "max_leaves": null, "min_child_weight": null, "missing": "NaN", "monotone_constraints": null, "multi_strategy": null, "n_estimators": 200, "n_jobs": 2, "num_parallel_tree": null, "objective": "reg:squarederror", "random_state": 42, "reg_alpha": null, "reg_lambda": null, "sampling_method": null, "scale_pos_weight": null, "subsample": 0.8, "tree_method": "hist", "validate_parameters": null, "verbosity": null}, "preprocessing": "tree"} |

Best ordinary configuration per model family

| run_id        | model                 |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|:--------------|:----------------------|---------------:|--------------:|-----------:|
| Lasso_13      | Lasso                 |      5.4154821 |    0.16882446 |  5.4104091 |
| ElasticNet_20 | ElasticNet            |      5.4195616 |    0.16837273 |  5.4214173 |
| Ridge_06      | Ridge                 |      5.4198438 |    0.16830696 |  5.4227327 |
| LINEAR        | LinearRegression      |      5.4198627 |    0.16828266 |  5.4230733 |
| XGB_RANDOM_20 | XGBRegressor          |      5.5135404 |    0.19442482 |  5.523009  |
| RF_GRID_06    | RandomForestRegressor |      5.8483229 |    0.16508887 |  5.7939831 |
| KNN_13        | KNeighborsRegressor   |      7.528172  |    0.27228122 |  7.3536182 |

The [experiment log](../experiments/experiment_log.csv) contains 75 runs for training-file SHA-256 `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`. Its columns are `run_id, model, data_version, params_json, cv_rmse_mean, cv_rmse_std, val_rmse, test_rmse, test_mae, test_r2, notes`. Shared configurations carry their procedure names in the notes. The baseline is a reference and the early-stopping diagnostic has only a validation score.

Selection used the lowest unrounded mean CV RMSE with run ID ordering for exact ties. The winner was `Lasso_13` with parameters `{"estimator": {"alpha": 0.01778279410038923, "copy_X": true, "fit_intercept": true, "max_iter": 50000, "positive": false, "precompute": false, "random_state": null, "selection": "cyclic", "tol": 0.0001, "warm_start": false}, "preprocessing": "linear"}`. Searching and ranking on the same folds can favour configurations with optimistic CV scores. The winner was fixed and refitted on all training orders before predicting held-out ETAs.

| run_id   | model   |   cv_rmse_mean |   cv_rmse_std |    val_rmse |   test_rmse |    test_mae |     test_r2 |
|:---------|:--------|---------------:|--------------:|------------:|------------:|------------:|------------:|
| FINAL    | Lasso   |     5.41548209 |  0.1688244608 | 5.410409121 | 5.576768139 | 4.143538454 | 0.857032612 |

Test RMSE reduction relative to the training-mean baseline: 62.190439%. Minimum 30% reduction: PASS.

## Task 7 — Residual and segment analysis

This analysis reuses the selected model's predictions for all 2,392 held-out orders. Residual equals actual minus predicted delivery time. A positive residual means the ETA underestimated delivery time and a negative one means it overestimated it.

Mean residual is +0.0049 minutes and residual standard deviation is 5.5779 minutes. All residual standard deviations use the sample formula (ddof=1). A mean near zero can conceal large individual errors of opposite signs.

On these synthetic orders, estimates are off by 4.1435 minutes on average in absolute terms. RMSE is 5.5768 minutes and gives larger errors more weight.

| city      |   orders |   rmse_min |
|:----------|---------:|-----------:|
| Bengaluru | 518.0000 |     5.2853 |
| Mumbai    | 525.0000 |     5.4239 |
| Delhi     | 450.0000 |     5.4767 |
| Hyderabad | 426.0000 |     5.4226 |
| Pune      | 473.0000 |     6.2460 |

Bands use original order distances in km. Short covers (0, 3], medium covers (3, 6], and long covers distances above 6. Missing distances form a separate group.

| segment          |   orders |   rmse_min |   residual_sd_min |
|:-----------------|---------:|-----------:|------------------:|
| short            | 950.0000 |     4.3477 |            4.3499 |
| medium           | 866.0000 |     4.9430 |            4.9449 |
| long             | 485.0000 |     5.9220 |            5.9280 |
| distance missing |  91.0000 |    14.1678 |           14.1522 |

The 91 orders missing distance match the reference count of 91. Error spread increases from short through medium to long trips. Wider ETA ranges may be appropriate for longer trips.

The highest city RMSE is 6.2460 minutes in Pune. The highest distance-group RMSE is 14.1678 minutes for distance missing orders.

### Model limitations

Among the reported segments, estimates are least reliable for distance missing orders (RMSE 14.1678 minutes). These synthetic orders provide limited evidence about how accurately the model would handle delays in live delivery operations.

## Task 8 — Artefact

The saved file contains the complete fitted Lasso pipeline from experiment `Lasso_13` that produced the FINAL predictions. Its estimator parameters match the FINAL log entry.

Artefact: `models/eta_pipeline.joblib`. Joblib compression level: 3. File size: 3,344 bytes (0.003344 decimal MB). Under 25,000,000 bytes: PASS.

SHA-256 of the published model file: `82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189`.

The first step is a FunctionTransformer calling `src.features.build_features` with frequencies for 240 restaurants across 9,568 training orders. The fitted ColumnTransformer supplies 30 features to the fitted Lasso estimator.

The reloaded pipeline predicted the first five original unimputed test orders using only the Task 2 checkout fields. Each row is paired with its indexed prediction from Task 6.

|   Test row index |   Original ETA (min) |   Reloaded ETA (min) |   Absolute difference (min) |
|-----------------:|---------------------:|---------------------:|----------------------------:|
|                0 |      49.808820122360 |      49.808820122360 |                           0 |
|                1 |      58.980546651715 |      58.980546651715 |                           0 |
|                2 |      57.486760315135 |      57.486760315135 |                           0 |
|                3 |      37.644615589782 |      37.644615589782 |                           0 |
|                4 |      58.292238002012 |      58.292238002012 |                           0 |

Maximum absolute difference: 0 minutes. Five finite predictions agree within absolute tolerance 1e-9 minutes and relative tolerance zero: PASS.

Inference requires the importable `src/features.py` module and its repository-relative lookup `data/restaurants.csv`. Restaurant frequencies travel inside the model. Never recompute them from a batch of requests.

**Never load a model file from an untrusted source.** Joblib uses pickle-based serialization, which can execute code during loading. The hash identifies the bytes produced by this run.

Part B Stage 1 verification is complete. The FINAL model meets the ETA success criterion.
