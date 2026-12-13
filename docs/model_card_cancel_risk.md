# Cancellation-risk model card

## Identity and intended use

`models/cancel_pipeline.joblib` is the default LogisticRegression pipeline, SHA-256 `0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0`. POST `/predict/cancel-risk` returns a score and flag for optional customer assistance. The selected rule in `models/cancel_threshold.json` is P(class 1) ≥ 0.13. Never automatically cancel, penalize, deny service or infer fraud. The XGBoost explanation exercise and neural comparison concern separate models.

## Data and selection

The synthetic five-city January–April 2026 orders use the original seed-42 stratified split. Training has 626 cancellations among 9,568 orders. The held-out split has 157 among 2,392. With this imbalance, always predicting completion gives high accuracy but misses all cancellations.

Only checkout time, restaurant lookup and training frequency, city, item count, basket value, distance, rider workload, weather, payment method and promo use enter the pipeline. Confirm that workload and weather are known at checkout and restaurant attributes reflect prior information. Exclude realized preparation and delivery times, refund, cancellation and personal or order keys. Fold-local imputation, scaling and drop-first encoding produce 30 inputs. Default logistic regression won the five-way training comparison on mean five-fold average precision (0.26417655). The selected model uses the full training split.

## Held-out evidence

Average precision was 0.3344601125 against prevalence 0.0656354515. The training out-of-fold sweep minimized penalties of INR 120 per missed cancellation and INR 15 per false alert. Lowering the decision threshold from 0.50 to 0.13 increases contacts and catches more cancellations. This does not establish calibrated confidence or actual intervention savings.

| Threshold | TN | FP | FN | TP | Flags | INR per 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| 0.13 | 2003 | 232 | 76 | 81 | 313 | 5267.56 |
| 0.50 | 2228 | 7 | 144 | 13 | 20 | 7267.98 |

### City performance at 0.13

| City      |   Orders |   Positives |   TP |   FP |   TN |   FN |   Selection |        TPR |        FPR |   Precision |
|:----------|---------:|------------:|-----:|-----:|-----:|-----:|------------:|-----------:|-----------:|------------:|
| Bengaluru |      518 |          33 |   14 |   52 |  433 |   19 |  0.12741313 | 0.42424242 | 0.10721649 |  0.21212121 |
| Delhi     |      450 |          25 |   11 |   38 |  387 |   14 |  0.10888889 | 0.44000000 | 0.08941176 |  0.22448980 |
| Hyderabad |      426 |          29 |   18 |   36 |  361 |   11 |  0.12676056 | 0.62068966 | 0.09068010 |  0.33333333 |
| Mumbai    |      525 |          29 |   18 |   69 |  427 |   11 |  0.16571429 | 0.62068966 | 0.13911290 |  0.20689655 |
| Pune      |      473 |          41 |   20 |   37 |  395 |   21 |  0.12050740 | 0.48780488 | 0.08564815 |  0.35087719 |

|   Demographic parity difference |   Equal opportunity difference |   Selection ratio | Ratio below 0.80   |
|--------------------------------:|-------------------------------:|------------------:|:-------------------|
|                      0.05682540 |                     0.19644723 |        0.65708812 | True               |

The selection ratio triggered review. Each city had only 25–41 cancellations. Gather representative labels and evaluate subgroup calibration on independent validation data before changing policy. Better recall may increase unwanted contacts and costs. This proposal is untested. The analysis reused the original test split.

### Proposed oversight volumes

| Interval     | Action       |   Orders |     Per 1000 |   Positives |       Rate |   Error INR |   Error INR/1000 |
|:-------------|:-------------|---------:|-------------:|------------:|-----------:|------------:|-----------------:|
| [0, 0.13)    | No action    |     2079 | 869.14715719 |          76 | 0.03655604 |        9120 |    3812.70903010 |
| [0.13, 0.20) | Confirmation |      152 |  63.54515050 |          22 | 0.14473684 |        1950 |     815.21739130 |
| [0.20, 1]    | Human call   |      161 |  67.30769231 |          59 | 0.36645963 |        1530 |     639.63210702 |

The 0.20 call boundary limits the training call pool to at most half the out-of-fold flags under a proposed capacity assumption. Staffing was not measured. Error penalties exclude contact costs and do not establish savings. Review context and preferences before contact. No automated adverse action is authorized.

## Limitations and oversight

False alerts can burden customers and support teams. City, payment choice and promotion use may proxy unequal access. Synthetic relationships, small subgroup counts and random splitting limit generalization. Monitor recent flag share, errors, drift, and subgroup recall, precision and unnecessary contacts with new labels. Respect opt-outs and require human review before a call. The proposed 0.20 call boundary leaves the binary flag intact.

See the [Part B sweep](../reports/partB_cancel_risk.md), [Part E oversight policy](../reports/partE_serving_and_responsible_ai.md) and [README](../README.md). Run `python -m mlops.pipeline_gates` on the saved release. Use `python -m scripts.partB_cancel` only in a separate training workspace.
