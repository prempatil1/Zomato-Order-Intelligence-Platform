# Part B Stage 3 — Neural-network challenger in PyTorch

## Task 17 — Architecture and parameter-count verification

The challenger will estimate cancellation risk at checkout. This run verifies an initialized network. Its logits have no established predictive performance.

### Training inputs and fitted preprocessing

The original unimputed split is `data/train.csv` (SHA-256 `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`). The saved Default Logistic Regression pipeline is `models/cancel_pipeline.joblib` (SHA-256 `0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0`). Its fitted steps are `features → preprocess → model`.

The prefix reuses the stored frequencies for 240 restaurants across 9,568 training orders. It applies the fitted numeric median imputer and scaler, plus the categorical mode imputer and one-hot encoder. Order IDs align the inputs with separately read labels. The input fields exclude identifiers as direct predictors and exclude outcomes. Rider workload is assumed available at checkout. The restaurant's historical average preparation time supplies the preparation-time proxy.

| Training input check                     | Observed                       |
|:-----------------------------------------|:-------------------------------|
| Training orders with aligned, unique IDs | 9,568                          |
| Preprocessor output type                 | numpy.ndarray                  |
| Contiguous dense float32 array           | (9568, 30)                     |
| Feature tensor                           | (9568, 30), torch.float32, cpu |
| Target tensor                            | (9568, 1), torch.float32, cpu  |
| Negative / positive labels               | 8,942 / 626                    |
| Finite inputs and targets                | Pass                           |

The network takes its input width of 30 from the transformed matrix. Columns follow the fitted numeric selector and encoder order. Five orders transformed again in a different order matched their original matrix rows exactly.

|   Matrix column (zero-based) | Fitted feature name                |
|-----------------------------:|:-----------------------------------|
|                            0 | numeric__items                     |
|                            1 | numeric__order_value_inr           |
|                            2 | numeric__distance_km               |
|                            3 | numeric__rider_load                |
|                            4 | numeric__promo_used                |
|                            5 | numeric__rating                    |
|                            6 | numeric__avg_prep_min              |
|                            7 | numeric__price_tier                |
|                            8 | numeric__hour                      |
|                            9 | numeric__peak_hour                 |
|                           10 | numeric__hour_sin                  |
|                           11 | numeric__hour_cos                  |
|                           12 | numeric__restaurant_frequency      |
|                           13 | numeric__distance_rain_interaction |
|                           14 | categorical__city_Delhi            |
|                           15 | categorical__city_Hyderabad        |
|                           16 | categorical__city_Mumbai           |
|                           17 | categorical__city_Pune             |
|                           18 | categorical__weather_heavy_rain    |
|                           19 | categorical__weather_rain          |
|                           20 | categorical__payment_mode_cod      |
|                           21 | categorical__payment_mode_upi      |
|                           22 | categorical__payment_mode_wallet   |
|                           23 | categorical__cuisine_Chinese       |
|                           24 | categorical__cuisine_Desserts      |
|                           25 | categorical__cuisine_North Indian  |
|                           26 | categorical__cuisine_Pizza         |
|                           27 | categorical__cuisine_South Indian  |
|                           28 | categorical__distance_band_medium  |
|                           29 | categorical__distance_band_short   |

The assignment requires reuse of Stage 2 preprocessing fitted on the entire original training partition. Orders later reserved for internal neural validation therefore contributed to the unsupervised preprocessing statistics. The held-out Part A test partition is reserved for final comparison and remains outside training, tuning and early stopping.

### Architecture and initialization

The linear widths are 30 → 64 → 32 → 1. Each hidden linear layer mixes its inputs, BatchNorm normalizes and rescales those hidden values, and ReLU passes positive values through while setting negative values to zero. The output linear layer returns one raw logit per order, available for a later logits-based binary loss.

The runner seeded Python, NumPy and PyTorch with 42. Each linear layer, including the output, received He normal weights with standard deviation √(2 / fan-in) and zero biases. This initial scale helps signals propagate through the ReLU hidden layers. BatchNorm scale starts at one and shift at zero. The checks verified layer order, widths, trainability, finite CPU parameters, linear biases and BatchNorm affine initialization.

Runtime environment: Python 3.12.10, PyTorch 2.15.0+cpu, device `cpu`. Float32 keeps the tensors and linear weights in the same precision.

### Trainable parameter counts

A linear layer has one weight per input-output pair and one bias per output. BatchNorm learns one scale and one shift per hidden feature. Its running mean, running variance and batch counter are stored buffers updated during training and excluded from both trainable counts.

|   Layer | Operation   | Formula      |   Manual |   PyTorch |
|--------:|:------------|:-------------|---------:|----------:|
|       1 | Linear      | 30 × 64 + 64 |     1984 |      1984 |
|       2 | BatchNorm1d | 2 × 64       |      128 |       128 |
|       3 | ReLU        | 0            |        0 |         0 |
|       4 | Linear      | 64 × 32 + 32 |     2080 |      2080 |
|       5 | BatchNorm1d | 2 × 32       |       64 |        64 |
|       6 | ReLU        | 0            |        0 |         0 |
|       7 | Linear      | 32 × 1 + 1   |       33 |        33 |

Manual total **4,289**. PyTorch total **4,289**. Exact equality passed for each layer and for the whole network.

### Five-order forward pass

| Check | Observed |
| --- | --- |
| Training input shape | `(5, 30)` |
| Raw logit shape | `(5, 1)` |
| Output dtype and device | torch.float32, cpu |
| All logits finite | True |
| Gradient tracking | requires_grad=False, grad_fn=None |
| Parameters and BatchNorm buffers | Exactly equal before and after evaluation |

Evaluation mode kept the BatchNorm running statistics fixed. Inference mode disabled gradient tracking. These checks establish the forward-pass contract before training.

Task 17 checks passed.

## Task 18 — Weighted binary cross-entropy and Adam optimizer

### Class weighting and loss configuration

| Original training class | Orders | Proportion | Aggregate loss coefficient |
| --- | ---: | ---: | ---: |
| Negative (0) | 8,942 | 93.457358% | 8,942 |
| Positive (1) | 626 | 6.542642% | 8,941.99976540 |

The full-training reference is negatives / positives = 8,942 / 626 = 14.284345047923322. The configured `pos_weight` is 14.284344673156738 (shape `(1,)`, torch.float32, cpu). It matches the ratio rounded to float32. Multiplying each positive term by this weight approximately equalizes the sums of the class coefficients. Actual loss contributions also depend on the logits.

This full-training ratio demonstrates the setup. After the internal split, Task 19 must recompute the weight using only fitting-subset targets. Validation and held-out labels stay outside that calculation. The assignment separately requires the full-training Stage 2 preprocessing described in Task 17.

`BCEWithLogitsLoss` takes raw logits and binary targets with matching shape `(N, 1)` and uses `mean` reduction. For logit z, probability p = sigmoid(z), label y and weight w, the per-order loss is −[w × y × log(p) + (1 − y) × log(1 − p)]. The mean divides the sum by the number of orders. PyTorch combines sigmoid and cross-entropy in a stable logits calculation. Passing a probability would cause it to be interpreted as a logit.

### Numerical loss checks

A zero logit corresponds to probability 0.5, giving an unweighted loss of ln(2). The comparisons use independent formulas and the measured float32 weight. Relative and absolute tolerances of 1e-6 accommodate float32 rounding.

| Case                             |      Expected |        PyTorch |   Absolute difference | Check   |
|:---------------------------------|--------------:|---------------:|----------------------:|:--------|
| Zero logit, negative             | 0.69314718056 | 0.693147182465 |     1.90465432315e-09 | PASS    |
| Zero logit, positive, unweighted | 0.69314718056 | 0.693147182465 |     1.90465432315e-09 | PASS    |
| Zero logit, positive, weighted   | 9.90115323635 | 9.90115356445  |     3.28108058056e-07 | PASS    |
| Zero logits, mixed batch mean    | 5.29715020845 | 5.29715061188  |     4.03424935236e-07 | PASS    |

Individual losses at large logits include confident correct and incorrect predictions.

|   Logit |   Target |       Weighted loss | Finite   |
|--------:|---------:|--------------------:|:---------|
|     100 |        1 |    5.6051938573e-43 | True     |
|     100 |        0 |  100                | True     |
|    -100 |        0 |    0                | True     |
|    -100 |        1 | 1428.43444824       | True     |

### Synthetic logit gradients

For two zero logits, the mean-loss derivatives are +0.5 / 2 for target 0 and −w × 0.5 / 2 for target 1. Gradient descent would lower the first logit and raise the second. Autograd differentiated only those two synthetic inputs. Both gradients were finite and their absolute-magnitude ratio matched the positive weight.

| Case                |       Expected |        PyTorch |   Absolute difference | Check   |
|:--------------------|---------------:|---------------:|----------------------:|:--------|
| Negative target (+) |  0.25          |  0.25          |                     0 | PASS    |
| Positive target (−) | -3.57108616829 | -3.57108616829 |                     0 | PASS    |

### Adam configuration and initialized state

| Adam setting                 | Observed   |
|:-----------------------------|:-----------|
| Optimizer                    | Adam       |
| Initial learning rate        | 0.001      |
| Beta 1                       | 0.9        |
| Beta 2                       | 0.999      |
| Epsilon                      | 1e-08      |
| Weight decay                 | 0          |
| AMSGrad                      | False      |
| Registered parameter tensors | 10         |
| Total scalar parameters      | 4289       |
| Per-parameter state entries  | 0          |

The initial learning rate sets the step scale and was chosen before training. Beta 1 controls the running average of gradients (direction). Beta 2 controls the running average of squared gradients (scale). Epsilon stabilizes division when that scale is very small.

Adam registered every trainable tensor exactly once. All model parameters, BatchNorm running statistics and batch counters compared equal to their pre-diagnostic snapshots. Model gradients remained `None` and Adam's per-parameter state remained empty. The network is still untrained. The synthetic checks establish loss behavior only. Predictive performance remains unmeasured.

Task 18 checks passed. Tasks 19–21 remain pending.
