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

Task 18 checks passed.

## Task 19 — Mini-batch training and validation

### Internal split and data integrity

The prepared tensors came from the original 9,568 training orders in `data/train.csv` (SHA-256 `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`). The runner split row positions once with scikit-learn's `train_test_split`, stratifying on `cancelled` with seed 42 and reserving 20% for validation. The positions covered every original row exactly once. The subsets had unique, disjoint order IDs. Looking up their IDs reproduced their features and targets in order. Both tensors retained finite CPU float32 values.

| Partition   |   Orders |   Negatives | Negative share   |   Positives | Positive share   | Features   | Targets   |
|:------------|---------:|------------:|:-----------------|------------:|:-----------------|:-----------|:----------|
| Fitting     |     7654 |        7153 | 93.454403%       |         501 | 6.545597%        | (7654, 30) | (7654, 1) |
| Validation  |     1914 |        1789 | 93.469175%       |         125 | 6.530825%        | (1914, 30) | (1914, 1) |

The assignment requires the fitted Stage 2 preprocessing. Its unsupervised statistics include all original training orders, including the internal validation rows. The original Part A test partition remains reserved for final evaluation.

### Fitting-only class weighting

The fitting negative-to-positive ratio was 7,153 / 501 = 14.277445109780439. The configured float32 weight was 14.277444839477539. The Task 18 reference of 14.284345047923322 used the full training class counts. Stratification preserves class shares approximately, so the fitting subset has a slightly different ratio. The fitting and validation losses used the same criterion constructed exclusively from the fitting labels.

### DataLoader configuration

| Partition   | Sampler           | Shuffle   |   Batch size | Drop last   |   Workers |   Batches |   Full batches |   Last batch |   Orders processed |
|:------------|:------------------|:----------|-------------:|:------------|----------:|----------:|---------------:|-------------:|-------------------:|
| Fitting     | RandomSampler     | True      |          256 | False       |         0 |        30 |             29 |          230 |               7654 |
| Validation  | SequentialSampler | False     |          256 | False       |         0 |         8 |              7 |          122 |               1914 |

Each dataset pairs a feature row with its target. Mini-batches let Adam update after a group of orders. The fitting sampler shuffles without replacement to vary batch composition. Its CPU generator is seeded once with 42. Sequential validation preserves the stored order IDs. Both loaders include their final partial batch.

### Five-step training loop

Training mode enables BatchNorm to update its running statistics. Each batch followed these steps.

1. Clear gradients left by the preceding batch.
2. Pass features through the network to produce one raw logit per order.
3. Compute mean fitting-weighted binary cross-entropy against the batch targets.
4. Backpropagate the loss to calculate a gradient for each trainable tensor.
5. Apply one Adam update using those gradients.

Epoch 1 completed 30 updates. The runner multiplied each mean batch loss by its batch size, summed these contributions and divided by the processed row count. The training loss summarizes predictions from successive model states during the epoch.

### Parameter updates

| Update check                      | Observed      |
|:----------------------------------|:--------------|
| Trainable scalar parameters       | 4289          |
| Trainable tensors changed         | 10 of 10      |
| Maximum absolute parameter change | 0.02821578272 |
| Adam parameters with state        | 10            |
| Adam steps per parameter          | 30            |
| BatchNorm layers.1 batch counter  | 0 → 30        |
| BatchNorm layers.4 batch counter  | 0 → 30        |

Every trainable tensor received finite gradients in every batch and remained finite after fitting. Adam's per-parameter counters matched the completed updates. Both BatchNorm layers retained finite running means and nonnegative finite running variances.

### Validation evaluation

Evaluation used the fixed post-epoch weights and sample-weighted loss over 1,914 orders in 8 batches. The runner computed class-1 average precision once over the complete set of sigmoid probabilities. The no-skill AP reference was the observed positive prevalence, 0.06530825. All logits, probabilities and losses were finite. Probabilities ranged from 0.09994697 to 0.91497719. Collected targets matched the stored validation order.

Evaluation mode fixed BatchNorm statistics and inference mode disabled gradient tracking for all forward passes. Model parameters, BatchNorm buffers, existing gradients and Adam step counters matched the snapshots taken immediately before validation.

### One-epoch training-loop verification

|   Epoch |   Training weighted BCE |   Validation weighted BCE |   Validation AP |   Learning rate |   Optimizer steps |
|--------:|------------------------:|--------------------------:|----------------:|----------------:|------------------:|
|       1 |              1.33789214 |                1.23057113 |      0.11911642 |        0.001000 |                30 |

### Limitations and next steps

This first epoch verifies the training and evaluation machinery and counts toward the fresh Task 20 run's 60-epoch budget.

Task 19 checks passed.

## Task 20 — Learning-rate scheduling, early stopping and model checkpoint

### Training configuration and reproducibility

The run used `data/train.csv` (SHA-256 `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`) and the fitted Stage 2 preprocessing from `models/cancel_pipeline.joblib` (SHA-256 `0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0`). Python 3.12.10 and PyTorch 2.15.0+cpu ran on cpu. Python, NumPy and PyTorch used seed 42. A fresh He-initialized 30 → 64 → 32 → 1 network had 4,289 trainable scalars by formula and 4,289 by PyTorch. Task 19's five-step loop supplied epoch 1 of this run.

The fixed stratified split supplied 7,654 fitting and 1,914 validation orders. Both losses used the fitting-only float32 positive weight 14.277444839477539. Both loaders used batches of 256, retained the partial batch and used zero workers. The fitting generator was seeded once and advanced between epochs. Validation order stayed fixed. Adam started at LR 0.001, with betas (0.9, 0.999), epsilon 1e-08, weight decay 0 and AMSGrad False.

### Learning-rate scheduler

ReduceLROnPlateau monitored unrounded full-validation average precision in max mode. A higher AP is better. Settings were factor 0.5, patience 3, absolute improvement threshold 0, cooldown 0, minimum LR 1e-6 and epsilon 1e-8. On the fourth consecutive miss, the scheduler can halve the rate for the next epoch, subject to the floor and epsilon. LR used and LR next were read directly from Adam before fitting and after the scheduler step.

Observed 2 reductions at epoch 14 (0.001 → 0.0005), epoch 18 (0.0005 → 0.00025).

### Early stopping and checkpoint selection

Each strictly higher AP replaced the best snapshot and reset the stopping counter. Equal scores retained the earlier epoch. Each snapshot included independent CPU copies of all weights, BatchNorm buffers and aligned raw validation logits. Eight consecutive misses stop training. A rate reduction leaves this counter running. The cap is 60 epochs. If both limits coincide, the recorded reason is validation AP patience.

### Complete epoch history

Losses are sample-count-weighted mean BCE. AP uses all validation probabilities in a single ranking.

|   Epoch |       Training BCE |    Validation BCE |      Validation AP |   LR used |   LR next | LR reduced   | New best   |     Best AP so far |   Epochs without improvement |   Optimizer updates |   Cumulative updates | Stopping event                 |
|--------:|-------------------:|------------------:|-------------------:|----------:|----------:|:-------------|:-----------|-------------------:|-----------------------------:|--------------------:|---------------------:|:-------------------------------|
|       1 | 1.33789213575269   | 1.23057112648943  | 0.1191164165050773 |    0.001  |   0.001   | False        | True       | 0.1191164165050773 |                            0 |                  30 |                   30 |                                |
|       2 | 1.182428939366795  | 1.135379556204458 | 0.1882432638808397 |    0.001  |   0.001   | False        | True       | 0.1882432638808397 |                            0 |                  30 |                   60 |                                |
|       3 | 1.115112782427995  | 1.097951164813625 | 0.2184911434197665 |    0.001  |   0.001   | False        | True       | 0.2184911434197665 |                            0 |                  30 |                   90 |                                |
|       4 | 1.079145249714265  | 1.069395429288332 | 0.2430736837365999 |    0.001  |   0.001   | False        | True       | 0.2430736837365999 |                            0 |                  30 |                  120 |                                |
|       5 | 1.047753666847095  | 1.055225421953849 | 0.2543495848589704 |    0.001  |   0.001   | False        | True       | 0.2543495848589704 |                            0 |                  30 |                  150 |                                |
|       6 | 1.025102165525938  | 1.043004858643284 | 0.2672406253645179 |    0.001  |   0.001   | False        | True       | 0.2672406253645179 |                            0 |                  30 |                  180 |                                |
|       7 | 1.007820133584144  | 1.040449085093591 | 0.2758127552434201 |    0.001  |   0.001   | False        | True       | 0.2758127552434201 |                            0 |                  30 |                  210 |                                |
|       8 | 0.9867507206231768 | 1.039797557434194 | 0.277479647547727  |    0.001  |   0.001   | False        | True       | 0.277479647547727  |                            0 |                  30 |                  240 |                                |
|       9 | 0.9703161990577134 | 1.041753763004032 | 0.2787732826453905 |    0.001  |   0.001   | False        | True       | 0.2787732826453905 |                            0 |                  30 |                  270 |                                |
|      10 | 0.9590337358537778 | 1.049496435944688 | 0.2814015490136592 |    0.001  |   0.001   | False        | True       | 0.2814015490136592 |                            0 |                  30 |                  300 |                                |
|      11 | 0.9513588941281041 | 1.050194951932383 | 0.2773515020831129 |    0.001  |   0.001   | False        | False      | 0.2814015490136592 |                            1 |                  30 |                  330 |                                |
|      12 | 0.933996210887596  | 1.063121104190591 | 0.2740224215550929 |    0.001  |   0.001   | False        | False      | 0.2814015490136592 |                            2 |                  30 |                  360 |                                |
|      13 | 0.9202788430279467 | 1.061148369200177 | 0.2688792915421232 |    0.001  |   0.001   | False        | False      | 0.2814015490136592 |                            3 |                  30 |                  390 |                                |
|      14 | 0.9153311033145485 | 1.067357954809534 | 0.269378235388231  |    0.001  |   0.0005  | True         | False      | 0.2814015490136592 |                            4 |                  30 |                  420 |                                |
|      15 | 0.8933983279451989 | 1.069521413701455 | 0.2698518416096291 |    0.0005 |   0.0005  | False        | False      | 0.2814015490136592 |                            5 |                  30 |                  450 |                                |
|      16 | 0.8896365745714884 | 1.069680103999071 | 0.2691312561971108 |    0.0005 |   0.0005  | False        | False      | 0.2814015490136592 |                            6 |                  30 |                  480 |                                |
|      17 | 0.8786538598865761 | 1.078820943396418 | 0.2637860230598918 |    0.0005 |   0.0005  | False        | False      | 0.2814015490136592 |                            7 |                  30 |                  510 |                                |
|      18 | 0.8744339572096855 | 1.082643939659015 | 0.2633810481082361 |    0.0005 |   0.00025 | True         | False      | 0.2814015490136592 |                            8 |                  30 |                  540 | validation AP patience reached |

### Training summary

Completed **18 epochs** and **540 Adam updates**. Best epoch **10** had validation AP **0.2814015490136592**, training BCE 0.9590337359 and validation BCE 1.0494964359. Maximum validation AP selected the checkpoint. The final attempted epoch was 18, with validation AP 0.2633810481082361, validation BCE 1.0826439397 and 8 consecutive misses. Stopping reason: validation AP patience reached. Early stopping triggered: yes. Initial LR was 0.001 and final post-scheduler LR was 0.00025. Validation no-skill AP was 0.0653082550.

### Best-state restoration

Strict restoration matched every captured parameter and buffer exactly. Restored validation BCE was 1.0494964359 and AP was 0.2814015490136592. Evaluation used the original sequential validation loader with gradients disabled. Restored AP matched the selected epoch and reloaded AP matched restored AP with absolute tolerance 1e-12.

### Model artefact and reload verification

`models/cancel_mlp.pt` contains only the restored network's state dictionary. Published size: **23,797 bytes** (0.023797 decimal MB). The strict 25,000,000-byte limit passed. SHA-256 of the published bytes: `a3062c4460a3f2ec9520b35b0655d151b53f8f49a330e3d12d289bf7361bc6a3`.

A fresh CPU CancellationMLP of the same architecture loaded the staged state with `map_location="cpu", weights_only=True` and `strict=True`. Its 4,289 trainable scalars and all persistent buffers matched the restored state exactly. Full-validation reload AP was 0.2814015490136592.

| Raw logits compared        |   Orders |   Max abs. error |   Mean abs. error |
|:---------------------------|---------:|-----------------:|------------------:|
| Restored vs best epoch     |     1914 |                0 |                 0 |
| Fresh reload vs best epoch |     1914 |                0 |                 0 |
| Fresh reload vs restored   |     1914 |                0 |                 0 |

First five orders in validation order

|   Validation order ID |   Best-epoch logit |   Reloaded logit |   Absolute difference |
|----------------------:|-------------------:|-----------------:|----------------------:|
|                106562 |   -1.39967429638   | -1.39967429638   |                     0 |
|                105402 |    0.230836629868  |  0.230836629868  |                     0 |
|                108045 |    0.729113817215  |  0.729113817215  |                     0 |
|                103514 |   -0.0719572901726 | -0.0719572901726 |                     0 |
|                105770 |   -1.17242789268   | -1.17242789268   |                     0 |

**PASS.** All raw logit comparisons used zero relative tolerance and absolute tolerance 1e-6. The checked file was published after verification. Its SHA-256 identifies these serialized bytes.

**Load model files only from trusted sources.** Weights-only loading reduces deserialization risk. Inference also requires the fitted Stage 2 preprocessing prefix and its restaurant lookup.

### Limitations and next steps

The network was fitted on 7,654 orders. Assignment-mandated Stage 2 preprocessing used all 9,568 original training orders, including those later reserved for internal validation. Using the same validation partition for scheduling and selection can make the best observed AP optimistic. Data are synthetic and weighted BCE probabilities may need calibration for live orders. Held-out performance remains unmeasured for the challenger. Task 21 will compare the frozen neural checkpoint and Stage 2 classifier on the same original held-out orders, using thresholds selected independently of those orders.

Task 20 checks passed. Task 21 remains pending.
