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

Task 20 checks passed.

## Task 21 — Classical ML versus neural-network challenger

<!-- comparison-evidence: 74b02e239a1bcec1a138668a963d76a0af9ce4ff5f4d6d3c3f1256daf82eb7aa -->

### Evaluation protocol and artefact provenance

The original unimputed split contained 9,568 training orders (SHA-256 `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`) and 2,392 held-out orders (SHA-256 `7efa4fba692c32f4277c14718c4eb686a9bb0ebaa07d390e413f9f4f007cdaed`). The sets had unique, disjoint order IDs. Both frozen models scored the same test rows in file order.

| Frozen artefact | Bytes | SHA-256 before and after scoring |
| --- | ---: | --- |
| `models/cancel_pipeline.joblib` | 3,489 | `0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0` |
| `models/cancel_threshold.json` | 640 | `4fe17d5dddfa03a3279afe2fdf875ee2161bac5dd3aa13a59c23d56bd9cec313` |
| `models/cancel_mlp.pt` | 23,797 | `a3062c4460a3f2ec9520b35b0655d151b53f8f49a330e3d12d289bf7361bc6a3` |

The neural checkpoint restored epoch 10 of the 30 → 64 → 32 → 1 network with 4,289 trainable parameters. Logistic regression scored raw checkout fields through its saved pipeline. The neural network used the same fitted features in the same order, including stored restaurant frequencies, and applied sigmoid once to each raw logit. The logistic cutoff came directly from the saved contract selected on stratified five-fold training predictions with seed 42.

### Validation-only neural threshold

The seed-42 stratified split supplied 7,654 neural fitting orders and 1,914 internal validation orders. The sequential validation pass reproduced AP 0.281401549014 and fitting-weighted BCE 1.049496435945. AP agreement used absolute tolerance 1e-8 and BCE used 1e-6 to allow floating-point and report rounding. The first five validation order IDs matched exactly and their logits agreed within 1e-6.

The inclusive grid produced 91 operating points. Each missed cancellation cost INR 120 and each unnecessary confirmation call cost INR 15. Minimum integer cost was INR 10,905, or INR 5,697.49 per 1,000. All minimizing thresholds were 0.63. The highest, **0.63**, was frozen before opening the held-out file. A score equal to a model's cutoff is flagged. Cost per 1,000 equals the integer cost divided by the partition's order count and multiplied by 1,000.

|   Threshold |   TN |   FP |   FN |   TP |   Flagged |   Precision |   Recall |       F1 |   Total cost INR |   INR per 1,000 |
|------------:|-----:|-----:|-----:|-----:|----------:|------------:|---------:|---------:|-----------------:|----------------:|
|        0.05 |   49 | 1740 |    1 |  124 |      1864 |    0.066524 | 0.992000 | 0.124686 |            26220 |        13699.06 |
|        0.06 |   72 | 1717 |    1 |  124 |      1841 |    0.067355 | 0.992000 | 0.126144 |            25875 |        13518.81 |
|        0.07 |   97 | 1692 |    1 |  124 |      1816 |    0.068282 | 0.992000 | 0.127769 |            25500 |        13322.88 |
|        0.08 |  119 | 1670 |    1 |  124 |      1794 |    0.069119 | 0.992000 | 0.129234 |            25170 |        13150.47 |
|        0.09 |  154 | 1635 |    2 |  123 |      1758 |    0.069966 | 0.984000 | 0.130643 |            24765 |        12938.87 |
|        0.10 |  176 | 1613 |    2 |  123 |      1736 |    0.070853 | 0.984000 | 0.132187 |            24435 |        12766.46 |
|        0.11 |  207 | 1582 |    2 |  123 |      1705 |    0.072141 | 0.984000 | 0.134426 |            23970 |        12523.51 |
|        0.12 |  240 | 1549 |    4 |  121 |      1670 |    0.072455 | 0.968000 | 0.134819 |            23715 |        12390.28 |
|        0.13 |  273 | 1516 |    4 |  121 |      1637 |    0.073916 | 0.968000 | 0.137344 |            23220 |        12131.66 |
|        0.14 |  301 | 1488 |    4 |  121 |      1609 |    0.075202 | 0.968000 | 0.139562 |            22800 |        11912.23 |
|        0.15 |  335 | 1454 |    4 |  121 |      1575 |    0.076825 | 0.968000 | 0.142353 |            22290 |        11645.77 |
|        0.16 |  373 | 1416 |    4 |  121 |      1537 |    0.078725 | 0.968000 | 0.145608 |            21720 |        11347.96 |
|        0.17 |  417 | 1372 |    4 |  121 |      1493 |    0.081045 | 0.968000 | 0.149567 |            21060 |        11003.13 |
|        0.18 |  453 | 1336 |    4 |  121 |      1457 |    0.083047 | 0.968000 | 0.152971 |            20520 |        10721.00 |
|        0.19 |  490 | 1299 |    6 |  119 |      1418 |    0.083921 | 0.952000 | 0.154245 |            20205 |        10556.43 |
|        0.20 |  515 | 1274 |    6 |  119 |      1393 |    0.085427 | 0.952000 | 0.156785 |            19830 |        10360.50 |
|        0.21 |  541 | 1248 |    7 |  118 |      1366 |    0.086384 | 0.944000 | 0.158283 |            19560 |        10219.44 |
|        0.22 |  572 | 1217 |    7 |  118 |      1335 |    0.088390 | 0.944000 | 0.161644 |            19095 |         9976.49 |
|        0.23 |  617 | 1172 |    8 |  117 |      1289 |    0.090768 | 0.936000 | 0.165488 |            18540 |         9686.52 |
|        0.24 |  659 | 1130 |    9 |  116 |      1246 |    0.093098 | 0.928000 | 0.169220 |            18030 |         9420.06 |
|        0.25 |  696 | 1093 |   10 |  115 |      1208 |    0.095199 | 0.920000 | 0.172543 |            17595 |         9192.79 |
|        0.26 |  728 | 1061 |   11 |  114 |      1175 |    0.097021 | 0.912000 | 0.175385 |            17235 |         9004.70 |
|        0.27 |  759 | 1030 |   12 |  113 |      1143 |    0.098863 | 0.904000 | 0.178233 |            16890 |         8824.45 |
|        0.28 |  791 |  998 |   13 |  112 |      1110 |    0.100901 | 0.896000 | 0.181377 |            16530 |         8636.36 |
|        0.29 |  823 |  966 |   15 |  110 |      1076 |    0.102230 | 0.880000 | 0.183181 |            16290 |         8510.97 |
|        0.30 |  848 |  941 |   17 |  108 |      1049 |    0.102955 | 0.864000 | 0.183986 |            16155 |         8440.44 |
|        0.31 |  878 |  911 |   17 |  108 |      1019 |    0.105986 | 0.864000 | 0.188811 |            15705 |         8205.33 |
|        0.32 |  903 |  886 |   18 |  107 |       993 |    0.107754 | 0.856000 | 0.191413 |            15450 |         8072.10 |
|        0.33 |  928 |  861 |   18 |  107 |       968 |    0.110537 | 0.856000 | 0.195791 |            15075 |         7876.18 |
|        0.34 |  958 |  831 |   19 |  106 |       937 |    0.113127 | 0.848000 | 0.199623 |            14745 |         7703.76 |
|        0.35 |  984 |  805 |   20 |  105 |       910 |    0.115385 | 0.840000 | 0.202899 |            14475 |         7562.70 |
|        0.36 | 1006 |  783 |   20 |  105 |       888 |    0.118243 | 0.840000 | 0.207305 |            14145 |         7390.28 |
|        0.37 | 1037 |  752 |   21 |  104 |       856 |    0.121495 | 0.832000 | 0.212029 |            13800 |         7210.03 |
|        0.38 | 1057 |  732 |   21 |  104 |       836 |    0.124402 | 0.832000 | 0.216441 |            13500 |         7053.29 |
|        0.39 | 1084 |  705 |   22 |  103 |       808 |    0.127475 | 0.824000 | 0.220793 |            13215 |         6904.39 |
|        0.40 | 1116 |  673 |   24 |  101 |       774 |    0.130491 | 0.808000 | 0.224694 |            12975 |         6779.00 |
|        0.41 | 1136 |  653 |   27 |   98 |       751 |    0.130493 | 0.784000 | 0.223744 |            13035 |         6810.34 |
|        0.42 | 1161 |  628 |   28 |   97 |       725 |    0.133793 | 0.776000 | 0.228235 |            12780 |         6677.12 |
|        0.43 | 1186 |  603 |   28 |   97 |       700 |    0.138571 | 0.776000 | 0.235152 |            12405 |         6481.19 |
|        0.44 | 1214 |  575 |   28 |   97 |       672 |    0.144345 | 0.776000 | 0.243413 |            11985 |         6261.76 |
|        0.45 | 1238 |  551 |   34 |   91 |       642 |    0.141745 | 0.728000 | 0.237288 |            12345 |         6449.84 |
|        0.46 | 1260 |  529 |   35 |   90 |       619 |    0.145396 | 0.720000 | 0.241935 |            12135 |         6340.13 |
|        0.47 | 1268 |  521 |   35 |   90 |       611 |    0.147300 | 0.720000 | 0.244565 |            12015 |         6277.43 |
|        0.48 | 1290 |  499 |   37 |   88 |       587 |    0.149915 | 0.704000 | 0.247191 |            11925 |         6230.41 |
|        0.49 | 1305 |  484 |   39 |   86 |       570 |    0.150877 | 0.688000 | 0.247482 |            11940 |         6238.24 |
|        0.50 | 1319 |  470 |   42 |   83 |       553 |    0.150090 | 0.664000 | 0.244838 |            12090 |         6316.61 |
|        0.51 | 1330 |  459 |   43 |   82 |       541 |    0.151571 | 0.656000 | 0.246246 |            12045 |         6293.10 |
|        0.52 | 1353 |  436 |   46 |   79 |       515 |    0.153398 | 0.632000 | 0.246875 |            12060 |         6300.94 |
|        0.53 | 1375 |  414 |   48 |   77 |       491 |    0.156823 | 0.616000 | 0.250000 |            11970 |         6253.92 |
|        0.54 | 1393 |  396 |   48 |   77 |       473 |    0.162791 | 0.616000 | 0.257525 |            11700 |         6112.85 |
|        0.55 | 1413 |  376 |   51 |   74 |       450 |    0.164444 | 0.592000 | 0.257391 |            11760 |         6144.20 |
|        0.56 | 1433 |  356 |   53 |   72 |       428 |    0.168224 | 0.576000 | 0.260398 |            11700 |         6112.85 |
|        0.57 | 1450 |  339 |   54 |   71 |       410 |    0.173171 | 0.568000 | 0.265421 |            11565 |         6042.32 |
|        0.58 | 1469 |  320 |   55 |   70 |       390 |    0.179487 | 0.560000 | 0.271845 |            11400 |         5956.11 |
|        0.59 | 1487 |  302 |   55 |   70 |       372 |    0.188172 | 0.560000 | 0.281690 |            11130 |         5815.05 |
|        0.60 | 1501 |  288 |   57 |   68 |       356 |    0.191011 | 0.544000 | 0.282744 |            11160 |         5830.72 |
|        0.61 | 1522 |  267 |   59 |   66 |       333 |    0.198198 | 0.528000 | 0.288210 |            11085 |         5791.54 |
|        0.62 | 1540 |  249 |   61 |   64 |       313 |    0.204473 | 0.512000 | 0.292237 |            11055 |         5775.86 |
|        0.63 | 1558 |  231 |   62 |   63 |       294 |    0.214286 | 0.504000 | 0.300716 |            10905 |         5697.49 |
|        0.64 | 1571 |  218 |   64 |   61 |       279 |    0.218638 | 0.488000 | 0.301980 |            10950 |         5721.00 |
|        0.65 | 1582 |  207 |   67 |   58 |       265 |    0.218868 | 0.464000 | 0.297436 |            11145 |         5822.88 |
|        0.66 | 1597 |  192 |   71 |   54 |       246 |    0.219512 | 0.432000 | 0.291105 |            11400 |         5956.11 |
|        0.67 | 1610 |  179 |   72 |   53 |       232 |    0.228448 | 0.424000 | 0.296919 |            11325 |         5916.93 |
|        0.68 | 1623 |  166 |   73 |   52 |       218 |    0.238532 | 0.416000 | 0.303207 |            11250 |         5877.74 |
|        0.69 | 1636 |  153 |   74 |   51 |       204 |    0.250000 | 0.408000 | 0.310030 |            11175 |         5838.56 |
|        0.70 | 1646 |  143 |   76 |   49 |       192 |    0.255208 | 0.392000 | 0.309148 |            11265 |         5885.58 |
|        0.71 | 1648 |  141 |   78 |   47 |       188 |    0.250000 | 0.376000 | 0.300319 |            11475 |         5995.30 |
|        0.72 | 1661 |  128 |   79 |   46 |       174 |    0.264368 | 0.368000 | 0.307692 |            11400 |         5956.11 |
|        0.73 | 1674 |  115 |   80 |   45 |       160 |    0.281250 | 0.360000 | 0.315789 |            11325 |         5916.93 |
|        0.74 | 1690 |   99 |   81 |   44 |       143 |    0.307692 | 0.352000 | 0.328358 |            11205 |         5854.23 |
|        0.75 | 1698 |   91 |   84 |   41 |       132 |    0.310606 | 0.328000 | 0.319066 |            11445 |         5979.62 |
|        0.76 | 1705 |   84 |   86 |   39 |       123 |    0.317073 | 0.312000 | 0.314516 |            11580 |         6050.16 |
|        0.77 | 1715 |   74 |   87 |   38 |       112 |    0.339286 | 0.304000 | 0.320675 |            11550 |         6034.48 |
|        0.78 | 1726 |   63 |   89 |   36 |        99 |    0.363636 | 0.288000 | 0.321429 |            11625 |         6073.67 |
|        0.79 | 1731 |   58 |   92 |   33 |        91 |    0.362637 | 0.264000 | 0.305556 |            11910 |         6222.57 |
|        0.80 | 1736 |   53 |   93 |   32 |        85 |    0.376471 | 0.256000 | 0.304762 |            11955 |         6246.08 |
|        0.81 | 1743 |   46 |   96 |   29 |        75 |    0.386667 | 0.232000 | 0.290000 |            12210 |         6379.31 |
|        0.82 | 1752 |   37 |   96 |   29 |        66 |    0.439394 | 0.232000 | 0.303665 |            12075 |         6308.78 |
|        0.83 | 1757 |   32 |   98 |   27 |        59 |    0.457627 | 0.216000 | 0.293478 |            12240 |         6394.98 |
|        0.84 | 1760 |   29 |  101 |   24 |        53 |    0.452830 | 0.192000 | 0.269663 |            12555 |         6559.56 |
|        0.85 | 1763 |   26 |  103 |   22 |        48 |    0.458333 | 0.176000 | 0.254335 |            12750 |         6661.44 |
|        0.86 | 1769 |   20 |  103 |   22 |        42 |    0.523810 | 0.176000 | 0.263473 |            12660 |         6614.42 |
|        0.87 | 1773 |   16 |  105 |   20 |        36 |    0.555556 | 0.160000 | 0.248447 |            12840 |         6708.46 |
|        0.88 | 1777 |   12 |  108 |   17 |        29 |    0.586207 | 0.136000 | 0.220779 |            13140 |         6865.20 |
|        0.89 | 1779 |   10 |  111 |   14 |        24 |    0.583333 | 0.112000 | 0.187919 |            13470 |         7037.62 |
|        0.90 | 1781 |    8 |  117 |    8 |        16 |    0.500000 | 0.064000 | 0.113475 |            14160 |         7398.12 |
|        0.91 | 1782 |    7 |  117 |    8 |        15 |    0.533333 | 0.064000 | 0.114286 |            14145 |         7390.28 |
|        0.92 | 1782 |    7 |  119 |    6 |        13 |    0.461538 | 0.048000 | 0.086957 |            14385 |         7515.67 |
|        0.93 | 1783 |    6 |  121 |    4 |        10 |    0.400000 | 0.032000 | 0.059259 |            14610 |         7633.23 |
|        0.94 | 1787 |    2 |  121 |    4 |         6 |    0.666667 | 0.032000 | 0.061069 |            14550 |         7601.88 |
|        0.95 | 1788 |    1 |  122 |    3 |         4 |    0.750000 | 0.024000 | 0.046512 |            14655 |         7656.74 |

### Held-out comparison

There were 157 cancellations and 2,235 negatives. The no-skill AP reference was 0.0656354515. AP measures the ranking of class-1 probabilities. Recall, precision, F1, confusion counts and cost use each model's frozen threshold.

| Model                       |   Fitting orders |   Threshold | Selection source           |      Test AP |       Recall |    Precision |           F1 |   TN |   FP |   FN |   TP |   Flagged |   Total cost INR |   INR per 1,000 |
|:----------------------------|-----------------:|------------:|:---------------------------|-------------:|-------------:|-------------:|-------------:|-----:|-----:|-----:|-----:|----------:|-----------------:|----------------:|
| Default Logistic Regression |             9568 |        0.13 | Five-fold training OOF     | 0.3344601125 | 0.5159235669 | 0.2587859425 | 0.3446808511 | 2003 |  232 |   76 |   81 |       313 |            12600 |     5267.558528 |
| Neural challenger           |             7654 |        0.63 | Internal neural validation | 0.2981852542 | 0.5031847134 | 0.2020460358 | 0.2883211679 | 1923 |  312 |   78 |   79 |       391 |            14040 |     5869.565217 |

Confusion columns use actual and predicted labels in [0, 1] order. The logistic confusion cells and integer cost matched Tasks 14 and 16 exactly. Logistic AP matched its eight-decimal checkpoint within half a displayed unit. Both confusion-based costs matched the sum of individual error costs.

| Metric    |         Manual |        Library |   Absolute difference | Model                       |
|:----------|---------------:|---------------:|----------------------:|:----------------------------|
| Precision | 0.258785942492 | 0.258785942492 |                     0 | Default Logistic Regression |
| Recall    | 0.515923566879 | 0.515923566879 |                     0 | Default Logistic Regression |
| F1        | 0.344680851064 | 0.344680851064 |                     0 | Default Logistic Regression |
| Precision | 0.202046035806 | 0.202046035806 |                     0 | Neural challenger           |
| Recall    | 0.503184713376 | 0.503184713376 |                     0 | Neural challenger           |
| F1        | 0.288321167883 | 0.288321167883 |                     0 | Neural challenger           |

### Business and predictive trade-offs

Each difference subtracts the logistic result from the neural result. A positive cost difference means higher neural cost. Relative change uses logistic cost as its denominator.

| Metric                        |   Neural minus logistic |
|:------------------------------|------------------------:|
| Average precision             |          -0.03627485827 |
| Recall (percentage points)    |          -1.27388535    |
| Precision (percentage points) |          -5.673990669   |
| Missed cancellations          |           2             |
| Unnecessary calls             |          80             |
| Total flagged                 |          78             |
| Total cost (INR)              |        1440             |
| Cost per 1,000 (INR)          |         602.006689      |
| Relative cost change (%)      |          11.42857143    |

Default Logistic Regression has higher AP. Default Logistic Regression has more detected cancellations. Default Logistic Regression has lower simulated cost.

False negatives are missed cancellations. False positives are unnecessary confirmation calls. Flagged orders give the total confirmation workload. The assigned INR penalties cover prediction errors. Infrastructure, maintenance, staffing expenses and inference latency remain unmeasured.

Logistic regression adds inspectable feature contributions on the log-odds scale. Its coefficients describe associations. The nonlinear hidden layers make direct feature-level interpretation more difficult. Task 15 SHAP values explain the separate XGBoost booster. Both models need the restaurant lookup and scikit-learn preprocessing. Neural inference also requires PyTorch and the saved weights. Part E's cancellation endpoint retains the Stage 2 pipeline and JSON threshold contract.

### Student recommendation

I recommend serving Default Logistic Regression with the cost-optimized threshold of 0.13. On the held-out test set, it achieved a higher PR-AUC (0.3345 versus 0.2982), precision (25.88% versus 20.20%), and recall (51.59% versus 50.32%) than the neural network.

Logistic Regression is also easier to interpret because its coefficients provide inspectable feature-level associations, whereas the neural network relies on nonlinear hidden layers.

From a business perspective, Logistic Regression achieved a lower simulated cost of INR 5,267.56 per 1,000 orders compared with INR 5,869.57 for the neural network, representing a 10.26% cost reduction. It also generated 80 fewer false alerts and missed two fewer cancellations.

Considering predictive performance, interpretability, and operating cost, Logistic Regression is the preferred deployment model for this dataset. However, real-world validation is necessary before production deployment.

*AI-use disclosure. This recommendation was drafted with AI assistance and reviewed by the student.*

<!-- recommendation reviewed -->

### Limitations

The data are synthetic. The neural model used fewer fitting orders, and weighted BCE scores may need probability calibration. The assignment requires shared Stage 2 preprocessing fitted on the entire training partition, including internal validation rows. Using that validation set for both epoch selection and threshold selection can make its cost estimate optimistic. One held-out split cannot establish general superiority. Scoring assumes rider workload is available at checkout and uses historical restaurant average preparation time. Actual operating costs may differ.

Task 21 numerical verification and recommendation review are complete. Part B Stage 3 is complete and locally verified.
