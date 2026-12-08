# Part B Stage 2 — Cancellation-risk classification

## Task 9 — Framing and imbalance diagnostics

At checkout, the operations team needs to decide which orders warrant a proactive confirmation call. This supervised binary classification problem uses the observed outcome `cancelled`. The positive class (1) is a cancelled order and the negative class (0) is a non-cancelled order. The quantity of interest is `P(cancelled = 1 | order-time features)`.

For these synthetic orders, the assignment assigns INR 120 to a missed cancellation (false negative, wasted rider dispatch) and INR 15 to a flag on a non-cancelled order (false positive, a confirmation call).

### Class balance on the original Part A split

Part A allocated 80% of orders to training and 20% to testing, stratified by cancellation with seed 42. Task 9 uses the original unimputed partitions in file order. Held-out labels are used only to describe the split and report the fixed baselines.

| Dataset | Total orders | Non-cancelled orders | Cancelled orders | Non-cancelled proportion | Cancellation proportion |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 9,568 | 8,942 | 626 | 93.4574% | 6.5426% |
| Test | 2,392 | 2,235 | 157 | 93.4365% | 6.5635% |

Cancellation is rare in both partitions. Stratification preserved similar positive proportions.

The training-file SHA-256 `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411` matches the Part A checkpoint. Both partitions contain exactly labels 0 and 1 with no missing targets. Order IDs are present, unique within each partition and disjoint across partitions. The measured sizes and cancellation counts match the checkpoint. Counts cover every order and the two class proportions sum to one in each partition.

### Reporting baselines

The never-cancelled dummy was fitted on training labels alone, with one placeholder zero per order as input. Every held-out prediction was zero. Test accuracy was **93.4365%**. The independent count check gives 2,235 / 2,392 = 93.4365%, agreeing within an absolute tolerance of 1e-12.

The primary evaluation metric is precision–recall AUC, computed throughout Stage 2 as average precision (AP) with `sklearn.metrics.average_precision_score`. AP weights precision by the increase in recall as the score threshold falls. Trapezoidal integration can give a different value.

Every order received the same score, the training cancellation prevalence (0.065426). Training no-skill AP was 0.065426. The primary held-out no-skill AP reference was **0.065635**. With all scores tied, all orders enter together. Each AP equals the positive proportion of its own partition within an absolute tolerance of 1e-12.

### Why precision–recall AUC is the headline metric

The never-cancelled dummy achieves 93.4365% test accuracy while identifying zero cancellations, so accuracy alone rewards predicting the common outcome. ROC-AUC measures ranking quality but does not directly reveal the precision of rare cancellation alerts, while PR-AUC summarizes alert precision across levels of recall for cancelled orders.

Task 9 checks passed. Tasks 10–16 remain pending.
