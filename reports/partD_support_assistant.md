# Part D — Support assistant

## Task 1 — Prompt-engineered ticket triage

Cached model `Qwen/Qwen2.5-0.5B-Instruct` on CPU in float32. Environment: Windows, Python 3.12.10, torch 2.15.0+cpu, transformers 5.27.0. Chat-template generation used greedy decoding, one beam, seed 42 and at most 48 new tokens.

Reproduce from the repository root with `python -m scripts.partD_triage`.

Both prompts classified the same ordered 100 rows from 600 synthetic tickets using `tickets.sample(100, random_state=42)`. Only the ticket text was inserted into each prompt. Both templates specified the same role, six labels and single-key JSON contract. The few-shot template added the first eligible text per category in file order. All six examples were distinct and absent by exact text from the entire evaluation sample. Both prompt strings were frozen before inference.

| Prompt    |   Evaluated |   Correct |   Accuracy |   Invalid |   Invalid rate |
|:----------|------------:|----------:|-----------:|----------:|---------------:|
| zero_shot |    100.0000 |   67.0000 |     0.6700 |    0.0000 |         0.0000 |
| few_shot  |    100.0000 |   85.0000 |     0.8500 |    0.0000 |         0.0000 |

An invalid output counts as incorrect and as a miss for its true category. For each class, the confusion row sum plus its invalid count equals its support. Undefined precision or recall is zero.

### Zero Shot

Prompt string SHA-256: `b033ab4a1d9e93665be7cde8d357177c3d1e63a0708f4faea137d6ff7a18a8c4`.

| Category        |   Support |   Invalid |   Precision |   Recall |
|:----------------|----------:|----------:|------------:|---------:|
| delivery_delay  |        18 |         0 |      1.0000 |   0.0556 |
| refund          |        13 |         0 |      1.0000 |   0.3846 |
| wrong_item      |        18 |         0 |      0.5143 |   1.0000 |
| payment_failure |        23 |         0 |      0.6296 |   0.7391 |
| food_quality    |        15 |         0 |      1.0000 |   0.9333 |
| account         |        13 |         0 |      0.6667 |   0.9231 |

Confusion matrix (rows are true categories, columns are predicted categories).

| Actual          |   delivery_delay |   refund |   wrong_item |   payment_failure |   food_quality |   account |
|:----------------|-----------------:|---------:|-------------:|------------------:|---------------:|----------:|
| delivery_delay  |                1 |        0 |           15 |                 2 |              0 |         0 |
| refund          |                0 |        5 |            1 |                 7 |              0 |         0 |
| wrong_item      |                0 |        0 |           18 |                 0 |              0 |         0 |
| payment_failure |                0 |        0 |            0 |                17 |              0 |         6 |
| food_quality    |                0 |        0 |            1 |                 0 |             14 |         0 |
| account         |                0 |        0 |            0 |                 1 |              0 |        12 |

### Few Shot

Prompt string SHA-256: `9663a9110d1d9d80797301b24f83dc43f6b9f59899e29d2f2617818dceaa43bb`.

| Category        |   Support |   Invalid |   Precision |   Recall |
|:----------------|----------:|----------:|------------:|---------:|
| delivery_delay  |        18 |         0 |      1.0000 |   0.4444 |
| refund          |        13 |         0 |      1.0000 |   0.9231 |
| wrong_item      |        18 |         0 |      0.9000 |   1.0000 |
| payment_failure |        23 |         0 |      0.7419 |   1.0000 |
| food_quality    |        15 |         0 |      1.0000 |   0.8667 |
| account         |        13 |         0 |      0.6875 |   0.8462 |

Confusion matrix (rows are true categories, columns are predicted categories).

| Actual          |   delivery_delay |   refund |   wrong_item |   payment_failure |   food_quality |   account |
|:----------------|-----------------:|---------:|-------------:|------------------:|---------------:|----------:|
| delivery_delay  |                8 |        0 |            0 |                 5 |              0 |         5 |
| refund          |                0 |       12 |            0 |                 1 |              0 |         0 |
| wrong_item      |                0 |        0 |           18 |                 0 |              0 |         0 |
| payment_failure |                0 |        0 |            0 |                23 |              0 |         0 |
| food_quality    |                0 |        0 |            2 |                 0 |             13 |         0 |
| account         |                0 |        0 |            0 |                 2 |              0 |        11 |

### Paired comparison

With examples, 21 previously incorrect tickets became correct and 3 previously correct tickets became incorrect.

Repeated synthetic complaints can share wording even when their full text differs. These measurements cover one model, one sample and one fixed set of examples. Production ticket performance is untested.

### Impact of Few-Shot Prompting

Adding six worked examples improved the ticket classification accuracy from 67% to 85%, an increase of 18 percentage points without additional model training. Few-shot prompting corrected 21 previously misclassified tickets but introduced three new errors. Refund and delivery-delay categories showed the largest gains, while payment failure achieved 100% recall. Wrong-item precision improved from 51.43% to 90%. However, delivery delay remained the weakest category, accounting for 10 of the 15 remaining errors. Food-quality and account recall also decreased slightly. Both prompts produced valid JSON for every ticket, indicating that the improvement came from better category selection rather than output formatting. Based on these results, I would prefer few-shot prompting for ticket triage, although further evaluation on diverse, real-world complaints is necessary because the synthetic dataset contains repeated and similar ticket texts.

*AI-use disclosure. AI assistance was used to draft this interpretation from the measured results.*

### Auditable responses

```jsonl
{"method": "zero_shot", "ticket_id": 111, "text": "change my phone number please help", "true": "account", "prediction": "account", "raw": "{\n  \"category\": \"account\"\n}"}
{"method": "zero_shot", "ticket_id": 420, "text": "an item is missing from my bag", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 566, "text": "an item is missing from my bag this is the third time", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 78, "text": "how do I get a refund for cancelled order please help", "true": "refund", "prediction": "refund", "raw": "{\n  \"category\": \"refund\"\n}"}
{"method": "zero_shot", "ticket_id": 182, "text": "refund not received yet very disappointed", "true": "refund", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 285, "text": "want to delete my account this is the third time", "true": "account", "prediction": "account", "raw": "{\n  \"category\": \"account\"\n}"}
{"method": "zero_shot", "ticket_id": 11, "text": "you sent the wrong order very disappointed", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 470, "text": "refund not received yet please help", "true": "refund", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 79, "text": "need reimbursement for the order this is the third time", "true": "refund", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 350, "text": "change my phone number urgent", "true": "account", "prediction": "account", "raw": "{\n  \"category\": \"account\"\n}"}
{"method": "zero_shot", "ticket_id": 56, "text": "received a different dish this is the third time", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 119, "text": "change my phone number", "true": "account", "prediction": "account", "raw": "{\n  \"category\": \"account\"\n}"}
{"method": "zero_shot", "ticket_id": 110, "text": "rider has not reached yet", "true": "delivery_delay", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 589, "text": "card declined but amount debited this is the third time", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 370, "text": "refund not received yet", "true": "refund", "prediction": "payment_failure", "raw": "{\"category\": \"payment_failure\"}"}
{"method": "zero_shot", "ticket_id": 235, "text": "half of the items are missing please help", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\": \"wrong_item\"}"}
{"method": "zero_shot", "ticket_id": 31, "text": "charged two times for one order order placed yesterday", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 213, "text": "food arrived after an hour order placed yesterday", "true": "delivery_delay", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 185, "text": "wallet balance deducted without order order placed yesterday", "true": "payment_failure", "prediction": "account", "raw": "{\n  \"category\": \"account\"\n}"}
{"method": "zero_shot", "ticket_id": 87, "text": "still waiting for my order since long this is the third time", "true": "delivery_delay", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 3, "text": "need reimbursement for the order this is the third time", "true": "refund", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 588, "text": "payment failed twice on UPI urgent", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 536, "text": "change my phone number", "true": "account", "prediction": "account", "raw": "{\n  \"category\": \"account\"\n}"}
{"method": "zero_shot", "ticket_id": 597, "text": "wallet balance deducted without order this is the third time", "true": "payment_failure", "prediction": "account", "raw": "{\n  \"category\": \"account\"\n}"}
{"method": "zero_shot", "ticket_id": 369, "text": "delivery time keeps increasing order placed yesterday", "true": "delivery_delay", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 540, "text": "update my saved address", "true": "account", "prediction": "account", "raw": "{\n  \"category\": \"account\"\n}"}
{"method": "zero_shot", "ticket_id": 73, "text": "charged two times for one order urgent", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 136, "text": "charged two times for one order please help", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 557, "text": "pizza was soggy and undercooked this is the third time", "true": "food_quality", "prediction": "food_quality", "raw": "{\n  \"category\": \"food_quality\"\n}"}
{"method": "zero_shot", "ticket_id": 438, "text": "money was deducted but order failed order placed yesterday", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 596, "text": "my order has someone else's food order placed yesterday", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 164, "text": "my order is very late please help", "true": "delivery_delay", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 83, "text": "my order has someone else's food", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 258, "text": "how do I get a refund for cancelled order order placed yesterday", "true": "refund", "prediction": "refund", "raw": "{\n  \"category\": \"refund\"\n}"}
{"method": "zero_shot", "ticket_id": 193, "text": "my order is very late please help", "true": "delivery_delay", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 454, "text": "wallet balance deducted without order", "true": "payment_failure", "prediction": "account", "raw": "{\n  \"category\": \"account\"\n}"}
{"method": "zero_shot", "ticket_id": 133, "text": "you sent the wrong order order placed yesterday", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 516, "text": "biryani tasted bad and smelled off very disappointed", "true": "food_quality", "prediction": "wrong_item", "raw": "{\"category\": \"wrong_item\"}"}
{"method": "zero_shot", "ticket_id": 442, "text": "OTP not coming to my number", "true": "account", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 276, "text": "found a hair in my food please help", "true": "food_quality", "prediction": "food_quality", "raw": "{\n  \"category\": \"food_quality\"\n}"}
{"method": "zero_shot", "ticket_id": 365, "text": "wallet balance deducted without order please help", "true": "payment_failure", "prediction": "account", "raw": "{\n  \"category\": \"account\"\n}"}
{"method": "zero_shot", "ticket_id": 30, "text": "charged two times for one order very disappointed", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\": \"payment_failure\"}"}
{"method": "zero_shot", "ticket_id": 507, "text": "card declined but amount debited please help", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 571, "text": "card declined but amount debited please help", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 25, "text": "card declined but amount debited very disappointed", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 183, "text": "card declined but amount debited urgent", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 474, "text": "how do I get a refund for cancelled order urgent", "true": "refund", "prediction": "refund", "raw": "{\n  \"category\": \"refund\"\n}"}
{"method": "zero_shot", "ticket_id": 105, "text": "change my phone number please help", "true": "account", "prediction": "account", "raw": "{\n  \"category\": \"account\"\n}"}
{"method": "zero_shot", "ticket_id": 64, "text": "I want my money back very disappointed", "true": "refund", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 491, "text": "received a different dish urgent", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 246, "text": "the food was cold and stale order placed yesterday", "true": "food_quality", "prediction": "food_quality", "raw": "{\n  \"category\": \"food_quality\"\n}"}
{"method": "zero_shot", "ticket_id": 249, "text": "found a hair in my food", "true": "food_quality", "prediction": "food_quality", "raw": "{\n  \"category\": \"food_quality\"\n}"}
{"method": "zero_shot", "ticket_id": 102, "text": "found a hair in my food order placed yesterday", "true": "food_quality", "prediction": "food_quality", "raw": "{\n  \"category\": \"food_quality\"\n}"}
{"method": "zero_shot", "ticket_id": 556, "text": "pizza was soggy and undercooked this is the third time", "true": "food_quality", "prediction": "food_quality", "raw": "{\n  \"category\": \"food_quality\"\n}"}
{"method": "zero_shot", "ticket_id": 592, "text": "refund not received yet very disappointed", "true": "refund", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 357, "text": "half of the items are missing", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 210, "text": "pizza was soggy and undercooked", "true": "food_quality", "prediction": "food_quality", "raw": "{\n  \"category\": \"food_quality\"\n}"}
{"method": "zero_shot", "ticket_id": 166, "text": "refund not received yet urgent", "true": "refund", "prediction": "wrong_item", "raw": "{\"category\": \"wrong_item\"}"}
{"method": "zero_shot", "ticket_id": 138, "text": "cannot log in to my account this is the third time", "true": "account", "prediction": "account", "raw": "{\n  \"category\": \"account\"\n}"}
{"method": "zero_shot", "ticket_id": 196, "text": "please refund the amount for this order order placed yesterday", "true": "refund", "prediction": "refund", "raw": "{\n  \"category\": \"refund\"\n}"}
{"method": "zero_shot", "ticket_id": 77, "text": "found a hair in my food please help", "true": "food_quality", "prediction": "food_quality", "raw": "{\n  \"category\": \"food_quality\"\n}"}
{"method": "zero_shot", "ticket_id": 177, "text": "wallet balance deducted without order very disappointed", "true": "payment_failure", "prediction": "account", "raw": "{\n  \"category\": \"account\"\n}"}
{"method": "zero_shot", "ticket_id": 330, "text": "please refund the amount for this order very disappointed", "true": "refund", "prediction": "refund", "raw": "{\"category\": \"refund\"}"}
{"method": "zero_shot", "ticket_id": 537, "text": "still waiting for my order since long order placed yesterday", "true": "delivery_delay", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 549, "text": "my order has someone else's food this is the third time", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 71, "text": "pizza was soggy and undercooked this is the third time", "true": "food_quality", "prediction": "food_quality", "raw": "{\n  \"category\": \"food_quality\"\n}"}
{"method": "zero_shot", "ticket_id": 562, "text": "rider has not reached yet urgent", "true": "delivery_delay", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 590, "text": "an item is missing from my bag", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 82, "text": "pizza was soggy and undercooked order placed yesterday", "true": "food_quality", "prediction": "food_quality", "raw": "{\n  \"category\": \"food_quality\"\n}"}
{"method": "zero_shot", "ticket_id": 317, "text": "pizza was soggy and undercooked please help", "true": "food_quality", "prediction": "food_quality", "raw": "{\"category\": \"food_quality\"}"}
{"method": "zero_shot", "ticket_id": 305, "text": "food arrived after an hour order placed yesterday", "true": "delivery_delay", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 7, "text": "received a different dish order placed yesterday", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 424, "text": "my order is very late this is the third time", "true": "delivery_delay", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 375, "text": "very oily and poor quality food this is the third time", "true": "food_quality", "prediction": "food_quality", "raw": "{\"category\": \"food_quality\"}"}
{"method": "zero_shot", "ticket_id": 430, "text": "card declined but amount debited this is the third time", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 538, "text": "cannot log in to my account this is the third time", "true": "account", "prediction": "account", "raw": "{\n  \"category\": \"account\"\n}"}
{"method": "zero_shot", "ticket_id": 313, "text": "my order is very late very disappointed", "true": "delivery_delay", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 239, "text": "my order has someone else's food this is the third time", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 560, "text": "my order is very late this is the third time", "true": "delivery_delay", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 433, "text": "charged two times for one order", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 287, "text": "an item is missing from my bag", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 427, "text": "an item is missing from my bag urgent", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 599, "text": "charged two times for one order urgent", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 362, "text": "want to delete my account", "true": "account", "prediction": "account", "raw": "{\n  \"category\": \"account\"\n}"}
{"method": "zero_shot", "ticket_id": 74, "text": "an item is missing from my bag order placed yesterday", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 40, "text": "cannot log in to my account please help", "true": "account", "prediction": "account", "raw": "{\n  \"category\": \"account\"\n}"}
{"method": "zero_shot", "ticket_id": 156, "text": "my order is very late please help", "true": "delivery_delay", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 219, "text": "card declined but amount debited order placed yesterday", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 371, "text": "card declined but amount debited", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 211, "text": "still waiting for my order since long order placed yesterday", "true": "delivery_delay", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 236, "text": "delivery time keeps increasing very disappointed", "true": "delivery_delay", "prediction": "wrong_item", "raw": "{\"category\": \"wrong_item\"}"}
{"method": "zero_shot", "ticket_id": 547, "text": "change my phone number very disappointed", "true": "account", "prediction": "account", "raw": "{\n  \"category\": \"account\"\n}"}
{"method": "zero_shot", "ticket_id": 61, "text": "card declined but amount debited very disappointed", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\n  \"category\": \"payment_failure\"\n}"}
{"method": "zero_shot", "ticket_id": 301, "text": "wallet balance deducted without order order placed yesterday", "true": "payment_failure", "prediction": "account", "raw": "{\n  \"category\": \"account\"\n}"}
{"method": "zero_shot", "ticket_id": 260, "text": "my order is very late very disappointed", "true": "delivery_delay", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 281, "text": "very oily and poor quality food please help", "true": "food_quality", "prediction": "food_quality", "raw": "{\"category\": \"food_quality\"}"}
{"method": "zero_shot", "ticket_id": 229, "text": "my order has someone else's food urgent", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 12, "text": "my order is very late urgent", "true": "delivery_delay", "prediction": "delivery_delay", "raw": "{\n  \"category\": \"delivery_delay\"\n}"}
{"method": "zero_shot", "ticket_id": 413, "text": "rider has not reached yet order placed yesterday", "true": "delivery_delay", "prediction": "wrong_item", "raw": "{\n  \"category\": \"wrong_item\"\n}"}
{"method": "zero_shot", "ticket_id": 84, "text": "biryani tasted bad and smelled off this is the third time", "true": "food_quality", "prediction": "food_quality", "raw": "{\n  \"category\": \"food_quality\"\n}"}
{"method": "few_shot", "ticket_id": 111, "text": "change my phone number please help", "true": "account", "prediction": "account", "raw": "{\"category\":\"account\"}"}
{"method": "few_shot", "ticket_id": 420, "text": "an item is missing from my bag", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 566, "text": "an item is missing from my bag this is the third time", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 78, "text": "how do I get a refund for cancelled order please help", "true": "refund", "prediction": "refund", "raw": "{\"category\":\"refund\"}"}
{"method": "few_shot", "ticket_id": 182, "text": "refund not received yet very disappointed", "true": "refund", "prediction": "refund", "raw": "{\"category\":\"refund\"}"}
{"method": "few_shot", "ticket_id": 285, "text": "want to delete my account this is the third time", "true": "account", "prediction": "account", "raw": "{\"category\":\"account\"}"}
{"method": "few_shot", "ticket_id": 11, "text": "you sent the wrong order very disappointed", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 470, "text": "refund not received yet please help", "true": "refund", "prediction": "refund", "raw": "{\"category\":\"refund\"}"}
{"method": "few_shot", "ticket_id": 79, "text": "need reimbursement for the order this is the third time", "true": "refund", "prediction": "refund", "raw": "{\"category\":\"refund\"}"}
{"method": "few_shot", "ticket_id": 350, "text": "change my phone number urgent", "true": "account", "prediction": "account", "raw": "{\"category\":\"account\"}"}
{"method": "few_shot", "ticket_id": 56, "text": "received a different dish this is the third time", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 119, "text": "change my phone number", "true": "account", "prediction": "account", "raw": "{\"category\":\"account\"}"}
{"method": "few_shot", "ticket_id": 110, "text": "rider has not reached yet", "true": "delivery_delay", "prediction": "account", "raw": "{\"category\":\"account\"}"}
{"method": "few_shot", "ticket_id": 589, "text": "card declined but amount debited this is the third time", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 370, "text": "refund not received yet", "true": "refund", "prediction": "refund", "raw": "{\"category\":\"refund\"}"}
{"method": "few_shot", "ticket_id": 235, "text": "half of the items are missing please help", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 31, "text": "charged two times for one order order placed yesterday", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 213, "text": "food arrived after an hour order placed yesterday", "true": "delivery_delay", "prediction": "delivery_delay", "raw": "{\"category\":\"delivery_delay\"}"}
{"method": "few_shot", "ticket_id": 185, "text": "wallet balance deducted without order order placed yesterday", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 87, "text": "still waiting for my order since long this is the third time", "true": "delivery_delay", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 3, "text": "need reimbursement for the order this is the third time", "true": "refund", "prediction": "refund", "raw": "{\"category\":\"refund\"}"}
{"method": "few_shot", "ticket_id": 588, "text": "payment failed twice on UPI urgent", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 536, "text": "change my phone number", "true": "account", "prediction": "account", "raw": "{\"category\":\"account\"}"}
{"method": "few_shot", "ticket_id": 597, "text": "wallet balance deducted without order this is the third time", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 369, "text": "delivery time keeps increasing order placed yesterday", "true": "delivery_delay", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 540, "text": "update my saved address", "true": "account", "prediction": "account", "raw": "{\"category\":\"account\"}"}
{"method": "few_shot", "ticket_id": 73, "text": "charged two times for one order urgent", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 136, "text": "charged two times for one order please help", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 557, "text": "pizza was soggy and undercooked this is the third time", "true": "food_quality", "prediction": "food_quality", "raw": "{\"category\":\"food_quality\"}"}
{"method": "few_shot", "ticket_id": 438, "text": "money was deducted but order failed order placed yesterday", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 596, "text": "my order has someone else's food order placed yesterday", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 164, "text": "my order is very late please help", "true": "delivery_delay", "prediction": "delivery_delay", "raw": "{\"category\":\"delivery_delay\"}"}
{"method": "few_shot", "ticket_id": 83, "text": "my order has someone else's food", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 258, "text": "how do I get a refund for cancelled order order placed yesterday", "true": "refund", "prediction": "refund", "raw": "{\"category\":\"refund\"}"}
{"method": "few_shot", "ticket_id": 193, "text": "my order is very late please help", "true": "delivery_delay", "prediction": "delivery_delay", "raw": "{\"category\":\"delivery_delay\"}"}
{"method": "few_shot", "ticket_id": 454, "text": "wallet balance deducted without order", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 133, "text": "you sent the wrong order order placed yesterday", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 516, "text": "biryani tasted bad and smelled off very disappointed", "true": "food_quality", "prediction": "food_quality", "raw": "{\"category\":\"food_quality\"}"}
{"method": "few_shot", "ticket_id": 442, "text": "OTP not coming to my number", "true": "account", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 276, "text": "found a hair in my food please help", "true": "food_quality", "prediction": "food_quality", "raw": "{\"category\":\"food_quality\"}"}
{"method": "few_shot", "ticket_id": 365, "text": "wallet balance deducted without order please help", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 30, "text": "charged two times for one order very disappointed", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 507, "text": "card declined but amount debited please help", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 571, "text": "card declined but amount debited please help", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 25, "text": "card declined but amount debited very disappointed", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 183, "text": "card declined but amount debited urgent", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 474, "text": "how do I get a refund for cancelled order urgent", "true": "refund", "prediction": "refund", "raw": "{\"category\":\"refund\"}"}
{"method": "few_shot", "ticket_id": 105, "text": "change my phone number please help", "true": "account", "prediction": "account", "raw": "{\"category\":\"account\"}"}
{"method": "few_shot", "ticket_id": 64, "text": "I want my money back very disappointed", "true": "refund", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 491, "text": "received a different dish urgent", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 246, "text": "the food was cold and stale order placed yesterday", "true": "food_quality", "prediction": "food_quality", "raw": "{\"category\":\"food_quality\"}"}
{"method": "few_shot", "ticket_id": 249, "text": "found a hair in my food", "true": "food_quality", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 102, "text": "found a hair in my food order placed yesterday", "true": "food_quality", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 556, "text": "pizza was soggy and undercooked this is the third time", "true": "food_quality", "prediction": "food_quality", "raw": "{\"category\":\"food_quality\"}"}
{"method": "few_shot", "ticket_id": 592, "text": "refund not received yet very disappointed", "true": "refund", "prediction": "refund", "raw": "{\"category\":\"refund\"}"}
{"method": "few_shot", "ticket_id": 357, "text": "half of the items are missing", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 210, "text": "pizza was soggy and undercooked", "true": "food_quality", "prediction": "food_quality", "raw": "{\"category\":\"food_quality\"}"}
{"method": "few_shot", "ticket_id": 166, "text": "refund not received yet urgent", "true": "refund", "prediction": "refund", "raw": "{\"category\":\"refund\"}"}
{"method": "few_shot", "ticket_id": 138, "text": "cannot log in to my account this is the third time", "true": "account", "prediction": "account", "raw": "{\"category\":\"account\"}"}
{"method": "few_shot", "ticket_id": 196, "text": "please refund the amount for this order order placed yesterday", "true": "refund", "prediction": "refund", "raw": "{\"category\":\"refund\"}"}
{"method": "few_shot", "ticket_id": 77, "text": "found a hair in my food please help", "true": "food_quality", "prediction": "food_quality", "raw": "{\"category\":\"food_quality\"}"}
{"method": "few_shot", "ticket_id": 177, "text": "wallet balance deducted without order very disappointed", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 330, "text": "please refund the amount for this order very disappointed", "true": "refund", "prediction": "refund", "raw": "{\"category\":\"refund\"}"}
{"method": "few_shot", "ticket_id": 537, "text": "still waiting for my order since long order placed yesterday", "true": "delivery_delay", "prediction": "account", "raw": "{\"category\":\"account\"}"}
{"method": "few_shot", "ticket_id": 549, "text": "my order has someone else's food this is the third time", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 71, "text": "pizza was soggy and undercooked this is the third time", "true": "food_quality", "prediction": "food_quality", "raw": "{\"category\":\"food_quality\"}"}
{"method": "few_shot", "ticket_id": 562, "text": "rider has not reached yet urgent", "true": "delivery_delay", "prediction": "account", "raw": "{\"category\":\"account\"}"}
{"method": "few_shot", "ticket_id": 590, "text": "an item is missing from my bag", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 82, "text": "pizza was soggy and undercooked order placed yesterday", "true": "food_quality", "prediction": "food_quality", "raw": "{\"category\":\"food_quality\"}"}
{"method": "few_shot", "ticket_id": 317, "text": "pizza was soggy and undercooked please help", "true": "food_quality", "prediction": "food_quality", "raw": "{\"category\":\"food_quality\"}"}
{"method": "few_shot", "ticket_id": 305, "text": "food arrived after an hour order placed yesterday", "true": "delivery_delay", "prediction": "delivery_delay", "raw": "{\"category\":\"delivery_delay\"}"}
{"method": "few_shot", "ticket_id": 7, "text": "received a different dish order placed yesterday", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 424, "text": "my order is very late this is the third time", "true": "delivery_delay", "prediction": "delivery_delay", "raw": "{\"category\":\"delivery_delay\"}"}
{"method": "few_shot", "ticket_id": 375, "text": "very oily and poor quality food this is the third time", "true": "food_quality", "prediction": "food_quality", "raw": "{\"category\":\"food_quality\"}"}
{"method": "few_shot", "ticket_id": 430, "text": "card declined but amount debited this is the third time", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 538, "text": "cannot log in to my account this is the third time", "true": "account", "prediction": "account", "raw": "{\"category\":\"account\"}"}
{"method": "few_shot", "ticket_id": 313, "text": "my order is very late very disappointed", "true": "delivery_delay", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 239, "text": "my order has someone else's food this is the third time", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 560, "text": "my order is very late this is the third time", "true": "delivery_delay", "prediction": "delivery_delay", "raw": "{\"category\":\"delivery_delay\"}"}
{"method": "few_shot", "ticket_id": 433, "text": "charged two times for one order", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 287, "text": "an item is missing from my bag", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 427, "text": "an item is missing from my bag urgent", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 599, "text": "charged two times for one order urgent", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 362, "text": "want to delete my account", "true": "account", "prediction": "account", "raw": "{\"category\":\"account\"}"}
{"method": "few_shot", "ticket_id": 74, "text": "an item is missing from my bag order placed yesterday", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 40, "text": "cannot log in to my account please help", "true": "account", "prediction": "account", "raw": "{\"category\":\"account\"}"}
{"method": "few_shot", "ticket_id": 156, "text": "my order is very late please help", "true": "delivery_delay", "prediction": "delivery_delay", "raw": "{\"category\":\"delivery_delay\"}"}
{"method": "few_shot", "ticket_id": 219, "text": "card declined but amount debited order placed yesterday", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 371, "text": "card declined but amount debited", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 211, "text": "still waiting for my order since long order placed yesterday", "true": "delivery_delay", "prediction": "account", "raw": "{\"category\":\"account\"}"}
{"method": "few_shot", "ticket_id": 236, "text": "delivery time keeps increasing very disappointed", "true": "delivery_delay", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 547, "text": "change my phone number very disappointed", "true": "account", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 61, "text": "card declined but amount debited very disappointed", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 301, "text": "wallet balance deducted without order order placed yesterday", "true": "payment_failure", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 260, "text": "my order is very late very disappointed", "true": "delivery_delay", "prediction": "payment_failure", "raw": "{\"category\":\"payment_failure\"}"}
{"method": "few_shot", "ticket_id": 281, "text": "very oily and poor quality food please help", "true": "food_quality", "prediction": "food_quality", "raw": "{\"category\":\"food_quality\"}"}
{"method": "few_shot", "ticket_id": 229, "text": "my order has someone else's food urgent", "true": "wrong_item", "prediction": "wrong_item", "raw": "{\"category\":\"wrong_item\"}"}
{"method": "few_shot", "ticket_id": 12, "text": "my order is very late urgent", "true": "delivery_delay", "prediction": "delivery_delay", "raw": "{\"category\":\"delivery_delay\"}"}
{"method": "few_shot", "ticket_id": 413, "text": "rider has not reached yet order placed yesterday", "true": "delivery_delay", "prediction": "account", "raw": "{\"category\":\"account\"}"}
{"method": "few_shot", "ticket_id": 84, "text": "biryani tasted bad and smelled off this is the third time", "true": "food_quality", "prediction": "food_quality", "raw": "{\"category\":\"food_quality\"}"}
```

## Task 2 — Retrieval index

Execution used cached `sentence-transformers/all-MiniLM-L6-v2` on CPU, Windows, Python 3.12.10, with torch 2.15.0+cpu, transformers 5.27.0, sentence-transformers 6.3.0, chromadb 1.5.9, langchain-text-splitters 1.2.0, numpy 2.2.6. Documents and queries share one encoder and the same normalization.

The corpus contains 18 distinct policies. Each embedded string uses `<doc_id>: <text>` so a quoted policy identifier travels with its terms. The two letters immediately after ZPOL- supply the category metadata.

| Representation   |   Longest (characters) |   Total chunks |
|:-----------------|-----------------------:|---------------:|
| Policy text      |                    130 |             18 |
| Indexed string   |                    142 |             18 |

Both measured maxima are below the 300-character limit. Recursive character splitting with zero overlap returned one unchanged chunk per policy in both representations. Smaller chunks could separate a refund condition from its time limit or its policy identifier.

Embedding shape (18, 384), dimension 384. Corpus norm range 1.000000000 to 1.000000119; maximum absolute deviation from one 1.192e-07. Corpus, stored and query vectors passed finite-value and unit-norm checks (absolute tolerance 1e-6, zero relative tolerance).

Persistent collection `zomato_help_center_minilm` in `chroma_store/` contains 18 records. Configured HNSW distance: `cosine`. Read-back checks matched IDs, complete indexed texts, metadata and supplied embeddings.

**Filtered query:** How long does a refund take if I cancel before the restaurant accepts my order?

Metadata filter: `where={"category": "RF"}`.

|   Rank | Document ID   | Category   | Indexed text                                                                                                                                   |   Cosine distance |   Cosine similarity |
|-------:|:--------------|:-----------|:-----------------------------------------------------------------------------------------------------------------------------------------------|------------------:|--------------------:|
|      1 | ZPOL-RF-02    | RF         | ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. |        0.28244823 |          0.71755177 |
|      2 | ZPOL-RF-03    | RF         | ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value.                        |        0.47684801 |          0.52315199 |
|      3 | ZPOL-RF-01    | RF         | ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app.                 |        0.47830933 |          0.52169067 |

Similarity equals one minus the returned cosine distance. Each similarity agreed with the direct normalized-vector dot product within 1e-5. This single filtered demonstration checks index behaviour; broader relevance evaluation is pending.

Rebuild from the repository root with `python -m scripts.partD_build_index`. The runner upserts source policies and removes obsolete IDs only in the designated collection. The local Chroma directory is Git-ignored.
