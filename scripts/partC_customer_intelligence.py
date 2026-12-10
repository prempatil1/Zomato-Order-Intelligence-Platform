"""Reproduce Part C Tasks 1–5 with python -m scripts.partC_customer_intelligence."""

import hashlib
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.analysis import calculate_log_skewness
from src.recommendation import (
    RESTAURANTS, USERS, evaluate_ratings, fit_recommender, recommend_five, split_ratings,
    verify_recommendation_examples,
)
from src.anomaly_detection import (
    align_truth, basket_rules, contamination_predictions, prepare_orders, score_flags, verify_evaluation_example,
)
from src.segmentation import (
    ELBOW_MARGIN, SegmentationResult, SegmentProjection, fit_customer_segments, interpret_profiles,
    project_segments, segment_profiles, verify_dunn_example, verify_task1_checkpoint,
)


CUSTOMERS = Path("data/customers.csv")
REPORT = Path("reports/partC_customer_intelligence.md")


def protected_hashes() -> dict[Path, str]:
    """Fingerprint source data and completed Part A/B outputs to check this run's write boundary."""
    paths = [*Path("data").glob("*"), *Path("models").glob("*"), Path("experiments/experiment_log.csv"),
             *REPORT.parent.glob("partA_*.md"), *REPORT.parent.glob("partB_*.md")]
    digests = {}
    for path in paths:
        if path.is_file():
            with path.open("rb") as source:
                digests[path] = hashlib.file_digest(source, "sha256").hexdigest()
    return digests


def explain_selection(result: SegmentationResult) -> str:
    """Explain the selected K from the observed WCSS reductions, elbow candidates and Dunn ranks."""
    table = result.metrics
    k = result.selected_k
    row = table.loc[k]
    gaps = table["Elbow gap"].iloc[1:-1]
    peak = gaps.idxmax()
    dunn_peak = table["Dunn"].idxmax()
    candidates = ", ".join(str(value) for value in result.elbow_candidates)
    lines = [
        "For equally spaced K, the elbow score is the vertical distance from the straight line between "
        "the endpoint WCSS values down to the observed WCSS, divided by the observed WCSS span. "
        f"The largest interior gap was {gaps.max():.6f} at K={peak}.",
        f"The comparison band was fixed at {ELBOW_MARGIN:.2f} of the WCSS span. If the peak does not "
        "exceed that margin, all six choices are eligible. Otherwise, interior choices within that margin "
        "of the peak are eligible. The highest unrounded Dunn among them wins, with smaller K breaking "
        "an exact Dunn tie.",
        f"Eligible K: {candidates}. **Selected K={k}**, with WCSS {row['WCSS']:.6f} "
        f"and Dunn {row['Dunn']:.8f}.",
    ]
    if k > table.index.min():
        lines.append(f"Moving from K={k - 1} to {k} reduced WCSS by {row['Decrease']:.6f} "
                     f"({row['Decrease (%)']:.2f}%).")
    if k < table.index.max():
        following = table.loc[k + 1]
        lines.append(f"Moving on to K={k + 1} gave a further signed reduction of {following['Decrease']:.6f} "
                     f"({following['Decrease (%)']:.2f}%).")
    if row["Dunn"] == table["Dunn"].max():
        lines.append("The selected solution also attains the highest Dunn index in the six fits.")
    else:
        lines.append(f"The highest Dunn overall was {table.at[dunn_peak, 'Dunn']:.8f} at K={dunn_peak} "
                     f"(WCSS {table.at[dunn_peak, 'WCSS']:.6f}). This alternative improves worst-case "
                     "separation relative to diameter but falls outside the WCSS elbow band.")
    if gaps.max() <= ELBOW_MARGIN:
        lines.append("Student review: the WCSS curve has no distinct interior bend under this rule. "
                     "Dunn determined the choice across all six fits.")
    elif len(result.elbow_candidates) > 1:
        lines.append("Student review: several interior bends fall within the margin. "
                     "Their measured Dunn indices determine the choice within that band.")
    elif row["Dunn"] < table["Dunn"].max():
        lines.append("Student review: the WCSS elbow and the overall Dunn maximum favour different fits.")
    if (table["Decrease"] < 0).any():
        lines.append("Student review: at least one larger K had higher fitted WCSS. K-Means can converge "
                     "to a local minimum, so interpret the observed bend with caution.")
    return "\n\n".join(lines)


def render_report(result: SegmentationResult, example: tuple[float, float, float], digest: str) -> str:
    """Format the validation, scaling, distance and selection evidence from this run."""
    z = result.standardised
    scales = pd.DataFrame({
        "Feature": z.columns, "Fitted mean": result.scaler.mean_, "Fitted scale": result.scaler.scale_,
        "Standardised mean": z.mean().to_numpy(), "Standardised population SD": z.std(ddof=0).to_numpy(),
    })
    table = result.metrics[["WCSS", "Manual WCSS", "Decrease", "Decrease (%)", "Min inter",
                            "Max diameter", "Dunn", "Elbow gap"]]
    display = table.map(lambda value: "N/A" if pd.isna(value) else f"{value:.8f}")
    error = (table["WCSS"] - table["Manual WCSS"]).abs().max()
    return "\n".join([
        "# Part C — Customer intelligence", "", "## Task 1 — Customer segmentation", "",
        f"Compare behavioural groupings of all {len(z):,} rows in `data/customers.csv` "
        f"(SHA-256 `{digest}`). This descriptive analysis uses the full customer panel. "
        "The order-level predictive split is separate.", "",
        "### Input validation and standardisation", "",
        f"The input had {z.index.nunique():,} unique, non-missing customer IDs. The four features below "
        "were numeric, finite, complete and nonconstant. Monthly orders and average basket value were "
        "nonnegative, and the two shares were in [0, 1]. IDs tracked file order through assignment. "
        "City and identifiers were excluded from all distances.", "",
        f"StandardScaler produced a {z.shape[0]:,} × {z.shape[1]} matrix by subtracting each fitted mean "
        "and dividing by the population standard deviation. Thus a one-standard-deviation change has "
        "the same scale for rupee values, order counts and shares. Original measurements were retained "
        "in customer order for later profiling.", "", scales.to_markdown(index=False, floatfmt=".10g"), "",
        "### K-Means and distance checks", "",
        "Each K used the same matrix, k-means++ initialization, 10 starts, seed 42, Lloyd's algorithm, "
        "300 maximum iterations and tolerance 0.0001. WCSS is the sum over customers of squared Euclidean "
        "distances to their assigned centroids. The independent sum agreed with fitted inertia "
        f"(maximum absolute difference {error:.3e}, rtol=1e-10, atol=1e-9). Each fit assigned every "
        "customer once, with K nonempty groups and finite centroids.", "",
        "The Dunn numerator is the smallest distance between customers in different clusters. The "
        "denominator is the largest distance between two distinct customers in the same cluster. Both "
        "use ordinary Euclidean distance on the standardised features. A singleton has diameter zero. "
        "A zero numerator is valid, while a zero maximum diameter leaves the ratio undefined.", "",
        f"For the synthetic groups {{0, 2}} and {{7, 10}}, the measured separation was {example[0]:g}, "
        f"the maximum diameter was {example[1]:g} and Dunn was {example[2]:.8f}. Swapping label names "
        "gave identical results.", "", display.to_markdown(disable_numparse=True), "",
        "Decreases compare consecutive tested K values. K=2 has no preceding fit. Selection uses full "
        "precision.", "", "### Elbow and selected K", "", explain_selection(result), "",
        "### Limitations and status", "",
        "WCSS rewards additional centroids. The elbow depends on the tested range and the stated margin. "
        "Dunn depends on two extreme point pairs and can be sensitive to overlapping groups or outliers. "
        "These synthetic customers describe one panel; segment stability on new customers is unverified.", "",
        "Task 1 runtime checks passed. The selected fit is used in Task 2.", "",
    ])


def render_task2(result: SegmentationResult, profiles: pd.DataFrame, interpretations: pd.DataFrame,
                 center_difference: float, projection: SegmentProjection) -> str:
    """Render the measured profiles, proposed actions and PCA evidence for the same fitted groups."""
    table = profiles.join(interpretations, validate="one_to_one")
    coordinates = projection.coordinates.join(interpretations[["Segment"]], validate="one_to_one")
    assert table["Segment"].is_unique and coordinates["Segment"].notna().all()
    baseline = result.original.mean().to_frame().T
    counts = profiles["Customers"]
    return "\n".join([
        "## Task 2 — Segment profiles and dimensionality reduction", "",
        f"The profiles cover the same {len(result.original):,} customers and K={result.selected_k} fit "
        "as Task 1. Customer IDs link each original measurement to its assigned group. "
        "City and customer ID play no part in the profiles or PCA.", "",
        "### Segment profiles and proposed actions", "",
        "Each feature column gives its group mean. Basket values are in INR, monthly orders are "
        "counts per month, and promotion and late-night shares are fractions from 0 to 1.", "",
        table.to_markdown(floatfmt=".6f"), "",
        "The following means across all customers provide a common reference for the three groups.", "",
        baseline.to_markdown(index=False, floatfmt=".6f"), "",
        "The first part of each name ranks the groups by mean monthly orders. The second uses the "
        "largest absolute difference from the panel mean among basket value, promotion share and "
        "late-night share, measured in panel standard deviations. Its sign indicates the direction. "
        "Tied frequency ranks or a gap below 0.05 standard deviations between the two strongest "
        "descriptors are flagged for review. Each action is a proposed pilot whose effect needs testing.", "",
        "### Principal components", "",
        "Full singular value decomposition of the four standardised customer features gives four "
        "perpendicular directions ordered by variance. Each ratio is the fraction of total variance "
        "along that direction. The cumulative column adds these fractions in order.", "",
        projection.variance.to_markdown(floatfmt=".8f"), "",
        f"PC1 and PC2 together retain {projection.variance.at['PC2', 'Cumulative (%)']:.6f}% of variance. "
        f"The first cumulative ratio to reach 0.95 at full precision occurs at "
        f"**{projection.components_95} component(s)**.", "",
        "### Centroids in the first two components", "",
        "The fitted PCA projects the three standardised K-Means centroids onto the same axes as the "
        "customers. The assignments come from the original four-dimensional fit. Equivalent PCA "
        "implementations can reverse an axis sign for every point while preserving the geometry.", "",
        coordinates[["Segment", "PC1", "PC2"]].to_markdown(floatfmt=".8f"), "",
        "### Runtime checks", "",
        f"The selected K, WCSS, Dunn index and both adjacent WCSS reductions matched the verified Task 1 "
        f"checkpoint (absolute tolerance 1e-7 for the metrics). The {len(counts)} nonempty groups "
        f"accounted for {counts.sum():,} customers and {profiles['Panel (%)'].sum():.8f}% of the panel. "
        "All group means were finite, and their customer-count-weighted averages reproduced the panel means. "
        f"The largest absolute difference between a fitted centroid in original units and its assigned "
        f"group mean was {center_difference:.3e} (absolute tolerance 1e-8 for both mean checks).", "",
        "The input and score matrices each had 1,800 rows and four columns with matching customer IDs. "
        "Scores, fitted PCA quantities and all three pairs of centroid coordinates were finite. "
        "The component vectors were orthonormal and the four nonnegative variance ratios summed to one "
        "(absolute tolerance 1e-10). The variance ordering and 95% crossing checks passed. "
        f"The largest absolute difference between a projected centroid coordinate and the corresponding "
        f"mean customer score was {projection.max_difference:.3e} (absolute tolerance 1e-8). "
        "Source data and protected Part A/B artefacts retained their pre-run SHA-256 hashes.", "",
        "### PCA limitation", "",
        "PCA favours linear combinations with high variance, which can give little weight to a behaviour "
        "that matters for marketing or separates two groups. A two-component view can therefore hide "
        "differences in promotion use or late-night ordering that the four-feature segmentation retains.", "",
        "Task 2 numerical checks passed. The segment names and proposed actions passed technical review.", "",
    ])


def training_skewness(train_ids: pd.Index) -> tuple[float, float]:
    """Reproduce Part A EDA and check against the two displayed, rounded reference values."""
    train = pd.read_csv("data/train_imputed.csv", usecols=["order_id", "delivery_time_min", "order_value_inr"],
                        dtype={"order_id": "Int64"}).set_index("order_id")
    pd.testing.assert_index_equal(train.index, train_ids)
    row = calculate_log_skewness(train).set_index("feature").loc["order_value_inr"]
    raw, logged = row["original_skewness"], row["natural_log_skewness"]
    message = "Part A skewness changed. Existing report retained. Recommendation requires re-review."
    np.testing.assert_allclose(raw, 10.5778, rtol=0, atol=0.00005, err_msg=message)
    np.testing.assert_allclose(logged, 0.667194, rtol=0, atol=0.0000005, err_msg=message)
    return float(raw), float(logged)


def recommendation_block(digest: str) -> tuple[str, str]:
    """Carry forward the review text, disclosure and the fingerprint on which they were based."""
    previous = REPORT.read_text(encoding="utf-8") if REPORT.exists() else ""
    start, end = "<!-- task4-review ", "<!-- end-task4-review -->"
    pending = "Pending manual review of the sensitivity table and training skewness."
    state, basis, text = "pending", digest, pending
    if start in previous or end in previous:
        pattern = re.escape(start) + r"(pending|reviewed) ([a-f0-9]{64}) -->\n(.*?)\n" + re.escape(end)
        match = re.search(pattern, previous, re.DOTALL)
        if not match or previous.count(start) != 1 or previous.count(end) != 1:
            raise ValueError("Ambiguous Task 4 review markers. Existing report preserved.")
        state, basis, text = match.groups()
    if state == "pending":
        status = "Final recommendation pending review."
        if text == pending:
            basis = digest
    else:
        paragraph, separator, disclosure = text.strip().partition("\n\n")
        if not paragraph.strip() or len(paragraph.split()) > 120 or not separator or not disclosure.strip():
            raise ValueError("Expected a reviewed paragraph of at most 120 words and a separate AI-use disclosure.")
        status = ("Reviewed recommendation retained." if basis == digest else
                  "Evidence changed. The retained recommendation requires re-review.")
    return f"{start}{state} {basis} -->\n{text}\n{end}\n\n{status}", status


def render_sensitivity(forests: dict[float, pd.Series], truth: pd.Series, comparison: pd.DataFrame,
                       stats: dict[str, float]) -> tuple[str, str]:
    """Compare measured alerts, missed injections and false alarms on the same benchmark."""
    table = pd.DataFrame.from_dict({level: score_flags(flags, truth) for level, flags in forests.items()},
                                   orient="index").rename_axis("Contamination")
    pd.testing.assert_series_equal(table.loc[0.01], comparison.loc["Isolation Forest"], check_names=False)
    table.insert(1, "Flagged proportion", table["Flagged"] / len(truth))
    # These are regression checks only. All report rows come from the current predictions.
    count_cols = ["Flagged", "TP", "FP", "FN", "TN"]
    message = "Task 3 checkpoint changed. Existing report retained. Recommendation requires re-review."
    np.testing.assert_array_equal(comparison.loc[["Z-score", "IQR", "Isolation Forest"], count_cols],
                                  [[120, 120, 0, 0, 11840], [156, 120, 36, 0, 11804],
                                   [120, 117, 3, 3, 11837]], err_msg=message)
    rates = comparison.loc[["Z-score", "IQR", "Isolation Forest"], ["Precision", "Recall", "F1"]]
    np.testing.assert_allclose(rates, [[1, 1, 1], [120 / 156, 1, 240 / 276], [0.975] * 3],
                               rtol=0, atol=1e-12, err_msg=message)
    # prepare_orders preserves train-then-test order and checks both partition sizes.
    train_ids = truth.index[:9568]
    raw, logged = training_skewness(train_ids)
    changes = []
    for lower, higher in zip(table.index[:-1], table.index[1:]):
        lost = int((forests[lower] & ~forests[higher]).sum())
        difference = table.loc[higher] - table.loc[lower]
        changes.append(f"From {lower:g} to {higher:g}, true detections changed by {int(difference['TP']):+d} "
                       f"and false alarms by {int(difference['FP']):+d}. Recall moved from "
                       f"{table.at[lower, 'Recall']:.4f} to {table.at[higher, 'Recall']:.4f} and precision "
                       f"from {table.at[lower, 'Precision']:.4f} to {table.at[higher, 'Precision']:.4f}. "
                       f"The higher setting dropped {lost} previously flagged orders "
                       f"({'nested' if lost == 0 else 'not nested'} for this pair).")
    best = table["F1"].max()
    winners = ", ".join(f"{level:g}" for level in table.index[table["F1"] == best])
    evidence = "\n\n".join([
        "## Task 4 — Sensitivity and limits",
        f"All three prespecified settings used the same {len(truth):,} orders, imputation and five "
        "features. Each forest used 100 trees, seed 42 and two workers. The 0.01 predictions also "
        "supply Task 3. Each fitted cutoff determines the realised flagged proportion.",
        table.to_markdown(floatfmt=".8f"),
        *changes,
        f"Highest measured forest F1 was {best:.8f} at contamination {winners}. "
        f"On the same orders, z-score F1 was {rates.at['Z-score', 'F1']:.8f} and IQR F1 was "
        f"{rates.at['IQR', 'F1']:.8f}. Repeated scoring on this synthetic benchmark provides "
        "no independent estimate of performance on future orders.",
        "### Part A skewness and masking",
        f"Across {len(train_ids):,} imputed training orders, pandas Series.skew() gave adjusted sample "
        f"skewness {raw:.8f} for basket value and {logged:.8f} after the natural log. The raw "
        "distribution has a strong right tail. Symmetric z-score limits can fit such data poorly. "
        "Many large baskets can raise the mean and standard deviation, moving the upper cutoff "
        f"outward (here INR {stats['z_high']:.6f}) and masking less extreme anomalies. "
        f"The z-score rule missed {int(comparison.at['Z-score', 'FN'])} labelled injections. "
        "This benchmark cannot establish whether less extreme, unlabelled anomalies were masked.",
    ])
    # Bind review to reported evidence and the underlying benchmark and per-order forest flags.
    fingerprint = hashlib.sha256()
    for frame in (table, comparison, pd.concat([truth, *forests.values()], axis=1)):
        fingerprint.update(frame.to_csv(lineterminator="\n").encode("utf-8"))
    fingerprint.update(repr((raw, logged, float(stats["z_high"]))).encode("ascii"))
    block, status = recommendation_block(fingerprint.hexdigest())
    section = (evidence + "\n\n### Deployment recommendation and limitations\n\n"
               + f"Current evidence SHA-256: `{fingerprint.hexdigest()}`.\n\n" + block
               + "\n")
    summary = ", ".join(f"{level:g}: {int(row['Flagged'])} flagged, F1 {row['F1']:.4f}"
                        for level, row in table.iterrows())
    return section, f"Sensitivity ({summary}). {status}"


def run_anomaly_comparison() -> tuple[str, str]:
    """Produce both anomaly sections from one prepared matrix and three forest fits."""
    features, audit = prepare_orders(Path("data/train.csv"), Path("data/test.csv"))
    z_flags, iqr_flags, stats = basket_rules(features["order_value_inr"])
    forests = contamination_predictions(features)
    forest = forests[0.01]
    predictions = {"Z-score": z_flags, "IQR": iqr_flags, "Isolation Forest": forest}

    # The detector inputs and flags are final before the benchmark IDs enter the analysis.
    injected = pd.read_csv("data/anomaly_truth.csv", usecols=["order_id"], dtype={"order_id": "Int64"},
                           skip_blank_lines=False).set_index("order_id").index
    assert len(injected) == 120, "Expected 120 rows in the original anomaly truth file."
    truth = align_truth(features.index, injected)
    excluded = injected.difference(features.index)
    positives = int(truth.sum())
    assert positives + len(excluded) == len(injected)
    verify_evaluation_example()
    comparison = pd.DataFrame.from_dict(
        {name: score_flags(flags, truth) for name, flags in predictions.items()}, orient="index"
    ).rename_axis("Method")
    coverage = (f"Cleaning excluded {len(excluded)} injected IDs"
                + (f" ({', '.join(map(str, excluded))})." if len(excluded) else "."))
    most_detected = comparison.loc[comparison["TP"] == comparison["TP"].max()]
    fewest_extras = comparison.loc[comparison["FP"] == comparison["FP"].min()]
    section = "\n".join([
        "## Task 3 — Anomaly detection, three methods", "",
        f"The descriptive analysis covers {len(features):,} unique cleaned orders from the original "
        "9,568-row training and 2,392-row test partitions. It fills missing values on a separate copy "
        "using the full-precision median of each feature across both partitions. Part B continues to "
        "use its separate, training-only preprocessing. Order IDs align predictions for evaluation. "
        "The five rows below identify all detector inputs.", "",
        audit.rename_axis("Feature").to_markdown(), "",
        "All observed inputs survived imputation unchanged, including extreme baskets. "
        "The resulting matrix contained only finite values.", "",
        "### Basket thresholds", "",
        f"The z-score subtracts the mean (INR {stats['mean']:.6f}) and divides by the population "
        f"standard deviation (INR {stats['sd']:.6f}, ddof=0). Absolute scores above 3 are flagged. "
        f"The corresponding boundaries were INR {stats['z_low']:.6f} and INR {stats['z_high']:.6f}.", "",
        f"Linear interpolation gave Q1 of INR {stats['q1']:.6f} and Q3 of INR {stats['q3']:.6f}. "
        f"Their difference, the IQR, was INR {stats['iqr']:.6f}. The fences extend 1.5 IQRs below "
        f"Q1 and above Q3, to INR {stats['low']:.6f} and INR {stats['high']:.6f}. Both rules use "
        "unrounded statistics and retain every observation. Boundary probes confirmed that exact "
        "endpoints are unflagged and the next representable values outside are flagged.", "",
        "### Isolation Forest", "",
        "One forest used 100 trees, contamination 0.01, random_state=42 and n_jobs=2. All other "
        "settings used library defaults, including max_samples='auto' (up to 256 orders per tree), "
        "max_features=1.0 and bootstrap=False. Random tree splits choose a threshold within a single "
        "feature's observed range, so the five features can be used in their original units. "
        f"The forest flagged {int(forest.sum()):,} orders ({forest.mean():.6%}). The fitted cutoff "
        "and score ties determine the realised fraction. Predictions of −1 agreed with negative "
        "decision scores, and +1 denoted all remaining orders.", "",
        "### Ground-truth coverage and comparison", "",
        f"The truth file contained {len(injected)} distinct injected order IDs. Of these, {positives} "
        f"were present among the cleaned orders (prevalence {truth.mean():.6%}). {coverage} "
        "Recall uses only the injections present in this evaluation universe.", "",
        comparison.to_markdown(floatfmt=".8f"), "",
        "Precision is TP/(TP+FP), recall is TP/(TP+FN) and F1 is 2TP/(2TP+FP+FN). "
        "A zero denominator yields zero. Every confusion table reconciled with the order count, "
        "positive count and flagged count. All three rates agreed with scikit-learn within "
        "absolute tolerance 1e-12 and zero relative tolerance. A separate reordered-ID example "
        "reproduced its known confusion counts and rates.", "",
        f"Highest number of injections detected: {', '.join(most_detected.index)} "
        f"({int(most_detected['TP'].iloc[0])} of {positives}). Fewest flags on unlabelled orders: "
        f"{', '.join(fewest_extras.index)} ({int(fewest_extras['FP'].iloc[0])}). These outcomes "
        "measure detection of synthetic abnormal baskets. An unlabelled order is a benchmark negative. "
        "The benchmark provides no independent verification of real-world fraud or normal behaviour.", "",
        "Task 3 numerical checks passed.", "",
    ])
    counts = ", ".join(f"{name} {int(count)}" for name, count in comparison["Flagged"].items())
    summary = f"{len(features):,} cleaned orders, {positives} benchmark positives. Flagged counts: {counts}."
    sensitivity, sweep_summary = render_sensitivity(forests, truth, comparison, stats)
    return section + "\n" + sensitivity, summary + " " + sweep_summary


def run_item_recommendation() -> tuple[str, str]:
    """Evaluate on held-out ratings, then refit to rank restaurants unknown to each panel user."""
    verify_recommendation_examples()
    ratings = pd.read_csv("data/interactions.csv", skip_blank_lines=False)
    train, test = split_ratings(ratings)
    model = fit_recommender(train)
    errors, predictions = evaluate_ratings(model, test)
    baseline, item_rmse = errors.loc["Global mean", "RMSE"], errors.loc["Item-based", "RMSE"]
    reduction = baseline - item_rmse
    possible = len(model.users) * len(model.restaurants)
    density = len(ratings) / possible
    sparsity = 1 - density
    split = pd.DataFrame([
        (name, len(frame), frame["user_id"].nunique(), frame["restaurant_id"].nunique())
        for name, frame in (("Full panel", ratings), ("Training", train), ("Test", test))
    ], columns=["Partition", "Ratings", "Users represented", "Restaurants represented"])
    cold_users = test.loc[~test["user_id"].isin(train["user_id"]), "user_id"]
    cold_items = test.loc[~test["restaurant_id"].isin(train["restaurant_id"]), "restaurant_id"]
    methods = predictions["Method"].value_counts().reindex(["Positive neighbours", "User mean", "Global mean"],
                                                           fill_value=0)
    assert methods.sum() == len(test) and methods["Global mean"] == len(cold_users)
    rmse_matches = 0.85 <= item_rmse <= 1.05 and reduction > 0
    sections = [
        "## Task 5 — Item-based collaborative filtering",
        f"The independent rating panel has {USERS:,} declared users and {RESTAURANTS} restaurants. "
        f"Of {possible:,} possible pairs, {len(ratings):,} had unique observed ratings "
        f"(range {ratings.rating.min()}–{ratings.rating.max()}) and {possible - len(ratings):,} were unrated. "
        f"Density was {density:.6%}. Sparsity, one minus density, was **{sparsity:.6%}**. "
        "The denominator includes users with no ratings. Ratings were never joined to the customer panel.",
        "### Rating-level holdout",
        "The split shuffled rating rows in their original CSV order with test_size=0.20 and seed 42. "
        "The two disjoint sets of user-restaurant pairs reconstructed every input rating exactly.",
        split.to_markdown(index=False),
        f"The test set contained {cold_users.nunique()} users absent from training ({len(cold_users)} ratings) "
        f"and {cold_items.nunique()} restaurants absent from training ({len(cold_items)} ratings). "
        f"The global training mean was {model.global_mean:.8f}.",
        "### How the scores were calculated",
        "Each observed training rating was centred by subtracting that user's mean across observed training "
        "ratings. Unrated entries became zero after centering. A separate observation mask keeps a rating "
        "equal to the user's mean eligible. Cosine similarity divides the dot product of two centred "
        "restaurant columns by the product of their lengths. A zero-length column has zero similarity.",
        "For each target, exclude the target itself and retain up to ten previously rated restaurants "
        "with strictly positive similarity. Sort by full-precision similarity descending, then smaller "
        "restaurant ID. Add the weighted sum of their centred ratings divided by the sum of absolute "
        "weights to the user's fitting mean. With no eligible neighbours use that mean. With no fitting "
        "ratings use the global fitting mean. Evaluation uses full-precision, unclipped predictions.",
        "The independent examples passed for observed-only centering, the hand-calculated cosine and "
        "weighted score, neighbour eligibility, both fallbacks, zero norms, the ten-neighbour limit, "
        "both tie-break rules and exclusion of rated items. Numerical checks used absolute tolerance "
        "1e-12 and zero relative tolerance. Matrix checks covered symmetry, diagonal values and cosine bounds.",
        "### Held-out rating error",
        errors.to_markdown(floatfmt=".8f"),
        f"RMSE is in rating points. The baseline minus item-based difference was {reduction:.8f} points "
        f"({100 * reduction / baseline:.4f}% relative to baseline). Manual RMSE agreed with scikit-learn. "
        f"Positive neighbours supplied {methods['Positive neighbours']:,} predictions, the user mean "
        f"supplied {methods['User mean']:,}, and the global mean supplied {methods['Global mean']:,}.",
    ]
    if reduction > 0:
        sections.append(f"The item-based predictor had lower error. Even with {sparsity:.2%} of pairs "
                        f"unrated, {methods['Positive neighbours'] / len(test):.2%} of held-out pairs had "
                        "a usable neighbour. Those overlaps allow predictions to reflect a user's relative "
                        "likes and dislikes, which a single global rating cannot express.")
    else:
        sections.append(f"The global baseline {'tied' if reduction == 0 else 'had lower error than'} the "
                        f"item-based fit. At {sparsity:.2%} sparsity, short histories restrict the evidence "
                        "for estimating similar tastes. The fallback counts above quantify missing coverage.")
    sections.extend([
        f"The assignment gives a global RMSE near 1.175 (observed difference {baseline - 1.175:+.6f}) "
        f"and item RMSE near 1.0. The expected item range 0.85–1.05 and improvement over baseline "
        f"{'were met' if rmse_matches else 'require review against the split and fallback counts above'}.",
        "### Recommendations after the full-panel refit",
        "After RMSE evaluation, a separate fit recomputed means and similarities from every rating. "
        "Every previously rated restaurant, including those rated in the test split, was excluded. "
        "All remaining scores were ranked after rounding to six decimals, with smaller IDs first on a tie.",
    ])
    full_model = fit_recommender(ratings)
    references = {1: [71, 58, 56, 46, 6], 2: [42, 68, 10, 8, 59], 3: [1, 11, 12, 13, 14]}
    lists = {}
    matches = True
    for user, reference in references.items():
        recommendations = recommend_five(full_model, user)
        ids = recommendations["restaurant_id"].tolist()
        history = ratings.loc[ratings["user_id"] == user, "restaurant_id"]
        assert len(ids) == 5 and set(ids).isdisjoint(history)
        lists[user] = ids
        matches &= ids == reference
        sections.extend([f"#### User {user}", recommendations.to_markdown(index=False, floatfmt=".6f"),
                         "Ordered IDs match the assignment." if ids == reference else
                         f"Reference differs: expected {reference}, observed {ids}. Check tied six-decimal "
                         "scores, eligible histories and neighbour counts in this table."])
        if user == 3:
            observed = ratings.loc[ratings["user_id"] == user, ["restaurant_id", "rating"]]
            count = len(observed)
            rating_sum = int(observed["rating"].sum())
            assert count == 3, f"User 3 history changed: found {count} ratings."
            assert rating_sum == 8, f"User 3 rating sum differs from verified history: {rating_sum}."
            arithmetic_mean = rating_sum / count
            np.testing.assert_allclose(full_model.user_means[user - 1], arithmetic_mean, rtol=0, atol=1e-12)
            scores_match = recommendations["Score"].eq(4).all()
            matches &= scores_match
            assert recommendations["Neighbours"].eq(1).all(), "Review changed User 3 neighbour counts."
            mean_status = ("matches" if np.isclose(arithmetic_mean, 4.0, rtol=0, atol=1e-12)
                           else "differs from")
            mean_note = f"User 3's observed mean ({arithmetic_mean:.6f}) {mean_status} the stated reference mean (4.0)."
            sections.extend(["User 3's complete observed rating history:", observed.to_markdown(index=False),
                             f"The {count} ratings sum to {rating_sum}. Their arithmetic mean "
                             f"({rating_sum}/{count}) agrees with the fitted user mean within 1e-12. {mean_note} "
                             f"All five predicted scores match the reference value 4.000000: {bool(scores_match)}. "
                             "Each prediction uses one positive neighbour. Its similarity cancels from the "
                             "weighted average, so adding the user's mean back to that neighbour's centred "
                             "rating gives the neighbour's original rating."])
    sections.append("Sparse histories limit neighbour coverage, and a cold-start user receives the same "
                    "global score for every restaurant. These synthetic preferences and rating errors "
                    "cannot establish whether customers would choose or enjoy a recommended restaurant.")
    reference_status = "match" if matches else "discrepancy"
    summary = (f"Sparsity {sparsity:.6%}; train/test ratings {len(train):,}/{len(test):,}; "
               f"global/item RMSE {baseline:.8f}/{item_rmse:.8f}. RMSE acceptance: "
               f"{'pass' if rmse_matches else 'review'}. Top-five outputs: {reference_status}. {mean_note} "
               + " ".join(f"User {user}: {ids}." for user, ids in lists.items()))
    if not (rmse_matches and matches):
        summary += " Review the assignment-reference discrepancy before acceptance."
    return "\n\n".join(sections) + "\n", summary


def main() -> None:
    """Publish Tasks 1–5 together after all numerical and integrity checks."""
    before = protected_hashes()
    customers = pd.read_csv(CUSTOMERS, skip_blank_lines=False)
    example = verify_dunn_example()
    result = fit_customer_segments(customers)
    verify_task1_checkpoint(result)
    profiles, center_difference = segment_profiles(result)
    interpretations = interpret_profiles(result, profiles)
    projection = project_segments(result)
    report = render_report(result, example, before[CUSTOMERS]) + "\n" + render_task2(
        result, profiles, interpretations, center_difference, projection
    )
    anomaly_section, anomaly_summary = run_anomaly_comparison()
    report += "\n" + anomaly_section
    item_section, item_summary = run_item_recommendation()
    report += "\n" + item_section
    assert protected_hashes() == before, "A source dataset or completed Part A/B artefact changed during the run."
    with TemporaryDirectory(dir=REPORT.parent) as directory:
        staged = Path(directory) / REPORT.name
        staged.write_text(report, encoding="utf-8")
        staged.replace(REPORT)
    print(f"Part C Tasks 1–5 numerical assertions passed. {len(customers):,} customers. Selected K={result.selected_k}. "
          f"Customers by cluster: {profiles['Customers'].to_dict()}. "
          f"Components for 95% variance: {projection.components_95}. {anomaly_summary} {item_summary} "
          f"Wrote {REPORT.as_posix()}.")


if __name__ == "__main__":
    main()
