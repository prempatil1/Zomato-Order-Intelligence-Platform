"""Reproduce Part C Tasks 1–4 with python -m scripts.partC_customer_intelligence."""

import hashlib
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.analysis import calculate_log_skewness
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
               + "\n\nTask 5 remains pending.\n")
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


def main() -> None:
    """Publish Tasks 1–4 together after all numerical and integrity checks."""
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
    assert protected_hashes() == before, "A source dataset or completed Part A/B artefact changed during the run."
    with TemporaryDirectory(dir=REPORT.parent) as directory:
        staged = Path(directory) / REPORT.name
        staged.write_text(report, encoding="utf-8")
        staged.replace(REPORT)
    print(f"Tasks 1–4 numerical checks passed. {len(customers):,} customers. Selected K={result.selected_k}. "
          f"Customers by cluster: {profiles['Customers'].to_dict()}. "
          f"Components for 95% variance: {projection.components_95}. {anomaly_summary} Wrote {REPORT.as_posix()}.")


if __name__ == "__main__":
    main()
