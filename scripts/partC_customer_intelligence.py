"""Reproduce Part C Task 1 from the repository root with python -m scripts.partC_customer_intelligence."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.segmentation import ELBOW_MARGIN, SegmentationResult, fit_customer_segments, verify_dunn_example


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
        "Task 1 runtime checks passed. Tasks 2–5 remain pending.", "",
    ])


def main() -> None:
    """Run only Task 1 and replace the Markdown report after the integrity checks succeed."""
    before = protected_hashes()
    customers = pd.read_csv(CUSTOMERS, skip_blank_lines=False)
    example = verify_dunn_example()
    result = fit_customer_segments(customers)
    report = render_report(result, example, before[CUSTOMERS])
    assert protected_hashes() == before, "A source dataset or completed Part A/B artefact changed during the run."
    with TemporaryDirectory(dir=REPORT.parent) as directory:
        staged = Path(directory) / REPORT.name
        staged.write_text(report, encoding="utf-8")
        staged.replace(REPORT)
    print(f"Task 1 checks passed for {len(customers):,} customers. Selected K={result.selected_k}. "
          f"Wrote {REPORT.as_posix()}.")


if __name__ == "__main__":
    main()
