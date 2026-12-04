"""Run Part A cleaning steps 1–4 and write the initial audit report.

Run from the repository root with:
    python -m scripts.partA_clean_and_audit
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.cleaning import clean_orders, validate_clean_orders


REFERENCE_COUNTS = {
    "Before cleaning": {"row_count": 12_400, "missing_cells": 1_245},
    "After step 1: remove exact duplicates": {"row_count": 12_000, "missing_cells": 1_200},
    "After step 2: standardise strings": {"row_count": 12_000, "missing_cells": 1_440},
    "After step 3: correct types": {"row_count": 12_000, "missing_cells": 1_440},
    "After step 4: remove impossible values": {"row_count": 11_960, "missing_cells": 1_437},
}
REPORT_PATH = Path("reports/partA_data_audit.md")


def build_reference_comparison(audit: pd.DataFrame) -> pd.DataFrame:
    """Compare actual audit records with references without replacing actual data."""

    comparison = audit.copy()
    comparison["official_reference_rows"] = comparison["stage"].map(
        lambda stage: REFERENCE_COUNTS[stage]["row_count"]
    )
    comparison["official_reference_missing_cells"] = comparison["stage"].map(
        lambda stage: REFERENCE_COUNTS[stage]["missing_cells"]
    )
    comparison["matches_reference"] = (
        comparison["row_count"].eq(comparison["official_reference_rows"])
        & comparison["missing_cells"].eq(comparison["official_reference_missing_cells"])
    )
    return comparison


def write_initial_report(audit: pd.DataFrame, comparison: pd.DataFrame) -> None:
    """Write only the Part A cleaning audit evidence available at this stage."""

    report = "\n".join(
        [
            "# Part A — Data Cleaning and Initial Audit",
            "",
            "> **Status: incomplete.** This report currently covers only cleaning steps 1–4 and post-cleaning assertions.",
            "> Train/test splitting, outlier flags, imputation, EDA, merges, NumPy analysis and hypothesis tests remain pending.",
            "",
            "## Cleaning audit (actual computed results)",
            "",
            audit.to_markdown(index=False),
            "",
            "## Reference comparison",
            "",
            "The official reference values below are comparison targets only; the audit table above is calculated from the local raw file.",
            "",
            comparison.to_markdown(index=False),
            "",
            "## Validation",
            "",
            "All required post-cleaning plain-assert checks passed for this run.",
            "",
        ]
    )
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> None:
    """Load raw orders, clean/validate them, print results and write the report."""

    raw_orders = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    cleaned_orders, audit_records = clean_orders(raw_orders)
    validate_clean_orders(cleaned_orders)

    audit = pd.DataFrame(audit_records)
    comparison = build_reference_comparison(audit)

    print("Cleaning audit (actual computed results):")
    print(audit.to_string(index=False))
    print(f"\nCleaned row count: {len(cleaned_orders)}")
    print("Data quality assertions: PASS")
    print("\nReference comparison:")
    print(comparison.to_string(index=False))

    write_initial_report(audit, comparison)
    print(f"\nWrote incomplete initial audit report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
