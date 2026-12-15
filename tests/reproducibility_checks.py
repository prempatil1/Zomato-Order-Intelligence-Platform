"""Check the frozen checkout from the repository root without loading any models."""

import csv
import hashlib
import json
from pathlib import Path


TRAIN = "data/train.csv"
LOG = "experiments/experiment_log.csv"
THRESHOLD = "models/cancel_threshold.json"
RAW_SHA256 = {
    TRAIN: "6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411",
    "data/test.csv": "7efa4fba692c32f4277c14718c4eb686a9bb0ebaa07d390e413f9f4f007cdaed",
    "data/train_imputed.csv": "4c45191b9080deb7c1fd3a2fa2414e60695024636d067137de62e9f62cc6856f",
    "data/test_imputed.csv": "d629e990b3c404a4b693f5e22dbaef05d026da1119b25966fcf7b9bd2e234adc",
    LOG: "a46bd471f5f0eab715752d652cb3c74fdbc495df6ebc2a37443cc04bef621dd2",
    THRESHOLD: "4fe17d5dddfa03a3279afe2fdf875ee2161bac5dd3aa13a59c23d56bd9cec313",
}
LF_SHA256 = {
    TRAIN: "00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d",
    "data/restaurants.csv": "f72e23b27c5521a982e62f865a46e6a28c41c2af04d6e39a4904aa2c5b8c2631",
}
MODEL_SHA256 = {
    "models/eta_pipeline.joblib": "82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189",
    "models/cancel_pipeline.joblib": "0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0",
    "models/cancel_mlp.pt": "a3062c4460a3f2ec9520b35b0655d151b53f8f49a330e3d12d289bf7361bc6a3",
}
LF_JSON = ("models/eta_confidence.json", "models/rag_threshold.json", "data/judge_human_scores.json")
FINAL_METRICS = {
    "test_rmse": "5.576768138953086",
    "test_mae": "4.143538453592655",
    "test_r2": "0.8570326120455758",
}


class IntegrityError(ValueError):
    """A checked file or record differs from the frozen evidence."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise IntegrityError(message)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_csv(data: bytes) -> bytes:
    """Match the internal ETA confidence contract, preserving the final newline."""
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def check_digest(name: str, data: bytes, expected: str) -> None:
    actual = sha256(data)
    require(actual == expected, f"{name} expected {expected}, found {actual}")


def check_raw_file(name: str, expected: str) -> None:
    check_digest(name, Path(name).read_bytes(), expected)


def check_csv_content(name: str, expected: str) -> None:
    check_digest(name, normalize_csv(Path(name).read_bytes()), expected)


def check_crlf(name: str, data: bytes) -> None:
    # Removing valid pairs leaves any stray CR or LF, including the extra CR in CRCRLF.
    remaining = data.replace(b"\r\n", b"")
    require(data.endswith(b"\r\n") and b"\r" not in remaining and b"\n" not in remaining,
            f"{name} requires consistent CRLF including the final newline")


def check_line_endings() -> None:
    for name in RAW_SHA256:
        check_crlf(name, Path(name).read_bytes())
    for name in LF_JSON:
        data = Path(name).read_bytes()
        require(b"\n" in data and b"\r" not in data, f"{name} requires LF only")


def read_rows(name: str) -> list[dict[str, str]]:
    with Path(name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def check_partition(split: str, size: int, cancellations: int) -> set[str]:
    original = read_rows(f"data/{split}.csv")
    filled = read_rows(f"data/{split}_imputed.csv")
    require(len(original) == len(filled) == size, f"{split} expected {size} rows in both files")
    ids = {row["order_id"] for row in original}
    require(len(ids) == size and all(ids), f"{split} duplicate or empty order ID")
    require(all(row["cancelled"] in ("0", "1") for row in original), f"{split} invalid label")
    require(sum(row["cancelled"] == "1" for row in original) == cancellations,
            f"{split} expected {cancellations} cancellations")

    # Compare CSV fields as strings so even a changed observed decimal is visible.
    fillable = {"distance_km", "prep_time_min", "rider_load", "weather"}
    for before, after in zip(original, filled, strict=True):
        order_id = before["order_id"]
        require(after["order_id"] == order_id, f"{split} imputed order differs at {order_id}")
        require(before.keys() == after.keys(), f"{split} column mismatch")
        for column, value in before.items():
            if value == "" and column in fillable:
                require(bool(after[column]), f"{order_id} missing imputation for {column}")
            else:
                require(after[column] == value, f"{order_id} changed {column}")
    return ids


def check_orders() -> None:
    train = check_partition("train", 9568, 626)
    test = check_partition("test", 2392, 157)
    require(train.isdisjoint(test), "Training and test IDs overlap")
    require(len(train | test) == 11960, "Expected 11,960 unique orders")


def check_versions(rows: list[dict[str, str]], training_digest: str) -> None:
    for number, row in enumerate(rows, start=2):
        require(row["data_version"] == training_digest, f"{LOG} line {number} data_version mismatch")


def check_experiments() -> None:
    rows = read_rows(LOG)
    require(len(rows) == 75, "Expected 75 experiments")
    check_versions(rows, sha256(Path(TRAIN).read_bytes()))
    final = [row for row in rows if row["run_id"] == "FINAL"]
    require(len(final) == 1 and final[0]["model"] == "Lasso", "Expected one FINAL Lasso row")
    for row in rows:
        for metric, expected in FINAL_METRICS.items():
            value = expected if row["run_id"] == "FINAL" else ""
            require(row[metric] == value, f"{row['run_id']} unexpected {metric}")


def expected_threshold(training_digest: str) -> dict:
    return {
        "threshold": 0.13, "model": "Default logistic", "positive_class": 1,
        "decision_rule": "probability >= threshold", "selection_source": "training out-of-fold predictions",
        "cv_folds": 5, "cv_seed": 42, "false_negative_cost_inr": 120, "false_positive_cost_inr": 15,
        "cost_per_orders": 1000, "training_orders": 9568, "training_sha256": training_digest,
        "threshold_grid": {"start": 0.05, "end": 0.95, "step": 0.01},
        "tie_break": "highest threshold at minimum total integer cost",
        "oof_cost_inr_per_1000": 5697.115384615385,
    }


def check_threshold(contract: dict, training_digest: str) -> None:
    require(contract["training_sha256"] == training_digest, "Threshold training_sha256 mismatch")
    expected = expected_threshold(training_digest)
    require(json.dumps(contract, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True),
            "Cancellation threshold selection contract changed")


def check_threshold_file() -> None:
    check_threshold(json.loads(Path(THRESHOLD).read_bytes()), sha256(Path(TRAIN).read_bytes()))


def expect_rejection(check, *args) -> None:
    try:
        check(*args)
    except IntegrityError:
        return
    raise IntegrityError(f"{check.__name__} accepted a corrupted fixture")


def check_fixtures() -> None:
    lf = b"id,value\n1,23\n"
    crlf = b"id,value\r\n1,23\r\n"
    check_crlf("fixture", crlf)
    require(sha256(lf) != sha256(crlf), "Raw digests must distinguish LF and CRLF")
    check_digest("normalized fixture", normalize_csv(crlf), sha256(normalize_csv(lf)))
    for invalid in (lf, b"a\rb\r\n", b"a\nb\r\n", b"a\r\r\n"):
        expect_rejection(check_crlf, "fixture", invalid)
    expect_rejection(check_digest, "changed CSV", normalize_csv(crlf.replace(b"23", b"24")), sha256(lf))
    versions = [{"data_version": sha256(crlf)}, {"data_version": sha256(lf)}]
    expect_rejection(check_versions, versions, sha256(crlf))
    expect_rejection(check_threshold, expected_threshold(sha256(lf)), sha256(crlf))
    expect_rejection(check_digest, "binary", b"\x00\n\xff", sha256(b"\x00\r\n\xff"))


def main() -> int:
    """Report independent failures together, including in checkouts predating .gitattributes."""
    checks = [
        ("CRLF and LF checkout rules", check_line_endings),
        ("Split membership, order, targets and observed fields", check_orders),
        ("75 experiment versions and FINAL metrics", check_experiments),
        ("Threshold and training provenance", check_threshold_file),
        ("In-memory regression fixtures", check_fixtures),
    ]
    for label, references, verify in (
        ("Raw file", RAW_SHA256, check_raw_file),
        ("Normalized LF", LF_SHA256, check_csv_content),
        ("Binary", MODEL_SHA256, check_raw_file),
    ):
        for name, expected in references.items():
            checks.append((f"{label} SHA-256 {name}", verify, name, expected))

    failures = 0
    for label, check, *args in checks:
        try:
            check(*args)
        except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
            failures += 1
            print(f"FAIL  {label} - {exc}")
        else:
            print(f"PASS  {label}")
    print(f"Reproducibility checks: {len(checks) - failures} passed, {failures} failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
