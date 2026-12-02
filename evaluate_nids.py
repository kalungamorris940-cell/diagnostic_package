from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from shield import NSL_FEATURES, build_model, classify_label, read_nsl

# =========================================================
# SHIELD OFFICIAL NSL-KDD TEST DIAGNOSTIC
# =========================================================

TRAIN_FILE = Path("data") / "KDDTrain+.txt"
TEST_FILE = Path("data") / "KDDTest+.txt"
REPORT_FILE = Path("shield_official_test_report.txt")
THRESHOLD = 0.90  # Fixed from the prior validation experiment.
TREES = 200
LABELS = ["normal", "attack"]


def verify_binary_test_file(path):
    """Confirm the official test input has 41 features plus binary label."""
    if not path.is_file():
        raise SystemExit(f"Test dataset not found: {path}")

    first_line = path.open("r", encoding="utf-8-sig").readline()
    separator = "\t" if "\t" in first_line else ","
    raw = pd.read_csv(path, header=None, sep=separator)

    if raw.shape[1] != 42:
        raise SystemExit(
            f"Expected the 42-column binary-labelled test file "
            f"(41 features + label); found {raw.shape[1]} columns. "
            "No model was trained and no report was saved."
        )

    raw_labels = raw.iloc[:, 41].astype(str).str.strip().str.lower()
    found = set(raw_labels.unique())
    allowed = {"normal", "attack", "normal.", "attack."}
    if not found or not found.issubset(allowed) or "normal" not in found or not (found & {"attack", "attack."}):
        raise SystemExit(
            "The test file has 42 columns, but its final column does not "
            f"contain the expected Normal/Attack labels. Found: {sorted(found)}"
        )

    return raw, raw_labels


def main():
    print("\n========================================")
    print(" SHIELD OFFICIAL TEST DIAGNOSTIC")
    print("========================================")
    print(f"Fixed threshold: {THRESHOLD:.2f}")

    for path in (TRAIN_FILE, TEST_FILE):
        if not path.is_file():
            raise SystemExit(f"Dataset not found: {path}")

    print("\n[1] Verifying official test dataset format...")
    raw_test, raw_test_labels = verify_binary_test_file(TEST_FILE)
    print(f"Verified: {raw_test.shape[1]} columns (41 features + binary label)")
    print(f"Test rows: {len(raw_test):,}")
    print("Test labels:", ", ".join(sorted(raw_test_labels.unique())))

    print("\n[2] Loading both datasets with SHIELD's reader...")
    train_df = read_nsl(TRAIN_FILE)
    test_df = read_nsl(TEST_FILE)
    X_train = train_df[NSL_FEATURES].copy()
    X_test = test_df[NSL_FEATURES].copy()
    y_train = train_df["label"].map(classify_label)
    y_test = test_df["label"].map(classify_label)

    if y_train.isna().any() or y_test.isna().any():
        raise SystemExit("A label could not be classified; evaluation stopped.")
    if set(y_test.unique()) != set(LABELS):
        raise SystemExit(f"Unexpected mapped test labels: {sorted(y_test.unique())}")

    print(f"Training rows: {len(X_train):,}")
    print(f"Official test rows: {len(X_test):,}")
    print("Training labels:", y_train.value_counts().to_dict())
    print("Test labels:", y_test.value_counts().to_dict())

    print("\n[3] Training a fresh Random Forest model...")
    model = build_model(SimpleNamespace(trees=TREES))
    model.fit(X_train, y_train)

    print("\n[4] Evaluating once on the official test set...")
    classes = list(model.classes_)
    attack_index = classes.index("attack")
    attack_probabilities = model.predict_proba(X_test)[:, attack_index]
    predictions = np.where(attack_probabilities >= THRESHOLD, "attack", "normal")

    accuracy = accuracy_score(y_test, predictions)
    recall = recall_score(y_test, predictions, pos_label="attack", zero_division=0)
    precision = precision_score(y_test, predictions, pos_label="attack", zero_division=0)
    f1 = f1_score(y_test, predictions, pos_label="attack", zero_division=0)
    matrix = confusion_matrix(y_test, predictions, labels=LABELS)
    tn, fp, fn, tp = matrix.ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    lines = [
        "SHIELD OFFICIAL NSL-KDD TEST DIAGNOSTIC",
        "========================================",
        f"Threshold: {THRESHOLD:.2f} (fixed from prior validation experiment)",
        f"Random Forest trees: {TREES}",
        f"Training records: {len(X_train)}",
        f"Official test records: {len(X_test)}",
        "Test file format: 42 columns (41 features + binary label)",
        "",
        f"Accuracy: {accuracy:.4%}",
        f"Attack recall: {recall:.4%}",
        f"Attack precision: {precision:.4%}",
        f"Attack F1: {f1:.4%}",
        f"False-positive rate: {fpr:.4%}",
        "",
        "Confusion matrix (rows=actual, columns=predicted):",
        "                 Normal   Attack",
        f"Actual normal    {tn:7d}  {fp:7d}",
        f"Actual attack    {fn:7d}  {tp:7d}",
        "",
        "Limitations:",
        "- This measures binary Normal/Attack classification, not recall for each attack type.",
        "- NSL-KDD is a historical benchmark and does not represent all current network traffic or threats.",
        "- The 0.90 threshold was chosen using a separate validation experiment; the earlier validation results do not guarantee test performance.",
        "- One benchmark evaluation does not establish real-world deployment performance.",
    ]
    report = "\n".join(lines)
    print("\n" + report)
    REPORT_FILE.write_text(report + "\n", encoding="utf-8")
    print(f"\nReport saved: {REPORT_FILE}")
    print("The existing shield_nids.joblib was not loaded or changed.")


if __name__ == "__main__":
    main()
