from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from sklearn.metrics import confusion_matrix

from shield import NSL_FEATURES, build_model, classify_label, read_nsl

# This diagnostic needs the 43-column NSL-KDD test file: 41 features,
# the original attack-category label, and the difficulty field.
TRAIN_FILE = Path("data") / "KDDTrain+.txt"
TEST_FILE = Path("data") / "KDDTest+_categorized.txt"
REPORT_FILE = Path("shield_attack_category_recall.csv")
THRESHOLD = 0.90
TREES = 200


def check_categorized_test_file(path):
    if not path.is_file():
        raise SystemExit(f"Test file not found: {path}")

    with path.open("r", encoding="utf-8-sig") as source:
        first_line = source.readline()
    separator = "\t" if "\t" in first_line else ","
    raw = pd.read_csv(path, header=None, sep=separator)

    if raw.shape[1] != 43:
        raise SystemExit(
            f"Cannot calculate per-attack-category recall: {path} has "
            f"{raw.shape[1]} columns. This script requires the 43-column "
            "categorized NSL-KDD test file (41 features + original attack "
            "label + difficulty). The current 42-column binary file only "
            "contains Normal/Attack and has lost the attack names."
        )

    labels = raw.iloc[:, 41].astype(str).str.strip().str.lower()
    categories = set(labels.unique())
    if "normal" not in categories and "normal." not in categories:
        raise SystemExit("The categorized test file has no Normal records.")
    if len(categories) <= 2:
        raise SystemExit(
            "The 43-column file does not appear to contain original attack "
            "categories, so per-category recall cannot be calculated."
        )


def main():
    print("\n========================================")
    print(" SHIELD ATTACK CATEGORY RECALL DIAGNOSTIC")
    print("========================================")
    print(f"Fixed threshold: {THRESHOLD:.2f}")
    print("Checking for original test attack labels...")
    check_categorized_test_file(TEST_FILE)

    if not TRAIN_FILE.is_file():
        raise SystemExit(f"Training dataset not found: {TRAIN_FILE}")

    train_df = read_nsl(TRAIN_FILE)
    test_df = read_nsl(TEST_FILE)
    X_train = train_df[NSL_FEATURES].copy()
    y_train = train_df["label"].map(classify_label)
    X_test = test_df[NSL_FEATURES].copy()
    actual_binary = test_df["label"].map(classify_label)
    original_labels = test_df["label"].astype(str).str.strip().str.lower()

    model = build_model(SimpleNamespace(trees=TREES))
    print(f"Training fresh {TREES}-tree Random Forest...")
    model.fit(X_train, y_train)

    attack_index = list(model.classes_).index("attack")
    probabilities = model.predict_proba(X_test)[:, attack_index]
    predicted_binary = pd.Series(
        ["attack" if p >= THRESHOLD else "normal" for p in probabilities],
        index=test_df.index,
    )

    rows = []
    for category in sorted(original_labels.unique()):
        if classify_label(category) != "attack":
            continue
        mask = original_labels == category
        count = int(mask.sum())
        detected = int((predicted_binary[mask] == "attack").sum())
        rows.append({
            "attack_category": category.rstrip("."),
            "records": count,
            "detected": detected,
            "missed": count - detected,
            "recall_percent": round(100 * detected / count, 2) if count else 0.0,
        })

    report = pd.DataFrame(rows).sort_values(
        ["recall_percent", "records", "attack_category"],
        ascending=[True, False, True],
    )
    print("\nPer-category attack recall (lowest recall first):")
    print(report.to_string(index=False))
    report.to_csv(REPORT_FILE, index=False)
    print(f"\nReport saved: {REPORT_FILE}")
    print("\nThis is a diagnostic breakdown of the official test set.")
    print("Do not use these category results to tune the model or threshold.")
    print("The existing shield_nids.joblib was not loaded or changed.")


if __name__ == "__main__":
    main()

