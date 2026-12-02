SHIELD diagnostic package
========================

## Contents
- evaluate_nids.py: fixed 0.90 binary evaluation on data/KDDTrain+.txt and the binary data/KDDTest+.txt.
- diagnose_attack_categories.py: category recall diagnostic. It expects data/KDDTest+_categorized.txt, a 43-column categorized NSL-KDD test file.
- shield_official_test_report.txt: official binary test evaluation summary.
- shield_attack_category_recall.csv: per-category recall output.
- shield_attack_diagnostic.csv and shield_threshold_comparison.csv: prior diagnostic outputs.

## How to use
1. Extract these files into the root SHIELD project folder (the folder containing shield.py).
2. Keep the project's data folder alongside them.
3. Run `python evaluate_nids.py` for the binary test report.
4. To run the category diagnostic, place the 43-column categorized test file at `data\KDDTest+_categorized.txt`, then run `python diagnose_attack_categories.py`.

The category report is for diagnosis on the official test set. Do not use it to select or tune thresholds. The scripts train fresh in-memory models and do not overwrite shield_nids.joblib.
