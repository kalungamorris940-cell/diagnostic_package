SHIELD OFFICIAL NSL-KDD TEST DIAGNOSTIC
========================================
Threshold: 0.90 (fixed from prior validation experiment)
Random Forest trees: 200
Training records: 125973
Official test records: 22544
Test file format: 42 columns (41 features + binary label)

Accuracy: 71.7974%
Attack recall: 52.1390%
Attack precision: 96.8727%
Attack F1: 67.7913%
False-positive rate: 2.2243%

Confusion matrix (rows=actual, columns=predicted):
                 Normal   Attack
Actual normal       9495      216
Actual attack       6142     6691

## Limitations:
- This measures binary Normal/Attack classification, not recall for each attack type.
- NSL-KDD is a historical benchmark and does not represent all current network traffic or threats.
- The 0.90 threshold was chosen using a separate validation experiment; the earlier validation results do not guarantee test performance.
- One benchmark evaluation does not establish real-world deployment performance.
