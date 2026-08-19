# Car Evaluation Classification

A machine learning project that predicts a car's acceptability (`unacc`, `acc`, `good`, `vgood`) from six categorical attributes, using the [UCI Car Evaluation dataset](https://archive.ics.uci.edu/dataset/19/car+evaluation).

## Dataset

- **Source:** UCI Machine Learning Repository (`ucimlrepo`, dataset id `19`)
- **Rows:** 1,728 | **Features:** 6 | **Target classes:** 4
- **Features:** `buying`, `maint`, `doors`, `persons`, `lug_boot`, `safety` (all categorical)
- **Target:** `class` — `unacc`, `acc`, `good`, `vgood`
- **Class distribution:** `unacc` 1210, `acc` 384, `good` 69, `vgood` 65 (imbalanced)
- No missing values, no duplicate rows.

## Approach

1. **EDA** — class distribution, null/duplicate checks, dtype inspection.
2. **Encoding** — all categorical features and the target are mapped to ordinal integers (e.g. `low`→0, `med`→1, `high`→2, `vhigh`→3), since the categories have a natural order.
3. **Visualization** — correlation heatmap of encoded features, and a boxplot of `safety` vs. `class`.
4. **Modeling** — `RandomForestClassifier` (300 trees, `max_depth=8`, `class_weight="balanced"` to handle class imbalance), trained on an 80/20 stratified train/test split.
5. **Evaluation** — accuracy, macro precision/recall/F1, confusion matrix, classification report, and multiclass ROC-AUC (one-vs-rest).
6. **Hyperparameter tuning** — `GridSearchCV` over `max_depth`, `min_samples_split`, and `min_samples_leaf` with 5-fold `StratifiedKFold`, optimizing macro F1, followed by cross-validated scoring of the tuned model on the full dataset.

## Results (baseline Random Forest)

| Metric | Train | Test |
|---|---|---|
| Accuracy | 0.954 | 0.951 |
| Precision (macro) | 0.883 | 0.883 |
| Recall (macro) | 0.969 | 0.942 |
| F1 (macro) | 0.920 | 0.909 |
| ROC-AUC (macro, OvR) | 0.996 | 0.993 |

The model performs strongly across all four classes, including the minority classes (`good`, `vgood`), thanks to `class_weight="balanced"` and stratified splitting.

## Tech Stack

- Python, pandas
- scikit-learn (`RandomForestClassifier`, `GridSearchCV`, `StratifiedKFold`)
- seaborn, matplotlib
- `ucimlrepo` for dataset access

## Project Structure

```
.
├── Car_Evaluation.ipynb   # full notebook: EDA, encoding, modeling, evaluation, tuning
└── README.md
```

## How to Run

```bash
pip install ucimlrepo pandas scikit-learn seaborn matplotlib
jupyter notebook Car_Evaluation.ipynb
```

## Possible Next Steps

- Compare Random Forest against other models (e.g. gradient boosting, logistic regression, SVM).
- Try one-hot encoding vs. ordinal encoding and compare performance.
- Deploy the tuned model behind a simple API for live predictions.
