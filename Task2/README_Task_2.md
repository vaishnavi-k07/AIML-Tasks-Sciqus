# AI/ML Task 2 – Investigating Suspiciously High Model Accuracy

## Project Overview

This notebook demonstrates a binary classification task using a synthetically generated dataset and a Random Forest classifier. The main objective is to train a model, evaluate its accuracy, and understand how a feature that directly contains the target information can lead to misleadingly high performance.

## Dataset

The dataset is generated inside the notebook using NumPy and pandas.

- **Number of records:** 6,000
- **Target classes:** Binary (`0` and `1`)
- **Positive class (`1`):** 120 records (2%)
- **Negative class (`0`):** 5,880 records (98%)

### Features

| Feature | Description |
|---|---|
| `feature_1` | Random values generated from a normal distribution with mean 50 and standard deviation 10 |
| `feature_2` | Random values generated from a normal distribution with mean 30 and standard deviation 5 |
| `feature_3` | Random values generated from a normal distribution with mean 100 and standard deviation 20 |
| `feature_4` | Direct copy of the target values |
| `target` | Binary target variable (`0` or `1`) |

**Important:** `feature_4` is identical to `target`. It therefore introduces target leakage: the model can learn the answer directly from an input feature instead of learning a genuine relationship.

## Workflow

1. Import NumPy, pandas, and the required scikit-learn modules.
2. Generate a synthetic dataset containing 6,000 observations.
3. Create an imbalanced binary target with 2% positive examples.
4. Add four input features, including `feature_4`, which duplicates the target.
5. Separate the input features and target variable.
6. Split the data into training and testing sets using an 80:20 split.
7. Train a `RandomForestClassifier` with 100 trees.
8. Predict the test-set labels and calculate accuracy.

## Machine Learning Model

The notebook uses:

- **Algorithm:** Random Forest Classifier
- **Number of estimators:** 100
- **Random state:** 42
- **Train-test split:** 80:20
- **Evaluation metric:** Accuracy

## Key Observation

A very high accuracy score in this experiment should not automatically be interpreted as evidence of a good predictive model.

The dataset contains a direct copy of the target in `feature_4`. This is **target leakage**, because information that would not legitimately be available as an independent predictor is supplied to the model. The severe class imbalance also means accuracy alone may hide poor performance on the minority class.

For a meaningful evaluation, remove `feature_4` and assess the model using additional metrics such as precision, recall, F1-score, balanced accuracy, ROC-AUC, and average precision. Use a stratified train-test split to preserve the class distribution in both sets.

## Requirements

Install the required packages:

```bash
pip install numpy pandas scikit-learn
```

## How to Run

### Google Colab
1. Upload `AIML_Task_2.ipynb` to Google Colab.
2. Run the notebook cells in order.

### Jupyter Notebook
1. Install the dependencies listed above.
2. Open `AIML_Task_2.ipynb` in Jupyter Notebook or JupyterLab.
3. Run all cells in order.

No external dataset file is required because the data is generated directly in the notebook.

## Project Structure

```text
.
├── AIML_Task_2.ipynb
└── README.md
```

## Conclusion

This task highlights why checking data quality and feature definitions is essential before trusting a machine learning result. A feature that duplicates the target can produce misleadingly high accuracy. Identifying and removing target leakage, accounting for class imbalance, and reporting suitable evaluation metrics are important steps toward a reliable classification model.
