# Industrial Machine Failure Prediction

An end-to-end machine learning project that uses a **Random Forest Classifier** to predict whether industrial equipment is likely to experience a failure based on its operating conditions.

## Project Overview

Unexpected machine failures can cause production downtime, maintenance costs, and operational disruption. This project builds a binary classification pipeline to identify potential equipment failures from machine operating parameters.

The notebook covers:

- Dataset loading and inspection
- Data quality checks and class-imbalance analysis
- Exploratory Data Analysis (EDA)
- Feature selection and leakage prevention
- Stratified train-test splitting
- Numerical and categorical preprocessing
- Random Forest model training
- Model evaluation using multiple classification metrics
- Confusion matrix, ROC curve, and Precision-Recall curve
- Feature importance analysis
- Prediction on a new machine observation

## Dataset

The notebook expects a CSV file named **`Dataset.csv`**.

The dataset loaded in the notebook contains **10,000 rows and 10 columns**. Its columns are:

| Column | Description |
|---|---|
| `UDI` | Unique data identifier |
| `Product ID` | Product identifier |
| `Type` | Machine/product type |
| `Air temperature [K]` | Air temperature in Kelvin |
| `Process temperature [K]` | Process temperature in Kelvin |
| `Rotational speed [rpm]` | Machine rotational speed in RPM |
| `Torque [Nm]` | Machine torque in Newton-metres |
| `Tool wear [min]` | Tool wear time in minutes |
| `Target` | Binary target: `0` = No Failure, `1` = Failure |
| `Failure Type` | Failure category or `No Failure` |

The notebook's loaded dataset has 9,652 records with no failure and 348 records with failure (3.39% positive class). This makes the task an **imbalanced binary classification problem**.

> The CSV dataset is required to run the notebook. It is not included automatically with the `.ipynb` file unless it is separately provided.

## Features Used

The model uses the following input features:

- `Type`
- `Air temperature [K]`
- `Process temperature [K]`
- `Rotational speed [rpm]`
- `Torque [Nm]`
- `Tool wear [min]`

The notebook excludes:

- `UDI` and `Product ID` because they are identifiers rather than operating measurements.
- `Failure Type` to avoid using a field that directly describes the failure outcome and could leak target information.

The prediction target is `Target`.

## Machine Learning Workflow

1. **Load the dataset** – Read `Dataset.csv` into a pandas DataFrame.
2. **Inspect the data** – Review sample records, data types, and descriptive statistics.
3. **Check data quality** – Inspect missing values, duplicate rows, target distribution, and inconsistent target/failure-type combinations.
4. **Explore the data** – Visualize class distribution, failure counts by machine type, numerical correlations, and operating measurements by target class.
5. **Select features** – Keep the six operating features and the binary `Target`.
6. **Split the data** – Use an 80:20 train-test split with stratification and `random_state=42`.
7. **Preprocess features** – Apply `StandardScaler` to numerical columns and `OneHotEncoder(handle_unknown="ignore")` to the categorical `Type` column using a `ColumnTransformer`.
8. **Train the model** – Fit a `RandomForestClassifier` with 100 trees, `max_depth=10`, `class_weight="balanced"`, and `random_state=42`, within a scikit-learn Pipeline.
9. **Evaluate the model** – Calculate Accuracy, Precision, Recall, F1-score, ROC-AUC, and Average Precision (PR-AUC), and display a classification report.
10. **Visualize model performance** – Generate a confusion matrix, ROC curve, and Precision-Recall curve.
11. **Analyze feature importance** – Inspect the Random Forest feature importance scores.
12. **Predict a new observation** – Use the trained pipeline to predict the failure class and estimated failure probability for a sample machine observation.

## Technologies and Libraries

- Python
- NumPy
- pandas
- Matplotlib
- Seaborn
- scikit-learn
  - `train_test_split`
  - `ColumnTransformer`
  - `Pipeline`
  - `StandardScaler`
  - `OneHotEncoder`
  - `RandomForestClassifier`
  - Classification metrics and evaluation displays

## How to Run

### Option 1: Google Colab

1. Open `AIML_Task_1.ipynb` in Google Colab.
2. Upload `Dataset.csv` to the Colab session.
3. Ensure the file is available at `/content/Dataset.csv`, which is the path used in the notebook.
4. Run **Runtime → Run all**.

### Option 2: Run locally

1. Download the notebook and `Dataset.csv`.
2. Install the required packages:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```

3. Update the dataset path in the notebook if needed. For example:

   ```python
   dataset_path = "Dataset.csv"
   ```

4. Start Jupyter:

   ```bash
   jupyter notebook
   ```

5. Open `AIML_Task_1.ipynb` and run all cells from top to bottom.

## Evaluation Metrics

The notebook reports:

| Metric | What it measures |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of predicted failures that are actual failures |
| Recall (Sensitivity) | Proportion of actual failures correctly detected |
| F1-score | Harmonic mean of precision and recall |
| ROC-AUC | Ability to rank positive cases above negative cases across thresholds |
| Average Precision (PR-AUC) | Summary of the precision-recall curve, useful for an imbalanced dataset |

Because failures are relatively rare, accuracy should not be considered on its own. Recall, precision, F1-score, ROC-AUC, Average Precision, and the confusion matrix should also be reviewed.

## Sample Prediction

The notebook demonstrates prediction for a new observation with:

- Type: `M`
- Air temperature: `303.0 K`
- Process temperature: `313.0 K`
- Rotational speed: `1400 RPM`
- Torque: `55.0 Nm`
- Tool wear: `200 minutes`

The notebook prints the predicted class (`No Failure` or `Failure`) and the model's estimated probability of failure. This is an illustrative model prediction, not a guarantee about actual machine condition.

## Project Structure

```text
.
├── AIML_Task_1.ipynb
├── Dataset.csv
└── README.md
```

## Notes and Limitations

- The notebook expects the dataset to be supplied separately as `Dataset.csv`.
- The reported dataset size and class distribution describe the data loaded in the notebook; results may differ if a different CSV is used.
- A stratified split helps preserve class proportions in training and testing data.
- Preprocessing is fitted within the scikit-learn Pipeline, helping prevent preprocessing information from the test set from leaking into training.
- Random Forest feature importance indicates how the fitted model uses features; it does not establish causation.
- The model is an educational predictive analysis and should be validated on representative operational data before being used for real maintenance decisions.

