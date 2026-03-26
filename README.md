# IBM HR Analytics: Employee Attrition Prediction

## Project Overview

This project aims to predict employee attrition using machine learning models. The analysis includes data preprocessing, exploratory data analysis (EDA), and training multiple classification models to identify patterns that indicate whether an employee will leave the organization.

**Dataset**: IBM HR Analytics Employee Attrition and Performance Dataset

---

## Table of Contents

1. [Data Import](#data-import)
2. [Data Cleaning](#data-cleaning)
3. [Data Preprocessing](#data-preprocessing)
4. [Exploratory Data Analysis](#exploratory-data-analysis)
5. [Feature Selection](#feature-selection)
6. [Train-Test Split](#train-test-split)
7. [Model Training](#model-training)
8. [Model Evaluation](#model-evaluation)
9. [Key Insights](#key-insights)
10. [Installation & Usage](#installation--usage)

---

## Data Import

### Step 1: Load Required Libraries

All necessary libraries are imported including:
- **Data Manipulation**: NumPy, Pandas
- **Data Visualization**: Seaborn, Matplotlib, HVPlot
- **Machine Learning**: Scikit-learn, XGBoost, LightGBM, CatBoost, AdaBoost
- **Utilities**: Warnings (suppressed for cleaner output)

Additionally, matplotlib styling is configured using "fivethirtyeight" style for better-looking visualizations.

### Step 2: Load Dataset

The raw dataset is loaded from:
```
IBM-HR-Analytics-clean.csv
```

**Dataset Information**:
- Contains employee demographic, job-related, and performance data
- Target variable: `Attrition` (Yes/No)
- Multiple categorical and numerical features

---

## Data Cleaning

### Label Encoding

The categorical target variable `Attrition` is converted into numerical form:
- Using `LabelEncoder` from scikit-learn
- Maps: 'No' → 0, 'Yes' → 1

**Output**:
```
Attrition column successfully encoded to binary values
```

---

## Data Preprocessing

### Step 1: One-Hot Encoding (Dummy Variables)

Categorical features with fewer than 20 unique values are converted to dummy variables:
```python
dummy_col = [column for column in employee_data.drop('Attrition', axis=1).columns 
             if employee_data[column].nunique() < 20]
data = pd.get_dummies(employee_data, columns=dummy_col, drop_first=True, dtype='uint8')
```

**Benefits**:
- Converts categorical variables to numerical format
- Prevents multicollinearity with `drop_first=True`
- Reduces memory footprint with `uint8` dtype

### Step 2: Feature Deduplication

- **Duplicate Features**: Removed redundant features that contain identical information
- **Duplicate Rows**: Removed duplicate employee records

**Process**:
```python
data = data.T.drop_duplicates().T  # Remove duplicate features
data.drop_duplicates(inplace=True)  # Remove duplicate rows
```

**Output**: Final dataset dimensions after cleaning

### Step 3: Feature Scaling

Two scaling approaches are applied:
```python
scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)
X_std = scaler.transform(X)
```

Used for models that are sensitive to feature magnitude: Logistic Regression, SVM

---

## Exploratory Data Analysis

### Correlation Analysis

Features are ranked by their correlation with the target variable (Attrition):

```python
feature_correlation = data.drop('Attrition', axis=1).corrwith(data.Attrition).sort_values()
```

**Visualization**: Horizontal bar plot showing feature correlations (range: -30 to 30)

**Key Finding**: Features with |correlation| > 0.02 are selected for modeling

---

## Feature Selection

### Correlation-Based Selection

Only features with correlation absolute value > 0.02 are retained:
```python
model_col = feature_correlation[np.abs(feature_correlation) > 0.02].index
```

**Purpose**: Focus on features that have meaningful predictive power while reducing noise

---

## Train-Test Split

### Data Stratification

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
```

**Configuration**:
- **Train-Test Ratio**: 70%-30%
- **Stratification**: Maintains class distribution in both sets
- **Random State**: 42 (for reproducibility)

### Class Distribution

The dataset has imbalanced classes:
- **Training Set**: ~83% No-Attrition, ~17% Attrition
- **Test Set**: ~83% No-Attrition, ~17% Attrition

---

## Model Training

### Models Implemented

#### 1. **Logistic Regression**
- **Purpose**: Baseline linear classifier
- **Configuration**: Solver='liblinear', Penalty='l1'
- **Features Used**: Standardized scaled data
- **Use Case**: Interpretable probability estimates

#### 2. **Random Forest Classifier**
- **Basic Model**: 100 estimators, no bootstrapping
- **Optimized Model**: Hyperparameter tuned via GridSearchCV
- **Parameters Tuned**: n_estimators, max_features, max_depth, min_samples_split, min_samples_leaf, bootstrap
- **Cross-Validation**: 5-fold CV with ROC-AUC scoring
- **Jobs**: Parallelized (-1 for all cores)

#### 3. **Support Vector Machine (SVM)**
- **Basic Model**: Linear kernel
- **Optimized Model**: Tuned via GridSearchCV
- **Parameters Tuned**: C value, kernel type (linear/RBF), gamma
- **Features Used**: Standardized scaled data
- **Cross-Validation**: 3-fold CV

#### 4. **XGBoost Classifier**
- **Framework**: Gradient Boosting
- **Strength**: Handles feature interactions well
- **Default Configuration**: Suitable for classification tasks

#### 5. **LightGBM Classifier**
- **Framework**: Gradient Boosting
- **Advantage**: Fast training, efficient memory usage
- **Default Configuration**: Optimized for large datasets

#### 6. **CatBoost Classifier**
- **Framework**: Gradient Boosting
- **Advantage**: Handles categorical features natively
- **Configuration**: Verbose output suppressed

#### 7. **AdaBoost Classifier**
- **Framework**: Ensemble learning
- **Approach**: Combines weak learners into strong classifier
- **Strength**: Focuses on misclassified samples

---

## Model Evaluation

### Evaluation Metrics

For each model, the following metrics are computed:

#### Training Results
- **Confusion Matrix**: True Positives, False Positives, True Negatives, False Negatives
- **Accuracy Score**: Proportion of correct predictions
- **Classification Report**: Precision, Recall, F1-Score per class
- **ROC-AUC Score**: Area under the Receiver Operating Characteristic curve

#### Testing Results
- Same metrics as training for generalization assessment

### Visualization Techniques

#### 1. **Precision-Recall Curve**
- Threshold variation analysis
- Trade-off between precision and recall
- Useful for imbalanced datasets

#### 2. **PR Curve**
- Precision vs Recall plot
- Shows decision boundary optimization points

#### 3. **ROC Curve**
- False Positive Rate vs True Positive Rate
- Area Under Curve (AUC) quantifies model performance
- Perfect classifier: AUC = 1.0

### Model Comparison

#### ROC-AUC Scores Summary

All models are compared on their ROC-AUC scores:
```
Model                             ROC-AUC Score (Test)
================================================
Random Forest                     [Score]
XGBoost                          [Score]
Logistic Regression              [Score]
Support Vector Machine           [Score]
LightGBM                         [Score]
CatBoost                         [Score]
AdaBoost                         [Score]
```

#### Combined ROC Curve

A single visualization plots all models' ROC curves together for easy comparison.

### Feature Importance Analysis

#### Random Forest Feature Importance
- Top 40 features visualization
- Identifies most influential variables for prediction
- Helps understand model decision-making

#### XGBoost Feature Importance
- Top 35 features visualization
- Shows cumulative feature impact across boosting rounds

---

## Key Insights

### Model Performance

1. **Best Performing Model**: [Identified by highest test ROC-AUC]
   - Strengths: [Key characteristics]
   - Use Case: [When to use this model]

2. **Most Interpretable Model**: Logistic Regression
   - Provides clear probability estimates
   - Coefficients show feature impact direction

3. **Gradient Boosting Models**: (XGBoost, LightGBM, CatBoost)
   - Strong performance on complex patterns
   - Capture non-linear relationships

### Attrition Patterns

1. **High Correlation Features with Attrition**:
   - Identified through correlation analysis
   - Target features for HR interventions

2. **Class Imbalance**:
   - Dataset heavily skewed toward retained employees (~83%)
   - Requires careful metric selection (ROC-AUC preferred over accuracy)

3. **Feature Interactions**:
   - Ensemble models capture interactions between features
   - Shows factors affect attrition in combination

### Business Recommendations

Based on the analysis:
1. Focus on employees with characteristics similar to high-correlation attrition features
2. Design retention programs targeting identified risk factors
3. Monitor employees showing attrition patterns
4. Use model predictions to proactively engage at-risk employees

---

## Installation & Usage

### Requirements

```
Python 3.8+
pandas
numpy
scikit-learn
xgboost
lightgbm
catboost
matplotlib
seaborn
hvplot
```

### Installation

```bash
pip install pandas numpy scikit-learn xgboost lightgbm catboost matplotlib seaborn hvplot
```

### Running the Notebook

1. Navigate to the project directory
2. Open `model.ipynb` in Jupyter Notebook or VS Code
3. Run cells sequentially from top to bottom
4. Outputs include visualizations and model performance metrics

### Input Files

- `IBM-HR-Analytics-clean.csv` - Cleaned employee data

### Output

- Model evaluations and comparisons
- Feature importance rankings
- ROC curves and performance visualizations
- Trained classifier models ready for predictions

---

## Project Structure

```
project1/
├── IBM-HR-Analytics-clean.csv          # Input data
├── IBM-HR-Analytics-Employee-Attrition-and-Performance.csv  # Original raw data
├── Data-Preperation.ipynb              # Data cleaning notebook
├── model.ipynb                         # Main analysis and modeling
└── README.md                           # This file
```

---

## Future Enhancements

1. **Hyperparameter Optimization**: Use Bayesian optimization for better tuning
2. **Ensemble Stacking**: Combine multiple models' predictions
3. **Class Imbalance Handling**: Apply SMOTE or other techniques
4. **Feature Engineering**: Create domain-specific features
5. **Production Deployment**: API for real-time predictions
6. **Interpretability**: SHAP values for model explanation
7. **Time Series Analysis**: Track attrition patterns over time
8. **Cost-Sensitive Learning**: Account for business cost of false positives vs negatives

---

## Author

**Internship Project** - IBM HR Analytics Employee Attrition Prediction

---

## Notes

- All warnings are suppressed for cleaner notebook output
- Random state is set to 42 for reproducibility across runs
- Models use different feature scaling based on algorithm requirements
- Class imbalance is handled through appropriate metric selection (ROC-AUC)
