# Customer Churn Prediction

A machine learning project that predicts whether a bank customer will leave (churn), using customer demographics and account information.

## Dataset
Churn_Modelling.csv provided by CodSoft: 10,000 customers, 14 columns. The target column is `Exited` (1 = churned, 0 = stayed). About 20% of customers churned (2,037 of 10,000). The dataset is not included in this repository; place the file in a `data/` folder to run the project.

## Approach
1. Data cleaning: checked missing values (none), duplicate rows and duplicate customer IDs (none), validated age (18-92) and credit score (350-850) ranges, dropped identifier columns (RowNumber, CustomerId, Surname)
2. Feature engineering: BalanceSalaryRatio, TenureByAge, IsZeroBalance, ProductsPerTenure; one-hot encoding of Geography and Gender
3. 80/20 stratified train-test split, done before any fitting to avoid data leakage
4. Outlier handling: IQR clipping on CreditScore, Age and BalanceSalaryRatio (bounds calculated from training data only)
5. Scaling with StandardScaler (for Logistic Regression)
6. Models: Logistic Regression, Random Forest and Gradient Boosting (tuned with GridSearchCV, 3-fold cross-validation, on training data only)
7. Decision threshold for Gradient Boosting chosen by cross-validation on training data (0.30)
8. Evaluation with accuracy, ROC-AUC, precision, recall, F1 and confusion matrices

## Results (test set, 2,000 customers)
| Model | Accuracy | ROC-AUC | Precision (churn) | Recall (churn) | F1 (churn) |
|-------|----------|---------|-------------------|----------------|------------|
| Logistic Regression | 71.40% | 0.7826 | 0.3887 | 0.7076 | 0.5017 |
| Random Forest | 81.10% | 0.8602 | 0.5260 | 0.7199 | 0.6079 |
| Gradient Boosting (tuned) | 87.15% | 0.8693 | 0.8151 | 0.4767 | 0.6016 |
| Gradient Boosting (threshold 0.3) | 85.05% | 0.8693 | 0.6268 | 0.6560 | 0.6411 |

Best Gradient Boosting parameters: learning_rate = 0.03, max_depth = 4, n_estimators = 200, subsample = 0.8.

**Final model: Gradient Boosting with tuned threshold.** Plain Gradient Boosting has the highest accuracy (87.15%) but misses more than half of the churners (recall 47.7%). Lowering the threshold to 0.3 raises recall to 65.6% and gives the best F1 (0.64), at a cost of about 2 points of accuracy. Because only about 20% of customers churn, accuracy alone is misleading, so precision, recall, F1 and ROC-AUC are reported as well.

## Key findings
Top predictors of churn (Gradient Boosting feature importance): Age (0.35), NumOfProducts (0.26), IsActiveMember (0.11) and Balance (0.06).

## Confusion Matrices
![Logistic Regression](confusion_matrix_Logistic_Regression.png)
![Random Forest](confusion_matrix_Random_Forest.png)
![Gradient Boosting tuned](confusion_matrix_Gradient_Boosting_tuned.png)
![Gradient Boosting tuned threshold](confusion_matrix_Gradient_Boosting_tuned_threshold.png)

## How to run
pip install -r requirements.txt
python churn_prediction.py