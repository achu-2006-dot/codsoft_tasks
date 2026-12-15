# Credit Card Fraud Detection

A machine learning project that classifies credit card transactions as fraudulent or legitimate.

## Dataset
Credit card transactions dataset (fraudTrain.csv and fraudTest.csv) provided by CodSoft. Not included in this repository because of its size. Place the files in a `data/` folder to run the project.

The data is highly imbalanced: only about 0.6% of transactions are fraud.

## Approach
1. Feature engineering: transaction amount, hour of day, customer age, distance between customer and merchant, gender, city population, and transaction category (one-hot encoded)
2. A random sample of 300,000 training rows was used for faster training
3. Scaling with StandardScaler (for Logistic Regression)
4. Models: Logistic Regression, Decision Tree, Random Forest, all with class_weight="balanced" to handle the imbalance
5. Evaluation on the separate test set (555,719 transactions)

## Why not accuracy?
Because fraud is so rare, a model that predicts "legitimate" every time would reach about 99.6% accuracy while catching no fraud. So the models are compared using precision, recall, F1 and ROC-AUC for the fraud class.

## Results (fraud class, test set)
| Model | ROC-AUC | Precision | Recall | F1 |
|-------|---------|-----------|--------|-----|
| Logistic Regression | 0.9080 | 0.0227 | 0.7441 | 0.0440 |
| Decision Tree | 0.9644 | 0.1138 | 0.9329 | 0.2028 |
| Random Forest | 0.9946 | 0.4544 | 0.8932 | 0.6023 |

Accuracy is high for all models because only about 0.4% of test transactions are fraud. Precision, recall, F1 and ROC-AUC for the fraud class give a more honest picture.

**Best model: Random Forest.** It caught about 89% of fraudulent transactions (1,916 of 2,145) while raising far fewer false alarms than the other models.

## Confusion Matrices
![Logistic Regression](confusion_matrix_Logistic_Regression.png)
![Decision Tree](confusion_matrix_Decision_Tree.png)
![Random Forest](confusion_matrix_Random_Forest.png)

## How to run
pip install -r requirements.txt
python fraud_detection.py

