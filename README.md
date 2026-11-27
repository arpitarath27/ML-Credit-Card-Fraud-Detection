# **Credit Card Fraud Detection**

## **1\. Project Overview**

Credit card fraud is a major challenge in the financial technology (FinTech) industry. Detecting fraudulent transactions accurately helps reduce financial losses and protect customers.

This project uses Machine Learning techniques to identify potentially fraudulent credit card transactions. It focuses on handling imbalanced data, comparing classification models, evaluating their performance, and developing a transaction risk-scoring workflow.

## **2\. Project Objectives**

* Analyse credit card transaction data.  
* Investigate class imbalance between legitimate and fraudulent transactions.  
* Perform data cleaning and exploratory data analysis.  
* Compare Logistic Regression and Random Forest models.  
* Evaluate model performance using appropriate classification metrics.  
* Develop a transaction risk-scoring workflow.

## **3\. Dataset**

**Dataset:** Credit Card Fraud Detection  
**Source:** Kaggle  
**Dataset Link:** [https\://www\.kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The dataset contains transactions made by European cardholders in September 2013\.

**Dataset details:**

* Total transactions: 284,807  
* Number of features: 30  
* Target column: `Class`  
* `Class = 0`: Legitimate transaction  
* `Class = 1`: Fraudulent transaction

**Feature description:**

* `Time`: Seconds elapsed between each transaction and the first transaction.  
* `V1` to `V28`: Anonymised features obtained through PCA transformation.  
* `Amount`: Transaction amount.  
* `Class`: Transaction label.

The dataset is highly imbalanced, with fraudulent transactions accounting for approximately 0.17% of the original records.

The dataset is not included in this repository. Refer to `data/README.md` for download instructions.

## **4\. Technologies Used**

* Python  
* Google Colab  
* Pandas  
* NumPy  
* Matplotlib  
* Seaborn  
* Scikit-learn  
* Joblib

## **5\. Project Workflow**

1. Data loading and inspection.  
2. Exploratory Data Analysis (EDA).  
3. Duplicate removal and data cleaning.  
4. Class imbalance analysis.  
5. Stratified train-test splitting.  
6. Model development using Logistic Regression and Random Forest.  
7. Model evaluation and comparison.  
8. Classification threshold selection using validation data.  
9. Final evaluation on the test dataset.  
10. Transaction risk scoring.  
11. Model saving and reloading.

## **6\. Machine Learning Models**

### **Logistic Regression**

Used as a baseline classification model. Both the original and class-balanced versions were evaluated.

### **Random Forest Classifier**

A Random Forest model was trained using `class_weight='balanced_subsample'` to address class imbalance.

The final model uses:

* 100 decision trees  
* Random state: 42  
* Classification threshold: 0.30

## **7\. Final Model Performance**

The final Random Forest model was evaluated on the held-out test dataset.

| Metric | Result |
| :---- | :---- |
| Accuracy | 99.95% |
| Precision | 94.52% |
| Recall | 72.63% |
| F1-score | 82.14% |
| Average Precision | 79.78% |

### **Confusion Matrix**

|  | Predicted Legitimate | Predicted Fraud |
| :---- | :---- | :---- |
| Actual Legitimate | 56,647 | 4 |
| Actual Fraud | 26 | 69 |

The model correctly identified 69 out of 95 fraudulent transactions in the test set. However, 26 fraudulent transactions were missed.

These results demonstrate the trade-off between identifying fraudulent transactions and minimising false alarms.

## **8\. Transaction Risk Scoring**

The system estimates a fraud score for each transaction and converts it into a risk score between 0 and 100\.

**Risk categories:**

* Low Risk: Below 10%  
* Medium Risk: 10% to below 30%  
* High Risk: 30% or above

Transactions with a predicted fraud score of at least 30% are classified as potentially fraudulent.

## **9\. Repository Structure**

```

ML-03-Credit-Card-Fraud/
│
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
│
├── data/
│   ├── README.md
│   └── sample_transactions.csv
│
├── notebooks/
│   └── ML03_Credit_Card_Fraud_Detection.ipynb
│
├── src/
│   └── fraud_detector.py
│
├── app.py
│
├── tests/
│   └── test_fraud_detector.py
│
├── results/
│   ├── model/
│   │   └── random_forest_model.pkl
│   │
│   ├── figures/
│   │   ├── class_distribution.png
│   │   ├── precision_recall_curve.png
│   │   ├── confusion_matrix.png
│   │   └── feature_importance.png
│   │
│   ├── metrics/
│   │   ├── evaluation_metrics.json
│   │   └── model_comparison.csv
│   │
│   └── predictions.csv
│
└── reports/
    └── ML03_Credit_Card_Fraud_Detection_Project_Report.pdf

```

## **10\. How to Run**

1. Clone or download this repository.  
2. Install the required Python dependencies.  
3. Download the dataset from the Kaggle link provided above.  
4. Place `creditcard.csv` inside the `data/` directory.  
5. Open the Jupyter notebook in Google Colab or Jupyter Notebook.  
6. Execute the notebook cells to reproduce the analysis and model training.

The trained model is saved using Joblib and can be loaded for transaction risk assessment.

## **11\. Limitations**

* The dataset contains very few fraudulent transactions compared with legitimate transactions.  
* The `V1` to `V28` features are anonymised, limiting interpretability.  
* The model missed 26 fraudulent transactions in the held-out test set.  
* The dataset represents historical transactions and may not reflect current fraud patterns.  
* The model has not been tested in a live banking or payment-processing environment.  
* Model scores should not be interpreted as calibrated real-world fraud probabilities.

## **12\. Future Improvements**

* Experiment with additional classification algorithms.  
* Explore advanced class-imbalance handling techniques.  
* Improve fraud detection recall while maintaining acceptable precision.  
* Develop a user-friendly transaction prediction interface.  
* Evaluate the model on newer transaction datasets.

## **13\. References**

1. Kaggle – Credit Card Fraud Detection Dataset: [https\://www\.kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)  
2. Scikit-learn Documentation: [https\://scikit-learn.org/](https://scikit-learn.org/)  
3. Pandas Documentation: [https\://pandas.pydata.org/docs/](https://pandas.pydata.org/docs/)  
4. Matplotlib Documentation: [https\://matplotlib.org/stable/](https://matplotlib.org/stable/)  
5. Seaborn Documentation: [https\://seaborn.pydata.org/](https://seaborn.pydata.org/)

---

**Project Category:** Machine Learning  
**Domain:** FinTech  
**Internship:** BLEEP Education

&nbsp;