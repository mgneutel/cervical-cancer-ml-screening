# Cervical Cancer Screening Prediction with Machine Learning

End-to-end supervised machine learning pipeline developed in Python for the **Machine Learning in Biomedical Engineering** course (MSc in Biomedical Engineering, NOVA FCT). The project evaluates predictive models across four clinical screening targets (**Hinselmann**, **Schiller**, **Cytology**, and **Biopsy**) using the UCI Cervical Cancer Risk Factors dataset.

## Overview & Pipeline
- **Dataset:** UCI Cervical Cancer Risk Factors (`ucimlrepo` ID 383, 858 clinical records with demographic, behavioral, and medical history features).
- **Data Preprocessing & Feature Engineering:**
  - Removal of high-missingness columns (`STDs: Time since first diagnosis`, `STDs: Time since last diagnosis`) and zero-variance features (`STDs: AIDS`, `STDs: cervical condylomatosis`).
  - Imputation of missing values (mean for continuous features, rounded mode for binary features) and removal of incomplete rows.
  - Removal of highly correlated features (`|r| > 0.6`) on the training splits to reduce multicollinearity and overfitting.
  - **Class Imbalance Handling:** Applied **SMOTE** (Synthetic Minority Over-sampling Technique) exclusively on training folds/splits to address severe positive-class scarcity.
  - Feature normalization via **Min-Max Scaling**.
- **Modeling & Evaluation:**
  - Trained and compared **Random Forest**, **Support Vector Classifier (SVC)**, and **Logistic Regression** models across all four diagnostic targets.
  - Performed hyperparameter optimization via **GridSearchCV** and evaluated generalization using **5-fold Stratified Cross-Validation** (with SMOTE inside each training fold).
  - Tracked **Accuracy, Precision, Recall (Sensitivity), F1-score, Specificity, ROC-AUC**, and **Confusion Matrices**.
- **Key Takeaways:** Highlighted the clinical challenge of extreme class imbalance in medical datasets—demonstrating how high overall accuracy can mask low minority-class recall (false negatives) and why larger, richer clinical datasets are critical for diagnostic decision support.

## Repository Contents
- `cervical_cancer_screening_ml.ipynb` — Complete Jupyter Notebook with data exploration, preprocessing, model training, hyperparameter tuning, and evaluation plots.
- `logo.png` — Header asset used in the notebook.
