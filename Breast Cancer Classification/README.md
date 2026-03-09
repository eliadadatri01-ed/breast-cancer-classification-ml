# 🧠 Breast Cancer Classification

Machine Learning project for breast cancer diagnosis (Benign vs Malignant classification) using multiple supervised learning models.

---

## 📌 Project Overview

This project compares different machine learning models on the Breast Cancer dataset.

The main objective is to:

- Build and evaluate multiple classification models
- Compare performance using standard metrics
- Minimize false negatives (critical in medical diagnosis)
- Identify the best performing model

---

## 📊 Models Implemented

- Decision Tree
- Decision Tree (Grid Search tuned)
- Support Vector Machine (SVM)
- Random Forest
- Logistic Regression

---

## 📈 Evaluation Metrics

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- False Negatives analysis

Special attention was given to **Recall for the Malignant (M) class**, since false negatives represent critical medical errors.

---

## 🏆 Results Summary

| Model | Accuracy | False Negatives |
|--------|----------|----------------|
| Decision Tree | 93% | 4 |
| Decision Tree (Grid) | 94% | 7 |
| SVM | 97% | 3 |
| Random Forest | 97% | 3 |
| Logistic Regression | 96% | 3 |

### Best Performing Models:
- **Random Forest**
- **SVM**

Random Forest was selected as the final model due to its robustness and high performance.



## 💾 Saved Model

The best performing model was saved as: 

`best_model_random_forest.pkl`


### ▶️ How to load the model

```python
import pickle

with open("best_model_random_forest.pkl", "rb") as f:
    model = pickle.load(f)
```


