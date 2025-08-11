# Task 5: Decision Trees and Random Forests

## 📌 Objective
The goal of this task is to explore **tree-based machine learning models** for classification, focusing on:
- Decision Tree Classifiers
- Random Forest Classifiers

We will train, visualize, evaluate, and interpret these models using the **Heart Disease Dataset**.

---

## 📊 Dataset
The dataset contains **303 patient records** with 14 features, including:
- **Numerical:** age, trestbps (resting blood pressure), chol (serum cholesterol), thalach (max heart rate achieved), etc.
- **Categorical:** sex, cp (chest pain type), fbs (fasting blood sugar), restecg (ECG results), slope, ca, thal.
- **Target variable:** `target` — 1 for presence of heart disease, 0 for absence.

---

## 🛠 Tools & Libraries
- **Python 3.x**
- `pandas`, `numpy` — data handling
- `matplotlib`, `seaborn` — visualization
- `scikit-learn` — machine learning models and evaluation

---

## 📌 Methodology

### **1. Data Preprocessing**
- Handled missing values (none in dataset).
- Converted categorical features into numerical format using **one-hot encoding** via `pd.get_dummies()`.
- Removed statistical outliers using IQR filtering.

**Final dataset shape:**  
`Rows: 290`  
`Columns: 22` (after encoding categorical variables)

---

### **2. Exploratory Data Analysis (EDA)**
- **Boxplots** revealed potential outliers in `chol`, `trestbps`, and `thalach`.
- **Scatter plots** showed a positive relationship between `thalach` and target outcome.
- **Class balance:** Slightly imbalanced (target = 1 : 54%, target = 0 : 46%).

---

### **3. Decision Tree Classifier**
- **Model:** `DecisionTreeClassifier(random_state=42)`
- **Train/Test split:** 80% / 20%

#### **Results (Full Tree)**
- **Training Accuracy:** **100%**
- **Test Accuracy:** **100%**
- **Classification Report:**
  - Precision: 1.00  
  - Recall: 1.00  
  - F1-score: 1.00  
- **Observation:** Severe overfitting — perfect train score is unrealistic for unseen data.

#### **After Controlling Depth (max_depth=5)**
- **Accuracy:** **86.83%**
- **Observation:** Overfitting reduced, better generalization.

---

### **4. Random Forest Classifier**
- **Model:** `RandomForestClassifier(n_estimators=100, random_state=42)`

#### **Results**
- **Training Accuracy:** **100%**
- **Test Accuracy:** **100%**
- **Classification Report:**
  - Precision: 1.00  
  - Recall: 1.00  
  - F1-score: 1.00  
- **Observation:** Still shows perfect accuracy — likely due to dataset size or potential data leakage.

---

### **5. Feature Importances (Random Forest)**
Top predictors:
1. `cp_2`
2. `thalach`
3. `oldpeak`
4. `ca`
5. `thal_2`

Interpretation:  
Chest pain type, maximum heart rate, and ST depression (`oldpeak`) are strong indicators of heart disease in this dataset.

---

### **6. Cross-Validation Results**
- **Decision Tree (max_depth=5):** Mean Accuracy = **98.8%** (±1.1%)
- **Random Forest:** Mean Accuracy = **98.8%** (±1.1%)

**Observation:** Both models achieve very high cross-validation accuracy, suggesting the dataset may be easily separable.

---

## 📈 Key Visuals
- Decision Tree plot showing splits.
- Feature importance bar chart (Random Forest).
- Boxplots and scatter plots from EDA.

---

## 📚 Learning Outcomes
- Decision Trees are interpretable but can overfit easily.
- Random Forests reduce variance and generally improve generalization, but here both models perform extremely well.
- Feature importance provides valuable insights into model decisions.
- Cross-validation confirms stability of results.

---
