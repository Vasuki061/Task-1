

# Titanic Dataset Preprocessing

## 📌 Project Overview

This project demonstrates a **step-by-step preprocessing pipeline** on the Titanic dataset.
It covers:

1. Importing and exploring the dataset
2. Handling missing values
3. Encoding categorical features
4. Normalizing/standardizing numerical features
5. Detecting and removing outliers

---

## 📂 Dataset

* Dataset used: **Titanic Dataset**
* Source options:

  * [Kaggle Titanic Dataset](https://www.kaggle.com/c/titanic/data) → download `train.csv`
  * OR use **Seaborn’s built-in Titanic dataset**

---

## ⚙️ Steps

### **1. Import Dataset and Explore**

```python
import pandas as pd
import seaborn as sns

# Option A: Load CSV
df = pd.read_csv("Titanic-Dataset.csv")

# Option B: Load Seaborn Titanic dataset
df = sns.load_dataset("titanic")

print(df.head())
print(df.info())
print(df.isnull().sum())
```

---

### **2. Handle Missing Values**

* Fill **numerical columns** (e.g., Age) with **median**
* Fill **categorical columns** (e.g., Embarked) with **mode**
* Drop columns with too many missing values (e.g., Cabin/Deck)

```python
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop(columns=['Cabin'], inplace=True)
```

---

### **3. Encode Categorical Features**

Convert categorical values to numbers using **One-Hot Encoding**.

```python
df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)
```

---

### **4. Normalize / Standardize Numerical Features**

Standardize values for **Age** and **Fare**.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])
```

---

### **5. Detect and Remove Outliers**

Visualize outliers with boxplots and remove them using the **IQR method**.

```python
import matplotlib.pyplot as plt
import seaborn as sns

# Boxplot
sns.boxplot(x=df['Fare'])
plt.show()

# Remove outliers
Q1 = df['Fare'].quantile(0.25)
Q3 = df['Fare'].quantile(0.75)
IQR = Q3 - Q1
df = df[(df['Fare'] >= Q1 - 1.5*IQR) & (df['Fare'] <= Q3 + 1.5*IQR)]
```

---

## ✅ Final Output

* Missing values handled
* Categorical features encoded
* Numerical features scaled
* Outliers removed
* Dataset ready for **Machine Learning modeling**

---

## 📊 Example Output

```text
Final dataset shape: (rows, columns)

Cleaned dataset preview:
   PassengerId  Survived  Pclass   Age   Fare  Sex_male  Embarked_Q  Embarked_S
0            1         0       3 -0.55 -0.51         1           0           1
1            2         1       1  0.65  0.79         0           0           0
2            3         1       3 -0.27 -0.49         0           0           1
```

---

✅ With this preprocessing pipeline, your dataset is **clean, consistent, and ML-ready**.

---


