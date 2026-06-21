# import numpy as np
# import pandas as pd
# import seaborn as sns
# import matplotlib.pyplot as plt
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.model_selection import cross_val_score
# from sklearn.metrics import r2_score
# from sklearn.model_selection import GridSearchCV
# from sklearn.naive_bayes import GaussianNB


# df = pd.read_csv("tested.csv",encoding="latin1")

# # print(df.head(n=20))

# df.drop(["PassengerId","Name","SibSp","Parch","Ticket","Cabin","Embarked"],axis="columns",inplace=True)

# df["Sex"] = df["Sex"].map({"female": 0, "male": 1})
# df['Age'].fillna(df['Age'].mean(),inplace=True)
# x=df.drop("Survived",axis=1)
# y=df.Survived

# # print(df.head(n=20))

# X_train, X_test, y_train, y_test = train_test_split(
#     x, y, test_size=0.25, random_state=42)

# model = GaussianNB()

# model.fit(X_train,y_train)
# model.predict(X_test)

# print(model.score(X_test,y_test))




# Titanic Survival Prediction using Naive Bayes

# ================== Importing Libraries ==================
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report
)

# ================== Load Dataset ==================
df = pd.read_csv("tested.csv", encoding="latin1")

# ================== Data Preprocessing ==================
# ================== Data Preprocessing ==================
# Drop irrelevant columns
df.drop(["PassengerId", "Name", "SibSp", "Parch", "Ticket", "Cabin", "Embarked"],
        axis="columns", inplace=True)

# Convert categorical column 'Sex' into numeric
df["Sex"] = df["Sex"].map({"female": 0, "male": 1})

# Handle missing values in 'Age'
df["Age"].fillna(df["Age"].mean(), inplace=True)

# 🚨 Handle any other NaN values
df.fillna(df.mean(numeric_only=True), inplace=True)

# Features (X) and Target (y)
X = df.drop("Survived", axis=1)
y = df["Survived"]


# ================== Train-Test Split ==================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# ================== Feature Scaling ==================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ================== Model Training ==================
model = GaussianNB()
model.fit(X_train, y_train)

# ================== Prediction ==================
y_pred = model.predict(X_test)

# ================== Evaluation ==================
print("🔹 Model Evaluation")
print("----------------------------")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ================== Confusion Matrix Heatmap ==================
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d",
            cmap="Blues", cbar=False,
            xticklabels=["Not Survived", "Survived"],
            yticklabels=["Not Survived", "Survived"])
plt.title("Confusion Matrix Heatmap")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ================== Cross-Validation ==================
cv_scores = cross_val_score(model, X, y, cv=5)
print("🔹 Cross-Validation")
print("----------------------------")
print("Scores:", cv_scores)
print("Mean Accuracy:", cv_scores.mean())
