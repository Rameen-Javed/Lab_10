from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
confusion_matrix, precision_score, recall_score,
f1_score, roc_auc_score
)
import pandas as pd
df = pd.read_csv("bank.csv", sep=";")
print(df.shape)
print(df["y"].value_counts())
numeric = ["age", "balance"]
categorical = ["job", "housing"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.20, random_state=42, stratify=y
)
print("Training:", len(X_train), "Testing:", len(X_test))
preprocessing = ColumnTransformer([
("numbers", StandardScaler(), numeric),
("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])
knn = Pipeline([
("prepare", preprocessing),
("model", KNeighborsClassifier(n_neighbors=3))
])
knn.fit(X_train, y_train)

predicted = knn.predict(X_test)
probability = knn.predict_proba(X_test)[:, 1]
print("Confusion matrix:\n", confusion_matrix(y_test, predicted))
print("Precision:", round(precision_score(y_test, predicted,
zero_division=0), 3))
print("Recall:", round(recall_score(y_test, predicted,
zero_division=0), 3))
print("F1:", round(f1_score(y_test, predicted,
zero_division=0), 3))

print("ROC-AUC:", round(roc_auc_score(y_test, probability), 3))

print("\nFalse Positive (FP):")
print("Model predicts yes, but the customer actually says no.")

print("\nFalse Negative (FN):")
print("Model predicts no, but the customer actually says yes.")
