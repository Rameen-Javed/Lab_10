import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    confusion_matrix,precision_score, recall_score,
    f1_score,roc_auc_score
)

df = pd.read_csv("bank.csv", sep=";")

numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,test_size=0.40,random_state=42, stratify=y
)

X_validation, X_test, y_validation, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50,random_state=42,stratify=y_temp
)

print("Dataset rows:", len(df))
print("Training:", len(X_train))
print("Validation:", len(X_validation))
print("Testing:", len(X_test))
candidates = []

for neighbors in [3, 5, 9]:

    preprocessing = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])

    knn = Pipeline([
        ("prepare", preprocessing),
        ("model", KNeighborsClassifier(n_neighbors=neighbors))
    ])

    knn.fit(X_train, y_train)

    predicted = knn.predict(X_validation)

    score = f1_score(
        y_validation, predicted, zero_division=0
    )

    candidates.append((
        f"KNN (n_neighbors={neighbors})", knn,score))

for depth in [3, 5, 8]:

    preprocessing = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])

    tree = Pipeline([
        ("prepare", preprocessing), ("model", DecisionTreeClassifier(
            max_depth=depth,random_state=42
        ))
    ])

    tree.fit(X_train, y_train)
    predicted = tree.predict(X_validation)

    score = f1_score(
        y_validation, predicted, zero_division=0
    )

    candidates.append((
        f"Decision Tree (max_depth={depth})", tree,score ))

print("\nSIX CANDIDATE MODELS")
print("Model | Validation F1-score")

for name, model, score in candidates:
    print(name, "|", round(score, 3))

chosen_name, chosen_model, chosen_score = max(
    candidates, key=lambda item: item[2]
)

print("\nCHOSEN MODEL")
print("Classifier:", chosen_name)
print("Validation F1-score:", round(chosen_score, 3))

predicted = chosen_model.predict(X_test)
probability = chosen_model.predict_proba(X_test)[:, 1]

print("\nFINAL TEST RESULTS")

print("Confusion matrix:\n",
      confusion_matrix(y_test, predicted))

print("Precision:", round(precision_score(
    y_test, predicted, zero_division=0), 3))

print("Recall:", round(recall_score(
    y_test, predicted, zero_division=0), 3))

print("F1-score:", round(f1_score(
    y_test, predicted, zero_division=0), 3))

print("ROC-AUC:", round(roc_auc_score(
    y_test, probability), 3))

test_recall = recall_score(
    y_test, predicted, zero_division=0
)

print("\nCONCLUSION")

print("A false negative means the model predicts no subscription,")
print("but the customer actually subscribes.")

print("Higher recall means the model identifies more actual subscribers")
print("and misses fewer customers who would subscribe.")

print("Final test recall:", round(test_recall, 3))
