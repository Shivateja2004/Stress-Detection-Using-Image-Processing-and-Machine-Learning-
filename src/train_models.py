import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from xgboost import XGBClassifier


def train_models(X_train, y_train):

    le = LabelEncoder()
    y_encoded = le.fit_transform(y_train)

    models = {
        "Naive Bayes": GaussianNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
    }

    accuracies = []
    f1_scores = []
    model_names = []

    trained_models = {}
    scores = {}

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_encoded)

        preds = model.predict(X_train)

        acc = accuracy_score(y_encoded, preds)
        f1 = f1_score(y_encoded, preds, average="weighted")

        accuracies.append(acc)
        f1_scores.append(f1)
        model_names.append(name)

        trained_models[name] = model
        scores[name] = acc

        print(f"{name} Accuracy:", acc)
        print(f"{name} F1 Score:", f1)

        # ---------------------------
        # Confusion Matrix
        # ---------------------------
        cm = confusion_matrix(y_encoded, preds)

        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Confusion Matrix - {name}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")

        os.makedirs("results", exist_ok=True)

        plt.savefig(f"results/confusion_matrix_{name}.png")
        plt.close()

    # ---------------------------
    # Model Comparison Graph
    # ---------------------------
    x = np.arange(len(model_names))
    width = 0.35

    plt.figure(figsize=(8,6))

    plt.bar(x - width/2, accuracies, width, label="Accuracy")
    plt.bar(x + width/2, f1_scores, width, label="F1 Score")

    plt.xticks(x, model_names)
    plt.ylabel("Score")
    plt.title("Model Comparison")

    plt.legend()

    plt.savefig("results/model_comparison.png")
    plt.close()

    # ---------------------------
    # Save Best Model
    # ---------------------------
    best_model_name = max(scores, key=scores.get)

    os.makedirs("models", exist_ok=True)

    joblib.dump(trained_models[best_model_name], "models/best_model.pkl")
    joblib.dump(le, "models/label_encoder.pkl")

    print("\nBest Model:", best_model_name)
    print("Model saved successfully.")