import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

def evaluate_model(model, X_test, y_test, le):

    preds = model.predict(X_test)
    y_true = le.transform(y_test)

    print(classification_report(y_true, preds))

    cm = confusion_matrix(y_true, preds)

    plt.figure(figsize=(6,6))
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title("Confusion Matrix")
    plt.show()