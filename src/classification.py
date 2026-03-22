import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
# =====================================================
# TRAIN MODELS
# =====================================================
def train_models(X_train, y_train):
    models = {
        "SVM": SVC(kernel="linear", probability=True),
        "Naive Bayes": GaussianNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000)
    }
    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained[name] = model
    return trained
# =====================================================
# EVALUATE MODELS
# =====================================================
def evaluate_models(models, X_test, y_test):
    results = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted")
        rec = recall_score(y_test, y_pred, average="weighted")
        f1 = f1_score(y_test, y_pred, average="weighted")
        results[name] = acc
        print(f"\n{name} Performance")
        print("---------------------")
        print("Accuracy :", acc)
        print("Precision:", prec)
        print("Recall   :", rec)
        print("F1 Score :", f1)
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(cm)
        disp.plot()
        plt.title(f"{name} Confusion Matrix")
        plt.show()
    return results
# =====================================================
# BAR CHART COMPARISON
# =====================================================
def plot_comparison(results):
    names = list(results.keys())
    scores = list(results.values())
    plt.figure(figsize=(6,4))
    plt.bar(names, scores)
    plt.title("Model Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.show()
# =====================================================
# PCA CLUSTER VISUALIZATION
# =====================================================
def plot_pca_clusters(X_pca, y):
    plt.figure(figsize=(6,5))
    for label in np.unique(y):
        idx = y == label
        plt.scatter(
            X_pca[idx,0],
            X_pca[idx,1],
            label=str(label),
            alpha=0.6
        )
    plt.legend()
    plt.title("PCA Reduced Feature Space")
    plt.show()
# =====================================================
# DECISION BOUNDARY (ONLY FOR 2D PCA)
# =====================================================
def plot_decision_boundary(model, X, y, title):
    h = 0.05
    x_min, x_max = X[:,0].min()-1, X[:,0].max()+1
    y_min, y_max = X[:,1].min()-1, X[:,1].max()+1
    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, h),
        np.arange(y_min, y_max, h)
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.figure(figsize=(6,5))
    plt.contourf(xx, yy, Z, alpha=0.3)
    for label in np.unique(y):
        idx = y == label
        plt.scatter(X[idx,0], X[idx,1], label=str(label))
    plt.legend()
    plt.title(title)
    plt.show()