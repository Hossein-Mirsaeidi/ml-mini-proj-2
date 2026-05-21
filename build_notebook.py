"""Generate the Mini-Project 2 Jupyter notebook (classification methods).

The notebook is intentionally code-focused: section headers and short purpose
lines only. All interpretation, analysis, and discussion live in report.pdf.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# ----------------------------------------------------------------------
md(r"""
# Machine Learning Mini-Project 2 — Breast Cancer Classification

Binary classification of breast tumors (**malignant = 0**, **benign = 1**)
comparing Logistic Regression, LDA, QDA, and SVM with linear, polynomial, and
RBF kernels on the Breast Cancer Wisconsin (Diagnostic) dataset.

Sections follow the project tasks. This notebook holds the **code, outputs, and
figures**; all interpretation, analysis, and discussion are in the accompanying
**`report.pdf`**.
""")

code(r"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (train_test_split, GridSearchCV,
                                     StratifiedKFold, cross_val_score)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegressionCV
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay,
                             classification_report, roc_curve, auc,
                             roc_auc_score)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Report figures are exported as vector PDFs straight from this notebook
os.makedirs("figures", exist_ok=True)

def savefig(name):
    plt.savefig(f"figures/{name}.pdf", format="pdf", bbox_inches="tight")
""")

# ---------------------------------------------------------------- Task 1
md(r"""
## 1. Exploratory Data Analysis
""")

code(r"""
# Load the dataset as a pandas DataFrame
data = load_breast_cancer(as_frame=True)
X = data.data          # 30 numeric features
y = data.target        # 0 = malignant, 1 = benign
df = data.frame

print(f"Instances: {X.shape[0]}   Features: {X.shape[1]}")
df.head()
""")

code(r"""
# Summary statistics
df.describe().T
""")

code(r"""
# Missing-value check
print("Total missing values:", df.isnull().sum().sum())
""")

code(r"""
# Class distribution
counts = y.value_counts().sort_index()

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(["malignant (0)", "benign (1)"], counts.values,
              color=["#d62728", "#2ca02c"])
ax.set_title("Class Distribution")
ax.set_ylabel("Number of samples")
for b, c in zip(bars, counts.values):
    ax.text(b.get_x() + b.get_width() / 2, c + 5, str(c), ha="center")
plt.tight_layout()
savefig("class_distribution")
plt.show()

print(f"Malignant: {counts[0]} ({counts[0]/len(y)*100:.1f}%)   "
      f"Benign: {counts[1]} ({counts[1]/len(y)*100:.1f}%)")
""")

code(r"""
# Correlation heatmap of the 10 "mean" features and the target
mean_features = [c for c in X.columns if c.startswith("mean")]
corr_df = df[mean_features + ["target"]].corr()

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
            square=True, ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title("Correlation Heatmap: 'mean' Features and Target")
plt.tight_layout()
savefig("correlation_heatmap")
plt.show()
""")

code(r"""
# Feature distributions grouped by class
subset = ["mean radius", "mean texture", "mean perimeter",
          "mean area", "mean concavity", "mean concave points"]
plot_df = df.copy()
plot_df["diagnosis"] = plot_df["target"].map({0: "malignant", 1: "benign"})

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, feat in zip(axes.ravel(), subset):
    sns.boxplot(data=plot_df, x="diagnosis", y=feat,
                palette={"malignant": "#d62728", "benign": "#2ca02c"}, ax=ax)
    ax.set_title(feat)
    ax.set_xlabel("")
fig.suptitle("Feature Distributions by Class", y=1.02, fontsize=14)
plt.tight_layout()
savefig("boxplots")
plt.show()
""")

code(r"""
# Rank features by absolute correlation with the target
target_corr = (df.corr()["target"].drop("target")
               .abs().sort_values(ascending=False))
print("Top 10 features by |correlation| with the target:\n")
print(target_corr.head(10).round(3))
""")

# ---------------------------------------------------------------- Task 2
md(r"""
## 2. Data Preprocessing

80/20 stratified split with a fixed seed, then `StandardScaler` fitted on the
training set only.
""")

code(r"""
# 80/20 stratified train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)

# Standardize: fit on TRAIN only, transform both sets
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Train: {X_train.shape[0]} samples   Test: {X_test.shape[0]} samples")
""")

# ---------------------------------------------------------------- Task 3
md(r"""
## 3. Logistic Regression

$\ell_2$-penalized logistic regression; $C$ chosen by 5-fold cross-validation.
""")

code(r"""
# Stratified 5-fold CV reused throughout
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Select C by cross-validation
C_values = np.logspace(-3, 3, 20)
logreg_cv = LogisticRegressionCV(
    Cs=C_values, cv=cv, penalty="l2", solver="lbfgs",
    scoring="accuracy", max_iter=5000, random_state=RANDOM_STATE)
logreg_cv.fit(X_train_scaled, y_train)
print(f"Best C selected by CV: {logreg_cv.C_[0]:.4f}")
""")

code(r"""
# Helper: evaluate a fitted model on the test set and store the metrics
results = {}

def evaluate(name, model, X_te, y_te, y_scores):
    y_pred = model.predict(X_te)
    results[name] = dict(
        model=model, y_pred=y_pred, y_scores=y_scores,
        Accuracy=accuracy_score(y_te, y_pred),
        Precision=precision_score(y_te, y_pred),
        Recall=recall_score(y_te, y_pred),
        F1=f1_score(y_te, y_pred),
        AUC=roc_auc_score(y_te, y_scores),
        MalignantRecall=recall_score(y_te, y_pred, pos_label=0))
    r = results[name]
    print(f"{name}: acc={r['Accuracy']:.4f}  prec={r['Precision']:.4f}  "
          f"rec={r['Recall']:.4f}  F1={r['F1']:.4f}  AUC={r['AUC']:.4f}")
    return y_pred
""")

code(r"""
# Test-set evaluation
lr_scores = logreg_cv.predict_proba(X_test_scaled)[:, 1]
lr_pred = evaluate("Logistic Regression", logreg_cv,
                   X_test_scaled, y_test, lr_scores)
print()
print(classification_report(y_test, lr_pred,
                            target_names=["malignant", "benign"]))
""")

code(r"""
# Cross-validation accuracy as a function of C
cv_scores = logreg_cv.scores_[1].mean(axis=0)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogx(C_values, cv_scores, "o-", color="#1f77b4")
ax.axvline(logreg_cv.C_[0], color="red", ls="--",
           label=f"best C = {logreg_cv.C_[0]:.3f}")
ax.set_xlabel("C (inverse regularization strength)")
ax.set_ylabel("Mean CV accuracy")
ax.set_title("Logistic Regression: CV Accuracy vs. C")
ax.legend()
plt.tight_layout()
savefig("logreg_cv")
plt.show()
""")

code(r"""
# Learned coefficients and odds ratios
coef = pd.DataFrame({
    "feature": X.columns,
    "coefficient": logreg_cv.coef_[0],
    "odds_ratio": np.exp(logreg_cv.coef_[0])
}).sort_values("coefficient", key=np.abs, ascending=False)
print(coef.head(10).to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 6))
top = coef.head(15).iloc[::-1]
colors = ["#2ca02c" if c > 0 else "#d62728" for c in top["coefficient"]]
ax.barh(top["feature"], top["coefficient"], color=colors)
ax.set_xlabel("Coefficient (log-odds of being benign)")
ax.set_title("Logistic Regression Coefficients (top 15 by magnitude)")
plt.tight_layout()
savefig("logreg_coef")
plt.show()
""")

# ---------------------------------------------------------------- Task 4
md(r"""
## 4. Linear Discriminant Analysis (LDA)
""")

code(r"""
lda = LinearDiscriminantAnalysis()
lda.fit(X_train_scaled, y_train)

lda_scores = lda.predict_proba(X_test_scaled)[:, 1]
lda_pred = evaluate("LDA", lda, X_test_scaled, y_test, lda_scores)
print()
print(classification_report(y_test, lda_pred,
                            target_names=["malignant", "benign"]))
""")

code(r"""
# Project the training data onto the single LDA discriminant axis
lda_proj = lda.transform(X_train_scaled).ravel()

fig, ax = plt.subplots(figsize=(7, 4))
for cls, color, label in [(0, "#d62728", "malignant"),
                          (1, "#2ca02c", "benign")]:
    sns.histplot(lda_proj[y_train == cls], bins=25, kde=True, color=color,
                 label=label, stat="density", alpha=0.5, ax=ax)
ax.set_title("Training data projected on the LDA discriminant axis")
ax.set_xlabel("LDA component")
ax.legend()
plt.tight_layout()
savefig("lda_projection")
plt.show()
""")

# ---------------------------------------------------------------- Task 5
md(r"""
## 5. Quadratic Discriminant Analysis (QDA)

QDA on 30 collinear features has unstable covariance estimates, so PCA
dimensionality is selected by cross-validation.
""")

code(r"""
# QDA on the full 30-dimensional feature space (baseline)
qda_full = QuadraticDiscriminantAnalysis().fit(X_train_scaled, y_train)
print(f"QDA (all 30 features) test accuracy: "
      f"{accuracy_score(y_test, qda_full.predict(X_test_scaled)):.4f}")
""")

code(r"""
# Select the PCA dimensionality for QDA via 5-fold CV (PCA fit inside the CV)
best_dim, best_cv = None, -1
for d in [5, 8, 10, 12, 15]:
    pipe = Pipeline([("pca", PCA(n_components=d, random_state=RANDOM_STATE)),
                     ("qda", QuadraticDiscriminantAnalysis())])
    score = cross_val_score(pipe, X_train_scaled, y_train,
                            cv=cv, scoring="accuracy").mean()
    print(f"  n_components = {d:2d}  ->  CV accuracy = {score:.4f}")
    if score > best_cv:
        best_cv, best_dim = score, d
print(f"Chosen number of PCA components: {best_dim}")
""")

code(r"""
# Final QDA model: PCA(best_dim) -> QDA
qda = Pipeline([("pca", PCA(n_components=best_dim, random_state=RANDOM_STATE)),
                ("qda", QuadraticDiscriminantAnalysis())])
qda.fit(X_train_scaled, y_train)

qda_name = f"QDA (PCA-{best_dim})"
qda_scores = qda.predict_proba(X_test_scaled)[:, 1]
qda_pred = evaluate(qda_name, qda, X_test_scaled, y_test, qda_scores)
print()
print(classification_report(y_test, qda_pred,
                            target_names=["malignant", "benign"]))
""")

# ---------------------------------------------------------------- Task 6
md(r"""
## 6. Support Vector Machines

Linear, polynomial, and RBF kernels tuned with `GridSearchCV` and 5-fold
stratified cross-validation. `probability=True` enables ROC curves.
""")

code(r"""
# Linear SVM: tune C
C_range = np.logspace(-3, 3, 10)
linear_grid = GridSearchCV(
    SVC(kernel="linear", probability=True, random_state=RANDOM_STATE),
    {"C": C_range}, cv=cv, scoring="accuracy", n_jobs=-1)
linear_grid.fit(X_train_scaled, y_train)
print(f"Linear SVM  best params: {linear_grid.best_params_}  "
      f"CV acc: {linear_grid.best_score_:.4f}")
""")

code(r"""
# CV accuracy vs C
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogx(C_range, linear_grid.cv_results_["mean_test_score"],
            "o-", color="#1f77b4")
ax.axvline(linear_grid.best_params_["C"], color="red", ls="--",
           label=f"best C = {linear_grid.best_params_['C']:.3f}")
ax.set_xlabel("C")
ax.set_ylabel("Mean CV accuracy")
ax.set_title("Linear SVM: CV Accuracy vs. C")
ax.legend()
plt.tight_layout()
savefig("linear_svm_cv")
plt.show()
""")

code(r"""
# Polynomial SVM: tune C and degree
poly_grid = GridSearchCV(
    SVC(kernel="poly", coef0=1.0, probability=True, random_state=RANDOM_STATE),
    {"C": np.logspace(-2, 2, 7), "degree": [2, 3, 4]},
    cv=cv, scoring="accuracy", n_jobs=-1)
poly_grid.fit(X_train_scaled, y_train)
print(f"Polynomial SVM  best params: {poly_grid.best_params_}  "
      f"CV acc: {poly_grid.best_score_:.4f}")
""")

code(r"""
# CV accuracy heatmap over (C, degree)
poly_pivot = pd.DataFrame(poly_grid.cv_results_).pivot_table(
    index="param_degree", columns="param_C", values="mean_test_score")

fig, ax = plt.subplots(figsize=(8, 3.8))
sns.heatmap(poly_pivot, annot=True, fmt=".3f", cmap="viridis", ax=ax,
            cbar_kws={"label": "Mean CV accuracy"})
ax.set_title("Polynomial SVM: CV Accuracy over (C, degree)")
ax.set_xlabel("C")
ax.set_ylabel("degree")
plt.tight_layout()
savefig("poly_svm_heatmap")
plt.show()
""")

code(r"""
# RBF SVM: tune C and gamma
rbf_grid = GridSearchCV(
    SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
    {"C": np.logspace(-2, 3, 10), "gamma": np.logspace(-4, 0, 10)},
    cv=cv, scoring="accuracy", n_jobs=-1)
rbf_grid.fit(X_train_scaled, y_train)
print(f"RBF SVM  best params: {rbf_grid.best_params_}  "
      f"CV acc: {rbf_grid.best_score_:.4f}")
""")

code(r"""
# CV accuracy heatmap over (C, gamma)
rbf_pivot = pd.DataFrame(rbf_grid.cv_results_).pivot_table(
    index="param_gamma", columns="param_C", values="mean_test_score")

fig, ax = plt.subplots(figsize=(9, 5))
sns.heatmap(rbf_pivot, annot=True, fmt=".3f", cmap="viridis", ax=ax,
            cbar_kws={"label": "Mean CV accuracy"})
ax.set_title("RBF SVM: CV Accuracy over (C, gamma)")
ax.set_xlabel("C")
ax.set_ylabel("gamma")
plt.tight_layout()
savefig("rbf_svm_heatmap")
plt.show()
""")

code(r"""
# Test-set evaluation of the three tuned SVMs
for name, grid in [("Linear SVM", linear_grid),
                    ("Polynomial SVM", poly_grid),
                    ("RBF SVM", rbf_grid)]:
    best = grid.best_estimator_
    scores = best.predict_proba(X_test_scaled)[:, 1]
    evaluate(name, best, X_test_scaled, y_test, scores)
""")

# ---------------------------------------------------------------- Task 7
md(r"""
## 7. Comparative Analysis

Metrics table, confusion matrices, and ROC curves for all six models. See
`report.pdf` for the full discussion.
""")

code(r"""
# a. Metrics table (best per column highlighted)
metrics_table = pd.DataFrame({
    name: {"Accuracy": r["Accuracy"], "Precision": r["Precision"],
           "Recall": r["Recall"], "F1-score": r["F1"], "AUC": r["AUC"],
           "Malignant recall": r["MalignantRecall"]}
    for name, r in results.items()
}).T.round(4)
metrics_table.style.highlight_max(axis=0, color="#b6e3b6").format("{:.4f}")
""")

code(r"""
# b. Confusion matrices for all six models
fig, axes = plt.subplots(2, 3, figsize=(14, 9))
for ax, (name, r) in zip(axes.ravel(), results.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, r["y_pred"]),
                           display_labels=["malig.", "benign"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name}\nacc={r['Accuracy']:.3f}")
fig.suptitle("Confusion Matrices — All Models (test set)", y=1.02, fontsize=14)
plt.tight_layout()
savefig("confusion_matrices")
plt.show()
""")

code(r"""
# c. ROC curves overlaid
fig, ax = plt.subplots(figsize=(8, 6.5))
for name, r in results.items():
    fpr, tpr, _ = roc_curve(y_test, r["y_scores"])
    ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc(fpr, tpr):.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="chance")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves — All Models")
ax.legend(loc="lower right")
plt.tight_layout()
savefig("roc_curves")
plt.show()
""")

code(r"""
# Error breakdown: FN = malignant predicted benign (cancer missed), FP = false alarm
print(f"{'Model':<22}{'FN (cancer missed)':<22}{'FP (false alarm)':<20}")
for name, r in results.items():
    cm = confusion_matrix(y_test, r["y_pred"])   # rows=true, cols=pred
    print(f"{name:<22}{cm[0, 1]:<22}{cm[1, 0]:<20}")
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python",
                   "name": "python3"},
    "language_info": {"name": "python", "version": "3.10"},
}

with open("Breast_Cancer_Classification.ipynb", "w") as f:
    nbf.write(nb, f)
print(f"Notebook written with {len(cells)} cells.")
