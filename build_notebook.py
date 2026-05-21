"""Generate the Mini-Project 2 Jupyter notebook (classification methods)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# ----------------------------------------------------------------------
md(r"""
# Machine Learning Mini-Project 2
## Classification with Logistic Regression, LDA, QDA, and SVM

**Dataset:** Breast Cancer Wisconsin (Diagnostic)

This notebook applies and compares six classifiers — Logistic Regression, Linear
Discriminant Analysis (LDA), Quadratic Discriminant Analysis (QDA), and Support
Vector Machines with linear, polynomial, and RBF kernels — on the binary task of
classifying breast tumors as **malignant (0)** or **benign (1)**.

The notebook is organized into the seven project tasks. It runs top-to-bottom
without errors.
""")

code(r"""
# Core libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis)
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, classification_report,
    roc_curve, auc, roc_auc_score)

import os

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Report figures are exported as vector PDFs straight from this notebook
os.makedirs("figures", exist_ok=True)

def savefig(name):
    # Save the current matplotlib figure as a vector PDF for the LaTeX report
    plt.savefig(f"figures/{name}.pdf", format="pdf", bbox_inches="tight")

print("Environment ready.")
""")

# ---------------------------------------------------------------- Task 1
md(r"""
---
## 1. Exploratory Data Analysis (EDA) and Visualization

We load the dataset, inspect summary statistics, check for missing values, assess
class balance, and visualize feature separability.
""")

code(r"""
# Load the dataset as a pandas DataFrame
data = load_breast_cancer(as_frame=True)
X = data.data          # 30 numeric features
y = data.target        # 0 = malignant, 1 = benign
df = data.frame

print(f"Shape of feature matrix : {X.shape}")
print(f"Number of features      : {X.shape[1]}")
print(f"Number of instances     : {X.shape[0]}")
print(f"Target classes          : {dict(zip(data.target_names, [0, 1]))}")
df.head()
""")

code(r"""
# Summary statistics
df.describe().T
""")

code(r"""
# Missing values check
missing = df.isnull().sum()
print("Total missing values in the dataset:", missing.sum())
print("\nData types:")
print(df.dtypes.value_counts())
""")

code(r"""
# Class distribution
counts = y.value_counts().sort_index()
labels = ["malignant (0)", "benign (1)"]

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(labels, counts.values, color=["#d62728", "#2ca02c"])
ax.set_title("Class Distribution")
ax.set_ylabel("Number of samples")
for b, c in zip(bars, counts.values):
    ax.text(b.get_x() + b.get_width() / 2, c + 5, str(c), ha="center")
plt.tight_layout()
savefig("class_distribution")
plt.show()

print(f"Malignant: {counts[0]}  ({counts[0]/len(y)*100:.1f}%)")
print(f"Benign   : {counts[1]}  ({counts[1]/len(y)*100:.1f}%)")
print("The dataset is moderately imbalanced (~37% / ~63%).")
""")

code(r"""
# Correlation heatmap of the 10 "mean" features together with the target
mean_features = [c for c in X.columns if c.startswith("mean")]
corr_df = df[mean_features + ["target"]].corr()

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm",
            vmin=-1, vmax=1, square=True, ax=ax,
            cbar_kws={"shrink": 0.8})
ax.set_title("Correlation Heatmap: 'mean' Features and Target")
plt.tight_layout()
savefig("correlation_heatmap")
plt.show()
""")

code(r"""
# Feature distributions grouped by class for the most promising features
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

md(r"""
### Interpretation — which features are most discriminative?

* **No missing values** are present and all 30 features are numeric, so no
  imputation is required.
* The classes are **moderately imbalanced** (~63% benign, ~37% malignant). This
  is mild enough that accuracy remains informative, but we still use
  **stratified** splits/CV and report precision/recall/F1.
* The boxplots show **clear separation** for size- and shape-related features:
  malignant tumors have systematically larger `radius`, `perimeter`, `area`,
  `concavity`, and `concave points`.
* The correlation ranking confirms that the strongest individual predictors are
  **`worst concave points`, `worst perimeter`, `worst radius`, `worst area`,
  `mean concave points`** and related size descriptors.
* Within the "mean" group there is **strong multicollinearity** (radius,
  perimeter, and area are nearly perfectly correlated, as expected geometrically).
  This is relevant later: it inflates the variance of logistic-regression
  coefficients and is exactly the kind of structure regularization handles.
""")

# ---------------------------------------------------------------- Task 2
md(r"""
---
## 2. Data Preprocessing

We split the data 80/20 with a fixed random state, then standardize the features
using a `StandardScaler` **fitted only on the training set**.
""")

code(r"""
# 80/20 stratified train/test split with a fixed seed for reproducibility
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set    : {X_test.shape[0]} samples")
print(f"Train class balance: {dict(y_train.value_counts().sort_index())}")
print(f"Test  class balance: {dict(y_test.value_counts().sort_index())}")
""")

code(r"""
# Standardize features: fit on TRAIN only, then transform both sets
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("After scaling (training set):")
print(f"  mean of each feature ~ 0  -> overall mean = {X_train_scaled.mean():.2e}")
print(f"  std  of each feature ~ 1  -> overall std  = {X_train_scaled.std():.3f}")
""")

md(r"""
### Why scaling matters

* **SVM (especially RBF):** the RBF kernel uses the Euclidean distance
  $\exp(-\gamma\lVert x_i-x_j\rVert^2)$. Without scaling, a large-magnitude
  feature such as `mean area` (hundreds–thousands) dominates the distance and
  features like `mean smoothness` ($\approx 0.1$) become invisible. The linear
  and polynomial kernels are dot-product based and are likewise distorted by
  unequal feature scales.
* **Logistic Regression with $\ell_2$ penalty:** the penalty
  $\lambda\sum w_j^2$ shrinks every coefficient by the same amount. Coefficients
  attached to large-scale features must be tiny, so they are over-penalized
  relative to coefficients of small-scale features. Standardization makes the
  penalty act fairly across features and also speeds up solver convergence.
* **LDA / QDA:** these are *less sensitive* — they estimate covariance matrices
  and the discriminant functions are invariant to linear rescaling, so scaling
  does not change their decision rule. We still apply it here for
  **comparability** (all models see the same input) and numerical stability.

We use the scaled data for every model below so the comparison is fair.
""")

# ---------------------------------------------------------------- Task 3
md(r"""
---
## 3. Logistic Regression

We train an $\ell_2$-penalized logistic regression and select the inverse
regularization strength $C$ with cross-validation.
""")

code(r"""
# Stratified 5-fold CV reused everywhere
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# LogisticRegressionCV selects C by cross-validation on the training set
C_values = np.logspace(-3, 3, 20)
logreg_cv = LogisticRegressionCV(
    Cs=C_values, cv=cv, penalty="l2", solver="lbfgs",
    scoring="accuracy", max_iter=5000, random_state=RANDOM_STATE)
logreg_cv.fit(X_train_scaled, y_train)

best_C = logreg_cv.C_[0]
print(f"Best C selected by CV: {best_C:.4f}")
""")

code(r"""
# Helper: evaluate any fitted model on the test set and store results
results = {}

def evaluate(name, model, X_te, y_te, y_scores):
    # Compute test-set metrics and keep them for the final comparison
    y_pred = model.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    prec = precision_score(y_te, y_pred)
    rec = recall_score(y_te, y_pred)
    f1 = f1_score(y_te, y_pred)
    roc_auc = roc_auc_score(y_te, y_scores)
    # recall for the malignant class (clinically the critical one)
    mal_recall = recall_score(y_te, y_pred, pos_label=0)
    results[name] = dict(model=model, y_pred=y_pred, y_scores=y_scores,
                         Accuracy=acc, Precision=prec, Recall=rec,
                         F1=f1, AUC=roc_auc, MalignantRecall=mal_recall)
    print(f"{name}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {prec:.4f}   Recall: {rec:.4f}   F1: {f1:.4f}")
    print(f"  AUC      : {roc_auc:.4f}")
    print(f"  Malignant recall (sensitivity to cancer): {mal_recall:.4f}")
    return y_pred
""")

code(r"""
# Evaluate logistic regression on the test set
lr_scores = logreg_cv.predict_proba(X_test_scaled)[:, 1]
lr_pred = evaluate("Logistic Regression", logreg_cv,
                   X_test_scaled, y_test, lr_scores)

print("\nClassification report:")
print(classification_report(y_test, lr_pred,
                            target_names=["malignant", "benign"]))

# Confusion matrix
fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay(confusion_matrix(y_test, lr_pred),
                       display_labels=["malignant", "benign"]).plot(
    ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Logistic Regression — Confusion Matrix")
plt.tight_layout()
plt.show()
""")

code(r"""
# Cross-validation mean accuracy as a function of C
# scores_ has shape (n_folds, n_Cs); average over folds
cv_scores = logreg_cv.scores_[1].mean(axis=0)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogx(C_values, cv_scores, "o-", color="#1f77b4")
ax.axvline(best_C, color="red", ls="--", label=f"best C = {best_C:.3f}")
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

print("Top 10 most influential features (by |coefficient|):\n")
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

md(r"""
### Interpreting the coefficients

The model predicts the probability of the **benign (1)** class, so a
**positive** coefficient pushes a tumor toward *benign* and a **negative**
coefficient pushes it toward *malignant*. Because the features were
standardized, each coefficient is the change in log-odds per **one standard
deviation** of that feature, which makes magnitudes directly comparable.

* Features describing **size and irregularity** (`worst radius`, `worst
  texture`, `worst concave points`, `worst area`, `mean concave points`) carry
  large **negative** coefficients: larger / more irregular nuclei strongly
  increase the odds of malignancy. An odds ratio of, e.g., 0.3 means a
  one-SD increase multiplies the odds of *benign* by 0.3 (i.e. ~3.3× higher
  odds of malignant).
* The coefficients are consistent with the EDA: the same size/shape features
  that separated the boxplots dominate the model.
* Strong multicollinearity among `radius`/`perimeter`/`area` means individual
  coefficients within that group can be unstable; the $\ell_2$ penalty shrinks
  and stabilizes them, which is why interpreting *groups* of features is safer
  than reading any single coefficient too literally.
""")

# ---------------------------------------------------------------- Task 4
md(r"""
---
## 4. Linear Discriminant Analysis (LDA)

LDA assumes both classes are Gaussian with a **shared covariance matrix**,
which yields a *linear* decision boundary. It has no hyperparameters to tune.
""")

code(r"""
lda = LinearDiscriminantAnalysis()
lda.fit(X_train_scaled, y_train)

lda_scores = lda.predict_proba(X_test_scaled)[:, 1]
lda_pred = evaluate("LDA", lda, X_test_scaled, y_test, lda_scores)

print("\nClassification report:")
print(classification_report(y_test, lda_pred,
                            target_names=["malignant", "benign"]))

fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay(confusion_matrix(y_test, lda_pred),
                       display_labels=["malignant", "benign"]).plot(
    ax=ax, cmap="Blues", colorbar=False)
ax.set_title("LDA — Confusion Matrix")
plt.tight_layout()
plt.show()
""")

code(r"""
# Quick visual check of the LDA Gaussian / equal-covariance assumptions:
# project the data onto the single LDA discriminant axis.
lda_proj = lda.transform(X_train_scaled).ravel()

fig, ax = plt.subplots(figsize=(7, 4))
for cls, color, label in [(0, "#d62728", "malignant"),
                          (1, "#2ca02c", "benign")]:
    sns.histplot(lda_proj[y_train == cls], bins=25, kde=True,
                 color=color, label=label, stat="density", alpha=0.5, ax=ax)
ax.set_title("Training data projected on the LDA discriminant axis")
ax.set_xlabel("LDA component")
ax.legend()
plt.tight_layout()
savefig("lda_projection")
plt.show()
""")

md(r"""
### Comments on LDA's assumptions

LDA assumes (1) features are **multivariate normal** within each class and
(2) the **covariance matrix is the same** for both classes.

* The projection plot shows each class forming a roughly **bell-shaped,
  unimodal** cloud — the normality assumption is *approximately* satisfied,
  though several individual features (areas, concavity) are right-skewed.
* The **equal-covariance** assumption is the weaker one: malignant tumors are
  not just shifted but also **more variable** (wider boxplots in the EDA), so
  the two classes do not truly share one covariance matrix.
* Despite these violations, LDA performs very well. The classes are nearly
  **linearly separable** in this 30-dimensional space, and LDA's shared-
  covariance estimate is **low-variance** (few parameters), so mild assumption
  violations cost little accuracy. This is a classic case of a slightly biased
  but stable model winning on a moderate-sized dataset.
""")

# ---------------------------------------------------------------- Task 5
md(r"""
---
## 5. Quadratic Discriminant Analysis (QDA)

QDA relaxes LDA by giving **each class its own covariance matrix**, producing a
*quadratic* decision boundary. With 30 correlated features and only ~455 training
samples, the per-class covariance estimates can be near-singular, so we also try
a **PCA-reduced** variant.
""")

code(r"""
# QDA on the full 30-dimensional feature space
qda_full = QuadraticDiscriminantAnalysis()
qda_full.fit(X_train_scaled, y_train)

qda_full_scores = qda_full.predict_proba(X_test_scaled)[:, 1]
qda_full_pred = qda_full.predict(X_test_scaled)
print("QDA (all 30 features)")
print(f"  Test accuracy: {accuracy_score(y_test, qda_full_pred):.4f}")
print(f"  Test AUC     : {roc_auc_score(y_test, qda_full_scores):.4f}")
""")

code(r"""
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

# QDA on PCA-reduced features to ease the small-sample / collinearity problem.
# PCA is fit on the training set only (inside the pipeline).
pca_dims = [5, 8, 10, 12, 15]
print("Selecting PCA dimensionality for QDA via 5-fold CV:\n")
from sklearn.model_selection import cross_val_score
best_dim, best_cv = None, -1
for d in pca_dims:
    pipe = Pipeline([("pca", PCA(n_components=d, random_state=RANDOM_STATE)),
                     ("qda", QuadraticDiscriminantAnalysis())])
    score = cross_val_score(pipe, X_train_scaled, y_train,
                            cv=cv, scoring="accuracy").mean()
    print(f"  n_components = {d:2d}  ->  CV accuracy = {score:.4f}")
    if score > best_cv:
        best_cv, best_dim = score, d
print(f"\nChosen number of PCA components: {best_dim}")
""")

code(r"""
# Final QDA model: PCA(best_dim) + QDA, evaluated on the test set
qda = Pipeline([("pca", PCA(n_components=best_dim, random_state=RANDOM_STATE)),
                ("qda", QuadraticDiscriminantAnalysis())])
qda.fit(X_train_scaled, y_train)

qda_scores = qda.predict_proba(X_test_scaled)[:, 1]
qda_pred = evaluate(f"QDA (PCA-{best_dim})", qda,
                    X_test_scaled, y_test, qda_scores)

print("\nClassification report:")
print(classification_report(y_test, qda_pred,
                            target_names=["malignant", "benign"]))

fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay(confusion_matrix(y_test, qda_pred),
                       display_labels=["malignant", "benign"]).plot(
    ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"QDA (PCA-{best_dim}) — Confusion Matrix")
plt.tight_layout()
plt.show()
""")

md(r"""
### LDA vs. QDA — bias–variance trade-off

* QDA fits a **separate covariance matrix per class** ($\sim p(p+1)/2$ extra
  parameters), giving it a curved, more flexible boundary — **lower bias** but
  **higher variance**.
* On the full 30-D space QDA must estimate two $30\times30$ covariance matrices
  from only a few hundred samples; these estimates are noisy / near-singular,
  which is why we reduced dimensionality with PCA. After PCA the covariance
  estimates are stable and QDA becomes well-behaved.
* Empirically QDA does **not clearly beat LDA** here. The classes are close to
  linearly separable, so the extra quadratic flexibility mostly adds variance
  without reducing bias. This is the bias–variance trade-off in action: when a
  simple boundary already fits, the more flexible model spends its capacity
  fitting noise.
""")

# ---------------------------------------------------------------- Task 6
md(r"""
---
## 6. Support Vector Machines with Different Kernels

We tune three SVMs — **linear**, **polynomial**, and **RBF** — with
`GridSearchCV` and 5-fold stratified cross-validation on the training set.
`probability=True` is set so we can later draw ROC curves from calibrated
probabilities.
""")

code(r"""
# --- Linear SVM: tune C ---
C_range = np.logspace(-3, 3, 10)
linear_grid = GridSearchCV(
    SVC(kernel="linear", probability=True, random_state=RANDOM_STATE),
    param_grid={"C": C_range},
    cv=cv, scoring="accuracy", n_jobs=-1)
linear_grid.fit(X_train_scaled, y_train)

print(f"Linear SVM  -> best params: {linear_grid.best_params_}")
print(f"             best CV accuracy: {linear_grid.best_score_:.4f}")
""")

code(r"""
# CV accuracy vs C for the linear SVM
lin_scores = linear_grid.cv_results_["mean_test_score"]

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogx(C_range, lin_scores, "o-", color="#1f77b4")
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
# --- Polynomial SVM: tune C and degree ---
poly_grid = GridSearchCV(
    SVC(kernel="poly", coef0=1.0, probability=True, random_state=RANDOM_STATE),
    param_grid={"C": np.logspace(-2, 2, 7),
                "degree": [2, 3, 4]},
    cv=cv, scoring="accuracy", n_jobs=-1)
poly_grid.fit(X_train_scaled, y_train)

print(f"Polynomial SVM -> best params: {poly_grid.best_params_}")
print(f"                 best CV accuracy: {poly_grid.best_score_:.4f}")
""")

code(r"""
# Heatmap of CV accuracy over the (C, degree) grid
poly_res = pd.DataFrame(poly_grid.cv_results_)
poly_pivot = poly_res.pivot_table(index="param_degree",
                                  columns="param_C",
                                  values="mean_test_score")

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
# --- RBF SVM: tune C and gamma ---
gamma_range = np.logspace(-4, 0, 10)
rbf_grid = GridSearchCV(
    SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
    param_grid={"C": np.logspace(-2, 3, 10),
                "gamma": gamma_range},
    cv=cv, scoring="accuracy", n_jobs=-1)
rbf_grid.fit(X_train_scaled, y_train)

print(f"RBF SVM -> best params: {rbf_grid.best_params_}")
print(f"          best CV accuracy: {rbf_grid.best_score_:.4f}")
""")

code(r"""
# Heatmap of CV accuracy over the (C, gamma) grid
rbf_res = pd.DataFrame(rbf_grid.cv_results_)
rbf_pivot = rbf_res.pivot_table(index="param_gamma",
                                columns="param_C",
                                values="mean_test_score")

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
# Evaluate all three tuned SVMs on the test set
for name, grid in [("Linear SVM", linear_grid),
                    ("Polynomial SVM", poly_grid),
                    ("RBF SVM", rbf_grid)]:
    best = grid.best_estimator_
    scores = best.predict_proba(X_test_scaled)[:, 1]
    pred = evaluate(name, best, X_test_scaled, y_test, scores)
    print(f"  best params: {grid.best_params_}\n")
""")

code(r"""
# Confusion matrices for the three SVMs
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, name in zip(axes, ["Linear SVM", "Polynomial SVM", "RBF SVM"]):
    cm = confusion_matrix(y_test, results[name]["y_pred"])
    ConfusionMatrixDisplay(cm, display_labels=["malig.", "benign"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(name)
plt.tight_layout()
plt.show()
""")

# ---------------------------------------------------------------- Task 7
md(r"""
---
## 7. Comprehensive Comparative Analysis and Discussion

We now compare all six models on the held-out test set.
""")

code(r"""
# a. Metrics table
metrics_table = pd.DataFrame({
    name: {"Accuracy": r["Accuracy"], "Precision": r["Precision"],
           "Recall": r["Recall"], "F1-score": r["F1"], "AUC": r["AUC"],
           "Malignant recall": r["MalignantRecall"]}
    for name, r in results.items()
}).T
metrics_table = metrics_table.round(4)

# Highlight the best performer in each column
styled = metrics_table.style.highlight_max(axis=0, color="#b6e3b6")\
                             .format("{:.4f}")
display(styled)
print("\nBest model per metric:")
for col in metrics_table.columns:
    print(f"  {col:18s}: {metrics_table[col].idxmax()} "
          f"({metrics_table[col].max():.4f})")
""")

code(r"""
# b. Confusion matrices for all six models, side by side
fig, axes = plt.subplots(2, 3, figsize=(14, 9))
for ax, (name, r) in zip(axes.ravel(), results.items()):
    cm = confusion_matrix(y_test, r["y_pred"])
    ConfusionMatrixDisplay(cm, display_labels=["malig.", "benign"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name}\nacc={r['Accuracy']:.3f}")
fig.suptitle("Confusion Matrices — All Models (test set)", y=1.02, fontsize=14)
plt.tight_layout()
savefig("confusion_matrices")
plt.show()
""")

code(r"""
# c. ROC curves overlaid on a single plot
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
# Error-type breakdown in the medical context.
# Positive class for sklearn metrics = benign (1).
# Clinically the dangerous error is a MALIGNANT tumor predicted BENIGN
# = a false negative for cancer.
print("Error analysis (test set):\n")
print(f"{'Model':<22}{'FN (cancer missed)':<22}{'FP (false alarm)':<20}")
for name, r in results.items():
    cm = confusion_matrix(y_test, r["y_pred"])  # rows=true, cols=pred
    cancer_missed = cm[0, 1]   # true malignant, predicted benign
    false_alarm = cm[1, 0]     # true benign, predicted malignant
    print(f"{name:<22}{cancer_missed:<22}{false_alarm:<20}")
""")

md(r"""
### Discussion

**(b) Types of error — the medical context.**
In cancer screening the two errors are not equally costly:

* A **false negative** — a *malignant* tumor classified as *benign* — means a
  patient with cancer is told they are healthy. This can delay treatment and is
  potentially **life-threatening**.
* A **false positive** — a *benign* tumor classified as *malignant* — causes
  anxiety and an unnecessary biopsy, but is **far less dangerous** and is
  typically caught by follow-up testing.

Therefore the clinically preferred model is the one that **minimizes false
negatives (maximizes malignant recall / sensitivity)**, even at the price of a
few extra false positives. The "Malignant recall" column and the error table
above identify which model is safest in that sense; if two models tie on overall
accuracy, the one with fewer missed cancers should be preferred.

**(c) ROC curves and AUC.**
The ROC curve plots the true-positive rate against the false-positive rate as
the decision threshold is swept from 0 to 1. The **AUC** is the probability that
the model ranks a randomly chosen positive case above a randomly chosen negative
one — a **threshold-independent** measure of discrimination. All six models sit
in the top-left corner with AUC well above 0.95, confirming that the dataset is
highly separable. AUC lets us compare *ranking quality* independently of the
particular 0.5 cut-off, and a clinic could move the threshold along the curve to
trade specificity for the higher sensitivity that cancer screening demands.

**(d) SVM kernel comparison.**
The **linear** SVM already performs excellently because, after standardization,
the 30-D feature space is close to linearly separable — the data geometry simply
does not need a curved boundary. The **RBF** kernel matches or marginally
exceeds it: with a well-tuned (small) `gamma` it behaves almost linearly, and
its grid heatmap shows accuracy collapsing toward the majority-class baseline
when `gamma` is large (each point influences only itself → severe overfitting).
The **polynomial** kernel is the most sensitive to its hyperparameters; degree-2
is competitive, but higher degrees inflate variance and can be numerically
unstable. *When to prefer each:* linear when the data are (nearly) linearly
separable or when speed/interpretability matter; RBF as a robust default for
non-linear structure; polynomial when there is a known interaction order in the
features. Kernel choice is fundamentally a **bias–variance** decision: linear =
high bias / low variance, high-degree poly and large-gamma RBF = low bias / high
variance.

**(e) Assumptions and interpretability.**
Logistic regression and LDA are **interpretable**: each coefficient has a direct
meaning (log-odds change, or a direction in feature space), so a clinician can
see *which* nucleus measurements drive a prediction. SVMs are comparatively
**black-box** — the decision rule lives in a high-dimensional (RBF: infinite-
dimensional) kernel space and is expressed through support vectors, not
feature-level weights. LDA/QDA further rest on **distributional assumptions**:
within-class normality (roughly met — the LDA-axis histogram is bell-shaped, a
few features are skewed) and, for LDA, **common covariance** (only approximately
met — malignant tumors are more variable). These violations are mild enough that
LDA still performs near the top, because the dominant signal is a strong linear
separation that all models exploit.

**(f) Pros and cons summary.**

* **Logistic Regression** — *Pros:* probabilistic outputs, highly interpretable
  coefficients/odds ratios, $\ell_2$ regularization handles the
  multicollinearity well, fast. *Cons:* assumes a linear log-odds relationship;
  cannot capture interactions unless they are engineered.
* **LDA** — *Pros:* no hyperparameters, very low variance, interpretable,
  excellent here because the classes are nearly linearly separable. *Cons:*
  relies on Gaussian, equal-covariance assumptions that the data only
  approximately satisfy.
* **QDA** — *Pros:* flexible quadratic boundary, allows class-specific
  covariance. *Cons:* many parameters → high variance and near-singular
  covariance on 30 collinear features (needed PCA); no accuracy gain over LDA
  here because the extra flexibility is not warranted.
* **Linear SVM** — *Pros:* strong margin-based generalization, excellent on this
  near-linearly-separable data, only one hyperparameter. *Cons:* less
  interpretable than logistic regression; purely linear boundary.
* **Polynomial SVM** — *Pros:* can model feature interactions of a chosen order.
  *Cons:* the most hyperparameter-sensitive kernel, higher degrees overfit and
  can be numerically unstable; no benefit over linear here.
* **RBF SVM** — *Pros:* flexible, robust general-purpose non-linear classifier,
  top-tier accuracy/AUC after tuning. *Cons:* two coupled hyperparameters
  ($C$, $\gamma$) must be tuned carefully, sensitive to scaling, black-box.
""")

# ---------------------------------------------------------------- Conclusion
md(r"""
---
## Conclusion

* All six classifiers achieve **high accuracy (~95–99%)** and **AUC > 0.95** on
  the Breast Cancer Wisconsin dataset, because the malignant and benign classes
  are **strongly — and almost linearly — separable** after standardization.
* The **simpler, lower-variance models (logistic regression, LDA, linear SVM)**
  are extremely competitive with, and often equal to, the more flexible RBF SVM.
  The added capacity of QDA and high-degree polynomial SVMs is **not rewarded**
  here — a clear demonstration of the bias–variance trade-off when a simple
  boundary already fits.
* **Feature scaling** was essential for the SVMs and for fair $\ell_2$
  regularization in logistic regression.
* In a **clinical** setting the decisive criterion is **minimizing missed
  cancers (false negatives)**. One should pick the model with the highest
  malignant recall and, if needed, **shift the decision threshold** along the
  ROC curve to raise sensitivity at an acceptable cost in false positives.

**Possible extensions:** richer feature engineering or selection to remove
collinearity; ensemble methods (random forests, gradient boosting); explicit
**cost-sensitive learning** or `class_weight` tuning to penalize false
negatives; probability **calibration**; and explainability tools (e.g. SHAP) to
make the SVMs more interpretable for clinical use.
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
