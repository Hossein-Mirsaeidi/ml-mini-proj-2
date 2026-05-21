                     Machine Learning Mini-Project 2
                 Classification with Logistic Regression, LDA, QDA, and SVM
                                        Due 12 Khordad 1405
                                             May 13, 2026
Overview and Learning Objectives
This mini-project focuses on binary classification using classical and modern techniques. You
will apply logistic regression, linear discriminant analysis (LDA), quadratic discriminant analysis
(QDA), and support vector machines (SVM) with various kernels to the well-known Breast Can-
cer Wisconsin (Diagnostic) dataset. The goal is to systematically compare these methods, tune
hyperparameters via cross-validation, evaluate performance with multiple metrics, and discuss the
theoretical and practical trade-offs.
Learning Outcomes:
   • Understand the mathematical foundations of logistic regression, discriminant analysis, and
      SVMs.
   • Gain practical experience in hyperparameter tuning (regularization, kernel parameters) using
      grid search with cross-validation.
   • Evaluate classifiers using accuracy, confusion matrix, precision, recall, F1-score, ROC curves,
      and AUC.
   • Analyze the effect of different SVM kernels (linear, polynomial, RBF) on decision boundaries
      and performance.
   • Critically compare models in terms of bias, variance, assumptions, and interpretability.
   • Communicate findings through a handwritten report, a short video, and clean, reproducible
      code.
Dataset: Breast Cancer Wisconsin (Diagnostic)
You will use the Breast Cancer Wisconsin (Diagnostic) dataset, accessible via scikit-learn.
It contains features computed from digitized images of fine needle aspirates (FNA) of breast masses.
The task is to classify tumors as malignant or benign.
   • Instances: 569
   • Features: 30 numeric attributes (mean, standard error, and worst values for 10 cell nucleus
      characteristics)
   • Target: binary (0 = malignant, 1 = benign)
Feature groups (each computed as mean, standard error, and worst/largest):
  Machine Learning Mini-Project 2                                              Classification Methods
             Category             Description
             radius               Mean of distances from center to points on the perimeter
             texture              Standard deviation of gray-scale values
             perimeter            Perimeter of the nucleus
             area                 Area of the nucleus
             smoothness           Local variation in radius lengths
             compactness          perimeter2 /area − 1.0
             concavity            Severity of concave portions of the contour
             concave points       Number of concave portions of the contour
             symmetry             Symmetry of the nucleus
             fractal dimension    “Coastline approximation” - 1
  Loading the data in Python:
1 from sklearn . datasets import load_br east_can cer
2 import pandas as pd
3
4 data = load_b re as t_ ca ncer ( as_frame = True )
5 X = data . data             # 30 features
6 y = data . target           # 0 = malignant , 1 = benign
7 df = data . frame
                             Listing 1: Loading the Breast Cancer dataset
  Project Tasks
  1. Exploratory Data Analysis (EDA) and Visualization (10%)
    • Display summary statistics and check for missing values.
    • Plot class distribution (bar plot) to assess balance.
    • Create a correlation heatmap of a few representative features (e.g., mean characteristics) with
       the target.
    • Visualize feature distributions (e.g., boxplots or histograms) for a subset of features, grouped
       by class, to spot separability.
    • Provide a short interpretation: which features seem most discriminative?
  2. Data Preprocessing (10%)
    • Split the data into training (80%) and testing (20%) sets. Set a fixed random state for
       reproducibility.
    • Feature scaling: Use StandardScaler to standardize the features. Fit only on the training
       set, then transform both sets.
    • Explain why scaling is critical for SVM (especially with RBF kernel) and logistic regression
       with regularization, while LDA/QDA are less sensitive (but still beneficial for comparability).
                                                     2
Machine Learning Mini-Project 2                                               Classification Methods
3. Logistic Regression (15%)
   • Train a logistic regression classifier with an l2 penalty. Use LogisticRegressionCV (or
      GridSearchCV) to select the inverse regularization strength C (e.g., C_values = np.logspace(-3,
      3, 20)). Choose the solver that supports l2 penalty, e.g., ’liblinear’ or ’lbfgs’.
   • Evaluate on the test set: accuracy, precision, recall, F1-score, and confusion matrix.
   • Plot the cross-validation mean accuracy as a function of C.
   • Report and interpret the learned coefficients (or odds ratios) to discuss feature importance.
4. Linear Discriminant Analysis (LDA) (10%)
   • Train an LDA classifier (LinearDiscriminantAnalysis) on the training data (no hyperpa-
      rameters to tune).
   • Evaluate on the test set: accuracy, confusion matrix, and other relevant metrics.
   • Comment on the models assumption of equal covariance matrices and normally distributed
      features. Does the data (after scaling) roughly satisfy these?
5. Quadratic Discriminant Analysis (QDA) (10%)
   • Train a QDA classifier (QuadraticDiscriminantAnalysis). Note that QDA can be prone to
      overfitting when the number of features is large relative to the sample size; you may optionally
      apply dimensionality reduction (e.g., use only a subset of features or PCA) if you encounter
      singular covariance warnings, but explain your approach.
   • Evaluate on the test set using the same metrics.
   • Compare the decision boundary flexibility with LDA: does QDA improve performance? Dis-
      cuss the bias-variance trade-off.
6. Support Vector Machine (SVM) with Different Kernels (20%)
You will build three SVM classifiers using different kernels: linear, polynomial, and RBF. For
each kernel, perform hyperparameter tuning via GridSearchCV with 5-fold cross-validation on the
training set.
   • Linear SVM: Tune the regularization parameter C (e.g., C_range = np.logspace(-3, 3,
      10)).
   • Polynomial SVM: Tune C and the polynomial degree degree (e.g., 2, 3, 4). Keep coef0
      default or tune as well.
   • RBF SVM: Tune C and the kernel coefficient γ (e.g., gamma_range = np.logspace(-4,
      0, 10)).
For each tuned model:
   • Report the best hyperparameters found.
   • Evaluate on the test set: accuracy, confusion matrix, precision, recall, F1.
                                                  3
Machine Learning Mini-Project 2                                              Classification Methods
  • Plot the cross-validation accuracy heatmaps (for two-dimensional grids) or line plots to visu-
      alize the tuning.
7. Comprehensive Comparative Analysis and Discussion (25%)
This section forms the core of your report. You must compare all models (logistic regression, LDA,
QDA, linear SVM, polynomial SVM, RBF SVM) on the test set.
  a. Metrics Table: Construct a table with rows for each model and columns: Accuracy, Preci-
      sion, Recall, F1-score, and AUC (if available). Highlight the best performer(s).
  b. Confusion Matrices: Display confusion matrices for all models (e.g., using side-by-side
      heatmaps). Discuss the types of errors (false positives vs. false negatives) in the medical
      context. Which model minimizes the more costly error?
   c. ROC Curves: Overlay the ROC curves of all models on a single plot, including the AUC
      values in the legend. Explain what the ROC curve and AUC reveal about model discrimina-
      tion.
  d. SVM Kernel Comparison: Compare linear, polynomial, and RBF SVMs. Under what
      circumstances might each be preferred? Relate your observations to the datasets geometry
      and the bias-variance trade-off.
   e. Assumptions and Interpretability: Contrast the interpretability of logistic regression and
      LDA (where coefficients have direct meaning) with the black-box nature of SVM. How do the
      assumptions of LDA/QDA (normality, common covariance) hold in this dataset? How does
      that affect performance?
   f. Pros and Cons Summary: In a short paragraph per model, summarize the advantages
      and disadvantages based on your empirical results and theoretical knowledge.
Deliverables
1. Handwritten Report (Maximum 10 Pages)
The report must be handwritten (on paper or a tablet with stylus) and submitted as a single
PDF. Structure your report as follows:
  1. Title Page (1 page): Project title, your name, student ID, date.
  2. Introduction (0.5–1 page): Problem statement, dataset overview, and project goals.
  3. Methodology (1.5–2 pages):
         • Mathematical description of the classifiers: logistic regression (sigmoid, cost function),
            LDA (linear discriminant function, assumption of common covariance), QDA (quadratic
            boundaries, separate covariance matrices), SVM (primal formulation, hinge loss, kernel
            trick for non-linear SVMs). Include key equations.
         • Evaluation metrics: Accuracy, precision, recall, F1, ROC and AUC.
         • Hyperparameter tuning with grid search and cross-validation.
  4. Experimental Setup and Results (2–3 pages):
                                                  4
Machine Learning Mini-Project 2                                            Classification Methods
        • EDA figures.
        • Table of test-set metrics .
        • Confusion matrices.
        • ROC curve plot with AUC.
        • Cross-validation tuning plots.
   5. Discussion (2–3 pages): Address all points in the Comparative Analysis task (Section 7).
      Handwrite your insights.
   6. Conclusion (0.5 page): Summarize key takeaways and possible extensions.
   7. Appendix (optional, not counted in page limit).
Important: All text and equations must be handwritten; printed items are limited to computer-
generated plots, tables, or diagrams. The handwritten parts must be legible. The report must not
exceed 10 handwritten pages (excluding title page and appendix).
2. Video Explanation (7 Minutes)
Record a 7-minute screen-capture video with audio narration that includes:
   • Brief walkthrough of the Jupyter notebook structure.
   • Live demonstration or explanation of key code sections: data loading, scaling, model training
      (especially SVM grid search), and evaluation.
   • Show and explain the most significant result plots (ROC curves, confusion matrices, metric
      comparison table).
   • Summarize the pros and cons of each method based on your findings.
   • Mention any challenges encountered and how you resolved them.
3. Jupyter Notebook
Submit a well-organized Jupyter notebook ( .ipynb ) that contains all your code, outputs, and
markdown comments. The notebook must:
   • Be divided into clearly labeled sections corresponding to each task.
   • Include comments explaining the purpose of code blocks.
   • Provide markdown cells with interpretations and answers to discussion questions.
   • Run without errors from top to bottom.
Submission Instructions
   • Combine the following files into a single ZIP archive named LastName_FirstName_ML_MiniProject2.zip:
         – Handwritten report (PDF scan).
         – Jupyter notebook (.ipynb).
                                                 5
Machine Learning Mini-Project 2                                            Classification Methods
         – A plain text file (e.g., video_link.txt) containing the video URL.
  • Submit the ZIP file via the course management platform.
Additional Tips and Resources
  • Scaling: Always scale before SVM or logistic regression. For LDA/QDA, scaling is not
      required but is acceptable for consistency. If you apply PCA for QDA, fit PCA on the
      training set and then transform.
  • GridSearchCV: Use GridSearchCV with scoring=’accuracy’ for SVM and logistic regres-
      sion. For large grids, be mindful of computation time. You may use RandomizedSearchCV as
      an alternative, but justify.
  • Cross-Validation Strategy: Use StratifiedKFold (5 folds) to preserve class distribution,
      especially if classes are slightly imbalanced.
  • SVM Tips: If the polynomial SVM takes too long, restrict the degree to [2,3] and a small
      C grid. For RBF, a typical γ grid is np.logspace(-4, 0, 10).
  • ROC Curves: Use roc_curve and auc from sklearn.metrics. For SVM, use decision_function
      or predict_proba if probability is enabled (probability=True).
  • Interpretation: A good discussion connects empirical results to theoretical concepts (bias-
      variance, overfitting, linear separability). Use your EDA to support arguments.
Academic Integrity
This is an individual project. You are encouraged to discuss ideas with classmates, but all code,
analysis, and written work must be your own.
                                                   6
