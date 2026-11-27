# Online Shoppers Purchasing Intention Prediction

## a. Problem Statement
The objective is to predict whether an online shopping session ends in a purchase using session-level attributes. This is a binary classification problem with Revenue as the target. Five classifiers are compared on the same test set using accuracy, ROC-AUC, precision, recall, F1-score and Matthews correlation coefficient (MCC). The comparison examines how well each classifier identifies purchasing sessions in an imbalanced dataset.

## b. Dataset Description
- Source: [UCI dataset 468](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
- Target: Revenue (0 = no purchase, 1 = purchase)
- Uploaded test set: 2,441 rows, 17 input features; 2,059 negative and 382 positive labels; no missing cells.
- 
### Dataset characteristics

The dataset is selected because it satisfies the minimum requirements of 1,000 instances and 12 input features. It also contains both numerical and categorical attributes and an imbalanced target, making it suitable for comparing different classification approaches.

| Property | Value |
|---|---|
| Original instances | 12,330 |
| Input features | 17 |
| Numerical features | 10 |
| Categorical features | 7 |
| Target | Revenue |
| Classification type | Binary |
| Original missing values | None reported by UCI |
| Verified test instances | 2,441 |
| Cleaned dataset size and duplicates removed | Confirm from executed notebook |
| Training instances and class counts | Confirm from executed notebook |

### Feature description

| Feature type | Attributes |
|---|---|
| Numerical | Administrative, Administrative_Duration, Informational, Informational_Duration, ProductRelated, ProductRelated_Duration, BounceRates, ExitRates, PageValues, SpecialDay |
| Categorical | Month, OperatingSystems, Browser, Region, TrafficType, VisitorType, Weekend |
| Target | Revenue |

The numerical attributes describe page visits, browsing duration, engagement rates, page value and proximity to special occasions. The categorical attributes represent session timing, visitor type and technical or regional characteristics.

### Class distribution

| Class | Original count | Original percentage | Test count | Test percentage |
|---|---:|---:|---:|---:|
| No purchase (0) | 10,422 | 84.53% | 2,059 | 84.35% |
| Purchase (1) | 1,908 | 15.47% | 382 | 15.65% |
| Total | 12,330 | 100% | 2,441 | 100% |

The majority class dominates both distributions. A classifier that always predicts no purchase achieves 84.35% accuracy on the supplied test set but fails to identify any purchasing sessions. Therefore, precision, recall, F1 and MCC are important alongside accuracy.

### Data preprocessing

The following procedure is implemented in the reference notebook; confirm it against the executed notebook before submission.

1. Import the dataset using `fetch_ucirepo(id=468)` and combine features and target for inspection.
2. Inspect missing values and remove rows with missing target labels. Encode Revenue as 0 or 1.
3. Identify and remove exact duplicate records before splitting.
4. Separate input features from the target and identify numerical and categorical columns.
5. Perform a stratified 80:20 train-test split with random seed 42 to preserve class proportions.
6. Apply median imputation and standard scaling to numerical attributes.
7. Apply most-frequent imputation and one-hot encoding to categorical attributes, ignoring unknown categories at inference.
8. Fit preprocessing exclusively on the training set and transform the test set without refitting to avoid preprocessing leakage.

The supplied test CSV contains no missing values. The reference design retains the natural class imbalance without oversampling. The exact training and cleaning statistics should be recorded from the executed notebook.

![Test class distribution](figures/test_class_distribution.png)

## c. GitHub Repository Link
GitHub account: [2026ct05166-alt](https://github.com/2026ct05166-alt).

**Replace this line with the actual assignment repository URL before submission.**

### Execution instructions
Install dependencies with `pip install -r requirements.txt`. Open your executed `model/classification.ipynb` in Jupyter or Colab and run sequentially. The learning reference uses `fetch_ucirepo(id=468)`. Skip Colab-only downloads in BITS Virtual Lab.

## d. Models Used
The five classifiers use the same training and test partition. The reference implementation uses the following baseline configurations; verify these against the executed notebook.

| Model | Configuration | Classification principle |
|---|---|---|
| Logistic Regression | max_iter=1000, random_state=42 | Linear probabilistic classification |
| Decision Tree | max_depth=10, random_state=42 | Recursive feature-based decision rules |
| kNN | n_neighbors=7 | Classification using nearby training samples |
| Gaussian Naive Bayes | Default parameters | Class-conditional Gaussian likelihoods |
| Random Forest | n_estimators=100, random_state=42, n_jobs=-1 | Ensemble of decision trees |

### Evaluation metrics

| Metric | Meaning |
|---|---|
| Accuracy | Fraction of correctly classified sessions |
| AUC | Ability to rank purchasing sessions above non-purchasing sessions across thresholds |
| Precision | Fraction of predicted purchases that are actual purchases |
| Recall | Fraction of actual purchases correctly identified |
| F1 | Harmonic mean of precision and recall |
| MCC | Correlation between predicted and actual binary labels, using all four confusion matrix outcomes |

Precision, recall and F1 refer to the positive purchase class. ROC-AUC is computed from positive-class probabilities in the reference implementation.

### Evaluation metrics comparison
Scores supplied in evaluation_results.csv:

| ML Model Name       |   Accuracy |    AUC |   Precision |   Recall |     F1 |    MCC |
|:--------------------|-----------:|-------:|------------:|---------:|-------:|-------:|
| Logistic Regression |     0.8869 | 0.8996 |      0.7524 |   0.4136 | 0.5338 | 0.5032 |
| Decision Tree       |     0.8869 | 0.8526 |      0.6514 |   0.5969 | 0.6230 | 0.5573 |
| kNN                 |     0.8763 | 0.8221 |      0.6869 |   0.3848 | 0.4933 | 0.4526 |
| Naive Bayes         |     0.2773 | 0.7502 |      0.1756 |   0.9791 | 0.2978 | 0.1375 |
| Random Forest       |     0.9000 | 0.9217 |      0.7556 |   0.5340 | 0.6258 | 0.5815 |

### Graphical representation
These plots were reconstructed from the supplied evaluation CSV.

![Metric comparison](figures/model_comparison.png)

![Heatmap](figures/performance_heatmap.png)

### Model-wise observations
| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Accuracy is 88.69% and AUC is 0.8996. Precision of 0.7524 is relatively high, but recall of 0.4136 shows that many purchasing sessions are missed. |
| Decision Tree | Accuracy matches Logistic Regression, while recall increases to 0.5969 and F1 to 0.6230. The model detects more purchasing sessions at the expense of lower precision. |
| kNN | Accuracy is 87.63%, but recall of 0.3848 is the lowest among the five models. Its MCC of 0.4526 indicates weaker overall classification than Logistic Regression, Decision Tree and Random Forest. |
| Naive Bayes | Recall is the highest at 0.9791, but precision is only 0.1756 and accuracy falls to 27.73%. This indicates substantial false-positive prediction. Its AUC of 0.7502 shows some ranking ability despite weak classification at the operating threshold. |
| Random Forest | Accuracy, AUC, precision, F1 and MCC are the highest among the five models. Its recall of 0.5340 is lower than Decision Tree and Naive Bayes, so it still misses some purchases. |

Training scores were not supplied, so overfitting cannot be established from these test results alone. Review these interpretations against the executed notebook and express your own conclusions.

### Overall winner
**Random Forest** is the overall winner on the supplied test split. It achieves 90.00% accuracy, 0.9217 AUC, 0.7556 precision, 0.6258 F1 and 0.5815 MCC. MCC is the primary comparison criterion because the target is imbalanced. Although Decision Tree provides higher recall, Random Forest has the strongest overall balance of classification and ranking performance. This conclusion is limited to the evaluated split and configurations; it does not establish superiority across other datasets or random seeds.

### Limitations

The comparison uses a single hold-out test partition rather than repeated cross-validation. In addition, the availability of PageValues at the intended prediction time should be checked before deploying the model for real-time purchase prediction.

## Reference
UCI Online Shoppers Purchasing Intention Dataset, https://doi.org/10.24432/C5F88Q
