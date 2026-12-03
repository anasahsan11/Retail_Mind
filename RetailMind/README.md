# RetailMind AI – Customer Churn Prediction

An end-to-end Machine Learning project that predicts customer churn using customer demographics, account information, subscribed services, and billing details.

The project follows a structured machine learning workflow, including Exploratory Data Analysis (EDA), data preprocessing, model training, model comparison, hyperparameter tuning, cross-validation, and model evaluation.

---

## Project Objectives

- Analyze customer data to identify churn patterns.
- Clean and preprocess raw customer information.
- Build reusable preprocessing pipelines.
- Train multiple machine learning classification models.
- Compare models using appropriate evaluation metrics.
- Optimize model performance using GridSearchCV.
- Analyze bias and variance using learning curves.
- Save trained models for future predictions.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and preprocessing |
| Matplotlib | Data visualization and learning curves |
| Joblib | Model serialization |
| Git & GitHub | Version control |

---

## Dataset Information

**Dataset:** Telco Customer Churn

**Source:** Kaggle – Blastchar Telco Customer Churn Dataset

The dataset contains customer information from a telecommunications company.

| Property | Value |
|---|---:|
| Total records | 7,043 |
| Total columns | 21 |
| Numerical features | 4 |
| Categorical features | 15 |
| Target variable | Churn |
| Missing TotalCharges values after conversion | 11 |
| Duplicate records | 0 |

### Target Distribution

The target variable is `Churn`.

- `No` → 0
- `Yes` → 1

| Churn Status | Customers | Percentage |
|---|---:|---:|
| No | 5,174 | 73.46% |
| Yes | 1,869 | 26.54% |

The dataset is imbalanced, with fewer customers leaving the company than staying.

Therefore, Recall is an important evaluation metric because identifying customers who may churn is a primary objective.

---

## Project Structure

```text
RetailMind_AI/
│
├── data/
│   ├── fashion-product-images-small/
│   │   ├── styles.csv
│   │   └── images1/
│   ├── Reviews.csv
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── notebooks/
│   └── churn_analysis.py
│
├── src/
│   ├── __init__.py
│   ├── Day1_train.py
│   ├── Day1_predict.py
│   ├── Day2_compare_models.py
│   ├── Day2_learning_analysis.py
│   ├── Day3_preprocessing.py
│   ├── Day3_tune_models.py
│   ├── Day4_feature_engineering.py
│   ├── Day4_feature_selection.py
│   ├── Day4_train_ensembles.py
│   ├── Day4_test_production_model.py
│   ├── Day5_mnist_demo.py
│   ├── Day5_train_ann.py
│   ├── Day5_compare_models.py
│   ├── Day6_cnn_image_classification.py
│   ├── Day7_transfer_learning.py
│   ├── Day8_explainable_vision.py
│   ├── Day9_lstm_demand_forecasting.py
│   ├── Day10_seq2seq_attention.py
│   ├── Day11_gan_vae_image_augmentation.py
│   ├── Day12_nlp_sentiment.py
│   ├── Day13_bert_text_intelligence.py
│   ├── Day14_llm_apps.py
│   ├── Day15_diffusion_marketing.py
│   ├── Day16_image_variations_video.py
│   ├── Day17_tts_multimodal_search.py
│   ├── Day18_rag_vector_database.py
│   |── Day19_rag_pipeline.py
│   └── Day20_advanced_rag_rerank_evaluate.py
|   └──Day21_ai_agents_tool_use.py
│
├── models/
│   ├── day1_logistic_regression_churn.joblib
│   ├── day2_decision_tree_champion.joblib
│   ├── day3_random_forest_tuned.joblib
│   ├── day4_xgboost_ensemble.joblib
│   ├── day5_mnist_ann.keras
│   ├── day5_churn_ann.keras
│   ├── day5_churn_ann_preprocessing.joblib
│   ├── day6_fashion_cnn.keras
│   ├── day7_mobilenetv2_transfer.keras
│   ├── day9_lstm_demand_forecaster.keras
│   ├── day9_sales_scaler.joblib
│   ├── day10_seq2seq_demand_forecaster.keras
│   ├── day12_sentiment_pipeline.joblib
│   │
│   ├── day13_bert_sentiment/
│   ├── day13_bert_ticket_routing/
│   ├── day14_summarization/
│   └── day15_stable_diffusion/
│
├── output/
│   ├── day1_eda_summary.txt
│   ├── day1_baseline_results.csv
│   ├── day1_sample_prediction.csv
│   ├── day2_model_comparison.csv
│   ├── day2_learning_curve.png
│   ├── day2_learning_curve_results.csv
│   ├── day3_tuning_results.csv
│   ├── day4_feature_engineering_preview.csv
│   ├── day4_feature_selection_results.csv
│   ├── day4_model_comparison.csv
│   ├── day4_production_predictions.csv
│   ├── day5_mnist_results.csv
│   ├── day5_ann_training_history.npz
│   ├── day5_ann_results.csv
│   ├── day5_model_comparison.csv
│   ├── day6_cnn_confusion_matrix.png
│   ├── day7_transfer_learning_comparison.csv
│   ├── day9_lstm_forecast_plot.png
│   ├── day9_lstm_forecast_results.csv
│   ├── day10_seq2seq_forecast_plot.png
│   ├── day10_attention_weights.png
│   ├── day11_synthetic_samples.png
│   ├── day11_accuracy_comparison.csv
│   ├── day12_informative_terms.csv
│   ├── day12_metrics.txt
│   ├── day13_sentiment_comparison.csv
│   ├── day13_ticket_classification.csv
│   ├── day13_metrics.txt
│   ├── day14_product_summaries.csv
│   ├── day15_test_image.png
│   ├── day15_product_15970_seed_42.png
│   ├── day15_prompt_library.csv
│   ├── day16_variations/
│   │   ├── variation_s0.35_g6.5.png
│   │   ├── variation_s0.35_g7.5.png
│   │   ├── variation_s0.55_g6.5.png
│   │   ├── variation_s0.55_g7.5.png
│   │   ├── variation_s0.75_g6.5.png
│   │   └── variation_s0.75_g7.5.png
│   ├── day16_variation_results.csv
│   ├── day16_promo_video.mp4
│   ├── day17_catalog_embeddings.npz
│   ├── day17_text_search_results.csv
│   ├── day17_image_search_results.csv
│   ├── day17_support_reply.wav
│   ├── day18_search_results.csv
│   |── day19_rag_answers.txt
│   ├── day20_rag_evaluation.csv
│   └── day20_best_config.txt
│   │
├── vector_store/
│   └── day18_faiss/
│       ├── index.faiss
│       └── index.pkl
│
├── README.md
├── requirements.txt
└── .gitignore
```

```

```

*Note: All trained model artifacts are stored in `models/` and all evaluation results, predictions, histories, and visualizations are stored in `output/`, both prefixed with the corresponding day name.*

---

# Day 1 – Exploratory Data Analysis and Baseline Model

## 1. Exploratory Data Analysis

Performed initial dataset analysis to understand:

- Dataset dimensions and structure.
- Numerical and categorical columns.
- Missing values.
- Duplicate records.
- Customer churn distribution.
- Data types and feature distributions.

### Data Cleaning

The `TotalCharges` column was initially stored as a string.

It was converted into a numerical column using:

```python
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)
```

This conversion identified 11 missing values.

The `customerID` column was excluded from model training because it is an identifier rather than a meaningful predictive feature.

## 2. Data Preprocessing

A reusable preprocessing pipeline was developed.

### Numerical Features

- SeniorCitizen
- tenure
- MonthlyCharges
- TotalCharges

Operations:

1. Missing value imputation using median.
2. Feature scaling using StandardScaler.

### Categorical Features

- gender
- Partner
- Dependents
- PhoneService
- MultipleLines
- InternetService
- OnlineSecurity
- OnlineBackup
- DeviceProtection
- TechSupport
- StreamingTV
- StreamingMovies
- Contract
- PaperlessBilling
- PaymentMethod

Operations:

1. Missing value imputation using most frequent value.
2. One-hot encoding using OneHotEncoder.

### Train-Test Split

| Dataset | Records |
|---|---:|
| Training | 5,634 |
| Testing | 1,409 |
| Total | 7,043 |

Configuration:

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

Stratification preserves the approximate target-class distribution in both sets.

## 3. Baseline Model – Logistic Regression

A Logistic Regression classifier was trained using the shared preprocessing pipeline.

### Evaluation Results

| Metric | Score |
|---|---:|
| Accuracy | 80.55% |
| Precision | 65.72% |
| Recall | 55.88% |
| ROC-AUC | 84.19% |

### Confusion Matrix

```text
[[926 109]
 [165 209]]
```

The baseline model was saved as:

```text
models/day1_logistic_regression_churn.joblib
```

The baseline metrics were saved as:

```text
output/day1_baseline_results.csv
```

The EDA summary was saved as:

```text
output/day1_eda_summary.txt
```

## 4. Prediction Pipeline

A reusable prediction function was implemented in `src/Day1_predict.py` (and sample prediction saved to `output/day1_sample_prediction.csv`).

The function:

- Loads the saved model.
- Accepts customer information.
- Predicts whether the customer is likely to churn.
- Returns the predicted class and churn probability.

Example output:

```text
Model loaded successfully!

========== CUSTOMER PREDICTION ==========
{'prediction': 'Yes', 'churn_probability': 0.6801}
```

The predicted probability is a model estimate, not a guarantee of actual customer behaviour.

---

# Day 2 – Model Comparison

## 1. Objective

The objective of Day 2 was to evaluate different classification algorithms using identical training and testing datasets.

The following models were trained:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

All models used the same reusable preprocessing strategy.

## 2. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- ROC-AUC
- Confusion Matrix

### Model Comparison

| Model | Accuracy | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 80.55% | 65.72% | 55.88% | 84.19% |
| Decision Tree | 72.89% | 48.96% | 50.53% | 65.73% |
| Random Forest | 77.79% | 60.34% | 47.59% | 81.62% |
| SVM | 79.13% | 64.18% | 48.40% | 79.05% |

## 3. Day 2 Champion Selection

Among the three newly evaluated algorithms, Decision Tree achieved the highest churn recall of 50.53%.

However, Logistic Regression remained the strongest overall model compared with the Day 2 candidates, achieving 55.88% recall and 84.19% ROC-AUC.

The Decision Tree comparison champion was saved as:

```text
models/day2_decision_tree_champion.joblib
```

The comparison results were saved as:

```text
output/day2_model_comparison.csv
```

---

# Day 3 – Hyperparameter Tuning and Model Optimization

## 1. Objective

Day 3 focused on improving model performance through hyperparameter tuning and cross-validation.

The main activities included:

- Defining hyperparameter grids.
- Applying GridSearchCV.
- Performing 5-fold stratified cross-validation.
- Comparing training and validation scores.
- Evaluating tuned models on the holdout test set.
- Selecting and saving a tuned champion model.
- Analyzing bias and variance using learning curves.

## 2. GridSearchCV

GridSearchCV was used to find suitable hyperparameter combinations for each candidate model.

Configuration:

```python
GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="recall",
    cv=5,
    n_jobs=-1,
    verbose=1,
    return_train_score=True
)
```

### Cross-Validation Strategy

StratifiedKFold was configured with:

```python
StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
```

Each model was trained and evaluated across five folds.

Recall was selected as the primary cross-validation scoring metric because detecting customers who may churn is the main project objective.

## 3. Hyperparameter Grids

### Decision Tree

```python
{
    "classifier__max_depth": [3, 5, 10, None],
    "classifier__min_samples_split": [2, 10, 20],
    "classifier__min_samples_leaf": [1, 5, 10]
}
```

### Random Forest

```python
{
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [5, 10, None],
    "classifier__min_samples_leaf": [1, 5],
    "classifier__max_features": ["sqrt"]
}
```

### Support Vector Machine

SVM used CalibratedClassifierCV with an underlying SVC estimator.

```python
{
    "classifier__estimator__C": [0.1, 1, 10],
    "classifier__estimator__kernel": ["linear", "rbf"],
    "classifier__estimator__gamma": ["scale", "auto"]
}
```

## 4. Best Hyperparameters

### Decision Tree

```python
{
    "classifier__max_depth": 5,
    "classifier__min_samples_leaf": 10,
    "classifier__min_samples_split": 2
}
```

### Random Forest

```python
{
    "classifier__max_depth": 10,
    "classifier__max_features": "sqrt",
    "classifier__min_samples_leaf": 5,
    "classifier__n_estimators": 100
}
```

### SVM

```python
{
    "classifier__estimator__C": 0.1,
    "classifier__estimator__gamma": "scale",
    "classifier__estimator__kernel": "linear"
}
```

## 5. Tuned Model Comparison

| Model | Best CV Recall | Training CV Recall | Test Accuracy | Test Precision | Test Recall | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Decision Tree | 0.5144 | 0.5530 | 0.7984 | 0.6347 | **0.5668** | 0.8282 |
| Random Forest | **0.5157** | 0.6077 | **0.8084** | **0.6793** | 0.5267 | **0.8418** |
| SVM | 0.5144 | 0.5189 | 0.7970 | 0.6467 | 0.5187 | 0.8287 |

## 6. Training vs Validation Performance

Training and validation recall were compared to understand possible overfitting.

| Model | Training Recall | Validation Recall | Difference |
|---|---:|---:|---:|
| Decision Tree | 0.5530 | 0.5144 | 0.0386 |
| Random Forest | 0.6077 | 0.5157 | 0.0920 |
| SVM | 0.5189 | 0.5144 | 0.0045 |

### Observations

- Decision Tree shows a relatively small training-validation gap.
- Random Forest shows a larger gap, suggesting possible overfitting.
- SVM has very similar training and validation recall, indicating more consistent but comparatively modest performance.

These differences are useful indicators, but they should be interpreted together with learning curves and other evaluation metrics.

## 7. Tuned Champion Model

Random Forest was selected as the Day 3 tuned champion based on its highest cross-validation recall.

It also achieved the highest ROC-AUC among the three tuned models.

### Important Results

- Best CV Recall: 51.57%
- Test Accuracy: 80.84%
- Test Precision: 67.93%
- Test Recall: 52.67%
- Test ROC-AUC: 84.18%

The tuned champion was saved as:

```text
models/day3_random_forest_tuned.joblib
```

The tuning results were exported to:

```text
output/day3_tuning_results.csv
```

**Metric-specific observation:** Decision Tree achieved the highest holdout test recall (56.68%), while Random Forest achieved the highest cross-validation recall and test ROC-AUC. The selected champion is based on cross-validation performance, not on having the highest score for every metric.

---

## 8. Learning Curve and Bias-Variance Analysis

The learning curve is used to understand how model performance changes as the training dataset size increases.

It compares:

- Training Recall
- Validation Recall

The analysis is implemented in:

```text
src/Day2_learning_analysis.py
```

The script uses Scikit-learn's `learning_curve()` function on `models/day3_random_forest_tuned.joblib` and generates a visualization.

### Learning Curve Interpretation

| Observation | Possible Interpretation |
|---|---|
| High training score, low validation score | Overfitting / high variance |
| Low training score, low validation score | Underfitting / high bias |
| Both scores improve as data increases | More data may help |
| Both scores stabilize close together | Model performance may have converged |

### Learning Curve Results

| Training Size | Training Recall | Validation Recall |
|---:|---:|---:|
| 450 | 0.6918 | 0.4963 |
| 1,352 | 0.6410 | 0.4809 |
| 2,253 | 0.6388 | 0.5124 |
| 3,154 | 0.6454 | 0.5351 |
| 4,507 | 0.6080 | 0.5151 |

Generated outputs:

```text
output/day2_learning_curve.png
output/day2_learning_curve_results.csv
```

---
## Day 4 – Feature Engineering and Ensemble Learning

## 1. Feature Engineering

Implemented a reusable Scikit-learn transformer named `CustomerFeatureEngineer`.

Six new features were created:

| Feature | Description |
|---|---|
| tenure_group | Groups customers by tenure |
| avg_monthly_charge | Average historical monthly charge |
| num_services | Number of subscribed services |
| is_month_to_month | Identifies monthly contracts |
| has_support_service | Identifies support/security subscriptions |
| has_online_service | Identifies internet subscribers |

The original dataset contained 19 features. After feature engineering, it contained 25 features.

## 2. Feature Selection

Used Scikit-learn's `SelectKBest` with `f_classif` to select informative features.

| Property | Result |
|---|---:|
| Original transformed features | 53 |
| Selected features | 20 |
| Feature reduction | 62.26% |

### Performance Comparison

| Metric | Without Selection | With Selection |
|---|---:|---:|
| Accuracy | 79.91% | 80.06% |
| Precision | 65.12% | 65.98% |
| Recall | 52.41% | 51.34% |
| ROC-AUC | 84.16% | 83.69% |

### Observation

Feature selection slightly improved accuracy and precision but reduced recall and ROC-AUC.

Since churn detection is the primary objective, all 53 transformed features were retained for ensemble training.

## 3. Ensemble Learning

Implemented and compared two ensemble algorithms:

- Random Forest – Bagging
- XGBoost – Gradient Boosting

Both models used the same training and testing split, along with the engineered features and preprocessing pipeline.

Class imbalance was addressed using:
- `class_weight="balanced"` in Random Forest.
- `scale_pos_weight` in XGBoost.

The calculated XGBoost positive-class weight was approximately 2.77.

### Ensemble Model Comparison

| Metric | Random Forest | XGBoost |
|---|---:|---:|
| Accuracy | 75.94% | 75.87% |
| Precision | 53.18% | 53.06% |
| Recall | 78.34% | 78.88% |
| F1 Score | 63.35% | 63.44% |
| ROC-AUC | 84.14% | 84.42% |

# 4. Day 4 Champion Model

**Selected model: XGBoost**

XGBoost was selected because it achieved the highest recall, F1-score, and ROC-AUC among the two Day 4 ensemble candidates.

### Final Metrics

- Accuracy: 75.87%
- Precision: 53.06%
- Recall: 78.88%
- F1 Score: 63.44%
- ROC-AUC: 84.42%

The complete trained pipeline was saved as:

`models/day4_xgboost_ensemble.joblib`

Comparison, feature engineering preview, and feature selection results were saved to:
- `output/day4_feature_engineering_preview.csv`
- `output/day4_feature_selection_results.csv`
- `output/day4_model_comparison.csv`

# 5. Production Model Verification

Loaded `models/day4_xgboost_ensemble.joblib` and generated predictions for five customer records (saved to `output/day4_production_predictions.csv`).

| Customer | Prediction | Churn Probability |
|---|---|---:|
| 1 | No | 2.09% |
| 2 | Yes | 94.56% |
| 3 | No | 25.12% |
| 4 | Yes | 56.77% |
| 5 | No | 1.63% |

The saved model successfully loaded and generated predictions using the complete preprocessing and feature-engineering pipeline.

## 6. Day 4 Conclusion

Day 4 introduced domain-based feature engineering, feature selection experiments, and ensemble learning.

XGBoost achieved the highest churn recall among the Day 4 ensemble candidates, reaching 78.88%.

The model is saved as a reusable pipeline for subsequent prediction and deployment work.

## Day 5 - Neural Networks and Deep Learning

### 1. MNIST Neural Network Demo (`src/Day5_mnist_demo.py`)
- Loaded the MNIST handwritten digit dataset.
- Normalized image pixel values.
- Built a neural network using Keras Sequential API (`Flatten -> Dense(128, relu) -> Dense(64, relu) -> Dense(10, softmax)`).
- Trained with `EarlyStopping` and evaluated on 10,000 test images.
- Achieved **97.29% test accuracy** (`test_loss = 0.0902`).

### 2. Customer Churn ANN (`src/Day5_train_ann.py`)
- Reused Day 4 `CustomerFeatureEngineer` and Day 3 preprocessing (`53` processed features).
- Built an ANN using TensorFlow/Keras (`Dense(128, relu) -> Dropout(0.3) -> Dense(64, relu) -> Dropout(0.2) -> Dense(32, relu) -> Dense(1, sigmoid)`).
- Used Binary Crossentropy loss, Adam (`lr=0.001`), `EarlyStopping(patience=5)`, and balanced class weights (`0: 0.6806`, `1: 1.8843`).
- Test evaluation: Accuracy `72.53%`, Precision `48.93%`, Recall `79.14%`, F1 Score `60.47%`, ROC-AUC `83.11%`.

### 3. Model Comparison (`src/Day5_compare_models.py`)

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Day 4 XGBoost | 75.87% | 53.06% | 78.88% | 63.44% | 84.42% |
| Day 5 ANN | 72.53% | 48.93% | **79.14%** | 60.47% | 83.11% |

- **Best Model by Recall:** Day 5 ANN (`79.14%` Recall).

### 4. Saved Models and Outputs
- Models (`models/`):
  - `models/day5_mnist_ann.keras`
  - `models/day5_churn_ann.keras`
  - `models/day5_churn_ann_preprocessing.joblib`
- Outputs (`output/`):
  - `output/day5_mnist_results.csv`
  - `output/day5_ann_training_history.npz`
  - `output/day5_ann_results.csv`
  - `output/day5_model_comparison.csv`

---

## Day 6 – CNN – Image Classification

> [!NOTE]
> **Lightweight CPU Configuration:** Because the current laptop hardware configuration is CPU-only with limited compute resources, the script uses lightweight parameters (`max_samples=2000` product images at `96x96` RGB, compact `16 -> 32 -> 32` Conv2D filters, and `5` epochs; `5,000` train / `1,000` test Fashion-MNIST samples for `3` epochs).

### 1. Objective
Add a computer vision module to auto-categorize retail product images (`masterCategory`) from the catalog.

### 2. What Was Implemented (`src/Day6_cnn_image_classification.py`)
1. **Fashion-MNIST Prototype (`run_fashion_mnist_prototype`):** Built and validated a lightweight CNN (`Conv2D -> MaxPooling2D -> Dropout -> Flatten -> Dense`) on `keras.datasets.fashion_mnist` (`5,000` train / `1,000` test, `28x28` grayscale, 10 classes, `3` epochs).
2. **Fashion Product Images Pipeline (`load_fashion_product_data`):** Loaded `2,000` product images and `masterCategory` labels (`['Accessories', 'Apparel', 'Footwear', 'Free Items', 'Personal Care']`) from `data/fashion-product-images-small/styles.csv` and `images/` using `tf.data.Dataset` (`96x96` RGB, normalized to `[0, 1]`, 80/20 split → `1,600` train / `400` validation) with Keras augmentation (`RandomFlip("horizontal")`, `RandomRotation(0.1)`).
3. **CNN Architecture (`build_cnn`):**
   - `Conv2D(16, 3x3, relu) -> MaxPooling2D(2x2) -> Dropout(0.25)`
   - `Conv2D(32, 3x3, relu) -> MaxPooling2D(2x2) -> Dropout(0.25)`
   - `Conv2D(32, 3x3, relu) -> MaxPooling2D(2x2) -> Dropout(0.25)`
   - `Flatten -> Dense(64, relu) -> Dropout(0.4) -> Dense(5, softmax)`
   - Compiled with `adam` optimizer and `sparse_categorical_crossentropy` loss.
4. **Confusion Matrix Evaluation:** Computed `tf.math.confusion_matrix` on the 400 validation samples and saved the plot to `output/day6_cnn_confusion_matrix.png`.
5. **Model Export:** Saved the trained catalog classifier to `models/day6_fashion_cnn.keras`.

### 3. Technologies & Libraries Used
- **TensorFlow / Keras** (`Sequential`, `Conv2D`, `MaxPooling2D`, `Dropout`, `Flatten`, `Dense`, `RandomFlip`, `RandomRotation`, `tf.data.Dataset`, `tf.math.confusion_matrix`)
- **Fashion-MNIST** (`keras.datasets.fashion_mnist`) & **Fashion Product Images** (`data/fashion-product-images-small`)
- **NumPy & Matplotlib** (array preparation and confusion matrix visualization)

### 4. Results
| Stage | Dataset / Split | Loss | Accuracy |
|---|---|---:|---:|
| Prototype CNN | Fashion-MNIST (`5,000` train / `1,000` test, 3 epochs) | `0.7232` | **74.30%** |
| Catalog CNN | Fashion Product Images (`1,600` train / `400` val, 5 epochs) | `0.5256` | **79.25%** |

- **Validation Confusion Matrix (`['Accessories', 'Apparel', 'Footwear', 'Free Items', 'Personal Care']`):**

```text
[[ 62  11  32   0   2]
 [ 10 153  10   0   2]
 [  8   0  90   0   0]
 [  0   1   1   0   0]
 [  4   0   2   0  12]]
```

- **Observation:** `Apparel` (`153` correct) and `Footwear` (`90` correct) classified strongly, while `Accessories` showed some confusion with `Footwear` (`32` misclassified) and `Apparel` (`11`), and the rare `Free Items` class (2 validation samples) was not predicted.
- **Saved Model & Output:**
  - Model: `models/day6_fashion_cnn.keras`
  - Output: `output/day6_cnn_confusion_matrix.png`

---

## Day 7 – Transfer Learning – RetailMind Vision Upgrade

> [!NOTE]
> **Lightweight CPU Configuration:** Trained using the same lightweight `2,000`-image (`96x96` RGB) subset and `MobileNetV2` width multiplier `alpha=0.35` (`5` epochs) so it runs cleanly on CPU-only laptop hardware.

### 1. Objective
Upgrade the Day 6 product image classifier using **transfer learning** (`MobileNetV2`) to achieve higher accuracy with less training.

### 2. What Was Implemented (`src/Day7_transfer_learning.py`)
1. **Pretrained Backbone (`build_transfer_model`):** Loaded `keras.applications.MobileNetV2` (`alpha=0.35`, `weights="imagenet"`, `include_top=False`) and froze the base (`base_model.trainable = False`).
2. **Classification Head:** Rescaled inputs from `[0, 1]` to `[-1, 1]`, passed through the frozen backbone, and added `GlobalAveragePooling2D -> Dropout(0.2) -> Dense(5, softmax)`. Compiled with `adam` and `sparse_categorical_crossentropy`, training only the classification head for `5` epochs.
3. **Comparison with Day 6 CNN:** Loaded `models/day6_fashion_cnn.keras` and evaluated both models on the exact same 400-image validation split, saving the comparison to `output/day7_transfer_learning_comparison.csv`.
4. **Model Export:** Saved the upgraded vision classifier to `models/day7_mobilenetv2_transfer.keras`.

### 3. Technologies & Libraries Used
- **TensorFlow / Keras** (`keras.applications.MobileNetV2`, `GlobalAveragePooling2D`, `Rescaling`, `Dropout`, `Dense`, `keras.Model`)
- **Dataset:** `data/fashion-product-images-small` (`styles.csv` + `images/`, reused via `load_fashion_product_data`)

### 4. Results
| Model | Validation Loss | Validation Accuracy |
|---|---:|---:|
| Day 6 From-Scratch CNN | `0.5256` | `79.25%` |
| Day 7 MobileNetV2 Transfer Learning (`alpha=0.35`) | **`0.1582`** | **`95.25%`** |

- **Conclusion:** Replacing the from-scratch CNN with a frozen pretrained `MobileNetV2` backbone improved validation accuracy from **79.25% to 95.25% (+16.00%)** and reduced validation loss from `0.5256` to `0.1582` in just 5 epochs on the exact same split.
- **Saved Model & Output:**
  - Model: `models/day7_mobilenetv2_transfer.keras`
  - Output: `output/day7_transfer_learning_comparison.csv`

---

## Day 8 – Explainable Vision (Grad-CAM)

> [!NOTE]
> **Execution Note:** This script was **not executed locally** (`output/day8_gradcam_explanations.png` was not generated locally) per laptop resource constraints. No new model is trained on Day 8; the script is provided in `src/Day8_explainable_vision.py` and verified for syntax.

### 1. Objective
Make the RetailMind vision classifier **explainable** by highlighting which parts of a product image drive each category prediction.

### 2. What Was Implemented (`src/Day8_explainable_vision.py`)
1. **Reuse Day 7 Classifier:** Loads `models/day7_mobilenetv2_transfer.keras` directly without training a new model.
2. **Grad-CAM Heatmap (`compute_gradcam`):** Uses `tf.GradientTape` to compute class-score gradients with respect to the last `Conv2D` feature map inside the `MobileNetV2` backbone and produces a normalized activation heatmap.
3. **Matplotlib Overlay:** Alpha-blends the Grad-CAM heatmap (`cmap="jet"`, `alpha=0.45`) over sample product images and saves the result to `output/day8_gradcam_explanations.png`.
4. **Unified Explainable Function (`explain_product_image`):** Combines image loading, prediction, confidence score, and resized Grad-CAM heatmap behind one simple reusable function.

### 3. Technologies & Libraries Used
- **TensorFlow / Keras** (`tf.GradientTape`, `keras.models.load_model`, `keras.utils.load_img`)
- **Matplotlib & NumPy** (heatmap resizing and alpha-blend overlay visualization)
- **Model & Dataset:** Reuses `models/day7_mobilenetv2_transfer.keras` and `data/fashion-product-images-small/images/`

### 4. Expected Results (Not Executed Locally)
- Generates a multi-panel visual explanation (`output/day8_gradcam_explanations.png`) showing each product image overlaid with its Grad-CAM attention heatmap, predicted `masterCategory`, and confidence score (e.g., highlighting shirt fabric/silhouette for `Apparel`, shoe shape for `Footwear`, or dial/strap regions for `Accessories`).




## Day 9 – RNN / LSTM – Demand Forecasting

> [!NOTE]
> **Lightweight CPU Configuration:** This implementation uses a lightweight LSTM architecture with 32 LSTM units, 104 weeks of synthetic sales data, a look-back window of 8 weeks, and 30 training epochs. The configuration is designed to run on CPU-only laptop hardware without requiring a GPU.

### 1. Objective

Introduce time series forecasting into RetailMind AI by implementing a Recurrent Neural Network (RNN) using **Long Short-Term Memory (LSTM)**.

The objective is to forecast weekly product/store demand using historical sales patterns to support inventory planning and demand estimation.

The model learns from previous sales observations and predicts the sales value for the upcoming week.

### 2. Dataset Information

**Dataset:** Rossmann Store Sales (Kaggle)

**Dataset Source:** Kaggle – Rossmann Store Sales

The original Rossmann dataset was not downloaded for this implementation. Therefore, synthetic weekly sales data was generated to demonstrate the complete LSTM forecasting workflow.

The generated data simulates common retail sales patterns using three components:

- **Trend:** Gradual increase in sales over time.
- **Seasonality:** Yearly seasonal fluctuations.
- **Noise:** Random variations in weekly sales.

### Synthetic Dataset Configuration

| Property | Value |
|---|---:|
| Total observations | 104 weeks |
| Time period | 2 years |
| Start date | January 2022 |
| Frequency | Weekly |
| Target variable | Sales |
| Look-back window | 8 weeks |
| Training samples | 84 |
| Testing samples | 12 |
| Prediction horizon | 1 week |

The synthetic sales data was generated using:

- Upward trend from 5,000 to 7,000.
- Yearly seasonal variation using a sine function with an amplitude of 1,500.
- Random noise with a standard deviation of 300.

**Important:** These are synthetic sales observations, not actual Rossmann store sales records.

### 3. Data Preprocessing and Sequence Generation

The generated sales data was converted into a time series using the Date column as the DataFrame index.

The following preprocessing operations were performed:

1. Generated weekly sales observations.
2. Applied MinMaxScaler to normalize sales values between 0 and 1.
3. Created supervised learning sequences using a sliding window.
4. Reshaped the input data into the required LSTM format.
5. Divided the sequences into training and testing datasets.

**Look-back Window:**

The model uses the previous 8 weeks of sales data to predict sales for the next week.

For example:

| Input (Previous 8 Weeks) | Target |
|---|---|
| Week 1–8 | Week 9 |
| Week 2–9 | Week 10 |
| Week 3–10 | Week 11 |
| ... | ... |
| Week 96–103 | Week 104 |

The resulting dataset contains:

- Total sequences: 96
- Training sequences: 84
- Testing sequences: 12

**LSTM Input Shape:**

`(samples, timesteps, features)`

`(96, 8, 1)`

Where:
- Samples represent the number of training sequences.
- Timesteps represent the previous 8 weeks.
- Features represent one sales variable.

### 4. Train-Test Split

The last 12 weeks were reserved for testing to evaluate the model on future observations.

| Dataset | Samples |
|---|---:|
| Training | 84 |
| Testing | 12 |
| Total | 96 |

The split preserves chronological order rather than randomly shuffling time series observations.

### 5. LSTM Model Architecture

A lightweight Sequential LSTM model was implemented using TensorFlow/Keras.

**Architecture:**

`Input (8 Timesteps, 1 Feature) → LSTM(32) → Dense(1)`

| Layer | Configuration | Purpose |
|---|---|---|
| Input | 8 timesteps, 1 feature | Receives historical sales sequences |
| LSTM | 32 units | Learns temporal patterns and dependencies |
| Dense | 1 neuron | Predicts next week's sales |

**Model Configuration:**

| Parameter | Value |
|---|---|
| Architecture | Sequential LSTM |
| LSTM Units | 32 |
| Optimizer | Adam |
| Loss Function | Mean Squared Error (MSE) |
| Epochs | 30 |
| Batch Size | 8 |
| Validation Split | 10% |

The LSTM layer learns patterns from historical sales observations and passes its learned representation to the Dense output layer, which generates the next-period sales prediction.

### 6. Model Training

The model was trained using the 84 training sequences.

During training:

- Adam optimizer updates model weights.
- Mean Squared Error measures prediction errors.
- Validation data monitors performance on unseen training sequences.
- Training runs for a maximum of 30 epochs.

The model learns temporal relationships between historical weekly sales values.

### 7. Model Evaluation

After training, predictions were generated for the 12 testing sequences.

The predicted values were initially in the normalized range of 0 to 1.

The inverse transformation using MinMaxScaler converted predictions back into the original sales scale.

Two evaluation metrics were calculated:

**Mean Absolute Error (MAE)**

MAE measures the average absolute difference between actual and predicted sales.

**Root Mean Squared Error (RMSE)**

RMSE measures the square root of the average squared prediction errors. It gives greater weight to larger prediction errors.

| Metric | Purpose |
|---|---|
| MAE | Measures average absolute prediction error |
| RMSE | Penalizes larger prediction errors more heavily |

Both metrics are expressed in the original sales units.

### 8. Actual vs Predicted Visualization

Matplotlib was used to generate a two-panel visualization.

**Panel 1 – Weekly Sales Distribution**

- Displays the complete 104-week synthetic sales series.
- Highlights the final 12-week testing period.
- Shows the overall sales trend and seasonal fluctuations.

**Panel 2 – Forecast vs Actual**

- Displays actual sales for the testing period.
- Displays LSTM-predicted sales.
- Shows MAE and RMSE in the chart title.
- Helps visualize how closely predictions follow actual sales.

The generated visualization is saved as:

`output/day9_lstm_forecast_plot.png`

### 9. Model Export

The trained LSTM forecasting model was saved using the Keras model format.

**Saved Model:**

`models/day9_lstm_demand_forecaster.keras`

The saved model can be loaded later using Keras for future demand forecasting experiments.

**Important:** The current implementation saves the trained LSTM model. The MinMaxScaler is not separately serialized, so it must also be saved and reused in a production forecasting pipeline to ensure new input data is scaled consistently.

### 10. Technologies and Libraries Used

- **TensorFlow / Keras:** LSTM model implementation and training.
- **Pandas:** Weekly time series data generation and manipulation.
- **NumPy:** Numerical operations and sequence generation.
- **Scikit-learn:** MinMaxScaler, MAE, and MSE calculations.
- **Matplotlib:** Actual vs predicted sales visualization.

### 11. Generated Models and Outputs

**Models (`models/`):**

- `models/day9_lstm_demand_forecaster.keras`

**Outputs (`output/`):**

- `output/day9_lstm_forecast_plot.png`

### 12. Day 9 Conclusion

Day 9 introduced Recurrent Neural Networks and LSTM-based time series forecasting into RetailMind AI.

A synthetic weekly retail sales dataset was generated to demonstrate how historical sales observations can be used to forecast future demand.

The implementation covered:

- Synthetic time series data generation.
- Weekly sales sequence preparation.
- MinMax scaling and supervised window generation.
- LSTM architecture development.
- Model training and evaluation.
- MAE and RMSE calculation.
- Actual vs predicted sales visualization.
- Saving the trained forecasting model.

The trained LSTM model provides a foundation for future demand forecasting and inventory planning modules.

**Execution Note:** The Rossmann dataset was not used in this implementation. The results demonstrate the LSTM workflow on synthetic data and should not be interpreted as real-world retail forecasting performance.



## Day 10 – Seq2Seq & Attention Forecasting

> [!NOTE]
> **Lightweight CPU Configuration:** This implementation uses a lightweight Sequence-to-Sequence architecture with an LSTM encoder containing 32 units, an additive Bahdanau Attention mechanism, and a four-week forecasting horizon. The model uses 8 weeks of historical sales data and trains for 50 epochs.

### 1. Objective

Upgrade the RetailMind AI demand forecasting module by implementing a **Sequence-to-Sequence (Seq2Seq) model with an Attention Mechanism**.

Unlike Day 9, which predicts only the next week's sales, Day 10 introduces multi-step forecasting by predicting the next four weeks of sales simultaneously.

The primary objectives are:

- Forecast demand for multiple future weeks.
- Implement an encoder-decoder forecasting architecture.
- Introduce an attention mechanism to identify relevant historical information.
- Compare multi-step forecasting performance against the Day 9 single-step LSTM.
- Visualize attention weights to understand historical information importance.
- Upgrade the demand forecasting module for future inventory and procurement planning.

### 2. Dataset Information

**Dataset:** Synthetic Rossmann-style Weekly Store Sales Data

**Dataset Source:** Same synthetic sales dataset generated in Day 9.

The original Rossmann Store Sales dataset was not downloaded. Therefore, the same synthetic sales generation strategy from Day 9 was reused.

The dataset simulates retail sales patterns using:

- **Trend:** Gradual upward sales movement.
- **Seasonality:** Yearly seasonal fluctuations.
- **Noise:** Random variations in weekly sales.

### Synthetic Dataset Configuration

| Property | Value |
|---|---:|
| Total observations | 104 weeks |
| Time period | 2 years |
| Frequency | Weekly |
| Target variable | Sales |
| Encoder input length | 8 weeks |
| Decoder output length | 4 weeks |
| Total supervised samples | 93 |
| Training samples | 83 |
| Testing samples | 10 |
| Prediction horizon | 4 weeks |

**Important:** The model uses synthetic sales observations rather than actual Rossmann sales records.

### 3. Data Preprocessing and Sequence Generation

The synthetic sales data was regenerated using the same approach as Day 9.

The following preprocessing operations were performed:

1. Generated 104 weeks of synthetic sales data.
2. Applied MinMaxScaler to normalize sales values between 0 and 1.
3. Created encoder input sequences using a sliding window.
4. Created decoder target sequences containing the next four weeks.
5. Reshaped encoder inputs into the required LSTM format.
6. Divided the sequences into training and testing datasets.

### Encoder and Decoder Sequence Generation

The Seq2Seq architecture uses two different sequence lengths:

**Encoder Input:**

The encoder receives the previous 8 weeks of sales data.

**Decoder Output:**

The decoder predicts sales for the next 4 weeks.

Example:

| Encoder Input | Decoder Target |
|---|---|
| Week 1–8 | Week 9–12 |
| Week 2–9 | Week 10–13 |
| Week 3–10 | Week 11–14 |
| ... | ... |
| Week 89–96 | Week 97–100 |

The resulting dataset contains:

- Total sequences: 93
- Training sequences: 83
- Testing sequences: 10

**Input and Output Shapes:**

Encoder input:

`(93, 8, 1)`

Decoder target:

`(93, 4)`

Where:

- 93 represents the total supervised samples.
- 8 represents the historical timesteps.
- 1 represents the sales feature.
- 4 represents the future weeks to forecast.

### 4. Train-Test Split

The last 10 supervised samples were reserved for testing.

| Dataset | Samples |
|---|---:|
| Training | 83 |
| Testing | 10 |
| Total | 93 |

The split preserves the chronological order of the generated sequences.

### 5. Seq2Seq Model Architecture

A Sequence-to-Sequence forecasting architecture was implemented using the TensorFlow/Keras Functional API.

The architecture consists of:

1. Encoder LSTM
2. Bahdanau Attention
3. Decoder Hidden Layer
4. Multi-step Dense Output Layer

**Architecture:**

`Input → Encoder LSTM(32) → Bahdanau Attention → Dense(64, ReLU) → Dense(4)`

| Component | Configuration | Purpose |
|---|---|---|
| Encoder Input | 8 timesteps, 1 feature | Receives historical sales data |
| Encoder LSTM | 32 units, return_sequences=True | Extracts temporal information from historical sales |
| Attention | Bahdanau Attention, 16 units | Assigns weights to encoder timesteps |
| Context Vector | Weighted encoder representation | Combines historical information |
| Decoder Hidden | Dense(64, ReLU) | Learns forecasting representation |
| Decoder Output | Dense(4) | Predicts the next four weeks |

### 6. Attention Mechanism – Bahdanau Attention

An additive attention mechanism based on Bahdanau Attention was implemented as a custom Keras layer.

The attention mechanism helps the model assign different importance weights to the historical encoder timesteps.

Instead of treating all historical weeks equally, the model calculates attention scores and converts them into normalized attention weights using Softmax.

**Attention Workflow:**

1. Encoder LSTM generates hidden representations for all 8 historical weeks.
2. A Dense layer transforms the encoder representations.
3. Tanh activation is applied.
4. Another Dense layer generates attention scores.
5. Softmax converts scores into attention weights.
6. The weighted encoder representations are combined to generate a context vector.

The context vector is passed to the decoder layers to generate four future sales predictions.

**Attention Output:**

`Attention Weights Shape: (batch_size, 8)`

The attention weights indicate the relative importance assigned to each historical timestep by the implemented attention layer.

### 7. Model Training

The Seq2Seq model was trained using the following configuration:

| Parameter | Value |
|---|---|
| Architecture | Seq2Seq with Attention |
| Encoder LSTM Units | 32 |
| Attention Units | 16 |
| Decoder Hidden Units | 64 |
| Output Neurons | 4 |
| Optimizer | Adam |
| Loss Function | Mean Squared Error (MSE) |
| Epochs | 50 |
| Batch Size | 8 |
| Validation Split | 10% |

The model was trained using the encoder sequences as input and the next four weeks of sales as target output.

### 8. Model Evaluation

After training, predictions were generated for the 10 testing samples.

Each testing sample produces four future sales predictions.

The predicted and actual values were converted back into their original sales scale using the inverse transformation of MinMaxScaler.

Two evaluation metrics were calculated:

**Mean Absolute Error (MAE)**

Measures the average absolute difference between actual and predicted sales.

**Root Mean Squared Error (RMSE)**

Measures the square root of the average squared prediction errors, penalizing larger prediction errors more heavily.

| Metric | Purpose |
|---|---|
| MAE | Measures average absolute prediction error |
| RMSE | Measures larger prediction errors more heavily |

Both metrics are calculated across all 40 forecast values (10 test samples × 4 future weeks).

### 9. Comparison with Day 9 LSTM

The Day 10 multi-step forecasting model was compared against the Day 9 single-step LSTM model.

For comparison, a separate single-step LSTM model was trained using the same generated sales data and an 8-week look-back window.

| Property | Day 9 | Day 10 |
|---|---|---|
| Architecture | LSTM | Seq2Seq with Attention |
| Historical Input | 8 weeks | 8 weeks |
| Forecast Horizon | 1 week | 4 weeks |
| LSTM Units | 32 | 32 |
| Training Epochs | 30 | 50 |
| Evaluation Metric | MAE | MAE and RMSE |
| Output | Single future value | Four future values |

**Important:** Day 9 MAE is calculated for one-step forecasting, whereas Day 10 MAE is calculated across four forecast horizons. These metrics provide context about the respective forecasting tasks but are not a perfectly equivalent model comparison.

### 10. Forecast Visualization

Matplotlib was used to generate two visualizations.

**A. Multi-Step Forecast Comparison**

The forecast visualization displays:

- Actual sales for the first future week.
- Predicted sales for the first future week.
- Actual sales for the fourth future week.
- Predicted sales for the fourth future week.
- MAE displayed in the chart title.

The visualization helps understand how closely the model follows actual sales across different forecast horizons.

Generated file:

`output/day10_seq2seq_forecast_plot.png`

**B. Attention Weights Heatmap**

An attention heatmap was generated using the attention weights from the first five testing samples.

The heatmap visualizes the importance assigned to each of the eight historical weeks.

| Heatmap Element | Description |
|---|---|
| Rows | First five testing samples |
| Columns | Eight historical weeks |
| Cell Values | Attention weights |
| Color Intensity | Relative attention weight |

The x-axis represents historical weeks:

- w-8: Oldest historical week.
- w-1: Most recent historical week.

The heatmap helps visualize how the attention layer distributes importance across historical sales observations.

Generated file:

`output/day10_attention_weights.png`

### 11. Model Export

The trained Seq2Seq forecasting model was saved using the Keras model format.

**Saved Model:**

`models/day10_seq2seq_demand_forecaster.keras`

The saved model exposes both:

- Multi-week sales predictions.
- Attention weights.

The exported model can be reused for future multi-week demand forecasting experiments.

**Important:** The current implementation does not separately save the MinMaxScaler. For future predictions, the same fitted scaler must be preserved and reused to maintain consistent preprocessing.

### 12. Technologies and Libraries Used

- **TensorFlow / Keras:** Seq2Seq architecture, LSTM and custom attention layer.
- **NumPy:** Numerical operations and sequence generation.
- **Scikit-learn:** MinMaxScaler, MAE and MSE calculations.
- **Matplotlib:** Forecast visualization and attention heatmap.
- **Seaborn (Optional):** Attention heatmap visualization when installed.

### 13. Generated Models and Outputs

**Models (`models/`):**

- `models/day10_seq2seq_demand_forecaster.keras`

**Outputs (`output/`):**

- `output/day10_seq2seq_forecast_plot.png`
- `output/day10_attention_weights.png`

### 14. Day 10 Conclusion

Day 10 upgraded the RetailMind AI demand forecasting module from single-step forecasting to multi-step forecasting using a Sequence-to-Sequence architecture with Bahdanau Attention.

The implementation covered:

- Synthetic weekly sales data generation.
- Encoder-decoder sequence preparation.
- Multi-step demand forecasting.
- Custom Bahdanau Attention implementation.
- LSTM-based Seq2Seq model development.
- Training and evaluation using MAE and RMSE.
- Comparison against Day 9 single-step LSTM.
- Attention weight visualization.
- Saving the trained multi-step forecasting model.

The new forecasting architecture provides the ability to generate four-week demand forecasts from eight weeks of historical sales observations.

This functionality establishes a foundation for future inventory planning, stock replenishment, and procurement decision-support modules.

**Execution Note:** The original Rossmann dataset was not used. The implementation uses synthetic sales data generated with the same methodology as Day 9. The results should therefore be interpreted as a demonstration of Seq2Seq and attention-based forecasting rather than real-world retail forecasting performance.



## Day 11 – GANs & VAEs: Image Augmentation

### Objective
Generate synthetic product images using a Variational Autoencoder (VAE) to address under-represented product categories and evaluate their impact on classification accuracy.

### Dataset
- **Fashion Product Images:** `data/fashion-product-images-small/`
- Uses `styles.csv` and the corresponding product images.
- Images are resized to 32 × 32 pixels and normalized to the range [0, 1].

### Implementation

1. **Rare Category Identification:** Analyzes image counts across `articleType` categories and identifies the least represented category. If fewer than 5 images are available, it switches to another category with at least 5 images.
2. **VAE Architecture:** Implements an Encoder and Decoder using convolutional layers, a 16-dimensional latent space, and the reparameterization trick.
3. **Synthetic Image Generation:** Trains the VAE for 30 epochs and generates 16 synthetic product images.
4. **CNN Comparison:** Trains two simple CNN classifiers:
   - Baseline CNN using the original training images.
   - Augmented CNN using original images along with generated synthetic images.
5. **Evaluation:** Compares per-class accuracy between both classifiers and saves the results in CSV format.

### Technologies Used
- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pillow (PIL)

### Outputs

| File | Description |
|---|---|
| `output/day11_synthetic_samples.png` | Grid of 16 generated images |
| `output/day11_accuracy_comparison.csv` | Baseline vs. augmented per-class accuracy |

### Key Learning Outcomes
- Understanding Variational Autoencoders (VAEs).
- Learning latent space sampling and image reconstruction.
- Generating synthetic images for data augmentation.
- Comparing classification performance before and after augmentation.

**Note:** This implementation uses a VAE; GAN architecture is not implemented.


## Day 12 – NLP & Classical Text Processing

### Objective
Build a sentiment analysis pipeline for Amazon product reviews using classical Natural Language Processing (NLP) techniques and Machine Learning.

### Dataset
- **Amazon Fine Food Reviews:** `data/Reviews.csv`
- Uses review text and ratings to identify positive and negative sentiments.
- Ratings 1–2 are classified as Negative, ratings 4–5 as Positive, and neutral 3-star reviews are excluded.
- Uses up to 15,000 reviews per sentiment for manageable training.

### Implementation

1. **Text Preprocessing:** Converts text to lowercase, tokenizes words, removes non-alphabetic characters and English stopwords using NLTK.
2. **TF-IDF Vectorization:** Converts cleaned review text into numerical features using TF-IDF with unigrams and bigrams.
3. **Sentiment Classification:** Trains a Logistic Regression classifier to predict positive and negative reviews.
4. **Model Evaluation:** Evaluates performance using accuracy, precision, recall, F1-score and confusion matrix.
5. **Informative Terms:** Extracts the top 20 terms associated with positive and negative sentiments using classifier coefficients.
6. **Model Persistence:** Saves the complete TF-IDF and Logistic Regression pipeline using Joblib for future predictions.

### Technologies Used
- Python
- NLTK
- Scikit-learn
- Pandas
- NumPy
- Joblib

### Outputs

| File | Description |
|---|---|
| `models/day12_sentiment_pipeline.joblib` | Saved TF-IDF and Logistic Regression pipeline |
| `output/day12_informative_terms.csv` | Top positive and negative sentiment terms |
| `output/day12_metrics.txt` | Model evaluation results |

### Key Learning Outcomes
- Understanding NLP preprocessing and text tokenization.
- Working with stopword removal and TF-IDF vectorization.
- Building sentiment classifiers using Logistic Regression.
- Evaluating text classification models.
- Saving complete ML pipelines for future use.

**Note:** This implementation uses classical NLP techniques and Logistic Regression. BERT and transformer-based models are not implemented in this increment.


## Day 13 – BERT & Transformer-Based Text Intelligence

### Objective
Implement transformer-based text classification using BERT for sentiment analysis and automated support-ticket routing. Compare the BERT sentiment model with the classical TF-IDF and Logistic Regression model developed on Day 12.

### Dataset
- **Dataset:** Amazon Product Reviews (`data/Reviews.csv`)
- Reused the dataset from Day 12.
- Positive reviews: Score 4–5.
- Negative reviews: Score 1–2.
- Neutral reviews (Score 3) were excluded.
- Used a balanced sample of up to 200 reviews per sentiment class, resulting in a maximum of 400 reviews for CPU-friendly training.

### Implementation

**1. BERT Tokenization**
- Used the pretrained `bert-base-uncased` tokenizer.
- Converted review text into token IDs and attention masks.
- Maximum sequence length: 64 tokens.
- Used padding and truncation to maintain consistent input dimensions.

**2. BERT Sentiment Classification**
- Loaded the pretrained `bert-base-uncased` model.
- Added a two-class classification head for Positive and Negative sentiment.
- Used an 80:20 training and testing split.
- Froze the pretrained BERT base layers and trained only the classification head to reduce CPU training requirements.
- Trained for 1 epoch with a batch size of 4.

**3. Comparison with Day 12**
- Loaded the saved Day 12 TF-IDF and Logistic Regression pipeline.
- Evaluated both models using the same test reviews.
- Compared their sentiment classification accuracy.

**4. Support-Ticket Classification**
- Created four support-ticket categories using keyword-based rules:
  - Delivery
  - Refund_Payment
  - Product_Issue
  - General
- Reused the sentiment-trained BERT backbone.
- Replaced the two-class output layer with a four-class classification head.
- Trained the ticket classification head using the same small dataset and CPU-friendly settings.

**5. Model Evaluation and Saving**
- Calculated overall accuracy and individual class accuracy.
- Saved both BERT models and their tokenizer files.
- Exported sentiment comparison and ticket classification results.

### Technologies Used
- Python
- PyTorch
- Hugging Face Transformers
- BERT (`bert-base-uncased`)
- Pandas
- NLTK
- Scikit-learn
- Joblib

### Model Configuration

| Parameter | Value |
|---|---|
| Pretrained Model | bert-base-uncased |
| Training Device | CPU |
| Maximum Reviews | 400 |
| Maximum Sequence Length | 64 |
| Batch Size | 4 |
| Epochs | 1 |
| Train-Test Split | 80:20 |
| BERT Base Layers | Frozen |
| Sentiment Classes | 2 |
| Ticket Categories | 4 |

### Results

**Sentiment Model**
- Training completed successfully.
- Training loss recorded: **0.7454**.
- The trained sentiment model was saved successfully.

**Model Comparison**
- Compared Day 12 TF-IDF + Logistic Regression against Day 13 BERT.
- Final accuracy values are available in the generated comparison CSV.

**Ticket Classification**
- Implemented four-category support-ticket classification.
- Final ticket-routing accuracy and individual class accuracies are available in the generated evaluation files after successful execution.

### Generated Files

**Models (`models/`)**
- `day13_bert_sentiment/` – Saved BERT sentiment classification model and tokenizer.
- `day13_bert_ticket_routing/` – Saved BERT support-ticket classification model and tokenizer.

**Outputs (`output/`)**
- `day13_sentiment_comparison.csv` – Accuracy comparison between Day 12 and Day 13 sentiment models.
- `day13_ticket_classification.csv` – Individual ticket-category accuracy.
- `day13_metrics.txt` – Overall sentiment and ticket-routing evaluation metrics.

### Key Learning Outcomes
- Understanding pretrained transformer models and BERT architecture.
- Working with tokenization, input IDs and attention masks.
- Using transfer learning for text classification.
- Understanding feature extraction by freezing pretrained model layers.
- Comparing classical NLP techniques with transformer-based models.
- Building multi-class text classification for support-ticket routing.
- Saving and reusing pretrained models using Hugging Face.

### Limitations
- Training was restricted to a small dataset because the system does not have a GPU.
- The BERT backbone was frozen; this implementation uses feature extraction rather than full BERT fine-tuning.
- Support-ticket categories were generated using keyword-based rules rather than manually labelled support-ticket data. Therefore, ticket-routing results should be treated as experimental.
- Only one training epoch was used to keep CPU execution manageable.
- Accuracy improvements are not guaranteed with this small dataset.

**Note:** This implementation uses BERT for both sentiment analysis and ticket classification. The Day 12 classical NLP pipeline was retained as the baseline for comparison.

# Day 14 – LLM Applications: Review Summarization and Product Support Chatbot

### 1. Objective

The objective of Day 14 was to explore Large Language Model (LLM) applications by building a product review summarization system and an AI-powered customer support chatbot.

The implementation focuses on:

- Summarizing customer reviews using a pretrained Hugging Face summarization model.
- Generating product-wise review summaries.
- Integrating the OpenAI API for chatbot responses.
- Building a product support chatbot using product information and store policies.
- Using prompt templates to guide chatbot responses.
- Maintaining conversation history during a chat session.
- Saving the pretrained summarization model locally for reuse.

### 2. Dataset Information

**Dataset:** Customer Reviews Dataset and Product Information and Store Policies

#### 2.1. Customer Reviews Dataset

**File:** `data/Reviews.csv`

The existing customer reviews dataset was used for review summarization.

The script identifies the review text and product ID columns from the dataset.

#### 2.2. Product Information and Store Policies

**File:** `data/product_policy.txt`

A sample product catalog and store policy document was created for chatbot testing.

It contains fictional product information, including:

- Wireless Bluetooth Headphones – BTH100
- Smart Fitness Watch – SFW200
- Portable Bluetooth Speaker – PBS300
- Stainless Steel Water Bottle – SWB400
- Ergonomic Office Chair – EOC500

The document also contains sample policies related to:

- Shipping and delivery
- Returns and refunds
- Product warranties
- Customer support

These are demonstration details created for the project, not actual retail policies.

### 3. Technologies and Libraries Used

- Python
- Pandas
- Hugging Face Transformers
- PyTorch
- OpenAI API
- DistilBART
- Google Colab / VS Code
- CSV and TXT files

### 4. Implementation

#### 4.1. Customer Review Summarization

A pretrained Hugging Face summarization model was used to summarize customer reviews.

**Model:** `sshleifer/distilbart-cnn-6-6`

The model was loaded using the Transformers summarization pipeline.

The implementation selects the five products with the highest number of reviews and processes up to five reviews per product.

The combined review text is passed to the summarization model to generate a short summary.

#### 4.2. Model Persistence

The pretrained summarization model and tokenizer are saved inside:

`models/day14_summarization/`

Before downloading the model, the script checks whether a previously saved model exists.

- If the model exists, it loads the model from the local directory.
- Otherwise, it downloads the pretrained model and saves it locally.

This avoids downloading the same model repeatedly.

The summarization pipeline uses PyTorch and CPU execution (`device=-1`).

#### 4.3. Product Review Summary Generation

For each selected product, the system generates a summary from its customer reviews.

The generated summaries are saved in:

`output/day14_product_summaries.csv`

The CSV contains:

| Column | Description |
|---|---|
| ProductId | Unique product identifier |
| Review_Count | Total number of reviews for the product |
| Summary | Generated summary of customer reviews |

#### 4.4. OpenAI API Integration

The OpenAI API was integrated to generate chatbot responses.

The API key is read from the environment variable:

`OPENAI_API_KEY`

The chatbot uses the `gpt-4o-mini` model to answer customer questions.

The API key is not hardcoded in the Python source code.

#### 4.5. Product Support Chatbot

An interactive customer support chatbot was implemented using the OpenAI API.

The chatbot uses three main sources of information:

1. Product metadata from the reviews dataset.
2. Generated product review summaries.
3. Product and store policies from `product_policy.txt`.

The selected product information and review summary are combined with the policy document to create the chatbot's context.

#### 4.6. Prompt Template

A system prompt is used to define the chatbot's behavior.

The prompt instructs the chatbot to:

- Answer using the provided product information and policies.
- Avoid inventing product details or store policies.
- Clearly mention when requested information is unavailable.
- Provide helpful and professional responses.

This helps ground chatbot answers in the supplied context.

#### 4.7. Conversation History

The chatbot maintains conversation history using a message list.

Each user message and assistant response is appended to the conversation.

The previous messages are passed along with the next request so the chatbot can maintain context throughout the current session.

The conversation history is maintained in memory and is not permanently stored after the program exits.

### 5. Results and Evaluation

The implementation generates product-wise summaries for the five products with the highest number of reviews.

The generated summaries contain:

- Product ID
- Total review count
- Summarized customer feedback

The chatbot uses the product information, generated summaries, and sample store policies to answer customer questions.

The generated summary results are stored in:

`output/day14_product_summaries.csv`

### 6. Generated Models and Outputs

**Models (`models/`):**

- `models/day14_summarization/` – Saved pretrained DistilBART model and tokenizer.

**Outputs (`output/`):**

| File | Description |
|---|---|
| `output/day14_product_summaries.csv` | Product-wise summaries generated from customer reviews. |

### 7. Day 14 Project File Structure

The following files and directories were used or generated during Day 14:

```text
RetailMind_AI/
│
├── data/
│   ├── Reviews.csv
│   └── product_policy.txt
│
├── src/
│   └── Day14_llm_apps.py
│
├── models/
│   └── day14_summarization/
│
└── output/
    └── day14_product_summaries.csv
```

**Note:** The downloaded summarization model is stored locally under `models/day14_summarization/`. Model files are excluded from GitHub to avoid committing large pretrained weights.

### 8. Execution Environment and Installation

The implementation can be executed using Google Colab or VS Code.

Install the required libraries:

```bash
pip install pandas transformers==4.57.1 torch openai
```

The implementation uses PyTorch for the summarization pipeline.

The summarization pipeline explicitly uses the PyTorch framework to avoid TensorFlow/Keras compatibility issues.

#### 8.1. OpenAI API Configuration

Set your OpenAI API key as an environment variable.

**Windows PowerShell:**

```powershell
$env:OPENAI_API_KEY="your_api_key"
```

Do not hardcode or upload your API key to GitHub.

### 9. Execution Steps

1. Ensure that `Reviews.csv` is available inside the `data/` directory.
2. Create the `product_policy.txt` file with sample product and store policy information.
3. Install the required Python libraries.
4. Set the `OPENAI_API_KEY` environment variable.
5. Execute the script:

```bash
python src/Day14_llm_apps.py
```

6. The script loads the customer reviews dataset.
7. It loads or downloads the pretrained summarization model.
8. It summarizes reviews for the top five products.
9. It saves the generated summaries in the `output/` directory.
10. Enter a product ID when prompted to start the chatbot.
11. Ask product-related or policy-related questions.
12. Type `exit` to end the conversation.

### 10. Important Implementation Notes

#### 10.1. Transformers Compatibility

During implementation, the latest Transformers version caused compatibility issues with the summarization pipeline.

The implementation was adjusted to use:

- `transformers==4.57.1`
- `framework="pt"` to explicitly select PyTorch.

This avoided relying on TensorFlow/Keras for summarization.

#### 10.2. Model Storage

Hugging Face normally caches downloaded models outside the project directory.

To maintain the project structure, the pretrained model and tokenizer are explicitly saved under:

`models/day14_summarization/`

#### 10.3. API Dependency

Unlike the local Hugging Face summarization model, chatbot responses require an active internet connection and a valid OpenAI API key.

OpenAI API usage may incur charges depending on usage and account pricing.

### 11. Key Learning Outcomes

- Understanding Large Language Model applications.
- Summarizing customer reviews using pretrained transformer models.
- Generating product-wise review summaries.
- Integrating external LLM APIs into Python applications.
- Understanding prompt engineering and context grounding.
- Building an interactive product support chatbot.
- Maintaining conversation history during a chat session.
- Saving and reusing pretrained models locally.

### 12. Conclusion

Day 14 provided practical experience with Large Language Model applications.

A pretrained DistilBART model was used to summarize customer reviews, while the OpenAI API was integrated to develop a product support chatbot.

The implementation explored review summarization, prompt engineering, context grounding, API integration, conversation history, and local model persistence.

This completed the Day 14 LLM application implementation in the RetailMind AI project.


---

# Day 15 – Marketing Image Generation using Stable Diffusion

### 1. Objective

The objective of Day 15 was to explore text-to-image generation using a pretrained Stable Diffusion model and generate marketing images for fashion products using product metadata.

The implementation focuses on:

- Loading a pretrained Stable Diffusion model.
- Creating dynamic prompts using product metadata.
- Applying negative prompts to avoid unwanted image characteristics.
- Controlling image generation using guidance scale.
- Using fixed random seeds for reproducible generation.
- Saving generated marketing images and prompt details.

### 2. Dataset Information

**Dataset:** Fashion Product Images Dataset

The implementation uses the existing Fashion Product Images dataset.

**Dataset file:**

`data/fashion-product-images-small/styles.csv`

The following product metadata fields were used to construct prompts:

| Column | Description |
|---|---|
| id | Unique product ID |
| productDisplayName | Product name |
| articleType | Product category |
| usage | Product usage or style |
| season | Product season |

The CSV file contained some malformed rows with inconsistent numbers of fields. These rows were skipped during loading using Pandas' Python CSV parser with `on_bad_lines="warn"`.

The original dataset was not modified.

### 3. Technologies and Libraries Used

- Python
- PyTorch
- Hugging Face Diffusers
- Transformers
- Accelerate
- Safetensors
- Pandas
- Stable Diffusion v1.5
- Google Colab
- Google Drive

### 4. Implementation

#### 4.1. Loading the Pretrained Model

The pretrained Stable Diffusion v1.5 model was loaded using the Hugging Face Diffusers library.

The model was loaded using FP16 precision (`torch.float16`) to reduce GPU memory usage.

The model was saved locally inside the project's models directory in Google Drive so that it could be reused without downloading it again.

**Model directory:**

`models/day15_stable_diffusion/`

#### 4.2. Product Metadata-Based Prompt Generation

Instead of manually writing a separate prompt for every product, prompts were dynamically constructed using product metadata.

The following fields were used:

- Product name
- Article type
- Usage
- Season

**Example product:**

| Field | Value |
|---|---|
| Product ID | 15970 |
| Product Name | Turtle Check Men Navy Blue Shirt |
| Category | Shirts |
| Usage | Casual |
| Season | Fall |

**Generated prompt:**

```text
Professional marketing photograph of Turtle Check Men Navy Blue Shirt,
Shirts, Casual style, Fall collection, premium product photography,
studio lighting, attractive composition, realistic details
```

#### 4.3. Negative Prompting

Negative prompts were used to discourage unwanted visual characteristics in generated images.

**Example negative prompt:**

```text
blurry, low quality, distorted, deformed, watermark, text
```

#### 4.4. Guidance Scale

The guidance scale was set to `7.5`.

It controls how closely the generated image follows the text prompt.

#### 4.5. Fixed Seed

A fixed random seed of `42` was used during image generation.

This helps make image generation reproducible when the same model, prompt, and generation settings are used.

#### 4.6. Image Generation

The Stable Diffusion pipeline generated images using:

- 30 inference steps
- Guidance scale: 7.5
- Random seed: 42
- Negative prompting
- GPU execution

#### 4.7. Saving Generated Outputs

Generated marketing images were saved inside the `output/` directory.

A CSV prompt library was also created to store product details and the prompts used for generation.

### 5. Results and Evaluation

The first marketing image was generated for:

**Product:** Turtle Check Men Navy Blue Shirt

**Product ID:** 15970

**Generated image:**

`output/day15_product_15970_seed_42.png`

The prompt information was saved in:

`output/day15_prompt_library.csv`

A separate test image was also generated while verifying the Stable Diffusion pipeline:

`output/day15_test_image.png`

### 6. Generated Models and Outputs

**Models (`models/`):**

- `models/day15_stable_diffusion/` – Saved pretrained Stable Diffusion v1.5 model.

**Outputs (`output/`):**

| File | Description |
|---|---|
| `output/day15_test_image.png` | Test image generated while verifying the Stable Diffusion pipeline. |
| `output/day15_product_15970_seed_42.png` | Generated marketing image for product ID 15970 using seed 42. |
| `output/day15_prompt_library.csv` | Stores product details and the prompts used for image generation. |

### 7. Day 15 Project File Structure

The following files and directories were used or generated during Day 15:

```text
RetailMind_AI/
│
├── data/
│   └── fashion-product-images-small/
│       └── styles.csv
│
├── src/
│   └── Day15_diffusion_marketing.py
│
├── models/
│   └── day15_stable_diffusion/
│
└── output/
    ├── day15_test_image.png
    ├── day15_product_15970_seed_42.png
    └── day15_prompt_library.csv
```

**Note:** The Stable Diffusion model was downloaded and saved in Google Drive during Colab execution. The large pretrained model files are not intended to be committed to GitHub. The local project can retain `models/.gitkeep` while the model remains in Google Drive.

### 8. Execution Environment and Installation

The implementation was developed and executed using **Google Colab with a GPU runtime**.

Since the local development machine did not have a dedicated GPU, Google Colab was used to run Stable Diffusion efficiently.

Google Drive was mounted in Colab to access the RetailMind AI project files and persist generated models and outputs.

**Execution environment:**

- Platform: Google Colab
- Hardware: NVIDIA GPU (T4, when available)
- Framework: PyTorch
- Image generation library: Hugging Face Diffusers
- Pretrained model: Stable Diffusion v1.5

Install the required libraries in the Google Colab environment:

```bash
pip install -U diffusers transformers accelerate safetensors
```

PyTorch was used for GPU execution. Google Colab's GPU-compatible PyTorch environment was used.

### 9. Execution Steps

1. Open Google Colab.
2. Create a notebook.
3. Select a GPU runtime.
4. Mount Google Drive.
5. Navigate to the RetailMind AI project directory.
6. Install the required libraries.
7. Authenticate with Hugging Face if required for model access.
8. Execute the Python script:

```python
%run src/Day15_diffusion_marketing.py
```

9. Enter a valid product ID when prompted.
10. The generated image and prompt information are saved in the `output/` directory.

### 10. Important Implementation Notes

- Stable Diffusion is a pretrained text-to-image generative model.
- Product metadata can be converted into descriptive prompts for marketing image generation.
- Negative prompts help discourage unwanted image characteristics.
- Guidance scale controls the influence of the text prompt on the generated image.
- Fixed seeds help reproduce generation results.
- GPU execution significantly reduces image generation time compared with CPU execution.
- Google Colab and Google Drive were used because the local machine did not have a dedicated GPU.

### 11. Key Learning Outcomes

- Understanding text-to-image generation using diffusion models.
- Loading and using pretrained Stable Diffusion models.
- Creating dynamic prompts from structured product metadata.
- Understanding positive and negative prompting.
- Controlling image generation using guidance scale and random seeds.
- Executing generative AI models using GPU environments.
- Saving and reusing pretrained models.
- Managing generated images and prompt information.

### 12. Conclusion

Day 15 provided practical experience with text-to-image generation using Stable Diffusion.

A pretrained diffusion model was integrated with the Fashion Product Images dataset to generate marketing images using dynamically constructed product prompts.

The implementation also explored negative prompting, guidance scale, fixed seeds, model persistence, and output management.

This completed the Day 15 implementation of the RetailMind AI project.

--------------------------------


## Day 16 – Image Variations & Promotional Video Generation

### Objective

The objective of Day 16 was to explore image-to-image generation using a pretrained Stable Diffusion model and create multiple visual variations of an existing fashion product image.

The implementation focuses on:

- Reusing the pretrained Stable Diffusion model from Day 15.
- Generating product image variations using Image-to-Image (Img2Img) generation.
- Experimenting with different strength and guidance-scale values.
- Comparing the generated variations.
- Creating a short promotional video using the original image and generated variations.

### Environment and Execution

The implementation was executed using **Google Colab with a GPU runtime**.

Since the local development machine does not have a dedicated GPU, Google Colab was used for image generation.

Google Drive was mounted to access the project files and reuse the pretrained Stable Diffusion model downloaded during Day 15.

**Execution Environment:**
- Platform: Google Colab
- Hardware: NVIDIA GPU (T4, when available)
- Framework: PyTorch
- Image Generation Library: Hugging Face Diffusers
- Model: Pretrained Stable Diffusion v1.5

### Technologies Used

- Python
- PyTorch
- Hugging Face Diffusers
- Stable Diffusion v1.5
- Pandas
- Pillow (PIL)
- OpenCV
- NumPy
- Google Colab
- Google Drive

### Dataset and Input Image

The existing Fashion Product Images dataset was reused.

**Dataset Files:**
- `data/fashion-product-images-small/styles.csv`
- `data/fashion-product-images-small/image1/`

The product metadata was used to identify the product and construct the generation prompt.

**Selected Product:**

| Field | Value |
|---|---|
| Product ID | 15970 |
| Product Name | Turtle Check Men Navy Blue Shirt |
| Category | Shirts |
| Usage | Casual |
| Season | Fall |
| Original Image | `15970.jpg` |

The original product image was resized to 512 × 512 pixels before passing it to the image-to-image pipeline.

### Implementation

**1. Loading the Pretrained Model**

The Stable Diffusion model saved during Day 15 was reused through the `StableDiffusionImg2ImgPipeline`.

No new model was trained or downloaded specifically for Day 16.

**Model Directory:**

`models/day15_stable_diffusion/`

**2. Image-to-Image Generation**

The original product image and a descriptive text prompt were passed to the Img2Img pipeline.

Unlike text-to-image generation, image-to-image generation uses an existing image as the starting point and modifies it according to the provided prompt.

**3. Strength Parameter**

The strength parameter controls how much the original image is modified during generation.

Three strength values were tested:

`[0.35, 0.55, 0.75]`

- Lower strength preserves more details from the original image.
- Higher strength allows greater visual changes.

**4. Guidance Scale**

The guidance scale controls how closely the generated image follows the text prompt.

Two values were tested:

`[6.5, 7.5]`

**5. Generation Configuration**

| Parameter | Value |
|---|---|
| Product ID | 15970 |
| Image Size | 512 × 512 |
| Strength Values | 0.35, 0.55, 0.75 |
| Guidance Scale | 6.5, 7.5 |
| Inference Steps | 30 |
| Random Seed | 42 |
| Total Variations | 6 |

A fixed random seed of 42 was used to improve reproducibility.

**6. Image Variation Generation**

Different combinations of strength and guidance scale were used to generate six variations of the same product image.

| Strength | Guidance Scale |
|---:|---:|
| 0.35 | 6.5 |
| 0.35 | 7.5 |
| 0.55 | 6.5 |
| 0.55 | 7.5 |
| 0.75 | 6.5 |
| 0.75 | 7.5 |

**7. Promotional Video Generation**

OpenCV was used to create a short promotional slideshow video.

The video combines:
- Original product image.
- Six generated image variations.

Each image is displayed for approximately two seconds, creating a simple promotional presentation of the product.

This is a slideshow-style video created from static images, not AI-generated motion.

### Generated Outputs

All generated files are stored inside the `output/` directory.

| File | Description |
|---|---|
| `output/day16_variations/` | Contains six generated product image variations |
| `output/day16_variation_results.csv` | Stores generation parameters and variation details |
| `output/day16_promo_video.mp4` | Promotional slideshow video created using OpenCV |

**Generated Variation Files:**

- `variation_s0.35_g6.5.png`
- `variation_s0.35_g7.5.png`
- `variation_s0.55_g6.5.png`
- `variation_s0.55_g7.5.png`
- `variation_s0.75_g6.5.png`
- `variation_s0.75_g7.5.png`

### Execution Steps

1. Open Google Colab.
2. Select a GPU runtime.
3. Mount Google Drive.
4. Navigate to the RetailMind AI project directory.
5. Ensure the pretrained model from Day 15 is available.
6. Ensure the Fashion Product Images dataset is available.
7. Execute the script:

```python
%run src/Day16_image_variations_video.py
```

8. The script generates six image variations.
9. The variation details are saved in CSV format.
10. Open the generated promotional video from the `output/` directory.

### Important Observations

- Image-to-image generation reuses an existing image as its starting point.
- Lower strength values preserve more of the original image.
- Higher strength values allow more noticeable visual changes.
- Guidance scale influences how closely the output follows the prompt.
- A fixed seed helps with reproducibility.
- The pretrained Stable Diffusion model from Day 15 can be reused for multiple image-generation tasks.
- Google Colab GPU execution was used because the local machine does not have a dedicated GPU.

### Conclusion

Day 16 extended the Stable Diffusion implementation from Day 15 by introducing image-to-image generation.

The implementation generated six product image variations using different strength and guidance-scale combinations. OpenCV was then used to combine the original image and generated variations into a short promotional slideshow video.

This module provided practical experience with Img2Img generation, parameter experimentation, image variation, and basic video creation using Python.

This completed the Day 16 implementation of the RetailMind AI project.

------------------------------------

## Day 17 – TTS Voice and Multimodal Product Search

### Objective

To enhance the RetailMind AI assistant with voice-based responses and multimodal product search using pretrained deep learning models.

This implementation covers:
- Converting text-based support replies into speech using Text-to-Speech (TTS).
- Generating image and text embeddings using CLIP.
- Searching products using natural language descriptions.
- Searching products using input images.
- Retrieving the most similar products using cosine similarity.

### Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- CLIP (`openai/clip-vit-base-patch32`)
- MMS TTS (`facebook/mms-tts-eng`)
- NumPy
- Pandas
- Pillow
- SciPy
- Google Colab (T4 GPU)

### Dataset

**Fashion Product Images Dataset**

The existing Fashion Product Images dataset was reused.

- `styles.csv` – Contains product metadata such as product ID, product name, article type, usage, and season.
- `image1/` – Contains product images used for image embedding generation and image-based search.

### Implementation

#### 1. CLIP Model Loading

Loaded the pretrained CLIP model (`openai/clip-vit-base-patch32`) using Hugging Face Transformers.

The model was used to generate embeddings for both product images and their corresponding text descriptions.

#### 2. Product Catalog Processing

Loaded product information from `styles.csv` and matched product IDs with their corresponding images.

Products with missing images were skipped.

A total of 44,417 product records were loaded, and matching images were processed to generate embeddings.

#### 3. Image and Text Embeddings

CLIP generated two types of embeddings:

- **Image Embeddings:** Numerical representations of product images.
- **Text Embeddings:** Numerical representations of product descriptions created using product metadata.

Both embeddings were normalized and saved in a compressed NumPy file for reuse.

#### 4. Text-Based Product Search

Implemented natural language product search.

Example query:

`blue casual shirt`

The query was converted into a text embedding and compared against the catalog's image embeddings.

Cosine similarity was used to retrieve the top 5 matching products.

#### 5. Image-Based Product Search

Implemented image-based product retrieval.

An input product image was converted into an image embedding and compared against the catalog's text embeddings.

The system returned the top 5 products based on similarity scores.

#### 6. Text-to-Speech (TTS)

Loaded the pretrained MMS English TTS model (`facebook/mms-tts-eng`).

The support reply text was converted into a speech waveform and saved as a WAV audio file.

This demonstrates voice-based delivery of customer support responses.

### Results

**Text Search Example**

Query: `blue casual shirt`

The system successfully retrieved relevant products, including:

- Turtle Check Men Navy Blue Shirt
- Quechua Men Sweat Proof Blue T-shirt
- Quechua Men Sweat Proof Grey T-shirt
- Puma Men Grey Leaping Cat T-shirt
- Reebok Men Track Pants

**Image Search Example**

Input image: Product ID `15970`

The system correctly retrieved `Turtle Check Men Navy Blue Shirt` as the top matching product with a similarity score of approximately `0.3393`.

### Generated Outputs

The following files were generated inside the `output/` directory:

| File | Description |
|---|---|
| `day17_catalog_embeddings.npz` | Stores image and text embeddings with product metadata |
| `day17_text_search_results.csv` | Results of text-based product search |
| `day17_image_search_results.csv` | Results of image-based product search |
| `day17_support_reply.wav` | Generated speech for the support reply |

### Execution Environment

The implementation was executed using Google Colab with a Tesla T4 GPU.

Pretrained models were downloaded from Hugging Face and used for inference without additional model training.

The generated catalog embeddings were saved and reused for subsequent searches, avoiding repeated embedding generation.

### Conclusion

Day 17 successfully demonstrates voice-based response generation and multimodal product retrieval in RetailMind AI.

By combining CLIP image-text embeddings with Text-to-Speech technology, the system supports both text-based and image-based product searches along with speech generation for customer support responses.

----------------------------------------------------------

## Day 18 – RAG Foundations and Vector Database

### Objective

To build a searchable knowledge base for RetailMind AI using product metadata and store policies.

The implementation focuses on converting documents into embeddings, storing them in a vector database, and retrieving relevant information through semantic search.

### Technologies Used

- Python
- Pandas
- Sentence Transformers
- `all-MiniLM-L6-v2`
- FAISS (Facebook AI Similarity Search)
- LangChain
- NumPy
- Google Colab (T4 GPU)

### Dataset

**Fashion Product Images Dataset and Store Policy Documents**

The existing Fashion Product Images dataset and project policy document were reused.

- `styles.csv` – Contains product metadata such as product ID, product name, article type, usage, and season.
- `product_policy.txt` – Contains store policies and information used to build the knowledge base.

### Implementation

#### 1. Collect Product and Policy Information

Loaded product metadata from `styles.csv` using Pandas.

Each product was converted into a text document containing its name, category, usage, and season.

The existing `product_policy.txt` file was also loaded and added to the document collection.

#### 2. Document Chunking

Used LangChain's `RecursiveCharacterTextSplitter` to divide documents into smaller chunks.

Configuration:

- Chunk Size: 500 characters
- Chunk Overlap: 50 characters

Chunking helps divide longer documents into manageable passages while retaining some context between consecutive chunks.

#### 3. Generate Text Embeddings

Used the pretrained Sentence Transformer model:

`sentence-transformers/all-MiniLM-L6-v2`

The model converts each text chunk into a numerical vector representing its semantic meaning.

The embeddings were normalized before storing them in the vector database.

#### 4. Build FAISS Vector Database

Used FAISS to create a searchable vector database from the generated document embeddings.

The database stores:
- Document embeddings
- Original text chunks
- Associated metadata, including product IDs and product names

The vector database was saved locally in the project directory for reuse.

#### 5. Persistent Vector Storage

Saved the FAISS database using LangChain's `save_local()` method.

The implementation checks whether an existing FAISS database is available. If it exists, the database is loaded instead of generating all embeddings again.

This avoids unnecessary embedding generation during subsequent executions.

#### 6. Semantic Search

Implemented semantic search using FAISS similarity retrieval.

The system accepts a natural language query, converts it into an embedding, and retrieves the top 5 most relevant document chunks.

Example query:

`blue casual shirt for men`

The retrieved results include product information and similarity scores.

### Results

**Dataset Processing**

| Metric | Result |
|---|---:|
| Product records loaded | 44,417 |
| Total source documents | 44,418 |
| Total chunks created | 44,427 |
| Search results retrieved | 5 |

**Sample Semantic Search Results**

Query: `blue casual shirt for men`

| Product Name | Similarity Score |
|---|---:|
| Mr. Men Men Turquoise Blue Printed T-shirt | 0.6248 |
| Mr.Men Men's Strong Blue T-shirt | 0.6199 |
| Mr. Men Printed Blue T-shirt | 0.6114 |
| Mr. Men Printed Blue T-shirt | 0.6114 |
| Mr. Men Printed Blue T-shirt | 0.6114 |

### Generated Outputs

The following files were generated:

| File | Description |
|---|---|
| `vector_store/day18_faiss/index.faiss` | Stores the FAISS vector index |
| `vector_store/day18_faiss/index.pkl` | Stores document and metadata mappings |
| `output/day18_search_results.csv` | Stores semantic search results |

### Execution Environment

The implementation was executed using Google Colab with a Tesla T4 GPU.

The pretrained Sentence Transformer model was downloaded from Hugging Face and used to generate embeddings without additional model training.

The FAISS vector database was persisted in Google Drive so that it could be reused in subsequent executions.

### Conclusion

Day 18 successfully establishes the knowledge base foundation for RetailMind AI.

Product metadata and store policy documents were converted into embeddings and stored in a persistent FAISS vector database.

Semantic search enables the retrieval of relevant product and policy information based on the meaning of user queries.

This vector database will serve as the retrieval foundation for the RAG-based assistant developed in the upcoming stages.


------------------------------------------------------------------

## Day 19 – RAG Pipeline and Grounded Question Answering

### 1. Objective

To extend the Day 18 RAG foundation into a complete question-answering pipeline using Retrieval-Augmented Generation (RAG).

The system retrieves relevant product and policy information from the existing FAISS vector database and uses Google Gemini to generate context-based answers.

### 2. Dataset Information

**Dataset:** Fashion Product Images Dataset and Store Policy Documents

Reused the Day 18 knowledge base created from:

- `styles.csv` – Product metadata such as name, category, usage, and season.
- `product_policy.txt` – Store policy information.

Existing vector database:

```text
vector_store/day18_faiss/
```

No new dataset or vector database was created.

### 3. Technologies and Libraries Used

- Python
- LangChain
- FAISS
- Sentence Transformers
- `all-MiniLM-L6-v2`
- Google Gemini
- `langchain-google-genai`
- `langchain-core`

### 4. Implementation

#### 4.1 Load Existing Vector Database

Loaded the Day 18 FAISS database using the same embedding model:

`sentence-transformers/all-MiniLM-L6-v2`

This avoids regenerating embeddings and rebuilding the vector database.

#### 4.2 Semantic Retrieval

Used FAISS similarity search to retrieve the top 5 relevant document chunks for each user question.

Configuration:

- Top K: 5
- Relevance Threshold: 0.30

Only documents meeting the relevance threshold are passed to the generation stage.

#### 4.3 Gemini-Based Answer Generation

Integrated Google Gemini through LangChain's `ChatGoogleGenerativeAI`.

A prompt template instructs Gemini to:

- Answer using only retrieved context.
- Avoid inventing product information or policies.
- Mention supporting source numbers.
- Return a fallback response when information is unavailable.

The generated answer and supporting sources are displayed to the user.

#### 4.4 Save Question-Answer Interactions

Implemented a file-saving function to store each interaction, including:

- User question
- Generated answer
- Supporting source content
- Relevance scores

Interactions are appended to a text file without overwriting previous records.

### 5. Results and Evaluation

**Test Query:**

```text
Show me blue casual shirts for men.
```

**Generated Answer:**

- Basics Men Blue Checked Shirt (Product ID: 41610)
- Basics Men Blue Shirt (Product ID: 41589)

**Additional Query:**

```text
What is the usage and season of this product?
```

| Product | Usage | Season |
|---|---|---|
| Basics Men Blue Checked Shirt | Casual | Summer |
| Basics Men Blue Shirt | Casual | Summer |

The pipeline successfully loaded the FAISS database, retrieved relevant documents, and generated answers using Gemini.

### 6. Generated Models and Outputs

No new model was trained or saved.

**Reused Vector Database:**

```text
vector_store/day18_faiss/
```

**Generated Output:**

| File | Description |
|---|---|
| `day19_rag_answers.txt` | Stores questions, generated answers, supporting sources, and relevance scores |

### 7. Day 19 Project File Structure

```text
RetailMind_AI/
│
├── src/
│   ├── Day18_rag_vector_database.py
│   └── Day19_rag_pipeline.py
│
├── vector_store/
│   └── day18_faiss/
│       ├── index.faiss
│       └── index.pkl
│
├── output/
│   ├── day18_search_results.csv
│   └── day19_rag_answers.txt
│
├── requirements.txt
└── README.md
```

### 8. Execution Environment and Installation

- Environment: Local Windows system using VS Code.
- Python Version: 3.12.10
- Execution Device: CPU for embedding generation.
- Gemini API key configured through the `GOOGLE_API_KEY` environment variable.

Required additional dependency:

```text
langchain-google-genai
```

### 9. Execution Steps

Activate the virtual environment:

```powershell
.venv\Scripts\activate
```

Configure the Gemini API key:

```powershell
$env:GOOGLE_API_KEY="YOUR_GEMINI_API_KEY"
```

Run the script:

```powershell
python src/Day19_rag_pipeline.py
```

Type `exit` to stop the assistant.

### 10. Important Implementation Notes

- Reused the Day 18 FAISS vector database.
- Used the same embedding model for query embeddings.
- Retrieved five documents per query.
- Applied a relevance threshold of 0.30.
- Gemini generates answers using the retrieved context.
- A fallback response is provided when relevant information is unavailable.
- Question-answer interactions are saved using append mode.
- No additional model training or vector database creation is performed.

### 11. Key Learning Outcomes

- Understanding the complete RAG workflow.
- Integrating FAISS retrieval with an LLM.
- Performing semantic search with relevance filtering.
- Creating context-aware prompts.
- Integrating Google Gemini with LangChain.
- Generating grounded answers with source references.
- Saving chatbot interactions.

### 12. Conclusion

Day 19 successfully extends the existing RAG foundation into a question-answering pipeline for RetailMind AI.

By combining FAISS, Sentence Transformers, LangChain, and Google Gemini, the system retrieves relevant product information and generates natural-language answers grounded in the available knowledge base.


---------------------------------------------------------------


## Day 20 – Advanced RAG: Hybrid Retrieval, Re-ranking and Evaluation

### 1. Objective

The objective of Day 20 was to improve the existing Day 19 RAG pipeline using advanced retrieval techniques and evaluate its performance.

The main tasks were:
- Implement Hybrid Retrieval using BM25 and FAISS.
- Apply Cross-Encoder re-ranking to improve document relevance.
- Create a small manually curated Q&A evaluation dataset.
- Evaluate the RAG pipeline using RAGAS metrics.
- Compare Day 19 and Day 20 configurations and save the best configuration.

### 2. Dataset Information

The same knowledge base created during Day 18 was reused.

**Source files:**
- `data/fashion-product-images-small/styles.csv`
- `data/product_policy.txt`

**Existing vector database:**
- `vector_store/day18_faiss/`

No new dataset or vector database was created.

A small manually curated Q&A dataset was also created inside the Python script for evaluation.

### 3. Technologies and Libraries Used

- Python
- LangChain
- FAISS – Vector Database
- BM25 – Keyword-based Retrieval
- Sentence Transformers – Text Embeddings
- Cross-Encoder – Document Re-ranking
- Hugging Face – Pre-trained Models
- Gemini API – Answer Generation
- RAGAS – RAG Evaluation
- Pandas – Evaluation Results

### 4. Implementation

#### 4.1 Hybrid Retrieval

Combined two retrieval techniques:

- BM25 retrieves documents based on keyword matching.
- FAISS retrieves documents based on semantic similarity.

The retrieved documents are combined and duplicate documents are removed.

#### 4.2 Cross-Encoder Re-ranking

A pre-trained Cross-Encoder model (`cross-encoder/ms-marco-MiniLM-L-6-v2`) was used to rank retrieved documents according to their relevance to the user's question.

The top 5 documents are selected for answer generation.

#### 4.3 Q&A Dataset and RAGAS Evaluation

Created a small manually curated evaluation dataset containing product-related questions and reference answers.

RAGAS was used to evaluate two metrics:

- **Faithfulness:** Measures whether the generated answer is supported by the retrieved context.
- **Answer Relevancy:** Measures how relevant the generated answer is to the user's question.

The Day 19 vector-search baseline and Day 20 hybrid retrieval with re-ranking were prepared for comparison.

#### 4.4 Configuration Comparison

The evaluation scores are used to compare both configurations.

The configuration with the higher average of Faithfulness and Answer Relevancy is selected and saved as the best configuration.

### 5. Results and Evaluation

The following components were successfully loaded:

- Existing Day 18 FAISS database.
- Sentence Transformer embedding model.
- Cross-Encoder re-ranking model.
- Gemini integration.

The evaluation execution was attempted, but Gemini returned a `503 UNAVAILABLE` error due to temporary model capacity limitations.

As a result:

- Complete baseline evaluation was not obtained.
- Day 20 evaluation was not completed.
- Final comparison scores are unavailable.
- The best configuration could not be verified.

No evaluation scores or performance improvements are claimed.

### 6. Generated Models and Outputs

**Models used:**
- Existing Day 18 Sentence Transformer embedding model.
- `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Gemini API model.

No new model was trained.

**Expected output files:**

| File | Description |
|---|---|
| `output/day20_rag_evaluation.csv` | Comparison of Day 19 and Day 20 evaluation scores |
| `output/day20_best_config.txt` | Selected retrieval configuration and evaluation scores |

These files are generated only after successful completion of the evaluation. Their successful generation has not yet been verified.

### 7. Day 20 Project File Structure

```text
RetailMind_AI/
│
├── src/
│   └── Day20_advanced_rag_rerank_evaluate.py
│
├── vector_store/
│   └── day18_faiss/
│       ├── index.faiss
│       └── index.pkl
│
├── output/
│   ├── day18_search_results.csv
│   ├── day19_rag_answers.txt
│   ├── day20_rag_evaluation.csv
│   └── day20_best_config.txt
│
├── requirements.txt
└── README.md
```

*Note: Day 20 output files are expected outputs and should be added to the actual structure after successful execution.*

### 8. Execution Environment and Installation

**Environment:**
- Operating System: Windows
- IDE: VS Code
- Python: 3.12.10
- Execution: Local Python virtual environment

Additional dependencies used:

```bash
pip install rank_bm25 sentence-transformers ragas==0.4.4
```

Gemini API integration was reused from Day 19 through the `langchain-google-genai` package.

The API key was configured using an environment variable.

### 9. Execution Steps

1. Activate the virtual environment:

```powershell
.venv\Scripts\activate
```

2. Configure the Gemini API key:

```powershell
$env:GOOGLE_API_KEY="YOUR_API_KEY"
```

3. Execute the Day 20 script:

```powershell
python src/Day20_advanced_rag_rerank_evaluate.py
```

### 10. Important Implementation Notes

- The existing Day 18 FAISS database is reused.
- The same embedding model from Day 18 is used for vector retrieval.
- BM25 and FAISS results are combined for hybrid retrieval.
- Cross-Encoder re-ranking selects the most relevant documents.
- RAGAS evaluates Faithfulness and Answer Relevancy.
- Gemini is used for answer generation and evaluation, so API availability and usage limits can affect execution.
- The evaluation was not completed because of a Gemini 503 availability error.

### 11. Key Learning Outcomes

- Understanding the difference between keyword-based and semantic retrieval.
- Combining BM25 and FAISS for Hybrid Retrieval.
- Understanding how Cross-Encoders improve document ranking.
- Creating a manually curated Q&A evaluation dataset.
- Understanding RAGAS evaluation metrics.
- Comparing retrieval configurations using evaluation scores.

### 12. Conclusion

Day 20 focused on improving the existing RAG pipeline through Hybrid Retrieval and Cross-Encoder re-ranking.

The retrieval components and required models were successfully loaded. RAGAS evaluation and configuration comparison were prepared, but the complete execution remained pending due to Gemini API availability limitations.

This day introduced advanced retrieval techniques and the importance of evaluating RAG systems using measurable quality metrics.


--------------------------------------------------------------------------------------



## Day 21 – AI Agents: Tool Use

### 1. Objective

The objective of Day 21 was to extend RetailMind AI with an AI agent capable of performing actions using external tools.

The main tasks were:

- Create order lookup and inventory lookup tools.
- Provide clear descriptions for each tool.
- Use Gemini function calling to select tools and extract arguments.
- Handle multiple tool calls and missing results.
- Integrate the existing RAG assistant with the AI agent.

### 2. Dataset Information

**Dataset:** UCI Online Retail II

**File:** `data/online_retail_II.xlsx`

The dataset contains retail transaction information, including:

- Invoice Number
- Stock Code
- Product Description
- Quantity
- Invoice Date
- Unit Price
- Customer ID
- Country

Both sheets of the Excel dataset are loaded and combined for processing.

The existing RetailMind knowledge base is also reused for product and store-policy questions.

### 3. Technologies and Libraries Used

- Python
- Pandas
- OpenPyXL
- LangChain Agents
- LangChain Tools
- Gemini API
- LangChain Google GenAI
- Sentence Transformers
- FAISS
- LangChain Hugging Face

### 4. Implementation

#### 4.1 Dataset Loading

Loaded both sheets of the Online Retail II Excel dataset using Pandas.

Standardized column names and prepared the transaction data for order and inventory lookups.

#### 4.2 Tool Creation

Created three callable tools using LangChain's `@tool` decorator:

- **Order Status Lookup:** Searches transaction records using an invoice number and returns invoice details.
- **Inventory Lookup:** Searches products using their stock codes and returns product information and historical sales quantity.
- **RAG Knowledge Search:** Searches the existing FAISS knowledge base for product information and store policies.

#### 4.3 AI Agent and Function Calling

Created an AI agent using LangChain's `create_agent()` and Gemini.

The agent understands the user's request, selects the appropriate tool and automatically provides the required arguments.

It can also invoke multiple tools when a question requires more than one lookup.

#### 4.4 RAG Integration

Connected the existing Day 18 FAISS knowledge base to the agent through the RAG search tool.

This allows the same assistant to answer knowledge-based questions and perform order or product lookups.

### 5. Results and Evaluation

The Day 21 implementation includes:

- Order lookup using invoice numbers.
- Product lookup using stock codes.
- RAG-based knowledge search.
- Gemini-powered tool selection and argument generation.
- Multiple-tool handling.
- Graceful handling of missing records.

Execution is pending successful Gemini API authentication and runtime verification. No successful test results are claimed yet.

### 6. Generated Models and Outputs

**Models reused:**

- `sentence-transformers/all-MiniLM-L6-v2`
- Existing Day 18 FAISS vector database.
- Gemini API model.

No new model was trained.

No additional output files are generated by this implementation. The agent displays its responses directly in the terminal.

### 7. Day 21 Project File Structure

```text
RetailMind_AI/
│
├── data/
│   ├── online_retail_II.xlsx
│   ├── fashion-product-images-small/
│   └── product_policy.txt
│
├── src/
│   ├── Day18_rag_vector_database.py
│   ├── Day19_rag_pipeline.py
│   ├── Day20_advanced_rag_rerank_evaluate.py
│   └── Day21_ai_agents_tool_use.py
│
├── vector_store/
│   └── day18_faiss/
│       ├── index.faiss
│       └── index.pkl
│
├── README.md
├── requirements.txt
└── .gitignore
```

*Only the Day 21 additions and relevant existing files are shown.*

### 8. Execution Environment and Installation

**Environment:**

- Operating System: Windows
- IDE: VS Code
- Python: 3.12.10
- Execution: Local Python virtual environment

Additional dependency:

```bash
pip install openpyxl
```

The implementation also uses the existing LangChain, Gemini, Hugging Face and FAISS dependencies from previous days.

### 9. Execution Steps

1. Activate the virtual environment:

```powershell
.venv\Scripts\activate
```

2. Install the Excel reader:

```powershell
pip install openpyxl
```

3. Download the Online Retail II dataset from the UCI Machine Learning Repository and place the Excel file inside the `data/` directory.

4. Configure the Gemini API key:

```powershell
$env:GOOGLE_API_KEY="YOUR_API_KEY"
```

5. Run the Day 21 script:

```powershell
python src/Day21_ai_agents_tool_use.py
```

### 10. Important Implementation Notes

- The existing Day 18 FAISS database is reused.
- The same embedding model is used for RAG retrieval.
- Gemini is responsible for selecting tools and generating responses.
- The agent can call multiple tools for a single request.
- The `C` prefix in invoice numbers indicates cancelled transactions.
- Order lookup returns transaction information, not actual delivery status.
- Inventory lookup calculates historical positive sales quantity, not current warehouse stock.
- Missing order or product records are handled with clear responses.
- The Gemini API key is stored as an environment variable and is not hardcoded.

### 11. Key Learning Outcomes

- Understanding AI agents and tool calling.
- Creating callable tools using LangChain.
- Understanding tool descriptions and argument schemas.
- Implementing Gemini function calling.
- Handling multiple tool calls.
- Connecting an AI agent with an existing RAG pipeline.
- Understanding the difference between an AI assistant that answers questions and one that can perform actions.

### 12. Conclusion

Day 21 introduced AI agents and tool usage into RetailMind AI.

The implementation connects Gemini with order lookup, inventory lookup and the existing RAG knowledge base.

This extends the assistant beyond question answering and provides the foundation for automating retail support tasks through AI-powered tools.


--------------------------------------------------------------------



## Day 22 – Multi-Agent Orchestration

### 1. Objective

The objective of Day 22 was to extend RetailMind AI into a multi-agent system where specialised agents collaborate to handle end-to-end retail support requests.

The main tasks were:

- Create specialised Support, Order and Inventory agents.
- Build a workflow using LangGraph.
- Implement shared state for passing information between agents.
- Add a supervisor to decide agent routing.
- Handle multi-step requests involving multiple agents.
- Combine agent results into one final response.

### 2. Dataset Information

The same dataset and knowledge base from previous days were reused.

**Dataset:**
- UCI Online Retail II – `data/online_retail_II.xlsx`

**Existing knowledge base:**
- `data/fashion-product-images-small/styles.csv`
- `data/product_policy.txt`

**Existing vector database:**
- `vector_store/day18_faiss/`

No new dataset or vector database was created.

### 3. Technologies and Libraries Used

- Python
- LangGraph
- LangChain
- Gemini API
- LangChain Google GenAI
- Pandas
- Sentence Transformers
- FAISS
- Pydantic

### 4. Implementation

#### 4.1 Shared State and Workflow

Created a shared state using `TypedDict` to maintain the user's question, agent results and final answer.

Used LangGraph's `StateGraph` to define the multi-agent workflow.

#### 4.2 Specialised Agents

Created three specialised agents:

- **Order Agent:** Handles order and invoice lookups using the existing Day 21 order tool.
- **Inventory Agent:** Handles product and stock-code lookups using the existing Day 21 inventory tool.
- **Support Agent:** Handles product information and store-policy questions using the existing RAG search tool.

#### 4.3 Supervisor and Routing

Created a supervisor using Gemini structured output.

The supervisor analyses the user's request and selects the required agents.

Conditional routing and LangGraph's `Send` mechanism pass the request to the selected agents.

#### 4.4 Multi-Agent Execution

Multiple agents can execute for a single user request.

Their results are collected in the shared state using an annotated list.

The final supervisor combines all agent results and generates one response for the user.
#### 4.5 Multi-Agent Workflow Architecture

The following diagram illustrates how the supervisor coordinates specialised agents.

```mermaid
flowchart TD
    A([User Request]) --> B[Supervisor / Router]

    B --> C[Order Agent]
    B --> D[Inventory Agent]
    B --> E[Support Agent]

    C --> G[Shared Results]
    D --> G
    E --> G

    G --> H[Supervisor: Combine Results]
    H --> I([Final Response])
```

### 5. Results and Evaluation

The multi-agent orchestration workflow was successfully implemented and executed.

The system supports:

- Individual order lookups.
- Individual inventory lookups.
- Product and store-policy questions through RAG.
- Requests requiring multiple specialised agents.
- Shared result collection.
- Combined final responses.

The workflow was tested successfully, demonstrating coordination between specialised agents.

### 6. Generated Models and Outputs

**Models reused:**
- Existing Gemini API model.
- `sentence-transformers/all-MiniLM-L6-v2`
- Existing Day 18 FAISS vector database.

No new model was trained.

No separate output files were generated. The final responses are displayed directly in the terminal.

### 7. Day 22 Project File Structure

```text
RetailMind_AI/
│
├── data/
│   ├── online_retail_II.xlsx
│   ├── fashion-product-images-small/
│   └── product_policy.txt
│
├── src/
│   ├── Day21_ai_agents_tool_use.py
│   └── Day22_multi_agent_orchestration.py
│
├── vector_store/
│   └── day18_faiss/
│       ├── index.faiss
│       └── index.pkl
│
├── README.md
├── requirements.txt
└── .gitignore
```

### 8. Execution Environment and Installation

**Environment:**
- Operating System: Windows
- IDE: VS Code
- Python: 3.12.10
- Execution: Local Python virtual environment

Additional dependencies:

```bash
pip install langgraph langchain
```

The existing Gemini, LangChain, FAISS and Hugging Face dependencies from previous days were reused.

### 9. Execution Steps

1. Activate the virtual environment:

```powershell
.venv\Scripts\activate
```

2. Install the required dependencies:

```powershell
pip install langgraph langchain
```

3. Configure the Gemini API key:

```powershell
$env:GOOGLE_API_KEY="YOUR_API_KEY"
```

4. Run the Day 22 script:

```powershell
python src/Day22_multi_agent_orchestration.py
```

5. Enter questions involving orders, inventory or product support.

6. Type `exit` to stop the assistant.

### 10. Important Implementation Notes

- Existing Day 21 tools are reused instead of creating duplicate implementations.
- The Day 18 FAISS database is reused for RAG-based support.
- Gemini acts as the supervisor and makes routing decisions.
- LangGraph manages workflow execution and agent coordination.
- Shared state maintains information between workflow nodes.
- Multiple specialised agents can execute in parallel.
- The final supervisor combines their results.
- No additional models or output files are required.

### 11. Key Learning Outcomes

- Understanding Multi-Agent Systems.
- Learning LangGraph and StateGraph.
- Creating specialised agents.
- Understanding shared state and result aggregation.
- Implementing conditional routing.
- Using the Send mechanism for parallel agent execution.
- Understanding supervisor-based orchestration.
- Building multi-step AI workflows.

### 12. Conclusion

Day 22 extended RetailMind AI from a single-agent tool-using assistant into a multi-agent orchestration system.

By combining specialised Support, Order and Inventory agents through LangGraph, the system can handle multi-step retail requests and combine information from multiple sources into one response.

This establishes the foundation for more advanced coordinated AI workflows in the upcoming project increments.


-------------------------------------------------------------------------------------



# Installation and Execution

## 1. Clone the Repository

```bash
git clone url

cd RetailMind_AI
```

## 2. Create Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 4. Dataset Setup

Place the Kaggle dataset inside:

```text
data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

## 5. Run Exploratory Data Analysis

```bash
python notebooks/churn_analysis.py
```

## 6. Run Baseline Model

```bash
python src/Day1_train.py
```

## 7. Run Prediction

```bash
python src/Day1_predict.py
```

## 8. Compare Models

```bash
python src/Day2_compare_models.py
```

## 9. Run Hyperparameter Tuning

```bash
python src/Day3_tune_models.py
```

## 10. Run Learning Curve Analysis

```bash
python src/Day2_learning_analysis.py
```

## 11. Run Feature Engineering, Selection & Ensembles (Day 4)

```bash
python src/Day4_feature_engineering.py
python src/Day4_feature_selection.py
python src/Day4_train_ensembles.py
python src/Day4_test_production_model.py
```

## 12. Run Neural Networks & Comparison (Day 5)

```bash
python src/Day5_mnist_demo.py
python src/Day5_train_ann.py
python src/Day5_compare_models.py
```

## 13. Run CNN Image Classification (Day 6)

```bash
python src/Day6_cnn_image_classification.py
```

## 14. Run Transfer Learning Vision Classifier (Day 7)

```bash
python src/Day7_transfer_learning.py
```

## 15. Run Explainable Vision / Grad-CAM (Day 8)

```bash
python src/Day8_explainable_vision.py
```

---

# Project Progress

| Day | Activities | Status |
|---|---|---|
| Day 1 | EDA, preprocessing, Logistic Regression baseline, prediction pipeline | Completed |
| Day 2 | Decision Tree, Random Forest, SVM model comparison, learning curve analysis | Completed |
| Day 3 | Reusable preprocessing, GridSearchCV hyperparameter tuning, champion selection | Completed |
| Day 4 | Feature engineering, feature selection, Random Forest & XGBoost ensembles | Completed |
| Day 5 | MNIST ANN demo, Churn ANN training, XGBoost vs ANN comparison | Completed |
| Day 6 | Lightweight CNN image classification & augmentation pipeline (`79.25%` val accuracy) | Completed |
| Day 7 | Lightweight MobileNetV2 transfer learning & Day 6 CNN comparison (`95.25%` val accuracy) | Completed |
| Day 8 | Grad-CAM explainability module reusing Day 7 MobileNetV2 model | Code Completed (Not Run Locally) |

---

## Future Enhancements

- Experiment with additional classification algorithms.
- Improve churn recall through class weighting and threshold optimization.
- Perform feature importance analysis.
- Experiment with ensemble learning.
- Build a REST API using FastAPI.
- Develop a customer churn prediction dashboard.
- Monitor model performance and data drift.

---

## Author

**ANAS AHSAN**


---

*RetailMind AI – Turning customer data into actionable churn predictions.*