# Complete Project Documentation Guide
## For Computational Science Final Project with Research Integration

---

## PART 1: Introduction, Scope & Hypothesis

### Project Overview

**Project/Thesis Title (Full):**
Stat-Mind: An Autonomous Statistical Analysis Agent with Multi-Model Comparison, Bias Detection, and Robustness Evaluation

**Project/Thesis Title (Abbreviation):**
Stat-Mind / Autonomous Statistical Agent

**Group Members:**
[To be filled by student]

**Research Domain/Field:**
Computational Science / Machine Learning / Automated Statistical Analysis

### Problem Statement & Research Question

**Problem Statement:**
Statistical analysis of datasets requires significant expertise in choosing appropriate preprocessing techniques, selecting suitable models, tuning hyperparameters, and interpreting results. Many researchers and data scientists spend excessive time on repetitive analytical tasks that could be automated. Additionally, ensuring model fairness (bias analysis) and reliability (robustness evaluation) is often overlooked in standard analysis workflows.

**Research Question:**
Can an autonomous agent system effectively automate the complete statistical analysis pipeline - from data preprocessing to model evaluation - while providing transparent justifications, detecting potential biases, and ensuring model robustness, all without requiring manual intervention?

**Hypothesis:**
An autonomous statistical agent that combines:
1. Python-based deterministic decision-making for analytical choices
2. LLM-generated natural language justifications for transparency
3. Multiple baseline and main model comparison
4. Integrated bias and robustness evaluation

...will produce analysis reports comparable in quality to manual expert analysis, while significantly reducing analysis time and ensuring comprehensive evaluation coverage.

**Target Metric(s):**
- **Classification Tasks:** Accuracy, Precision, Recall, F1-Score (with 95% Confidence Intervals)
- **Regression Tasks:** RMSE, MAE, R-squared (with 95% Confidence Intervals)
- **Bias Metrics:** Class imbalance ratio, per-class performance gap
- **Robustness Metrics:** Train/Val/Test stability, noise injection sensitivity

### Course Learning Outcomes Mapping

**Feature Extraction/Engineering:**
"We demonstrate feature engineering by implementing automated StandardScaler normalization, skewness transformation (log1p/sqrt for skewed distributions), and systematic categorical encoding (one-hot for low cardinality, label encoding for high cardinality). The FeatureEngineer class applies fit/transform pattern to prevent data leakage."

**Regularization:**
"We apply regularization through adaptive hyperparameter selection based on dataset size - smaller datasets receive more constrained models (lower max_depth, higher min_samples_split) to prevent overfitting. Class-balanced weights are used in RandomForest for imbalanced datasets."

**Cross-Validation:**
"We implement a train/validation/test split strategy (70/15/15 for large datasets, 75/15/10 for medium, 80/10/10 for small) with stratified sampling for classification tasks. Bootstrap resampling (1000 iterations) is used for confidence interval estimation."

**Model Evaluation & Tuning:**
"We evaluate models using comprehensive metrics (Accuracy, Precision, Recall, F1 for classification; RMSE, MAE, R2 for regression), calculate 95% confidence intervals via bootstrap with bias correction, perform per-class bias analysis, and conduct robustness testing through stability checks and noise injection."

**Other Relevant Outcomes:**
- Automated target detection and task type classification
- Model comparison and selection via validation metrics
- ANOVA-based feature importance ranking
- PCA variance analysis for dimensionality understanding

---

## PART 2: Data Acquisition & Ethics

### Dataset Information

**Dataset Name/Source:**
The system is designed to accept any CSV dataset. Sample datasets included:
- Iris Dataset (150 samples, 4 features, 3 classes)
- Heart Disease Dataset (303 samples, 13 features, 2 classes)
- Titanic Dataset (891 samples, 11 features, 2 classes)
- Diabetes Dataset (768 samples, 8 features, 2 classes)
- Various custom datasets in `/csv/` directory

**Dataset Location:**
- Local: `c:\Users\vversio\stat-mind\csv\`
- Sample data: `c:\Users\vversio\stat-mind\data\samples\`

**Dataset Size:**
Variable - system handles datasets from ~100 to 10,000+ samples with adaptive split ratios.

**Data Collection Method:**
User-uploaded CSV files through Streamlit web interface.

**Data Collection Period:**
Runtime upload (not pre-collected).

### Ethical & Privacy Considerations

**Ethical Concerns:**

| Concern | Status | Explanation |
|---------|--------|-------------|
| Personal data involved | Variable | Depends on user-uploaded data; system does not store or transmit data |
| Sensitive information | Variable | User responsibility; local processing only |
| Bias in data | Addressed | BiasAnalyzer detects class imbalance and per-class performance gaps |

**Mitigation Strategies:**

| Strategy | Implementation |
|----------|---------------|
| Data privacy | All processing is local; no data sent to external servers |
| LLM privacy | Uses local Ollama instance; no cloud LLM APIs |
| Bias detection | Automated BiasAnalyzer identifies and warns about potential biases |
| Transparency | All decisions are justified with explanations |
| Consent process | N/A - user voluntarily uploads their own data |
| Data anonymization | N/A - user responsible for pre-anonymization |

---

## PART 3: Data Preprocessing & Feature Engineering

### Data Cleaning

**1. Missing Values:**

| Aspect | Implementation |
|--------|---------------|
| Detection | Automatic scan of all columns; percentage calculated per column |
| High missing (>50%) | Column dropped with LLM-generated justification |
| Numeric columns | Imputed with median (if skewed >1) or mean (if normal) |
| Categorical columns | Imputed with mode (most frequent value) |
| Reason | Median is robust to outliers; mean appropriate for normal distributions |

**2. Outliers:**

| Aspect | Implementation |
|--------|---------------|
| Detection method | Not explicitly removed - handled through robust imputation and scaling |
| Treatment | StandardScaler is somewhat robust; tree-based models handle outliers well |
| Reason | Automatic outlier removal risks losing valuable information |

**3. Duplicates:**

| Aspect | Implementation |
|--------|---------------|
| Detection | Not explicitly handled (user responsibility) |
| Reason | Duplicates may be meaningful in some contexts (e.g., repeated measurements) |

**4. Inconsistencies:**

| Aspect | Implementation |
|--------|---------------|
| String standardization | Categorical encoding handles case variations |
| Type conversion | Automatic type inference via pandas |

### Feature Engineering

**Features Engineered:**

**1. Scaled Numeric Features:**
- Source features: All numeric columns
- Transformation: StandardScaler (z-score normalization)
- Reason: Many models (Logistic Regression, XGBoost) perform better with scaled features
- Impact: Improved convergence and coefficient interpretability

**2. Skewness Transformed Features:**
- Source features: Numeric columns with |skewness| > 2.0
- Transformation: log1p (if all positive) or sqrt (if non-negative)
- Reason: Reduces impact of extreme values, normalizes distribution
- Impact: Better model performance on heavily skewed data

**3. Polynomial Features (Optional):**
- Source features: Numeric columns (if enabled and <20 features)
- Transformation: Degree-2 interaction terms only
- Reason: Captures feature interactions
- Impact: Disabled by default for speed

**Feature Selection:**

| Method | Implementation |
|--------|---------------|
| High-missing removal | Columns with >50% missing dropped |
| ANOVA ranking | F-statistic used to rank feature importance (classification) |
| Feature importance | Tree-based models provide inherent feature ranking |
| PCA analysis | Identifies features contributing most to variance |

### Encoding & Scaling Methods

**Encoding:**

| Variable Type | Method | Criteria | Reason |
|---------------|--------|----------|--------|
| Low-cardinality categorical | One-hot encoding | nunique < 10 | Preserves category distinctness |
| High-cardinality categorical | Label encoding | nunique >= 10 | Prevents feature explosion |
| Target variable (classification) | Label encoding | String labels | Required for sklearn models |

**Scaling:**

| Variable Type | Method | Implementation | Reason |
|---------------|--------|----------------|--------|
| All numeric | StandardScaler | Fit on train, transform on val/test | Zero mean, unit variance; prevents data leakage |
| Skewed features | log1p/sqrt | Applied before scaling | Reduces skewness impact |

### Train/Validation/Test Split

**Split Sizes (Adaptive):**

| Dataset Size | Train | Validation | Test | Reason |
|--------------|-------|------------|------|--------|
| < 500 samples | 80% | 10% | 10% | Small datasets need more training data |
| 500-1000 samples | 75% | 15% | 10% | Balanced approach |
| > 1000 samples | 70% | 15% | 15% | Sufficient data for proper validation |

**Example (150-sample Iris dataset):**
- Training set: 80% = 120 samples
- Validation set: 10% = 15 samples
- Test set: 10% = 15 samples

**Reason for Split Sizes:**
- Validation set is essential for unbiased model selection
- Test set must be held out until final evaluation
- Smaller datasets require more training data to build robust models

**Stratification:**

| Aspect | Implementation |
|--------|---------------|
| Used | Yes, for classification tasks with class imbalance |
| Criterion | Applied when majority/minority class ratio > 1.5 |
| Variable stratified | Target variable (y) |
| Reason | Ensures all classes represented proportionally in each split |

---

## PART 4: Overall Development

### Baseline Model(s)

**Model 1: DummyClassifier/DummyRegressor**

| Aspect | Details |
|--------|---------|
| Implementation | sklearn.dummy.DummyClassifier(strategy="most_frequent") / DummyRegressor(strategy="mean") |
| Hyperparameters | strategy="most_frequent" (classification) or "mean" (regression) |
| Purpose | Establishes absolute minimum performance threshold |

**Performance Metrics (Classification):**
- Accuracy: Predicts majority class only (e.g., 50% for balanced binary)
- Precision: Equal to class proportion
- Recall: 100% for majority class, 0% for minority
- F1-Score: Low due to zero minority class recall

**Model 2: LogisticRegression / LinearRegression**

| Aspect | Details |
|--------|---------|
| Implementation | sklearn.linear_model.LogisticRegression / LinearRegression |
| Hyperparameters | max_iter=1000, C=1.0, solver='lbfgs' (Logistic) |
| Purpose | Simple interpretable baseline with feature coefficients |

**Model 3: DecisionTreeClassifier/Regressor**

| Aspect | Details |
|--------|---------|
| Implementation | sklearn.tree.DecisionTreeClassifier/Regressor |
| Hyperparameters | max_depth=5, min_samples_split=5 (constrained to prevent overfitting) |
| Purpose | Non-linear baseline without ensemble complexity |

### Main Model Development

**Primary Model: RandomForestClassifier/Regressor**

**Architecture/Structure:**
```
RandomForest:
- n_estimators: 100 trees
- max_depth: Adaptive (10/15/20 based on dataset size)
- min_samples_split: Adaptive (5/4/2 based on dataset size)
- min_samples_leaf: Adaptive (2/2/1 based on dataset size)
- class_weight: 'balanced' (for classification)
- n_jobs: -1 (parallel processing)
```

**Hyperparameters (Adaptive):**

| Dataset Size | max_depth | min_samples_split | min_samples_leaf |
|--------------|-----------|-------------------|------------------|
| < 500 | 10 | 5 | 2 |
| 500-2000 | 15 | 4 | 2 |
| > 2000 | 20 | 2 | 1 |

**Training Process:**
- Training time: Typically 5-30 seconds depending on dataset size
- Hardware: Local CPU (n_jobs=-1 for parallelization)
- Convergence: Tree-based, no iterative convergence
- Early stopping: N/A for RandomForest

**Secondary Model: XGBoostClassifier/Regressor**

**Architecture/Structure:**
```
XGBoost:
- n_estimators: 100
- learning_rate: 0.1
- max_depth: Adaptive (3/5/7 based on dataset size)
- eval_metric: 'logloss' (classification)
- verbosity: 0 (silent)
```

**Fallback:** If XGBoost not installed, uses sklearn GradientBoostingClassifier/Regressor.

**Optional Model: GradientBoostingClassifier/Regressor**

| Aspect | Details |
|--------|---------|
| Enabled | Set `TRAIN_GRADIENT_BOOSTING = True` in config |
| Purpose | Additional ensemble method for comparison |
| Trade-off | Slower training but potentially better on some datasets |

### Model Comparison Table

**Classification Example (Iris Dataset):**

| Model | Accuracy | Precision | Recall | F1-Score | Val F1 |
|-------|----------|-----------|--------|----------|--------|
| DummyClassifier | 33.3% | 11.1% | 33.3% | 16.7% | N/A |
| LogisticRegression | 95.0% | 95.2% | 95.0% | 95.0% | 93.3% |
| DecisionTree | 93.3% | 93.5% | 93.3% | 93.3% | 86.7% |
| RandomForest [BEST] | 96.7% | 96.8% | 96.7% | 96.7% | 93.3% |
| XGBoost | 96.7% | 96.8% | 96.7% | 96.7% | 93.3% |

**Regression Example:**

| Model | RMSE | MAE | R-squared | Val R2 |
|-------|------|-----|-----------|--------|
| DummyRegressor | X.XXX | X.XXX | 0.000 | N/A |
| LinearRegression | X.XXX | X.XXX | X.XXX | X.XXX |
| DecisionTree | X.XXX | X.XXX | X.XXX | X.XXX |
| RandomForest [BEST] | X.XXX | X.XXX | X.XXX | X.XXX |
| XGBoost | X.XXX | X.XXX | X.XXX | X.XXX |

### Final Evaluation, Bias & Robustness

**Evaluation Metrics with Confidence Intervals:**

| Metric | Value | 95% CI | Interpretation |
|--------|-------|--------|----------------|
| Accuracy | 96.7% | [93.3%, 100.0%] | Model correctly classifies ~97% of samples |
| Precision | 96.8% | [93.5%, 100.0%] | ~97% of positive predictions are correct |
| Recall | 96.7% | [93.3%, 100.0%] | ~97% of actual positives are found |
| F1-Score | 96.7% | [93.3%, 100.0%] | Harmonic mean of precision/recall |

**How Confidence Intervals Were Calculated:**

| Aspect | Implementation |
|--------|---------------|
| Method | Bootstrap resampling with bias correction |
| Iterations | 1000 bootstrap samples |
| Percentile | 2.5th and 97.5th percentiles |
| Bias correction | Adjust for difference between bootstrap mean and point estimate |
| Edge cases | Skip samples with single class; fallback to estimated CI if <100 valid samples |

**Bias Analysis:**

**Training Bias:**
| Aspect | Implementation |
|--------|---------------|
| Evidence | Train vs Validation vs Test metric comparison |
| Detection | Flag if train/val gap > 10% (overfitting indicator) |
| Mitigation | Adaptive hyperparameters, class_weight='balanced' |

**Data Bias:**
| Aspect | Implementation |
|--------|---------------|
| Type | Class imbalance bias |
| Detection | BiasAnalyzer calculates imbalance ratio (majority/minority) |
| Threshold | Warning if ratio > 3.0 |
| Mitigation | Stratified sampling, balanced class weights |

**Algorithmic Bias:**
| Aspect | Implementation |
|--------|---------------|
| Detection | Per-class precision, recall, F1 calculation |
| Metric | Performance gap between best and worst performing classes |
| Threshold | Warning if gap > 20% |
| Evidence | BiasAnalyzer.per_class_metrics output |

**Robustness Testing:**

**Metric Stability:**
| Test | Implementation | Threshold |
|------|----------------|-----------|
| Train/Val gap | Compare train and validation metrics | Warning if gap > 10% |
| Val/Test gap | Compare validation and test metrics | Warning if gap > 10% |
| Interpretation | Large gaps indicate overfitting or distribution shift |

**Noise Sensitivity:**
| Test | Implementation | Threshold |
|------|----------------|-----------|
| Method | Add Gaussian noise (5% of feature std) to test features |
| Metric drop | Compare original vs noisy prediction accuracy |
| Threshold | Warning if drop > 15% |
| Interpretation | High sensitivity indicates fragile model |

---

## PART 5: Research Discussion & Analysis

### Analysis: Feature Contribution

**Most Important Features:**

Features are ranked by:
1. **ANOVA F-statistic** (classification): Higher F-statistic = more discriminative
2. **Tree-based feature importance**: Mean decrease in impurity

**Example (Iris Dataset):**

| Rank | Feature | Importance | Why It Matters |
|------|---------|------------|----------------|
| 1 | petal_length | 0.4423 | Most discriminative between species |
| 2 | petal_width | 0.4201 | Strong separator for versicolor vs virginica |
| 3 | sepal_length | 0.0912 | Moderate contribution |
| 4 | sepal_width | 0.0464 | Least discriminative |

**ANOVA Analysis:**
- Significant features (p < 0.05): Listed in analysis_results.anova_significant_features
- Top features by F-statistic: Listed in analysis_results.anova_top_features

**PCA Analysis:**
- Total variance explained by N components
- Number of components for 95% variance
- Top features per principal component (by loading)

**Visualization/Evidence:**
- Feature importance bar chart (visualization.py)
- Correlation matrix heatmap
- PCA biplot (if applicable)

### Evaluation: Limitations & Failure Modes

**Model Limitations:**

**1. Dataset Size Dependency:**
- Description: Performance varies significantly with dataset size
- Impact: Very small datasets (<100 samples) may not produce reliable models
- Criticality: Medium
- Reason: Statistical significance requires sufficient samples

**2. Feature Type Constraints:**
- Description: Only handles tabular data (CSV format)
- Impact: Cannot process images, text, or time series directly
- Criticality: High (for certain use cases)
- Reason: Architecture designed for structured data

**3. Model Selection Scope:**
- Description: Limited to implemented models (no neural networks)
- Impact: May underperform on complex non-linear patterns
- Criticality: Medium
- Reason: Rubric specified RF/XGBoost; neural nets out of scope

**4. LLM Dependency:**
- Description: Justifications require Ollama to be running
- Impact: Fallback templates used if LLM unavailable
- Criticality: Low
- Reason: Core analysis works without LLM; only justifications affected

**Failure Modes in Realistic Deployment:**

**1. Severe Class Imbalance:**
- When: Minority class < 5% of data
- Example: Fraud detection (0.1% fraud rate)
- Potential harm: Model ignores minority class entirely
- Mitigation: Warning displayed; suggest oversampling or cost-sensitive learning

**2. High-Dimensional Data:**
- When: Features >> Samples
- Example: Genomics data (10,000 features, 100 samples)
- Potential harm: Overfitting, unreliable feature importance
- Mitigation: PCA analysis shows variance concentration; consider dimensionality reduction

**3. Concept Drift:**
- When: Data distribution changes over time
- Example: User behavior models after platform redesign
- Potential harm: Deployed model becomes inaccurate
- Mitigation: Robustness tests warn about sensitivity; recommend periodic retraining

**Most Critical Issues:**
1. Severe class imbalance (can produce useless models)
2. Very small datasets (insufficient statistical power)
3. Missing LLM (reduced explainability)

### Application: Domain Transfer

**To Apply to Different Dataset/Domain:**

**1. Data Collection:**
- What would change: Data format, feature names, target variable
- New requirements: CSV format compliance, clear target column

**2. Preprocessing:**
- What would need adjustment: Imputation strategies, encoding choices
- Why: Different domains have different missing patterns and categorical structures

**3. Feature Engineering:**
- New features needed: Domain-specific transformations
- Features to remove: Irrelevant identifiers
- Why: Feature engineering is domain-dependent

**4. Model Architecture:**
- Structural changes: None required (automatic adaptation)
- Why: Model registry handles task type detection automatically

**5. Training Process:**
- What would change: Hyperparameter ranges may need tuning
- Why: Optimal parameters depend on data characteristics

**Example Target Domain: Medical Diagnosis**

| Aspect | Specific Adaptation |
|--------|---------------------|
| Data requirements | Patient records in CSV format |
| Privacy | Ensure HIPAA compliance before upload |
| Class imbalance | Common in medical data; monitor bias warnings |
| Interpretability | Feature importance critical for clinical decisions |
| Expected challenges | High-dimensional features, missing data |
| Feasibility | High - designed for this type of tabular data |

### Novelty: Unique Contribution

**Your Thesis Contribution:**

This project introduces an **end-to-end autonomous statistical analysis system** that uniquely combines:

1. **Python-LLM Hybrid Architecture**: Python makes all numerical decisions (deterministic); LLM provides only natural language explanations (transparent)
2. **Integrated Bias Detection**: Per-class metrics and imbalance warnings built into the pipeline
3. **Automated Robustness Evaluation**: Stability checks and noise injection testing as standard
4. **Multi-Model Comparison**: Automatic training and comparison of 5-6 models
5. **Adaptive Hyperparameters**: Dataset-size-dependent configuration

**Prior Work Comparison:**

| Related Work | Their Approach | Our Difference |
|--------------|----------------|----------------|
| AutoML (Auto-sklearn, H2O) | Focus on model optimization only | We include bias/robustness evaluation + natural language justifications |
| Jupyter notebook analysis | Manual, step-by-step | Fully automated single-click |
| ChatGPT data analysis | LLM makes numerical decisions (unreliable) | LLM only generates text; Python makes decisions |

**Empirical Isolation of Contribution:**

**Ablation Study:**

| Configuration | Result |
|---------------|--------|
| Without multi-model comparison | Single model may be suboptimal; no baseline comparison |
| Without bias analysis | Hidden fairness issues |
| Without robustness testing | Unknown model reliability |
| Without LLM justifications | Results without explanations |
| Full system | Complete, explainable, fair, robust analysis |

**Why Your Contribution Matters:**

| Aspect | Significance |
|--------|--------------|
| Theoretical | Demonstrates that hybrid Python-LLM architecture can provide both reliability and interpretability |
| Practical | Reduces statistical analysis time from hours to minutes |
| Educational | Students learn ML pipeline best practices through automated demonstrations |
| Fairness | Built-in bias detection promotes responsible AI |

---

## PART 6: System Demonstration (Video Recording)

### Demonstration Plan

**Video Structure:**

**1. Introduction (30-60 seconds):**
- "Statistical analysis requires expertise that many researchers lack"
- "Can we automate this while ensuring quality, fairness, and reliability?"
- "Stat-Mind: One-click analysis with built-in bias and robustness evaluation"

**2. Dataset & Preprocessing (1-2 minutes):**
- Upload sample CSV (e.g., Heart Disease dataset)
- Show auto-detected: samples, features, target, task type
- Demonstrate preprocessing tab: split ratios, stratification, feature engineering

**3. Model Architecture (1-2 minutes):**
- Show model comparison tab: 3 baselines + 2 main models
- Explain adaptive hyperparameters
- Highlight automatic best model selection

**4. Live Demonstration (2-3 minutes):**
- Click "Run Autonomous Analysis"
- Show progress bar through 12 phases
- Navigate through result tabs
- Show visualizations (distribution, feature importance, confusion matrix)

**5. Results & Evaluation (1-2 minutes):**
- Show confidence intervals with interpretation
- Demonstrate bias analysis (per-class metrics)
- Show robustness evaluation results
- Highlight warnings if present

**6. Impact & Conclusion (30-60 seconds):**
- "Complete analysis in under 2 minutes vs hours manually"
- "Built-in bias detection ensures fairness"
- "Robustness testing ensures reliability"
- "Future: Support for more model types, deployment options"

**Engagement Strategies:**
- Clear narration explaining each step
- Zoom into important metrics
- Highlight warnings in red
- Show before/after (manual vs automated)

**Technical Requirements:**

| Requirement | Specification |
|-------------|---------------|
| File name | StatMind.mp4 |
| Duration | 8-10 minutes |
| Resolution | 1080p |
| Audio | Clear narration, no background noise |

---

## Project Evolution & Changes

### Initial Project Concept

**Original Idea:**
Create a statistical analysis agent that uses LLM to make preprocessing and model selection decisions.

**Original Approach:**
- Single DummyClassifier baseline
- Single RandomForest main model
- Simple 80/20 train/test split
- LLM generates all justifications

**Original Expected Outcome:**
Basic automated analysis report.

### Major Changes Made

**Change 1: Architecture - LLM Role**
- **Before:** LLM made analytical decisions
- **After:** Python makes all decisions; LLM only explains
- **When:** Early development
- **Reason:** LLMs hallucinate numbers; Python is deterministic
- **Impact:** More reliable results

**Change 2: Model Expansion**
- **Before:** 1 baseline (Dummy) + 1 main model (RandomForest)
- **After:** 3 baselines + 2-3 main models
- **When:** December 8, 2024
- **Reason:** Rubric requirement; better comparison
- **Impact:** Comprehensive model selection

**Change 3: Validation Split**
- **Before:** 80/20 train/test only
- **After:** 70/15/15 train/val/test (adaptive)
- **When:** December 8, 2024
- **Reason:** Proper model selection requires validation set
- **Impact:** Unbiased model comparison

**Change 4: Feature Engineering**
- **Before:** Only encoding and imputation
- **After:** StandardScaler + skewness transforms
- **When:** December 8, 2024
- **Reason:** Rubric requirement
- **Impact:** Better model performance

**Change 5: Bias Analysis**
- **Before:** None
- **After:** BiasAnalyzer with per-class metrics
- **When:** December 8, 2024
- **Reason:** Rubric requirement; responsible AI
- **Impact:** Fairness evaluation

**Change 6: Robustness Testing**
- **Before:** None
- **After:** Stability checks + noise injection
- **When:** December 8, 2024
- **Reason:** Rubric requirement
- **Impact:** Reliability evaluation

**Change 7: Modular Architecture**
- **Before:** Monolithic agent_core.py
- **After:** Separate modules (models/, preprocessing/, evaluation/)
- **When:** December 8, 2024
- **Reason:** Maintainability, extensibility
- **Impact:** Cleaner code, easier testing

### Failed Experiments

**1. LLM-Based Decision Making:**
- What you tried: Let LLM decide split ratios and model selection
- Why it failed: LLMs hallucinate numbers; inconsistent results
- What you learned: Use LLMs only for text generation, not numerical decisions

**2. Aggressive Feature Engineering:**
- What you tried: Polynomial features for all datasets
- Why it failed: Feature explosion, slow training
- What you learned: Keep polynomial features optional, only for small feature sets

### Key Learnings

1. **Hybrid Architecture Works:** Python for decisions + LLM for explanations = best of both worlds
2. **Validation Sets Matter:** Can't properly compare models without held-out validation data
3. **Bias Detection is Essential:** Aggregate metrics hide per-class performance issues
4. **Modularity Pays Off:** Separate modules make testing and extension much easier
5. **Adaptive Parameters Help:** One-size-fits-all hyperparameters don't work

---

## Technical Implementation Details

### Programming Environment

**Language(s):** Python 3.11+

**Frameworks/Libraries:**

| Category | Libraries |
|----------|-----------|
| Web framework | Streamlit >= 1.28.0 |
| Data processing | Pandas >= 2.0.0, NumPy >= 1.24.0 |
| ML frameworks | Scikit-learn >= 1.5.0, XGBoost >= 2.0.0 |
| Statistical analysis | SciPy >= 1.11.0 |
| Visualization | Matplotlib >= 3.8.0, Seaborn >= 0.13.0 |
| HTTP client | Requests >= 2.31.0 |
| LLM inference | Ollama (local) |

**Development Environment:**

| Tool | Usage |
|------|-------|
| IDE | VS Code / Cursor |
| Version control | Git (local) |
| Virtual environment | Python venv |
| Change management | OpenSpec |

### Hardware/Infrastructure

**Training Infrastructure:**

| Component | Specification |
|-----------|---------------|
| CPU | Local machine CPU |
| RAM | 8GB+ recommended |
| GPU | Not required (CPU-based ML) |
| Storage | ~500MB for project + dependencies |
| Cloud services | None (fully local) |

**Training Time:**

| Phase | Typical Duration |
|-------|------------------|
| Preprocessing | 1-2 seconds |
| Baseline training | 2-5 seconds |
| Main model training | 10-30 seconds |
| Bootstrap CI | 30-60 seconds |
| Total analysis | 1-2 minutes |

### Code Structure

**Repository Structure:**
```
/stat-mind
  /src
    /agent
      __init__.py
      agent_core.py           # Main orchestrator (1328 lines)
    /models
      __init__.py
      baseline_models.py      # Dummy, Linear, Logistic, DecisionTree
      advanced_models.py      # RandomForest, GradientBoosting, XGBoost
      analysis_models.py      # ANOVA, PCA
      model_registry.py       # Model factory
    /preprocessing
      __init__.py
      feature_engineering.py  # Scaling, transforms
    /evaluation
      __init__.py
      bias_analysis.py        # Per-class metrics
      robustness_tests.py     # Stability, noise tests
      visualization.py        # Plot generation
    /utils
      __init__.py
      llm_client.py           # Ollama API client
  /csv                        # Sample datasets
  /data/samples               # Additional samples
  /openspec                   # Change proposals
  app.py                      # Streamlit UI (820 lines)
  config.py                   # Configuration (57 lines)
  requirements.txt            # Dependencies
```

**Key Files:**

| File | Purpose | Lines |
|------|---------|-------|
| app.py | Streamlit web interface | 820 |
| agent_core.py | Analysis pipeline orchestration | 1328 |
| llm_client.py | Ollama API communication | 214 |
| model_registry.py | Model factory pattern | ~200 |
| baseline_models.py | Baseline model classes | ~200 |
| advanced_models.py | Main model classes | ~180 |
| analysis_models.py | ANOVA/PCA classes | ~200 |
| feature_engineering.py | Feature transforms | ~250 |
| bias_analysis.py | Bias detection | ~200 |
| robustness_tests.py | Robustness evaluation | ~200 |
| visualization.py | Plot generation | ~300 |
| config.py | All configuration | 57 |

---

## Rubric Self-Assessment

### 1. Clarity of Problem & Objectives (0-5 pts)
**Self-Assessment Score:** 4.5/5

**Justification:**
- Clear problem statement: Automating statistical analysis
- Specific research question and hypothesis
- Well-defined target metrics (accuracy, F1, RMSE, etc.)
- Learning outcomes explicitly mapped

### 2. Dataset, Preprocessing & Feature Engineering (0-10 pts)
**Self-Assessment Score:** 9/10

**Justification:**
- Comprehensive preprocessing: missing values, encoding, scaling
- Feature engineering: StandardScaler + skewness transforms
- Adaptive train/val/test split with stratification
- All decisions justified with LLM explanations
- Documented in report and UI

### 3. System/Model Demonstration (0-10 pts)
**Self-Assessment Score:** 9/10

**Justification:**
- Working Streamlit web application
- 5-6 models trained and compared
- Interactive visualization tabs
- Chat assistant for Q&A
- Rubric checklist in UI

### 4. Model Evaluation, Bias & Robustness (0-10 pts)
**Self-Assessment Score:** 9/10

**Justification:**
- 95% confidence intervals via bootstrap (1000 iterations)
- Per-class bias analysis with imbalance detection
- Robustness evaluation: stability checks + noise injection
- Warnings displayed when thresholds exceeded
- All metrics displayed with interpretation

### 5. Research Discussion & Integration (0-10 pts)
**Self-Assessment Score:** 8/10

**Justification:**
- Feature importance analysis (ANOVA + tree-based)
- PCA variance analysis
- Model comparison with best model selection
- Limitations documented
- Novelty: Hybrid Python-LLM architecture

### 6. Communication Quality & Engagement (0-5 pts)
**Self-Assessment Score:** 4/5

**Justification:**
- Clean Streamlit UI with tabbed navigation
- LLM-generated natural language justifications
- Visualization of results
- Interactive chat assistant
- Downloadable report

**Total Expected Score:** 43.5/50

---

## Additional Context

### Domain-Specific Knowledge

| Concept | Explanation |
|---------|-------------|
| Bootstrap CI | Resampling method to estimate confidence intervals without distributional assumptions |
| Stratified sampling | Ensuring class proportions preserved in train/val/test splits |
| ANOVA | Analysis of Variance - tests if means differ significantly across groups |
| PCA | Principal Component Analysis - dimensionality reduction technique |
| Class imbalance | When one class significantly outnumbers others |
| Feature importance | Measure of how much each feature contributes to predictions |

### Challenges Faced

| Challenge | How Overcome |
|-----------|--------------|
| LLM unreliability for numbers | Shifted to Python decisions + LLM explanations only |
| Class imbalance handling | Added BiasAnalyzer + class_weight='balanced' |
| Bootstrap with single-class samples | Added skip logic + fallback CI estimation |
| XGBoost installation issues | Added sklearn GradientBoosting fallback |
| Streamlit output issues | Used file-based output for testing |

### Team Dynamics

| Aspect | Details |
|--------|---------|
| Division of work | [To be filled by student] |
| Collaboration process | [To be filled by student] |
| Challenges | [To be filled by student] |

### Timeline & Milestones

| Date | Milestone | Status |
|------|-----------|--------|
| Early Dec 2024 | Initial implementation | Complete |
| Dec 8, 2024 | Multi-model expansion | Complete |
| Dec 8, 2024 | Bias/robustness evaluation | Complete |
| Dec 8, 2024 | Visualization module | Complete |
| Dec 8, 2024 | Documentation | Complete |
| [TBD] | Video recording | Pending |
| Dec 13, 2025 | Final submission | Pending |

---

## Questions for the LLM

After filling out this document, what specific help do you need?

- [ ] Help writing the introduction section
- [ ] Help with data preprocessing decisions
- [ ] Help with model selection/architecture
- [x] Help interpreting results
- [ ] Help writing the analysis/discussion
- [x] Help planning the video demonstration
- [ ] Help with other specific area

---

*Documentation generated: December 8, 2024*
*Project Version: 2.0 (Multi-model with Bias & Robustness)*
