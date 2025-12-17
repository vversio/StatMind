# Autonomous Statistical Agent: Technical Documentation

**Project:** Autonomous Statistical Analysis Agent  
**Version:** 1.0  
**Date:** December 2024

---

## 1. Intended Use-Cases, Operational Domain, and Real-World Application Scenarios

### 1.1 System Overview

The Autonomous Statistical Agent is a fully automated machine learning system designed to perform end-to-end statistical analysis on tabular datasets with zero manual intervention. The system accepts CSV file uploads and autonomously executes a complete data science workflow, from data preprocessing through model training to statistical evaluation, generating academic-grade reports compliant with university course rubrics.

### 1.2 Intended Use-Cases

#### Primary Use-Case: Academic Statistical Analysis
- **Target Users:** University students, researchers, and data science practitioners requiring rapid statistical analysis for academic projects
- **Scenario:** A student needs to complete a computational science final project requiring:
  - Autonomous preprocessing decisions with justifications (Part 3)
  - Baseline vs main model comparison (Part 4)
  - Statistical evaluation with 95% confidence intervals (Part 5)
  - Functional demonstration interface (Part 6)
- **Workflow Integration:** Upload CSV → Click "Run Autonomous Analysis" → Receive complete rubric-compliant report in 30-60 seconds

#### Secondary Use-Cases

**1. Rapid Prototyping for Data Scientists**
- Quick baseline analysis of new datasets
- Automated preprocessing pipeline testing
- Model performance benchmarking

**2. Educational Tool for Statistics Courses**
- Demonstrates complete statistical analysis workflow
- Shows autonomous decision-making in data science
- Provides template for academic report writing

**3. Research Data Analysis**
- Initial exploratory analysis of research datasets
- Automated statistical evaluation for publications
- Confidence interval calculation for hypothesis testing

### 1.3 Operational Domain

**Domain:** Statistical Machine Learning and Data Science

**Supported Task Types:**
- **Binary Classification:** Predicting categorical outcomes (e.g., disease diagnosis, customer churn)
- **Multiclass Classification:** Predicting multiple classes (e.g., image classification, sentiment analysis)
- **Regression:** Predicting continuous values (e.g., house prices, temperature forecasting)

**Data Characteristics:**
- **Format:** CSV files with tabular structure
- **Size:** Optimized for datasets with 100-10,000 samples
- **Features:** Supports both numeric and categorical features
- **Missing Values:** Automatically handles missing data up to 50% per column
- **Target Detection:** Auto-detects target column or accepts manual specification

### 1.4 Real-World Application Scenarios

#### Scenario 1: Medical Diagnosis Dataset
- **Dataset:** Heart disease prediction (303 samples, 14 features)
- **Problem:** Predict presence of heart disease from patient characteristics
- **Agent Actions:**
  - Detects binary classification task
  - Applies 80/20 split (small dataset)
  - Uses stratified sampling (class imbalance detected)
  - Trains DummyClassifier baseline (54% accuracy)
  - Trains RandomForestClassifier (83% accuracy)
  - Calculates 95% CI: [78%, 88%]
  - Generates complete report with justifications

#### Scenario 2: Customer Analytics
- **Dataset:** Customer churn prediction (1000+ samples)
- **Problem:** Predict customer retention
- **Agent Actions:**
  - Applies 75/25 split (larger dataset)
  - Handles missing categorical values with mode imputation
  - Encodes categorical features (one-hot for low cardinality)
  - Compares baseline vs main model performance
  - Provides feature importance ranking

#### Scenario 3: Academic Research
- **Dataset:** Experimental results with continuous target
- **Problem:** Predict experimental outcomes
- **Agent Actions:**
  - Detects regression task
  - Trains DummyRegressor baseline (mean predictor)
  - Trains RandomForestRegressor
  - Calculates RMSE, MAE, R² with confidence intervals
  - Generates statistical evaluation report

### 1.5 Target Users

**Primary Users:**
1. **University Students:** Completing computational science or statistics coursework requiring autonomous analysis demonstration
2. **Data Science Students:** Learning complete ML pipeline workflows
3. **Researchers:** Needing rapid statistical analysis of experimental data

**Secondary Users:**
1. **Data Analysts:** Quick exploratory analysis of new datasets
2. **ML Practitioners:** Baseline model comparison and preprocessing validation
3. **Educators:** Teaching statistical analysis methodologies

### 1.6 Deployment Environments

**Local Deployment:**
- **Platform:** Windows, macOS, Linux
- **Requirements:** Python 3.10+, Ollama runtime, 4GB+ RAM
- **Access:** Web browser (localhost:8501)
- **Network:** Local only (Ollama API on localhost:11434)

**Cloud Deployment (Future):**
- Streamlit Cloud, Heroku, AWS EC2
- Requires Ollama service or alternative LLM API
- Public or private access depending on configuration

### 1.7 Problems It Solves

**Problem 1: Manual Statistical Analysis is Time-Consuming**
- **Solution:** Complete analysis in 30-60 seconds vs hours of manual work
- **Impact:** Enables rapid iteration and exploration

**Problem 2: Inconsistent Preprocessing Decisions**
- **Solution:** Automated, rule-based decision-making with statistical justification
- **Impact:** Ensures best practices are always followed

**Problem 3: Lack of Statistical Rigor in ML Reports**
- **Solution:** Automatic calculation of 95% confidence intervals via bootstrap
- **Impact:** Provides robust statistical evaluation beyond point estimates

**Problem 4: Academic Rubric Compliance**
- **Solution:** Structured report generation matching course requirements
- **Impact:** Guarantees all rubric components are included

**Problem 5: Limited ML Expertise Required**
- **Solution:** Zero-configuration autonomous operation
- **Impact:** Makes advanced statistical analysis accessible to non-experts

### 1.8 Workflow Integration

**Complete Workflow:**
```
User Uploads CSV
    ↓
Agent Analyzes Dataset Structure
    ↓
Agent Makes Preprocessing Decisions (Python)
    ↓
Agent Generates Justifications (LLM)
    ↓
Agent Executes Preprocessing
    ↓
Agent Trains Baseline Model
    ↓
Agent Trains Main Model
    ↓
Agent Calculates 95% Confidence Intervals
    ↓
Agent Generates Structured Report
    ↓
User Downloads Report (TXT)
```

**Integration Points:**
- **Input:** CSV file upload via Streamlit UI
- **Processing:** Autonomous agent pipeline (8 phases)
- **Output:** Structured markdown report with all rubric sections
- **External Systems:** Ollama LLM API (optional, has fallbacks)

### 1.9 Dependencies and External Systems

**Core Dependencies:**
- **Python Libraries:** pandas, numpy, scikit-learn, scipy, streamlit, requests
- **ML Framework:** scikit-learn (models, metrics, preprocessing)
- **Statistical Library:** scipy (statistical functions)
- **Data Processing:** pandas (DataFrame operations)

**External Systems:**
- **Ollama LLM Service:** Local LLM inference for justification generation
  - **Model:** Fine-tuned `stats-agent:latest` (Qwen2.5-Coder-7B-Instruct)
  - **API:** HTTP REST API on localhost:11434
  - **Purpose:** Natural language justification generation
  - **Fallback:** Template-based justifications if unavailable

**System Requirements:**
- Python 3.10+
- 4GB+ RAM (for model inference and data processing)
- Ollama runtime (for LLM justifications, optional)

---

## 2. Unique Qualities, Features, and Differentiators

### 2.1 Hybrid Architecture: Deterministic Decisions + LLM Explanations

**Novel Approach:** The system uniquely combines deterministic Python decision-making with LLM-generated natural language justifications, creating a hybrid architecture that ensures reliability while providing human-readable explanations.

**Technical Implementation:**
- **Python Layer:** Makes all preprocessing and modeling decisions using rule-based logic
- **LLM Layer:** Generates academic-style justifications explaining Python's decisions
- **Separation:** Clear boundary between decision-making (Python) and explanation (LLM)

**Advantages:**
1. **Reliability:** Python decisions are deterministic, testable, and reproducible
2. **Explainability:** LLM provides natural language explanations for non-technical users
3. **Speed:** Single LLM call per decision type (not iterative tool-calling)
4. **Robustness:** System works even if LLM is unavailable (template fallbacks)

**Comparison to Conventional Solutions:**
- **Traditional AutoML:** Provides decisions but lacks detailed justifications
- **LLM-Only Systems:** May make inconsistent decisions, slower, less reliable
- **This System:** Combines best of both - reliable decisions + human explanations

### 2.2 Fully Autonomous One-Click Analysis

**Feature:** Complete end-to-end analysis in a single button click with zero configuration required.

**Workflow:**
1. User uploads CSV
2. User clicks "Run Autonomous Analysis"
3. System completes all 8 phases automatically
4. User receives complete report

**Differentiators:**
- **No Manual Configuration:** Unlike AutoML tools requiring parameter tuning
- **No Code Writing:** Unlike Jupyter notebook workflows
- **No Decision Making:** Unlike interactive analysis tools requiring user choices
- **Complete Pipeline:** Unlike tools that only handle preprocessing OR modeling

**Technical Implementation:**
- Automatic target column detection (checks common names, defaults to last column)
- Automatic task type detection (classification vs regression)
- Automatic preprocessing strategy selection based on data characteristics
- Automatic model selection (RandomForest for both classification and regression)

### 2.3 Statistical Rigor with Bootstrap Confidence Intervals

**Feature:** Automatic calculation of 95% confidence intervals using bootstrap resampling (1000 iterations) for all evaluation metrics.

**Technical Details:**
- **Method:** Bootstrap resampling with replacement
- **Iterations:** 1000 (configurable)
- **Confidence Level:** 95% (2.5th and 97.5th percentiles)
- **Metrics:** Accuracy, Precision, Recall, F1 (classification); RMSE, MAE, R² (regression)

**Algorithm:**
```python
for iteration in range(1000):
    # Resample test set with replacement
    indices = random.randint(0, n, n)
    X_boot = X_test[indices]
    y_boot = y_test[indices]
    
    # Calculate metric on bootstrap sample
    y_pred = model.predict(X_boot)
    metric_value = calculate_metric(y_boot, y_pred)
    metrics.append(metric_value)

# Calculate confidence interval
CI_lower = percentile(metrics, 2.5th)
CI_upper = percentile(metrics, 97.5th)
```

**Advantages:**
- Provides uncertainty quantification beyond point estimates
- Non-parametric method (no distribution assumptions)
- Robust to small sample sizes
- Standard practice in academic statistical analysis

**Comparison:**
- **Most ML Tools:** Only provide point estimates (e.g., "83% accuracy")
- **This System:** Provides confidence intervals (e.g., "83% [78%, 88%]")
- **Impact:** Enables proper statistical interpretation and hypothesis testing

### 2.4 Intelligent Preprocessing Decision-Making

**Feature:** Rule-based preprocessing decisions that adapt to dataset characteristics.

**Decision Rules:**

**1. Train/Test Split Ratio:**
- **Rule:** If n_samples < 1000 → 80/20 split, else → 75/25 split
- **Rationale:** Small datasets need more training data; larger datasets can afford larger test sets

**2. Stratification:**
- **Rule:** If classification task AND imbalance_ratio > 1.5 → Use stratified sampling
- **Rationale:** Maintains class proportions in train/test sets for imbalanced data

**3. Missing Value Imputation:**
- **Numeric:** If |skewness| > 1 → median, else → mean
- **Categorical:** Always mode (most frequent)
- **Rationale:** Median robust to outliers in skewed distributions

**4. Categorical Encoding:**
- **Rule:** If cardinality < 10 → one-hot encoding, else → label encoding
- **Rationale:** One-hot preserves information for low cardinality; label encoding prevents feature explosion for high cardinality

**5. Column Dropping:**
- **Rule:** If missing_percentage > 50% → drop column
- **Rationale:** Columns with >50% missing are unreliable for modeling

**Advantages:**
- **Adaptive:** Decisions change based on data characteristics
- **Justified:** Each decision has statistical reasoning
- **Transparent:** All decisions are explained in the report

### 2.5 Baseline Model Comparison

**Feature:** Automatic training and comparison of baseline models before main model.

**Implementation:**
- **Classification:** DummyClassifier (most frequent class)
- **Regression:** DummyRegressor (mean value)
- **Purpose:** Establishes minimum performance threshold

**Metrics Calculated:**
- **Improvement:** Absolute and relative improvement over baseline
- **Comparison Table:** Side-by-side baseline vs main model metrics
- **Interpretation:** Statistical significance of improvement

**Advantages:**
- **Context:** Provides baseline for evaluating main model performance
- **Validation:** Ensures main model actually improves over naive baseline
- **Academic Standard:** Required in most statistical analysis rubrics

### 2.6 Rubric-Compliant Report Generation

**Feature:** Structured report generation matching academic course requirements.

**Report Structure:**
```
Part 3 - Data Preprocessing
  - Dataset Summary
  - Train/Test Split Justification
  - Missing Value Handling
  - Feature Encoding Decisions

Part 4 - Model Development
  - Baseline Model Results
  - Main Model Results
  - Performance Comparison

Part 5 - Statistical Evaluation
  - 95% Confidence Intervals
  - Feature Importance
  - Statistical Interpretation
```

**Features:**
- **Structured Format:** Clear sections matching rubric parts
- **Complete Coverage:** All rubric requirements automatically included
- **Academic Tone:** Professional, scientific writing style
- **Downloadable:** TXT format for submission

**Advantages:**
- **Compliance:** Guarantees all rubric components are present
- **Time-Saving:** No manual report writing required
- **Consistency:** Standardized format across all analyses

### 2.7 Fine-Tuned LLM for Domain-Specific Justifications

**Feature:** Uses fine-tuned language model specifically trained for statistical analysis justifications.

**Technical Details:**
- **Base Model:** Qwen2.5-Coder-7B-Instruct
- **Fine-Tuning:** LoRA/QLoRA on statistical reasoning dataset
- **Training Data:** 50 examples covering preprocessing, baselines, confidence intervals
- **Deployment:** Ollama GGUF format for local inference

**Advantages:**
- **Domain Expertise:** Model understands statistical terminology
- **Academic Tone:** Generates professional, rubric-appropriate explanations
- **Context-Aware:** Incorporates dataset statistics into justifications
- **Efficiency:** Single fine-tuned model vs multiple specialized models

### 2.8 Production-Level Architecture

**Feature:** Clean, modular codebase with separation of concerns.

**Architecture:**
```
stat-mind/
├── app.py                 # Streamlit UI (presentation layer)
├── config.py              # Configuration constants
├── src/
│   ├── agent/
│   │   └── agent_core.py  # Core analysis logic (business layer)
│   └── utils/
│       └── llm_client.py  # LLM integration (service layer)
```

**Design Principles:**
- **Separation of Concerns:** UI, business logic, and services separated
- **Modularity:** Each component has single responsibility
- **Testability:** Core logic can be tested independently
- **Maintainability:** Clear structure for future enhancements

**Advantages:**
- **Scalability:** Easy to add new features or models
- **Maintainability:** Clear code organization
- **Testability:** Unit testing possible for each component
- **Professional:** Production-ready code structure

### 2.9 Performance Optimizations

**Optimizations:**
1. **Parallel Processing:** RandomForest uses `n_jobs=-1` for multi-core training
2. **Efficient Data Structures:** pandas DataFrames for vectorized operations
3. **Bootstrap Limiting:** 1000 iterations (sufficient for 95% CI, configurable)
4. **Model Selection:** RandomForest chosen for speed (faster than XGBoost for small datasets)
5. **LLM Caching:** Connection status cached to avoid repeated checks

**Performance Characteristics:**
- **Analysis Time:** 30-60 seconds for typical datasets (100-1000 samples)
- **Memory Usage:** ~2-4GB (depends on dataset size and Ollama model)
- **Scalability:** Handles datasets up to 10,000 samples efficiently

### 2.10 Robust Error Handling

**Features:**
- **LLM Fallback:** Template-based justifications if Ollama unavailable
- **Data Validation:** Handles missing columns, empty DataFrames gracefully
- **Type Checking:** Validates data types before processing
- **Graceful Degradation:** System continues even if LLM fails

**Advantages:**
- **Reliability:** System works in various failure scenarios
- **User Experience:** Clear error messages, no crashes
- **Flexibility:** Can operate with or without LLM

---

## 3. System Purpose, Objectives, and Success Criteria

### 3.1 Overarching Purpose

The Autonomous Statistical Agent is designed to democratize advanced statistical analysis by providing a fully automated system that performs complete machine learning workflows without requiring expertise in data science, statistics, or programming. The system bridges the gap between complex statistical methodologies and accessible, user-friendly interfaces, enabling users to obtain rigorous statistical analysis results through a simple one-click operation.

**Core Mission:** To make professional-grade statistical analysis accessible, fast, and reliable for users ranging from students to researchers, while maintaining the rigor and completeness required for academic and research applications.

### 3.2 Core Problem Addressed

**Primary Problem:** Statistical analysis and machine learning workflows are traditionally time-consuming, require extensive domain expertise, and involve numerous manual decisions that can introduce inconsistency and error. Students, researchers, and practitioners often spend hours or days on:
- Data preprocessing decisions (imputation strategies, encoding methods, split ratios)
- Model selection and training
- Statistical evaluation and confidence interval calculation
- Report generation and documentation

**Secondary Problems:**
1. **Inconsistency:** Different analysts may make different preprocessing decisions for the same dataset
2. **Lack of Rigor:** Many analyses omit confidence intervals and baseline comparisons
3. **Time Constraints:** Manual analysis is too slow for rapid prototyping
4. **Expertise Barrier:** Requires knowledge of statistics, ML, and programming
5. **Rubric Compliance:** Academic projects require specific report structures that are easy to miss

### 3.3 Specific Objectives

#### Objective 1: Complete Automation
- **Goal:** Zero manual intervention required after CSV upload
- **Success Metric:** User can obtain complete analysis report with single button click
- **Implementation:** 8-phase autonomous pipeline covering all analysis steps

#### Objective 2: Statistical Rigor
- **Goal:** Provide statistically rigorous evaluation with confidence intervals
- **Success Metric:** All metrics include 95% confidence intervals via bootstrap
- **Implementation:** 1000-iteration bootstrap resampling for all evaluation metrics

#### Objective 3: Rubric Compliance
- **Goal:** Generate reports matching academic course requirements
- **Success Metric:** Report includes all required sections (Parts 3, 4, 5)
- **Implementation:** Structured report generation with checklist verification

#### Objective 4: Explainability
- **Goal:** Provide clear justifications for all preprocessing decisions
- **Success Metric:** Every decision includes natural language explanation
- **Implementation:** LLM-generated justifications with dataset context

#### Objective 5: Performance
- **Goal:** Complete analysis in under 60 seconds for typical datasets
- **Success Metric:** Analysis completes in 30-60 seconds for datasets < 1000 samples
- **Implementation:** Optimized algorithms, parallel processing, efficient data structures

#### Objective 6: Reliability
- **Goal:** System works consistently across different datasets and scenarios
- **Success Metric:** Handles common edge cases (missing values, mixed types, etc.)
- **Implementation:** Robust error handling, data validation, fallback mechanisms

### 3.4 Success Evaluation Criteria

#### Quantitative Metrics

**1. Analysis Completion Rate**
- **Target:** 95%+ of valid CSV uploads complete successfully
- **Measurement:** Number of successful analyses / total attempts
- **Current Status:** System handles common CSV formats and edge cases

**2. Report Completeness**
- **Target:** 100% of reports include all rubric sections
- **Measurement:** Automated checklist verification
- **Current Status:** All reports include Parts 3, 4, 5 with all required components

**3. Analysis Speed**
- **Target:** < 60 seconds for datasets < 1000 samples
- **Measurement:** Time from button click to report generation
- **Current Status:** Typically 30-60 seconds depending on dataset size and LLM response time

**4. Statistical Accuracy**
- **Target:** Confidence intervals calculated correctly (validated against manual calculations)
- **Measurement:** Comparison with known statistical results
- **Current Status:** Bootstrap implementation matches standard statistical methods

#### Qualitative Metrics

**1. User Experience**
- **Target:** Intuitive interface requiring minimal learning
- **Measurement:** User feedback, ease of use surveys
- **Indicators:** Single-button operation, clear progress indicators, structured output

**2. Report Quality**
- **Target:** Academic-grade reports suitable for submission
- **Measurement:** Rubric compliance, professional tone, completeness
- **Indicators:** Structured format, proper justifications, statistical rigor

**3. Explainability**
- **Target:** Justifications are clear and reference dataset characteristics
- **Measurement:** Human evaluation of justification quality
- **Indicators:** Context-aware explanations, academic tone, statistical reasoning

### 3.5 Long-Term Goals

#### Short-Term (Current Implementation)
- ✅ Complete autonomous analysis pipeline
- ✅ Rubric-compliant report generation
- ✅ Statistical evaluation with confidence intervals
- ✅ User-friendly Streamlit interface

#### Medium-Term (Future Enhancements)
- **Multi-Model Support:** Add XGBoost, Neural Networks as alternatives
- **Hyperparameter Tuning:** Automatic hyperparameter optimization
- **Cross-Validation:** K-fold cross-validation option
- **Visualization:** Automatic generation of plots and charts
- **Export Formats:** PDF, HTML report formats in addition to TXT

#### Long-Term (Vision)
- **Cloud Deployment:** Web-based service accessible without local installation
- **Multi-Task Support:** Time series analysis, clustering, unsupervised learning
- **Collaborative Features:** Share analyses, compare results across datasets
- **Educational Mode:** Step-by-step explanations of each decision
- **API Integration:** Programmatic access for integration with other tools

### 3.6 Major Subsystem Contributions

#### Subsystem 1: Dataset Analysis Module
**Purpose:** Understand dataset structure and characteristics  
**Contribution:** Provides foundation for all subsequent decisions
- Identifies task type (classification/regression)
- Detects data quality issues (missing values, data types)
- Calculates statistical properties (skewness, class distribution)
- **Impact:** Enables adaptive preprocessing and model selection

#### Subsystem 2: Preprocessing Decision Engine
**Purpose:** Make intelligent preprocessing decisions  
**Contribution:** Ensures optimal data preparation
- Determines train/test split ratio based on dataset size
- Selects imputation strategies based on data distribution
- Chooses encoding methods based on feature cardinality
- **Impact:** Maximizes model performance through appropriate preprocessing

#### Subsystem 3: LLM Justification Generator
**Purpose:** Generate human-readable explanations  
**Contribution:** Provides transparency and academic compliance
- Creates natural language justifications for each decision
- Incorporates dataset statistics into explanations
- Maintains academic/professional tone
- **Impact:** Makes system decisions understandable and rubric-compliant

#### Subsystem 4: Model Training Pipeline
**Purpose:** Train and evaluate machine learning models  
**Contribution:** Produces predictive models and performance metrics
- Trains baseline models for comparison
- Trains main models (RandomForest) for prediction
- Calculates comprehensive evaluation metrics
- **Impact:** Provides the core predictive capability

#### Subsystem 5: Statistical Evaluation Engine
**Purpose:** Provide rigorous statistical assessment  
**Contribution:** Ensures statistical validity of results
- Calculates 95% confidence intervals via bootstrap
- Computes feature importance rankings
- Provides statistical interpretation
- **Impact:** Enables proper statistical inference and hypothesis testing

#### Subsystem 6: Report Generation System
**Purpose:** Create structured, comprehensive reports  
**Contribution:** Delivers final output in required format
- Structures report according to rubric requirements
- Combines Python results with LLM justifications
- Formats output for academic submission
- **Impact:** Provides complete, submission-ready documentation

#### Subsystem 7: User Interface Layer
**Purpose:** Provide accessible interaction point  
**Contribution:** Makes system usable by non-technical users
- Handles file uploads and data preview
- Displays progress and results
- Enables report download
- **Impact:** Lowers barrier to entry, enables widespread adoption

### 3.7 System Integration and Cohesion

All subsystems work together in a coordinated 8-phase pipeline:

1. **Dataset Analysis** → Informs preprocessing decisions
2. **Preprocessing Decisions** → Guides preprocessing execution
3. **Justification Generation** → Explains decisions for transparency
4. **Preprocessing Execution** → Prepares data for modeling
5. **Baseline Training** → Establishes performance baseline
6. **Main Model Training** → Creates predictive model
7. **Statistical Evaluation** → Validates model performance
8. **Report Generation** → Synthesizes all results

Each phase depends on previous phases and contributes to the final objective: a complete, rigorous, rubric-compliant statistical analysis report.

---

## Conclusion

The Autonomous Statistical Agent represents a novel approach to automated statistical analysis, combining the reliability of deterministic decision-making with the explainability of natural language generation. By addressing the core problems of time consumption, inconsistency, and expertise requirements, the system makes advanced statistical analysis accessible to a broad range of users while maintaining the rigor required for academic and research applications.

The system's unique hybrid architecture, statistical rigor, and complete automation differentiate it from existing solutions, positioning it as a valuable tool for students, researchers, and practitioners who need rapid, reliable, and rigorous statistical analysis.

---

**Document Version:** 1.0  
**Last Updated:** December 2024  
**Author:** Autonomous Statistical Agent Development Team
