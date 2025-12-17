# Complete Project Documentation: Stat-Mind

## 1. Project Overview

**Project Name:** Stat-Mind (Autonomous Statistical Agent)

**Original Purpose/Goal:**
Create an autonomous statistical analysis agent that can analyze CSV datasets and generate comprehensive statistical reports with minimal user intervention. The agent uses Python for all analytical decisions and an LLM (via Ollama) for generating natural language justifications.

**Current Purpose/Goal (if changed):**
The project has evolved to become a rubric-compliant statistical analysis platform that fulfills academic requirements for a Computational Science final project. It now includes:
- Multiple baseline and main models
- Train/Val/Test splits
- Feature engineering
- Bias and robustness evaluation
- Comprehensive visualizations
- ANOVA and PCA analysis

**Target Users/Audience:**
- Data science students completing coursework
- Researchers needing quick statistical analysis
- Anyone wanting automated statistical reports from CSV data

**Project Type:** Web Application (Streamlit-based)

---

## 2. Technical Stack

**Programming Languages:**
- Python 3.11+

**Frameworks & Libraries:**
- **Web Framework:** Streamlit >= 1.28.0
- **Data Processing:** Pandas >= 2.0.0, NumPy >= 1.24.0
- **Machine Learning:** Scikit-learn >= 1.5.0, XGBoost >= 2.0.0
- **Statistical Analysis:** SciPy >= 1.11.0
- **Visualization:** Matplotlib >= 3.8.0, Seaborn >= 0.13.0
- **HTTP Client:** Requests >= 2.31.0
- **Utilities:** python-dateutil >= 2.8.0

**Database(s):**
- None (file-based, CSV input)

**Infrastructure/Hosting:**
- Local deployment (Streamlit)
- Ollama for local LLM inference

**Development Tools:**
- VS Code / Cursor IDE
- Python virtual environment (.venv)
- OpenSpec for change management

**Version Control:**
- Git (local repository)

---

## 3. Project Timeline & Evolution

**Original Start Date:** December 2024

**Major Milestones:**

- **Version 1.0:** Initial implementation
  - Basic autonomous agent with DummyClassifier/Regressor baseline
  - RandomForest as single main model
  - Simple train/test split (no validation set)
  - LLM-generated justifications for preprocessing decisions
  - Basic Streamlit UI

- **Version 2.0:** Current version (December 8, 2024)
  - Multiple baseline models (Dummy, Linear/Logistic Regression, Decision Tree)
  - Multiple main models (RandomForest, XGBoost, optional GradientBoosting)
  - Train/Val/Test split with adaptive ratios
  - Feature engineering (scaling, skewness transformation)
  - ANOVA and PCA statistical analysis
  - Bias analysis (per-class metrics, class imbalance detection)
  - Robustness evaluation (stability checks, noise injection)
  - Comprehensive visualizations
  - Model comparison tables
  - Chat assistant for Q&A about analysis
  - Extended rubric compliance checklist

**Key Decision Points:**

1. **Architecture Decision:** Python makes ALL analytical decisions; LLM ONLY generates justifications
   - Why: Ensures deterministic, reliable results; LLMs can hallucinate numbers

2. **Model Registry Pattern:** Centralized model factory instead of inline model creation
   - Why: Cleaner code, easier to add new models, better separation of concerns

3. **3-Way Split:** Added validation set for proper model selection
   - Why: Required by rubric; prevents overfitting during model selection

---

## 4. Current Project Structure

**Main Components/Modules:**

1. **app.py** - Streamlit web interface, handles UI rendering and user interaction
2. **config.py** - Centralized configuration for all settings
3. **src/agent/agent_core.py** - Main AutonomousAgent class, orchestrates entire analysis pipeline
4. **src/utils/llm_client.py** - Ollama API client for LLM communication
5. **src/models/** - Model infrastructure
   - baseline_models.py - Baseline model classes
   - advanced_models.py - Main model classes (RF, XGBoost, GradientBoosting)
   - analysis_models.py - ANOVA and PCA analysis classes
   - model_registry.py - Factory pattern for model instantiation
6. **src/preprocessing/feature_engineering.py** - Feature scaling and transformation
7. **src/evaluation/** - Evaluation modules
   - bias_analysis.py - Per-class metrics, imbalance detection
   - robustness_tests.py - Stability and noise injection tests
   - visualization.py - Plot generation

**File/Folder Structure:**

```
/stat-mind
  /src
    /agent
      __init__.py
      agent_core.py          # Main analysis orchestrator
    /models
      __init__.py
      baseline_models.py     # Dummy, Linear, Logistic, DecisionTree
      advanced_models.py     # RandomForest, GradientBoosting, XGBoost
      analysis_models.py     # ANOVA, PCA
      model_registry.py      # Model factory
    /preprocessing
      __init__.py
      feature_engineering.py # Scaling, skewness transforms
    /evaluation
      __init__.py
      bias_analysis.py       # Per-class metrics
      robustness_tests.py    # Stability checks
      visualization.py       # Plot generation
    /utils
      __init__.py
      llm_client.py          # Ollama API client
  /openspec
    /changes
      /expand-statistical-capabilities
        proposal.md
        design.md
        tasks.md
  /csv                       # Sample datasets
  /data/samples              # Additional sample data
  /docs                      # Documentation
  /agentic-tuned             # Fine-tuned LLM files
  app.py                     # Streamlit entry point
  config.py                  # Configuration
  requirements.txt           # Dependencies
  AGENTS.md                  # OpenSpec instructions
```

**Key Files & Their Purpose:**

| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI, handles file upload, displays results, chat interface |
| `config.py` | All configuration constants (model settings, thresholds, etc.) |
| `agent_core.py` | AutonomousAgent class - main analysis pipeline (12 phases) |
| `llm_client.py` | OllamaClient for LLM API calls, fallback templates |
| `model_registry.py` | Factory pattern for creating model instances |
| `baseline_models.py` | BaseModel class + 4 baseline implementations |
| `advanced_models.py` | RandomForest, GradientBoosting, XGBoost models |
| `analysis_models.py` | ANOVAAnalysis, PCAAnalysis classes |
| `feature_engineering.py` | FeatureEngineer for scaling/transforms |
| `bias_analysis.py` | BiasAnalyzer for per-class metrics |
| `robustness_tests.py` | RobustnessAnalyzer for stability checks |
| `visualization.py` | Visualizer for all plot generation |

---

## 5. All Changes Made

### Architecture Changes

**Before:**
```
app.py
  └── agent_core.py (monolithic)
       ├── _train_baseline() → Single DummyClassifier/Regressor
       ├── _train_main_model() → Single RandomForest
       └── _calculate_confidence_intervals()
```

**After:**
```
app.py (enhanced UI)
  └── agent_core.py (orchestrator)
       ├── _analyze_dataset()
       ├── _make_preprocessing_decisions()
       ├── _execute_preprocessing()
       │    └── feature_engineering.py
       ├── _train_baselines() → model_registry.py
       │    └── baseline_models.py (4 models)
       ├── _train_main_models() → model_registry.py
       │    └── advanced_models.py (3 models)
       ├── _run_analysis_models()
       │    └── analysis_models.py (ANOVA, PCA)
       ├── _evaluate_bias()
       │    └── bias_analysis.py
       ├── _evaluate_robustness()
       │    └── robustness_tests.py
       ├── _calculate_confidence_intervals()
       ├── _generate_visualizations()
       │    └── visualization.py
       └── _generate_report()
```

**Reason:** 
- Original code was monolithic with limited model support
- Rubric required multiple baselines, main models, bias analysis, robustness evaluation
- Modular structure improves maintainability and testability

### Feature Additions

#### 1. Multiple Baseline Models
- **What it does:** Trains 3 baseline models (Dummy, Linear/Logistic Regression, Decision Tree)
- **Why added:** Rubric requirement for multiple baselines
- **Date added:** December 8, 2024
- **Implementation:** Created `baseline_models.py` with `BaseModel` class and 4 subclasses

#### 2. Multiple Main Models
- **What it does:** Trains RandomForest and XGBoost (optionally GradientBoosting)
- **Why added:** Rubric requirement for RF/XGBoost models
- **Date added:** December 8, 2024
- **Implementation:** Created `advanced_models.py` with XGBoost integration (with sklearn fallback)

#### 3. Train/Val/Test Split
- **What it does:** 3-way data split with adaptive ratios based on dataset size
- **Why added:** Rubric requirement for proper validation
- **Date added:** December 8, 2024
- **Implementation:** Modified `_execute_preprocessing()` for sequential splitting

| Dataset Size | Train | Val | Test |
|--------------|-------|-----|------|
| < 500 | 80% | 10% | 10% |
| 500-1000 | 75% | 15% | 10% |
| > 1000 | 70% | 15% | 15% |

#### 4. Feature Engineering
- **What it does:** StandardScaler for numeric features, skewness transformation (log1p/sqrt)
- **Why added:** Rubric requirement for feature engineering beyond encoding
- **Date added:** December 8, 2024
- **Implementation:** Created `feature_engineering.py` with `FeatureEngineer` class

#### 5. ANOVA Analysis
- **What it does:** One-way ANOVA to rank feature importance by F-statistic
- **Why added:** Rubric requirement for statistical significance testing
- **Date added:** December 8, 2024
- **Implementation:** Created `ANOVAAnalysis` class using scipy.stats.f_oneway

#### 6. PCA Analysis
- **What it does:** Principal Component Analysis for dimensionality analysis
- **Why added:** Rubric requirement for PCA
- **Date added:** December 8, 2024
- **Implementation:** Created `PCAAnalysis` class using sklearn.decomposition.PCA

#### 7. Bias Analysis
- **What it does:** Per-class metrics (precision, recall, F1), class imbalance detection, performance gap analysis
- **Why added:** Rubric requirement for bias/fairness evaluation
- **Date added:** December 8, 2024
- **Implementation:** Created `BiasAnalyzer` class with configurable thresholds

#### 8. Robustness Evaluation
- **What it does:** Train/val/test metric stability, noise injection testing
- **Why added:** Rubric requirement for robustness evaluation
- **Date added:** December 8, 2024
- **Implementation:** Created `RobustnessAnalyzer` class

#### 9. Visualizations
- **What it does:** Class distribution, feature importance, correlation matrix, model comparison, confusion matrix, scatter plots
- **Why added:** Improve report quality and data understanding
- **Date added:** December 8, 2024
- **Implementation:** Created `Visualizer` class with 8 plot methods

#### 10. Model Registry
- **What it does:** Factory pattern for model instantiation based on task type
- **Why added:** Clean architecture, easy model addition
- **Date added:** December 8, 2024
- **Implementation:** `ModelRegistry` class with catalogs and factory methods

#### 11. Chat Assistant
- **What it does:** Interactive Q&A about analysis results using LLM
- **Why added:** Improve user experience, answer follow-up questions
- **Date added:** Earlier in development
- **Implementation:** `answer_question()` method in `llm_client.py`, chat tab in UI

### Features Removed/Deprecated

None - all original features preserved and enhanced.

### Refactoring & Code Changes

| Area | Change | Reason |
|------|--------|--------|
| `_train_baseline()` | Renamed to `_train_baselines()`, now loops through registry | Support multiple baselines |
| `_train_main_model()` | Renamed to `_train_main_models()`, now loops through registry | Support multiple main models |
| `PreprocessingDecisions` | Added `train_ratio`, `val_ratio`, `test_ratio`, `feature_engineering_*` fields | Support 3-way split and FE |
| `ModelResults` | Added `val_accuracy`, `val_f1`, `val_rmse`, `val_r2` fields | Store validation metrics |
| Progress phases | Expanded from 8 to 12 phases | New analysis steps added |
| Report generation | Added sections for all baselines, all main models, ANOVA/PCA, bias, robustness | Comprehensive reporting |

### UI/UX Changes

| Change | Description |
|--------|-------------|
| Added "Model Comparison" tab | Tables showing all baseline and main model metrics |
| Added "Visualizations" tab | Displays generated plots |
| Enhanced "Evaluation" tab | Now includes bias analysis and robustness results |
| Enhanced "Preprocessing" tab | Shows feature engineering summary |
| Extended rubric checklist | 14 items instead of 8 |
| Model comparison tables | Highlight best model with [BEST] marker |

### Performance Optimizations

| Optimization | How | Result |
|--------------|-----|--------|
| Adaptive hyperparameters | Adjust max_depth, min_samples based on dataset size | Better performance on small datasets |
| XGBoost fallback | Use sklearn GradientBoosting if XGBoost unavailable | Graceful degradation |
| Visualization downsampling | Max 1000 points for scatter plots | Faster rendering |
| Sequential model training | Train fastest models first | Better user feedback |

### Bug Fixes & Issues Resolved

| Issue | Fix |
|-------|-----|
| Inconsistent justification headings | Added `normalize_justification_text()` to convert markdown headings to bold |
| Low confidence interval metrics | Added bias correction, handle single-class bootstrap samples |
| Bootstrap CI variance | Set random seed, added fallback for insufficient samples |

### Third-party Integration Changes

| Change | Service | Reason |
|--------|---------|--------|
| Added | XGBoost | Rubric requirement for XGBoost model |
| Added | Matplotlib/Seaborn | Visualization generation |
| Unchanged | Ollama API | LLM justification generation |

---

## 6. Current Functionality

**What the project does now (step-by-step):**

1. User uploads CSV file via Streamlit interface
2. User selects target column (or auto-detect)
3. User clicks "Run Autonomous Analysis"
4. **Phase 1:** Analyze dataset (samples, features, task type, missing values)
5. **Phase 2:** Make preprocessing decisions (split ratios, stratification, imputation, encoding)
6. **Phase 3:** Generate LLM justifications for decisions
7. **Phase 4:** Execute preprocessing (encoding, imputation, feature engineering, 3-way split)
8. **Phase 5:** Train 3 baseline models, select best
9. **Phase 6:** Train 2-3 main models, select best based on validation metrics
10. **Phase 7:** Run ANOVA and PCA analysis
11. **Phase 8:** Evaluate model bias (per-class metrics, imbalance)
12. **Phase 9:** Evaluate robustness (stability, noise injection)
13. **Phase 10:** Calculate 95% confidence intervals (bootstrap, 1000 iterations)
14. **Phase 11:** Generate visualizations (6+ plots)
15. **Phase 12:** Generate structured report
16. User reviews results in tabs (Preprocessing, Model Comparison, Evaluation, Visualizations, Full Report, Chat)
17. User can ask follow-up questions via chat assistant
18. User downloads report as TXT file

**Core Features (current):**

| Feature | Description |
|---------|-------------|
| Auto dataset analysis | Detect task type, target column, missing values |
| Multi-model training | 3 baselines + 2-3 main models |
| Model selection | Automatic best model selection via validation metrics |
| Feature engineering | Scaling + skewness transformation |
| Statistical analysis | ANOVA feature ranking + PCA variance analysis |
| Bias evaluation | Per-class metrics, imbalance detection |
| Robustness testing | Stability checks, noise injection |
| Confidence intervals | 95% CI via bootstrap (1000 iterations) |
| Visualizations | 6+ automated plots |
| LLM justifications | Natural language explanations for decisions |
| Chat assistant | Interactive Q&A about results |
| Rubric checklist | 14-item compliance verification |

**User Flow(s):**

**Main flow:**
1. Upload CSV -> Preview data -> Select target -> Run Analysis -> View Results -> Download Report

**Alternative flows:**
- Change target column and re-run
- Ask questions via chat assistant
- View different result tabs

---

## 7. Configuration & Environment

**Environment Variables Needed:**
None required - all configuration in `config.py`

**Configuration Files:**

| File | What it configures |
|------|-------------------|
| `config.py` | All settings (see below) |

**Key Configuration Settings:**

```python
# LLM
OLLAMA_BASE_URL = "http://localhost:11434"
MODEL_NAME = "stats-agent:latest"

# Analysis
BOOTSTRAP_ITERATIONS = 1000
CONFIDENCE_LEVEL = 0.95
RANDOM_STATE = 42

# Model Selection
BASELINE_MODELS = {'classification': ['dummy', 'logistic_regression', 'decision_tree'], ...}
MAIN_MODELS = {'classification': ['random_forest', 'xgboost'], ...}
TRAIN_GRADIENT_BOOSTING = False

# Validation Split
USE_VALIDATION_SPLIT = True
VAL_SPLIT_RATIO = 0.15
TEST_SPLIT_RATIO = 0.15

# Feature Engineering
ENABLE_FEATURE_ENGINEERING = True
ENABLE_SCALING = True
SCALING_METHOD = 'standard'

# Bias/Robustness
ENABLE_BIAS_ANALYSIS = True
ENABLE_ROBUSTNESS_TESTS = True

# Visualization
ENABLE_VISUALIZATIONS = True
```

**Different Environments:**

| Environment | Specifics |
|-------------|-----------|
| Development | Local Streamlit, local Ollama |
| Production | Same (designed for local use) |

---

## 8. Dependencies & Integrations

**External APIs/Services:**

| Service | Purpose |
|---------|---------|
| Ollama API | Local LLM inference for justification generation |

**Key Dependencies:**

| Package | Version | Purpose |
|---------|---------|---------|
| streamlit | >= 1.28.0 | Web UI framework |
| pandas | >= 2.0.0 | Data manipulation |
| numpy | >= 1.24.0 | Numerical operations |
| scikit-learn | >= 1.5.0 | ML models, preprocessing |
| xgboost | >= 2.0.0 | XGBoost model |
| scipy | >= 1.11.0 | Statistical tests (ANOVA) |
| matplotlib | >= 3.8.0 | Visualization |
| seaborn | >= 0.13.0 | Statistical plots |
| requests | >= 2.31.0 | Ollama API communication |

**Authentication/Authorization:**
- None required (local application)

---

## 9. Known Issues & Technical Debt

**Current Bugs/Issues:**

1. **Sklearn feature names warning:** During bootstrap CI calculation, numpy arrays don't preserve feature names
   - Impact: Harmless warning in console
   - Fix: Convert arrays back to DataFrame before prediction

2. **Streamlit deprecation warning:** `use_container_width` will be removed after 2025-12-31
   - Impact: Warning messages in console
   - Fix: Replace with `width='stretch'` or `width='content'`

**Technical Debt:**

1. Unit tests not implemented for new modules
2. Integration tests pending
3. Plot download buttons not implemented
4. Color coding in comparison tables not implemented
5. Progress indicator doesn't show current model being trained

**Workarounds Currently in Place:**

| Workaround | Description |
|------------|-------------|
| XGBoost fallback | If XGBoost not installed, falls back to sklearn GradientBoosting |
| LLM fallback | If Ollama unavailable, uses template-based justifications |
| Bootstrap fallback | If insufficient valid samples, uses estimated CI |

---

## 10. Future Plans (if any)

**Planned Changes:**

1. Add unit tests for all new modules
2. Add integration tests with diverse datasets
3. Fix sklearn feature names warning
4. Update Streamlit API calls (deprecation warnings)
5. Add plot download buttons
6. Implement color coding in comparison tables

**Ideas Being Considered:**

- Support for more model types (neural networks, SVMs)
- Time series analysis support
- Export to PDF/HTML report formats
- Cloud deployment option

---

## 11. Important Context & Decisions

**Why certain technologies were chosen:**

| Technology | Reason |
|------------|--------|
| Streamlit | Simple, Python-native web framework |
| Ollama | Local LLM inference, no API costs |
| Scikit-learn | Industry standard, comprehensive |
| XGBoost | High performance, rubric requirement |

**Trade-offs made:**

| Decision | Gave Up | Gained |
|----------|---------|--------|
| Local LLM (Ollama) | Cloud LLM capabilities | Privacy, no API costs |
| Modular architecture | Simplicity | Maintainability, extensibility |
| Multiple models | Speed | Robustness, comparison ability |
| Bootstrap CI | Analytical CI | Distribution-free estimation |

**Failed experiments/approaches:**

None documented - initial implementation evolved directly.

**Key learnings:**

1. LLMs should not make numerical decisions - they hallucinate
2. Validation sets are crucial for fair model comparison
3. Bias analysis reveals issues not visible in aggregate metrics
4. Modular code is worth the initial investment

---

## 12. Documentation & Resources

**Existing documentation locations:**

| Document | Location |
|----------|----------|
| This file | `PROJECT_DOCUMENTATION.md` |
| OpenSpec proposal | `openspec/changes/expand-statistical-capabilities/` |
| Agent instructions | `AGENTS.md` |

**Related resources:**

- Final Project rubric: `FINAL_PROJECT_-_Computational_Science.pdf`
- Sample datasets: `csv/` directory
- Fine-tuned model files: `agentic-tuned/`

---

## 13. Anything Else Important

**Unique challenges faced:**

1. Balancing model complexity with training speed
2. Handling class imbalance in small datasets
3. Ensuring confidence intervals are meaningful
4. Making LLM justifications consistent

**Special considerations:**

- Dataset size affects split ratios and model hyperparameters
- Classification vs regression requires different model selections
- Feature engineering must fit on train, transform on val/test (prevent data leakage)

**Domain-specific knowledge needed:**

- Statistical concepts (confidence intervals, ANOVA, PCA)
- Machine learning fundamentals (train/val/test split, overfitting)
- Classification vs regression metrics

**Quirks or non-obvious behaviors:**

1. XGBoost automatically falls back to GradientBoosting if not installed
2. Ollama unavailability triggers template-based justifications
3. Stratification only applied for classification with imbalanced classes
4. Feature engineering only applies to numeric columns
5. ANOVA only runs for classification tasks
6. Bias analysis only runs for classification tasks
7. Robustness evaluation requires 3-way split (needs validation set)

---

## Appendix: Rubric Compliance Checklist

| Requirement | Status | Implementation |
|-------------|--------|----------------|
| Dataset analyzed | YES | `_analyze_dataset()` |
| Train/Val/Test split | YES | 3-way split with adaptive ratios |
| Feature engineering | YES | StandardScaler + skewness transforms |
| Preprocessing justified | YES | LLM-generated justifications |
| Multiple baselines | YES | Dummy, Linear/Logistic, DecisionTree |
| Multiple main models | YES | RandomForest, XGBoost |
| Baseline vs Main comparison | YES | Report section + UI table |
| ANOVA/PCA analysis | YES | `_run_analysis_models()` |
| Bias analysis | YES | Per-class metrics, imbalance detection |
| Robustness evaluation | YES | Stability checks, noise injection |
| 95% Confidence intervals | YES | Bootstrap with 1000 iterations |
| Feature importance | YES | Tree-based feature importances |
| Visualizations | YES | 6+ automated plots |
| Structured report | YES | `_generate_report()` |

---

*Documentation generated: December 8, 2024*
