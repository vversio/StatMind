# System Architecture Documentation

## 1. Prompt Engineering for Output Structure

### Location: `src/utils/llm_client.py`

The prompt engineering for LLM-generated justifications happens in the `_build_prompt()` method (lines 72-87).

**File:** `src/utils/llm_client.py`
**Method:** `_build_prompt(self, prompt: str, context: dict) -> str`

```python
def _build_prompt(self, prompt: str, context: dict) -> str:
    """Build a structured prompt with dataset context."""
    context_str = "\n".join([f"- {k}: {v}" for k, v in context.items()])
    return f"""You are a statistical analysis assistant. Generate a clear, academic justification for the following decision.

Dataset Statistics:
{context_str}

Task: {prompt}

Provide a concise 2-3 sentence justification that:
1. References the specific dataset characteristics
2. Explains why this decision is appropriate
3. Uses academic/professional tone

Justification:"""
```

**How to Modify:**
- Edit lines 75-87 in `src/utils/llm_client.py`
- Change the system prompt (line 75) to modify the LLM's role/persona
- Modify the instruction format (lines 82-85) to change output style
- Adjust the context formatting (line 74) to change how dataset stats are presented

**Additional Prompt Parameters:**
- Temperature: Line 97 in `_call_ollama()` method - currently set to `0.3` (lower = more consistent)
- Max tokens: Line 98 - currently set to `150` tokens (limits response length)

### Report Structure Engineering

**Location:** `src/agent/agent_core.py`
**Method:** `_generate_report()` (lines 567-714)

The report structure is hardcoded in Python, not LLM-generated. To modify the report format:

1. **Report Header** (lines 574-578): Modify the title and formatting
2. **Part 3 Section** (lines 580-627): Preprocessing report structure
3. **Part 4 Section** (lines 629-673): Model development report structure
4. **Part 5 Section** (lines 675-708): Statistical evaluation report structure

**Example modification:**
```python
# Line 576 - Change report title
report_lines.append("YOUR CUSTOM REPORT TITLE")

# Line 580 - Change section headers
report_lines.append("## YOUR CUSTOM SECTION NAME")
```

---

## 2. Equations Used for All Models

### Classification Metrics

#### Accuracy
**Location:** `src/agent/agent_core.py` lines 430, 464, 517
**Equation:**
```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
         = Correct Predictions / Total Predictions
```
**Implementation:** `sklearn.metrics.accuracy_score(y_true, y_pred)`

#### Precision (Weighted Average)
**Location:** Lines 431, 465, 518
**Equation:**
```
Precision = TP / (TP + FP)

Weighted Precision = Σ(Precision_i × Support_i) / Total Samples
```
**Implementation:** `sklearn.metrics.precision_score(y_true, y_pred, average='weighted')`

#### Recall (Weighted Average)
**Location:** Lines 432, 466, 519
**Equation:**
```
Recall = TP / (TP + FN)

Weighted Recall = Σ(Recall_i × Support_i) / Total Samples
```
**Implementation:** `sklearn.metrics.recall_score(y_true, y_pred, average='weighted')`

#### F1-Score (Weighted Average)
**Location:** Lines 433, 467, 520
**Equation:**
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)

Weighted F1 = Σ(F1_i × Support_i) / Total Samples
```
**Implementation:** `sklearn.metrics.f1_score(y_true, y_pred, average='weighted')`

### Regression Metrics

#### Root Mean Squared Error (RMSE)
**Location:** Lines 440, 478, 545
**Equation:**
```
RMSE = √(MSE) = √(Σ(y_true - y_pred)² / n)
```
**Implementation:** `np.sqrt(sklearn.metrics.mean_squared_error(y_true, y_pred))`

#### Mean Absolute Error (MAE)
**Location:** Lines 441, 479, 546
**Equation:**
```
MAE = Σ|y_true - y_pred| / n
```
**Implementation:** `sklearn.metrics.mean_absolute_error(y_true, y_pred)`

#### R-squared (Coefficient of Determination)
**Location:** Lines 442, 480, 547
**Equation:**
```
R² = 1 - (SS_res / SS_tot)
   = 1 - (Σ(y_true - y_pred)² / Σ(y_true - y_mean)²)
```
**Implementation:** `sklearn.metrics.r2_score(y_true, y_pred)`

### Confidence Intervals (Bootstrap Method)

**Location:** `src/agent/agent_core.py` method `_calculate_confidence_intervals()` (lines 493-561)

**Bootstrap Algorithm:**
1. For each iteration i = 1 to 1000:
   - Resample test set with replacement: `indices = random.randint(0, n, n)`
   - Calculate metric on resampled data: `metric_i = calculate_metric(y_boot, y_pred_boot)`
2. Collect all metric values: `[metric_1, metric_2, ..., metric_1000]`
3. Calculate percentiles:
   ```
   CI_lower = percentile(values, 2.5th)   # α/2 = 0.025
   CI_upper = percentile(values, 97.5th)  # 1 - α/2 = 0.975
   ```
4. Margin of Error:
   ```
   MOE = (CI_upper - CI_lower) / 2
   ```

**Implementation:**
```python
# Lines 523-524, 550-551
lower = np.percentile(values, alpha/2 * 100)      # 2.5th percentile
upper = np.percentile(values, (1 - alpha/2) * 100)  # 97.5th percentile
margin_of_error = (upper - lower) / 2
```

### Baseline Models

#### DummyClassifier (Most Frequent)
**Location:** Line 425
**Equation:**
```
y_pred = mode(y_train)  # Always predicts the most common class
```
**Implementation:** `sklearn.dummy.DummyClassifier(strategy="most_frequent")`

#### DummyRegressor (Mean)
**Location:** Line 435
**Equation:**
```
y_pred = mean(y_train)  # Always predicts the mean value
```
**Implementation:** `sklearn.dummy.DummyRegressor(strategy="mean")`

### Main Models

#### Random Forest Classifier
**Location:** Lines 455-461
**Algorithm:**
- Ensemble of decision trees (n_estimators=100)
- Each tree votes on class prediction
- Final prediction = majority vote
- Feature importance = average impurity decrease across all trees

**Key Parameters:**
- `n_estimators=100` (from config.py)
- `random_state=42` (from config.py)
- `n_jobs=-1` (parallel processing)

#### Random Forest Regressor
**Location:** Lines 469-475
**Algorithm:**
- Ensemble of decision trees (n_estimators=100)
- Each tree predicts a value
- Final prediction = average of all tree predictions
- Feature importance = average variance reduction across all trees

**Key Parameters:**
- `n_estimators=100` (from config.py)
- `random_state=42` (from config.py)
- `n_jobs=-1` (parallel processing)

---

## 3. How the Tool Calling Works

### Important Note: This System Does NOT Use Traditional Tool Calling

This system uses a **hybrid architecture** where:
- **Python makes ALL decisions** (deterministic, fast, reliable)
- **LLM ONLY generates natural language justifications** (explanations)

### Architecture Flow

```
┌─────────────────────────────────────────────────────────────┐
│                    USER UPLOADS CSV                          │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│              PYTHON DOES THE ACTUAL WORK                     │
│  (Fast, Deterministic, Reliable)                            │
├─────────────────────────────────────────────────────────────┤
│  Phase 1: Analyze dataset structure                         │
│  Phase 2: Make preprocessing decisions                      │
│  Phase 3: Generate LLM justifications (explanations only)   │
│  Phase 4: Execute preprocessing                            │
│  Phase 5: Train baseline model                             │
│  Phase 6: Train main model                                  │
│  Phase 7: Calculate 95% CI (bootstrap)                      │
│  Phase 8: Generate structured report                        │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│         LLM WRITES JUSTIFICATIONS (ONLY)                    │
│  (Natural Language, Academic Tone)                          │
├─────────────────────────────────────────────────────────────┤
│  For each Python decision, LLM generates:                  │
│  - Split ratio justification                               │
│  - Stratification justification                             │
│  - Imputation justification                                │
│  - Encoding justification                                  │
│  - Dropped columns justification                            │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│              COMBINED INTO FINAL REPORT                      │
│  (Python Facts + LLM Natural Language)                      │
└─────────────────────────────────────────────────────────────┘
```

### Detailed Workflow

#### Step 1: Python Makes Decision
**Location:** `src/agent/agent_core.py` method `_make_preprocessing_decisions()` (lines 250-290)

Example: Python decides on 80/20 split
```python
# Line 257-260
if info.n_samples < SMALL_DATASET_THRESHOLD:
    prep.split_ratio = 0.8  # Python decides: 80/20
else:
    prep.split_ratio = 0.75  # Python decides: 75/25
```

#### Step 2: Python Calls LLM for Justification
**Location:** `src/agent/agent_core.py` method `_generate_justifications()` (lines 293-345)

```python
# Line 308-312
split_context = {
    "n_samples": info.n_samples,
    "n_features": info.n_features,
    "split_ratio": f"{int(prep.split_ratio*100)}/{int((1-prep.split_ratio)*100)}"
}
prep.split_justification = self.llm.generate_justification(
    f"Justify the {int(prep.split_ratio*100)}/{int((1-prep.split_ratio)*100)} train/test split.",
    split_context
)
```

#### Step 3: LLM Generates Justification
**Location:** `src/utils/llm_client.py` method `generate_justification()` (lines 46-70)

1. Builds structured prompt with context (line 64)
2. Calls Ollama API (line 67)
3. Returns natural language justification
4. Falls back to template if LLM unavailable (line 61)

**Ollama API Call:**
```python
# Lines 89-107 in llm_client.py
url = f"{self.base_url}/api/generate"
payload = {
    "model": self.model,
    "prompt": full_prompt,  # Structured prompt with context
    "stream": False,
    "options": {
        "temperature": 0.3,
        "num_predict": 150
    }
}
response = requests.post(url, json=payload)
justification = response.json().get("response", "")
```

#### Step 4: Python Continues Execution
**Location:** `src/agent/agent_core.py` method `_execute_preprocessing()` (lines 350-412)

Python executes the actual split using the decision it made:
```python
# Lines 407-412
self._X_train, self._X_test, self._y_train, self._y_test = train_test_split(
    X, y,
    test_size=1 - prep.split_ratio,  # Uses Python's decision
    random_state=RANDOM_STATE,
    stratify=stratify_param
)
```

#### Step 5: Report Combines Both
**Location:** `src/agent/agent_core.py` method `_generate_report()` (lines 567-714)

```python
# Lines 601-609
report_lines.append(f"- Split Ratio: {int(prep.split_ratio*100)}/{int((1-prep.split_ratio)*100)}")
report_lines.append(f"- Training Samples: {len(self._X_train)}")
report_lines.append(f"- Test Samples: {len(self._X_test)}")
report_lines.append("")
report_lines.append(f"**Justification:** {prep.split_justification}")  # LLM's explanation
```

### Key Differences from Traditional Tool Calling

| Traditional Tool Calling | This System |
|---------------------------|-------------|
| LLM decides what to do | Python decides what to do |
| LLM calls tools/functions | Python executes directly |
| LLM receives tool results | LLM only receives context |
| Iterative LLM-tool loop | Single LLM call per decision |
| LLM orchestrates workflow | Python orchestrates workflow |

### Why This Architecture?

1. **Reliability:** Python decisions are deterministic and testable
2. **Speed:** No iterative LLM calls, just one per justification
3. **Accuracy:** ML decisions use proven algorithms, not LLM reasoning
4. **Cost:** Fewer LLM API calls (only for explanations)
5. **Rubric Compliance:** Guaranteed to follow statistical best practices

### Fallback Mechanism

**Location:** `src/utils/llm_client.py` method `_fallback_justification()` (lines 109-137)

If Ollama is unavailable, the system uses template-based justifications:
```python
if "split" in prompt.lower():
    if isinstance(n_samples, int) and n_samples < 1000:
        return f"An 80/20 train/test split was chosen due to the relatively small dataset size ({n_samples} samples)..."
```

This ensures the system works even without LLM connectivity.

---

## Summary

1. **Prompt Engineering:** Modify `_build_prompt()` in `src/utils/llm_client.py` (lines 72-87)
2. **Equations:** All metrics use standard sklearn implementations (see equations above)
3. **Tool Calling:** This is NOT traditional tool calling - it's a hybrid where Python decides and LLM explains
