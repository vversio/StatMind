# Configuration constants for the Statistical Agent

# Ollama Configuration
OLLAMA_BASE_URL = "http://localhost:11434"
MODEL_NAME = "stats-agent:latest"

# Analysis Parameters
BOOTSTRAP_ITERATIONS = 1000
CONFIDENCE_LEVEL = 0.95
MAX_MISSING_THRESHOLD = 0.50  # Drop columns with >50% missing
LOW_CARDINALITY_THRESHOLD = 10  # Use one-hot encoding below this
SMALL_DATASET_THRESHOLD = 1000  # Use 80/20 split below this

# Model Parameters
RANDOM_FOREST_ESTIMATORS = 100
RANDOM_STATE = 42

# Model Selection Settings
BASELINE_MODELS = {
    'classification': ['dummy', 'logistic_regression', 'decision_tree'],
    'regression': ['dummy', 'linear_regression', 'decision_tree']
}
MAIN_MODELS = {
    'classification': ['random_forest', 'xgboost'],
    'regression': ['random_forest', 'xgboost']
}
TRAIN_GRADIENT_BOOSTING = False  # Set to True to include GradientBoosting (slower)

# Validation Split Settings
USE_VALIDATION_SPLIT = True
VAL_SPLIT_RATIO = 0.15
TEST_SPLIT_RATIO = 0.15

# Feature Engineering Settings
ENABLE_FEATURE_ENGINEERING = True
ENABLE_SCALING = True
SCALING_METHOD = 'standard'  # 'standard' or 'minmax'
SKEW_THRESHOLD = 2.0
CREATE_POLYNOMIAL_FEATURES = False  # Disabled by default for speed

# Bias and Robustness Settings
ENABLE_BIAS_ANALYSIS = True
IMBALANCE_THRESHOLD = 3.0  # Class ratio threshold for imbalance warning
GAP_WARNING_THRESHOLD = 0.20  # Performance gap threshold for bias warning

ENABLE_ROBUSTNESS_TESTS = True
STABILITY_THRESHOLD = 0.10  # Max acceptable train/val/test metric gap
NOISE_INJECTION_LEVEL = 0.05  # 5% noise for robustness test

# Visualization Settings
ENABLE_VISUALIZATIONS = True
MAX_FEATURES_FOR_CORRELATION = 20
VISUALIZATION_DPI = 150

# File Paths
OUTPUT_DIR = "outputs/reports"
