"""
Baseline Models for Statistical Analysis.

Contains simple baseline models for establishing minimum performance thresholds:
- DummyBaseline: Most frequent (classification) or mean (regression) predictor
- LinearRegressionBaseline: Simple linear regression
- LogisticRegressionBaseline: Logistic regression with L2 regularization
- DecisionTreeBaseline: Shallow decision tree
"""

from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np

from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score
)


@dataclass
class ModelResults:
    """Container for model training results."""
    model_name: str = ""
    model_type: str = ""  # 'baseline' or 'main'
    # Classification metrics
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    # Regression metrics
    rmse: float = 0.0
    mae: float = 0.0
    r2: float = 0.0
    # Validation metrics (separate from test)
    val_accuracy: float = 0.0
    val_f1: float = 0.0
    val_rmse: float = 0.0
    val_r2: float = 0.0
    # Feature importance (if available)
    feature_importance: Dict[str, float] = field(default_factory=dict)


class BaseModel:
    """Base class for all models."""
    
    def __init__(self, task_type: str, random_state: int = 42):
        self.task_type = task_type
        self.random_state = random_state
        self.model = None
        self.is_fitted = False
    
    def fit(self, X, y):
        """Fit the model."""
        self.model.fit(X, y)
        self.is_fitted = True
        return self
    
    def predict(self, X):
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        return self.model.predict(X)
    
    def evaluate(self, X, y, prefix: str = "") -> Dict[str, float]:
        """Evaluate model and return metrics."""
        y_pred = self.predict(X)
        
        if self.task_type == "classification":
            metrics = {
                f"{prefix}accuracy": accuracy_score(y, y_pred),
                f"{prefix}precision": precision_score(y, y_pred, average='weighted', zero_division=0),
                f"{prefix}recall": recall_score(y, y_pred, average='weighted', zero_division=0),
                f"{prefix}f1": f1_score(y, y_pred, average='weighted', zero_division=0)
            }
        else:
            metrics = {
                f"{prefix}rmse": np.sqrt(mean_squared_error(y, y_pred)),
                f"{prefix}mae": mean_absolute_error(y, y_pred),
                f"{prefix}r2": r2_score(y, y_pred)
            }
        
        return metrics
    
    def get_feature_importance(self, feature_names: list) -> Dict[str, float]:
        """Get feature importance if available."""
        return {}


class DummyBaseline(BaseModel):
    """
    Dummy baseline model.
    
    Classification: Predicts the most frequent class
    Regression: Predicts the mean value
    """
    
    def __init__(self, task_type: str, random_state: int = 42):
        super().__init__(task_type, random_state)
        
        if task_type == "classification":
            self.model = DummyClassifier(strategy="most_frequent", random_state=random_state)
            self.name = "DummyClassifier (Most Frequent)"
        else:
            self.model = DummyRegressor(strategy="mean")
            self.name = "DummyRegressor (Mean)"


class LinearRegressionBaseline(BaseModel):
    """
    Linear Regression baseline model.
    
    Only for regression tasks.
    """
    
    def __init__(self, task_type: str = "regression", random_state: int = 42):
        if task_type != "regression":
            raise ValueError("LinearRegression is only for regression tasks")
        
        super().__init__(task_type, random_state)
        self.model = LinearRegression()
        self.name = "LinearRegression"
    
    def get_feature_importance(self, feature_names: list) -> Dict[str, float]:
        """Get coefficients as feature importance."""
        if not self.is_fitted:
            return {}
        
        importances = np.abs(self.model.coef_)
        if len(importances.shape) > 1:
            importances = importances.mean(axis=0)
        
        # Normalize
        if importances.sum() > 0:
            importances = importances / importances.sum()
        
        return dict(sorted(
            zip(feature_names, importances),
            key=lambda x: -x[1]
        )[:10])


class LogisticRegressionBaseline(BaseModel):
    """
    Logistic Regression baseline model.
    
    Only for classification tasks. Uses L2 regularization.
    """
    
    def __init__(self, task_type: str = "classification", random_state: int = 42,
                 max_iter: int = 1000, C: float = 1.0):
        if task_type != "classification":
            raise ValueError("LogisticRegression is only for classification tasks")
        
        super().__init__(task_type, random_state)
        self.model = LogisticRegression(
            max_iter=max_iter,
            C=C,
            random_state=random_state,
            solver='lbfgs',
            multi_class='auto'
        )
        self.name = "LogisticRegression"
    
    def get_feature_importance(self, feature_names: list) -> Dict[str, float]:
        """Get coefficients as feature importance."""
        if not self.is_fitted:
            return {}
        
        importances = np.abs(self.model.coef_)
        if len(importances.shape) > 1:
            importances = importances.mean(axis=0)
        
        # Normalize
        if importances.sum() > 0:
            importances = importances / importances.sum()
        
        return dict(sorted(
            zip(feature_names, importances),
            key=lambda x: -x[1]
        )[:10])


class DecisionTreeBaseline(BaseModel):
    """
    Decision Tree baseline model.
    
    Works for both classification and regression.
    Uses shallow depth to prevent overfitting.
    """
    
    def __init__(self, task_type: str, random_state: int = 42,
                 max_depth: int = 5, min_samples_split: int = 5):
        super().__init__(task_type, random_state)
        
        if task_type == "classification":
            self.model = DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                random_state=random_state
            )
            self.name = "DecisionTreeClassifier"
        else:
            self.model = DecisionTreeRegressor(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                random_state=random_state
            )
            self.name = "DecisionTreeRegressor"
    
    def get_feature_importance(self, feature_names: list) -> Dict[str, float]:
        """Get feature importance from tree."""
        if not self.is_fitted:
            return {}
        
        importances = self.model.feature_importances_
        
        return dict(sorted(
            zip(feature_names, importances),
            key=lambda x: -x[1]
        )[:10])
