"""
Advanced Models for Statistical Analysis.

Contains main models for achieving high performance:
- RandomForestModel: Ensemble of decision trees
- GradientBoostingModel: Gradient boosted trees (sklearn)
- XGBoostModel: XGBoost implementation
"""

from typing import Dict, Any, Optional
import numpy as np

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

# Try to import XGBoost, make it optional
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from src.models.baseline_models import BaseModel


class RandomForestModel(BaseModel):
    """
    Random Forest model.
    
    Works for both classification and regression.
    Adaptive hyperparameters based on dataset size.
    """
    
    def __init__(self, task_type: str, random_state: int = 42,
                 n_estimators: int = 100, n_samples: int = 1000):
        super().__init__(task_type, random_state)
        
        # Adaptive hyperparameters based on dataset size
        if n_samples < 500:
            max_depth = 10
            min_samples_split = 5
            min_samples_leaf = 2
        elif n_samples < 2000:
            max_depth = 15
            min_samples_split = 4
            min_samples_leaf = 2
        else:
            max_depth = 20
            min_samples_split = 2
            min_samples_leaf = 1
        
        if task_type == "classification":
            self.model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                class_weight='balanced',
                random_state=random_state,
                n_jobs=-1
            )
            self.name = "RandomForestClassifier"
        else:
            self.model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state,
                n_jobs=-1
            )
            self.name = "RandomForestRegressor"
    
    def get_feature_importance(self, feature_names: list) -> Dict[str, float]:
        """Get feature importance from forest."""
        if not self.is_fitted:
            return {}
        
        importances = self.model.feature_importances_
        
        return dict(sorted(
            zip(feature_names, importances),
            key=lambda x: -x[1]
        )[:10])


class GradientBoostingModel(BaseModel):
    """
    Gradient Boosting model (sklearn implementation).
    
    Works for both classification and regression.
    """
    
    def __init__(self, task_type: str, random_state: int = 42,
                 n_estimators: int = 100, learning_rate: float = 0.1,
                 n_samples: int = 1000):
        super().__init__(task_type, random_state)
        
        # Adaptive hyperparameters
        if n_samples < 500:
            max_depth = 3
            min_samples_split = 5
        elif n_samples < 2000:
            max_depth = 4
            min_samples_split = 4
        else:
            max_depth = 5
            min_samples_split = 2
        
        if task_type == "classification":
            self.model = GradientBoostingClassifier(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                random_state=random_state
            )
            self.name = "GradientBoostingClassifier"
        else:
            self.model = GradientBoostingRegressor(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                random_state=random_state
            )
            self.name = "GradientBoostingRegressor"
    
    def get_feature_importance(self, feature_names: list) -> Dict[str, float]:
        """Get feature importance from boosting."""
        if not self.is_fitted:
            return {}
        
        importances = self.model.feature_importances_
        
        return dict(sorted(
            zip(feature_names, importances),
            key=lambda x: -x[1]
        )[:10])


class XGBoostModel(BaseModel):
    """
    XGBoost model.
    
    Works for both classification and regression.
    Falls back to GradientBoosting if XGBoost not installed.
    """
    
    def __init__(self, task_type: str, random_state: int = 42,
                 n_estimators: int = 100, learning_rate: float = 0.1,
                 n_samples: int = 1000):
        super().__init__(task_type, random_state)
        
        # Adaptive hyperparameters
        if n_samples < 500:
            max_depth = 3
        elif n_samples < 2000:
            max_depth = 5
        else:
            max_depth = 7
        
        if not XGBOOST_AVAILABLE:
            # Fallback to sklearn GradientBoosting
            if task_type == "classification":
                self.model = GradientBoostingClassifier(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    random_state=random_state
                )
                self.name = "XGBoost (fallback: GradientBoosting)"
            else:
                self.model = GradientBoostingRegressor(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    random_state=random_state
                )
                self.name = "XGBoost (fallback: GradientBoosting)"
        else:
            if task_type == "classification":
                self.model = xgb.XGBClassifier(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    random_state=random_state,
                    use_label_encoder=False,
                    eval_metric='logloss',
                    verbosity=0
                )
                self.name = "XGBoostClassifier"
            else:
                self.model = xgb.XGBRegressor(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    random_state=random_state,
                    verbosity=0
                )
                self.name = "XGBoostRegressor"
    
    def get_feature_importance(self, feature_names: list) -> Dict[str, float]:
        """Get feature importance from XGBoost."""
        if not self.is_fitted:
            return {}
        
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
        else:
            return {}
        
        return dict(sorted(
            zip(feature_names, importances),
            key=lambda x: -x[1]
        )[:10])
