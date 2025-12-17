"""
Model Registry for Statistical Analysis.

Provides a centralized registry for model instantiation and configuration.
Implements factory pattern for creating models based on task type.
"""

from typing import Dict, List, Any, Optional, Type
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.baseline_models import (
    BaseModel,
    DummyBaseline,
    LinearRegressionBaseline,
    LogisticRegressionBaseline,
    DecisionTreeBaseline
)
from src.models.advanced_models import (
    RandomForestModel,
    GradientBoostingModel,
    XGBoostModel
)
from src.models.analysis_models import (
    ANOVAAnalysis,
    PCAAnalysis
)


class ModelRegistry:
    """
    Registry for model instantiation and configuration.
    
    Provides factory methods to create models based on task type
    and dataset characteristics.
    """
    
    # Model catalogs by task type
    BASELINE_CATALOG = {
        'classification': {
            'dummy': DummyBaseline,
            'logistic_regression': LogisticRegressionBaseline,
            'decision_tree': DecisionTreeBaseline
        },
        'regression': {
            'dummy': DummyBaseline,
            'linear_regression': LinearRegressionBaseline,
            'decision_tree': DecisionTreeBaseline
        }
    }
    
    MAIN_MODEL_CATALOG = {
        'classification': {
            'random_forest': RandomForestModel,
            'gradient_boosting': GradientBoostingModel,
            'xgboost': XGBoostModel
        },
        'regression': {
            'random_forest': RandomForestModel,
            'gradient_boosting': GradientBoostingModel,
            'xgboost': XGBoostModel
        }
    }
    
    ANALYSIS_CATALOG = {
        'anova': ANOVAAnalysis,
        'pca': PCAAnalysis
    }
    
    # Default model lists (can be overridden by config)
    DEFAULT_BASELINES = {
        'classification': ['dummy', 'logistic_regression', 'decision_tree'],
        'regression': ['dummy', 'linear_regression', 'decision_tree']
    }
    
    DEFAULT_MAIN_MODELS = {
        'classification': ['random_forest', 'xgboost'],
        'regression': ['random_forest', 'xgboost']
    }
    
    @classmethod
    def get_baseline_models(cls, task_type: str, 
                           model_list: Optional[List[str]] = None) -> List[str]:
        """
        Get list of baseline model names for a task type.
        
        Args:
            task_type: 'classification' or 'regression'
            model_list: Optional custom list of models
        
        Returns:
            List of model names
        """
        if model_list:
            # Filter to only valid models for this task
            valid = cls.BASELINE_CATALOG.get(task_type, {}).keys()
            return [m for m in model_list if m in valid]
        
        return cls.DEFAULT_BASELINES.get(task_type, [])
    
    @classmethod
    def get_main_models(cls, task_type: str,
                       model_list: Optional[List[str]] = None,
                       include_gradient_boosting: bool = False) -> List[str]:
        """
        Get list of main model names for a task type.
        
        Args:
            task_type: 'classification' or 'regression'
            model_list: Optional custom list of models
            include_gradient_boosting: Whether to include GB (slower)
        
        Returns:
            List of model names
        """
        if model_list:
            valid = cls.MAIN_MODEL_CATALOG.get(task_type, {}).keys()
            return [m for m in model_list if m in valid]
        
        models = cls.DEFAULT_MAIN_MODELS.get(task_type, []).copy()
        
        if include_gradient_boosting and 'gradient_boosting' not in models:
            models.insert(1, 'gradient_boosting')
        
        return models
    
    @classmethod
    def create_baseline(cls, model_name: str, task_type: str,
                       random_state: int = 42, **kwargs) -> BaseModel:
        """
        Create a baseline model instance.
        
        Args:
            model_name: Name of the model (e.g., 'dummy', 'logistic_regression')
            task_type: 'classification' or 'regression'
            random_state: Random seed
            **kwargs: Additional model parameters
        
        Returns:
            Instantiated model
        """
        catalog = cls.BASELINE_CATALOG.get(task_type, {})
        
        if model_name not in catalog:
            raise ValueError(f"Unknown baseline model '{model_name}' for task '{task_type}'")
        
        model_class = catalog[model_name]
        
        # Handle special cases
        if model_name in ['logistic_regression', 'linear_regression']:
            return model_class(task_type=task_type, random_state=random_state, **kwargs)
        
        return model_class(task_type=task_type, random_state=random_state, **kwargs)
    
    @classmethod
    def create_main_model(cls, model_name: str, task_type: str,
                         random_state: int = 42, n_samples: int = 1000,
                         **kwargs) -> BaseModel:
        """
        Create a main model instance.
        
        Args:
            model_name: Name of the model (e.g., 'random_forest', 'xgboost')
            task_type: 'classification' or 'regression'
            random_state: Random seed
            n_samples: Dataset size for adaptive hyperparameters
            **kwargs: Additional model parameters
        
        Returns:
            Instantiated model
        """
        catalog = cls.MAIN_MODEL_CATALOG.get(task_type, {})
        
        if model_name not in catalog:
            raise ValueError(f"Unknown main model '{model_name}' for task '{task_type}'")
        
        model_class = catalog[model_name]
        
        return model_class(
            task_type=task_type,
            random_state=random_state,
            n_samples=n_samples,
            **kwargs
        )
    
    @classmethod
    def create_analysis_model(cls, model_name: str, **kwargs) -> Any:
        """
        Create an analysis model instance.
        
        Args:
            model_name: Name of the analysis ('anova', 'pca')
            **kwargs: Analysis parameters
        
        Returns:
            Instantiated analysis model
        """
        if model_name not in cls.ANALYSIS_CATALOG:
            raise ValueError(f"Unknown analysis model '{model_name}'")
        
        model_class = cls.ANALYSIS_CATALOG[model_name]
        return model_class(**kwargs)
    
    @classmethod
    def get_all_available_models(cls, task_type: str) -> Dict[str, List[str]]:
        """
        Get all available models for a task type.
        
        Returns:
            Dictionary with 'baseline', 'main', and 'analysis' model lists
        """
        return {
            'baseline': list(cls.BASELINE_CATALOG.get(task_type, {}).keys()),
            'main': list(cls.MAIN_MODEL_CATALOG.get(task_type, {}).keys()),
            'analysis': list(cls.ANALYSIS_CATALOG.keys())
        }
    
    @classmethod
    def get_model_info(cls, model_name: str, task_type: str) -> Dict[str, Any]:
        """
        Get information about a model.
        
        Returns:
            Dictionary with model metadata
        """
        # Check baselines
        if model_name in cls.BASELINE_CATALOG.get(task_type, {}):
            return {
                'name': model_name,
                'type': 'baseline',
                'task_type': task_type,
                'class': cls.BASELINE_CATALOG[task_type][model_name].__name__
            }
        
        # Check main models
        if model_name in cls.MAIN_MODEL_CATALOG.get(task_type, {}):
            return {
                'name': model_name,
                'type': 'main',
                'task_type': task_type,
                'class': cls.MAIN_MODEL_CATALOG[task_type][model_name].__name__
            }
        
        # Check analysis models
        if model_name in cls.ANALYSIS_CATALOG:
            return {
                'name': model_name,
                'type': 'analysis',
                'task_type': 'any',
                'class': cls.ANALYSIS_CATALOG[model_name].__name__
            }
        
        return {'name': model_name, 'type': 'unknown'}
