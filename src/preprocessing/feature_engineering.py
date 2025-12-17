"""
Feature Engineering for Statistical Analysis.

Provides feature transformation and engineering capabilities:
- Scaling (StandardScaler, MinMaxScaler)
- Skewness transformation (log, sqrt)
- Polynomial features
- Target encoding for high-cardinality categoricals
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from dataclasses import dataclass, field

from sklearn.preprocessing import StandardScaler, MinMaxScaler, PolynomialFeatures
from scipy import stats


@dataclass
class EngineeringLog:
    """Log of feature engineering decisions."""
    scaling_applied: bool = False
    scaling_method: str = ""
    scaled_features: List[str] = field(default_factory=list)
    
    skew_transforms: Dict[str, str] = field(default_factory=dict)  # feature: transform_type
    original_skewness: Dict[str, float] = field(default_factory=dict)
    transformed_skewness: Dict[str, float] = field(default_factory=dict)
    
    polynomial_features_created: bool = False
    n_polynomial_features: int = 0
    
    target_encoded_features: List[str] = field(default_factory=list)


class FeatureEngineer:
    """
    Feature engineering pipeline.
    
    Applies transformations in a controlled order to prevent data leakage.
    All transformations are fit on training data and applied to val/test.
    """
    
    def __init__(self, 
                 apply_scaling: bool = True,
                 scaling_method: str = 'standard',
                 skew_threshold: float = 2.0,
                 create_polynomials: bool = False,
                 polynomial_degree: int = 2,
                 max_polynomial_features: int = 20):
        """
        Initialize feature engineer.
        
        Args:
            apply_scaling: Whether to apply feature scaling
            scaling_method: 'standard' or 'minmax'
            skew_threshold: Threshold for skewness transformation
            create_polynomials: Whether to create polynomial features
            polynomial_degree: Degree of polynomial features
            max_polynomial_features: Max features before skipping polynomials
        """
        self.apply_scaling = apply_scaling
        self.scaling_method = scaling_method
        self.skew_threshold = skew_threshold
        self.create_polynomials = create_polynomials
        self.polynomial_degree = polynomial_degree
        self.max_polynomial_features = max_polynomial_features
        
        self.scaler: Optional[Any] = None
        self.poly_transformer: Optional[PolynomialFeatures] = None
        self.skew_transforms: Dict[str, str] = {}
        self.numeric_columns: List[str] = []
        self.feature_names: List[str] = []
        
        self.log = EngineeringLog()
        self.is_fitted = False
    
    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> 'FeatureEngineer':
        """
        Fit the feature engineer on training data.
        
        Args:
            X: Training features
            y: Training target (optional, for target encoding)
        
        Returns:
            self
        """
        X = X.copy()
        self.feature_names = list(X.columns)
        
        # Identify numeric columns
        self.numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
        
        # Step 1: Analyze and fit skewness transforms
        self._fit_skew_transforms(X)
        
        # Step 2: Fit scaler
        if self.apply_scaling and self.numeric_columns:
            self._fit_scaler(X)
        
        # Step 3: Fit polynomial features (if enabled and reasonable)
        if self.create_polynomials and len(self.numeric_columns) <= self.max_polynomial_features:
            self._fit_polynomial(X)
        
        self.is_fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform features using fitted transformers.
        
        Args:
            X: Features to transform
        
        Returns:
            Transformed features
        """
        if not self.is_fitted:
            raise ValueError("FeatureEngineer must be fitted before transform")
        
        X = X.copy()
        
        # Step 1: Apply skewness transforms
        X = self._apply_skew_transforms(X)
        
        # Step 2: Apply scaling
        if self.apply_scaling and self.scaler is not None:
            X = self._apply_scaling(X)
        
        # Step 3: Apply polynomial features (if fitted)
        if self.poly_transformer is not None:
            X = self._apply_polynomial(X)
        
        return X
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> pd.DataFrame:
        """Fit and transform in one step."""
        self.fit(X, y)
        return self.transform(X)
    
    def _fit_skew_transforms(self, X: pd.DataFrame):
        """Identify and prepare skewness transforms."""
        self.skew_transforms = {}
        
        for col in self.numeric_columns:
            try:
                skewness = X[col].skew()
                
                if pd.isna(skewness):
                    continue
                
                self.log.original_skewness[col] = skewness
                
                if abs(skewness) > self.skew_threshold:
                    # Determine transform type
                    if (X[col] > 0).all():
                        # All positive: use log1p
                        self.skew_transforms[col] = 'log1p'
                    elif (X[col] >= 0).all():
                        # Non-negative: use sqrt
                        self.skew_transforms[col] = 'sqrt'
                    # else: skip transform (has negative values)
                    
                    if col in self.skew_transforms:
                        self.log.skew_transforms[col] = self.skew_transforms[col]
                        
            except Exception:
                continue
    
    def _apply_skew_transforms(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply skewness transforms."""
        for col, transform in self.skew_transforms.items():
            if col not in X.columns:
                continue
                
            try:
                if transform == 'log1p':
                    X[col] = np.log1p(X[col])
                elif transform == 'sqrt':
                    X[col] = np.sqrt(X[col])
                
                # Record transformed skewness
                self.log.transformed_skewness[col] = X[col].skew()
                
            except Exception:
                continue
        
        return X
    
    def _fit_scaler(self, X: pd.DataFrame):
        """Fit the scaler on numeric columns."""
        if self.scaling_method == 'standard':
            self.scaler = StandardScaler()
        elif self.scaling_method == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown scaling method: {self.scaling_method}")
        
        # Only fit on numeric columns that exist
        cols_to_scale = [c for c in self.numeric_columns if c in X.columns]
        
        if cols_to_scale:
            self.scaler.fit(X[cols_to_scale])
            self.log.scaling_applied = True
            self.log.scaling_method = self.scaling_method
            self.log.scaled_features = cols_to_scale
    
    def _apply_scaling(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply scaling to numeric columns."""
        if self.scaler is None:
            return X
        
        cols_to_scale = [c for c in self.log.scaled_features if c in X.columns]
        
        if cols_to_scale:
            X[cols_to_scale] = self.scaler.transform(X[cols_to_scale])
        
        return X
    
    def _fit_polynomial(self, X: pd.DataFrame):
        """Fit polynomial feature transformer."""
        cols = [c for c in self.numeric_columns if c in X.columns]
        
        if len(cols) < 2 or len(cols) > self.max_polynomial_features:
            return
        
        self.poly_transformer = PolynomialFeatures(
            degree=self.polynomial_degree,
            include_bias=False,
            interaction_only=True  # Only interactions, not powers
        )
        
        self.poly_transformer.fit(X[cols])
        self.log.polynomial_features_created = True
        
        # Calculate number of new features
        n_original = len(cols)
        n_total = self.poly_transformer.n_output_features_
        self.log.n_polynomial_features = n_total - n_original
    
    def _apply_polynomial(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply polynomial features."""
        if self.poly_transformer is None:
            return X
        
        cols = [c for c in self.numeric_columns if c in X.columns]
        
        if not cols:
            return X
        
        try:
            poly_features = self.poly_transformer.transform(X[cols])
            poly_names = self.poly_transformer.get_feature_names_out(cols)
            
            # Create DataFrame with polynomial features
            poly_df = pd.DataFrame(poly_features, columns=poly_names, index=X.index)
            
            # Keep non-numeric columns and add polynomial features
            non_numeric = X.drop(columns=cols, errors='ignore')
            X = pd.concat([non_numeric, poly_df], axis=1)
            
        except Exception:
            pass
        
        return X
    
    def get_engineering_summary(self) -> str:
        """Get a summary of all engineering applied."""
        lines = ["Feature Engineering Summary:"]
        lines.append("-" * 40)
        
        # Scaling
        if self.log.scaling_applied:
            lines.append(f"Scaling: {self.log.scaling_method.title()}Scaler applied to {len(self.log.scaled_features)} features")
        else:
            lines.append("Scaling: Not applied")
        
        # Skewness transforms
        if self.log.skew_transforms:
            lines.append(f"Skewness Transforms: {len(self.log.skew_transforms)} features transformed")
            for feat, transform in self.log.skew_transforms.items():
                orig = self.log.original_skewness.get(feat, 0)
                trans = self.log.transformed_skewness.get(feat, 0)
                lines.append(f"  - {feat}: {transform} (skew: {orig:.2f} -> {trans:.2f})")
        else:
            lines.append("Skewness Transforms: None needed")
        
        # Polynomial features
        if self.log.polynomial_features_created:
            lines.append(f"Polynomial Features: {self.log.n_polynomial_features} interaction terms created")
        else:
            lines.append("Polynomial Features: Not created")
        
        # Target encoding
        if self.log.target_encoded_features:
            lines.append(f"Target Encoding: Applied to {len(self.log.target_encoded_features)} features")
        
        return "\n".join(lines)


def calculate_feature_skewness(X: pd.DataFrame) -> Dict[str, float]:
    """Calculate skewness for all numeric features."""
    skewness = {}
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    
    for col in numeric_cols:
        try:
            skewness[col] = X[col].skew()
        except Exception:
            pass
    
    return skewness


def detect_high_cardinality_categoricals(X: pd.DataFrame, threshold: int = 10) -> List[str]:
    """Detect categorical columns with high cardinality."""
    high_card = []
    
    for col in X.select_dtypes(include=['object', 'category']).columns:
        if X[col].nunique() > threshold:
            high_card.append(col)
    
    return high_card
