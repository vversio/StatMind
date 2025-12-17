"""
Analysis Models for Statistical Analysis.

Contains models for feature analysis and dimensionality reduction:
- ANOVAAnalysis: One-way ANOVA for feature importance ranking
- PCAAnalysis: Principal Component Analysis for dimensionality reduction
"""

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


@dataclass
class ANOVAResult:
    """Container for ANOVA results."""
    feature_name: str
    f_statistic: float
    p_value: float
    is_significant: bool = False  # p < 0.05


@dataclass
class PCAResult:
    """Container for PCA results."""
    n_components: int = 0
    explained_variance_ratio: List[float] = field(default_factory=list)
    cumulative_variance: List[float] = field(default_factory=list)
    components: Optional[np.ndarray] = None
    feature_loadings: Dict[str, List[float]] = field(default_factory=dict)


class ANOVAAnalysis:
    """
    One-way ANOVA for feature importance analysis.
    
    Performs ANOVA test for each feature against the target variable
    to determine which features have significant relationship with the target.
    """
    
    def __init__(self, significance_level: float = 0.05):
        self.significance_level = significance_level
        self.results: List[ANOVAResult] = []
        self.is_fitted = False
    
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> 'ANOVAAnalysis':
        """
        Perform ANOVA analysis for each feature.
        
        Args:
            X: Feature matrix (DataFrame with column names)
            y: Target variable (should be categorical for ANOVA)
        
        Returns:
            self
        """
        self.results = []
        
        # Get unique classes
        classes = np.unique(y)
        
        if len(classes) < 2:
            # Can't perform ANOVA with single class
            self.is_fitted = True
            return self
        
        # For each feature, perform one-way ANOVA
        for col in X.columns:
            try:
                # Group feature values by target class
                groups = [X[col][y == c].dropna().values for c in classes]
                
                # Filter out empty groups
                groups = [g for g in groups if len(g) > 0]
                
                if len(groups) < 2:
                    continue
                
                # Perform one-way ANOVA
                f_stat, p_value = stats.f_oneway(*groups)
                
                if np.isnan(f_stat) or np.isnan(p_value):
                    continue
                
                result = ANOVAResult(
                    feature_name=col,
                    f_statistic=f_stat,
                    p_value=p_value,
                    is_significant=(p_value < self.significance_level)
                )
                self.results.append(result)
                
            except Exception:
                # Skip features that cause errors
                continue
        
        # Sort by F-statistic (descending)
        self.results.sort(key=lambda x: x.f_statistic, reverse=True)
        self.is_fitted = True
        
        return self
    
    def get_top_features(self, n: int = 10) -> List[str]:
        """Get top N features by F-statistic."""
        return [r.feature_name for r in self.results[:n]]
    
    def get_significant_features(self) -> List[str]:
        """Get features with significant p-values."""
        return [r.feature_name for r in self.results if r.is_significant]
    
    def get_results_dataframe(self) -> pd.DataFrame:
        """Get results as a DataFrame."""
        if not self.results:
            return pd.DataFrame(columns=['Feature', 'F-Statistic', 'P-Value', 'Significant'])
        
        return pd.DataFrame([
            {
                'Feature': r.feature_name,
                'F-Statistic': r.f_statistic,
                'P-Value': r.p_value,
                'Significant': r.is_significant
            }
            for r in self.results
        ])


class PCAAnalysis:
    """
    Principal Component Analysis for dimensionality reduction.
    
    Analyzes feature variance and provides dimensionality reduction.
    """
    
    def __init__(self, n_components: Optional[int] = None, 
                 variance_threshold: float = 0.95):
        """
        Initialize PCA analysis.
        
        Args:
            n_components: Number of components (None = auto based on variance)
            variance_threshold: Minimum cumulative variance to explain
        """
        self.n_components = n_components
        self.variance_threshold = variance_threshold
        self.pca: Optional[PCA] = None
        self.scaler: Optional[StandardScaler] = None
        self.result: Optional[PCAResult] = None
        self.feature_names: List[str] = []
        self.is_fitted = False
    
    def fit(self, X: pd.DataFrame) -> 'PCAAnalysis':
        """
        Fit PCA to the data.
        
        Args:
            X: Feature matrix
        
        Returns:
            self
        """
        self.feature_names = list(X.columns) if hasattr(X, 'columns') else []
        
        # Scale data first
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Determine number of components
        n_features = X.shape[1]
        if self.n_components is None:
            # Use min of features or samples, capped at 10
            self.n_components = min(n_features, X.shape[0], 10)
        
        # Fit PCA
        self.pca = PCA(n_components=self.n_components)
        self.pca.fit(X_scaled)
        
        # Store results
        cumulative = np.cumsum(self.pca.explained_variance_ratio_)
        
        self.result = PCAResult(
            n_components=self.n_components,
            explained_variance_ratio=self.pca.explained_variance_ratio_.tolist(),
            cumulative_variance=cumulative.tolist(),
            components=self.pca.components_
        )
        
        # Calculate feature loadings
        if self.feature_names:
            for i, comp in enumerate(self.pca.components_):
                self.result.feature_loadings[f'PC{i+1}'] = comp.tolist()
        
        self.is_fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform data using fitted PCA."""
        if not self.is_fitted:
            raise ValueError("PCA must be fitted before transform")
        
        X_scaled = self.scaler.transform(X)
        return self.pca.transform(X_scaled)
    
    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(X)
        return self.transform(X)
    
    def get_components_for_variance(self, threshold: float = 0.95) -> int:
        """Get number of components needed to explain threshold variance."""
        if not self.is_fitted or self.result is None:
            return 0
        
        cumulative = self.result.cumulative_variance
        for i, var in enumerate(cumulative):
            if var >= threshold:
                return i + 1
        
        return len(cumulative)
    
    def get_top_features_per_component(self, n: int = 5) -> Dict[str, List[Tuple[str, float]]]:
        """Get top N features by absolute loading for each component."""
        if not self.is_fitted or not self.feature_names:
            return {}
        
        result = {}
        for i, comp in enumerate(self.pca.components_):
            # Get feature indices sorted by absolute loading
            indices = np.argsort(np.abs(comp))[::-1][:n]
            
            result[f'PC{i+1}'] = [
                (self.feature_names[idx], comp[idx])
                for idx in indices
            ]
        
        return result
    
    def get_results_summary(self) -> Dict:
        """Get summary of PCA results."""
        if not self.is_fitted or self.result is None:
            return {}
        
        return {
            'n_components': self.result.n_components,
            'explained_variance_ratio': self.result.explained_variance_ratio,
            'cumulative_variance': self.result.cumulative_variance,
            'total_variance_explained': self.result.cumulative_variance[-1] if self.result.cumulative_variance else 0,
            'components_for_95_variance': self.get_components_for_variance(0.95)
        }
