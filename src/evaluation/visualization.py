"""
Visualization for Statistical Analysis.

Provides comprehensive visualization capabilities:
- Class distribution plots
- Feature importance charts
- Correlation matrices
- Model comparison charts
- Prediction scatter plots
- Confusion matrices
- PCA biplots
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix


class Visualizer:
    """
    Comprehensive visualization for statistical analysis.
    
    Generates plots for data exploration, model evaluation,
    and results presentation.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (10, 6),
                 style: str = 'whitegrid'):
        """
        Initialize visualizer.
        
        Args:
            figsize: Default figure size
            style: Seaborn style
        """
        self.figsize = figsize
        self.style = style
        sns.set_style(style)
        
        # Color palette
        self.colors = sns.color_palette("husl", 10)
    
    def plot_class_distribution(self, y: np.ndarray, 
                                title: str = "Target Class Distribution") -> plt.Figure:
        """Plot target variable distribution."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        if len(np.unique(y)) <= 20:
            # Categorical: bar chart
            unique, counts = np.unique(y, return_counts=True)
            bars = ax.bar(range(len(unique)), counts, color=self.colors[:len(unique)])
            ax.set_xticks(range(len(unique)))
            ax.set_xticklabels(unique, rotation=45, ha='right')
            
            # Add count labels
            for bar, count in zip(bars, counts):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                       f'{count}', ha='center', va='bottom')
        else:
            # Continuous: histogram
            ax.hist(y, bins=30, color=self.colors[0], edgecolor='black', alpha=0.7)
            ax.axvline(np.mean(y), color='red', linestyle='--', label=f'Mean: {np.mean(y):.2f}')
            ax.legend()
        
        ax.set_xlabel('Class' if len(np.unique(y)) <= 20 else 'Value')
        ax.set_ylabel('Count')
        ax.set_title(title)
        
        plt.tight_layout()
        return fig
    
    def plot_feature_importance(self, importances: Dict[str, float],
                                title: str = "Feature Importance") -> plt.Figure:
        """Plot feature importance as horizontal bar chart."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Sort by importance
        sorted_items = sorted(importances.items(), key=lambda x: x[1], reverse=True)
        features = [item[0] for item in sorted_items]
        values = [item[1] for item in sorted_items]
        
        # Create horizontal bar chart
        y_pos = np.arange(len(features))
        bars = ax.barh(y_pos, values, color=self.colors[0])
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features)
        ax.invert_yaxis()  # Top feature at top
        ax.set_xlabel('Importance')
        ax.set_title(title)
        
        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_width(), bar.get_y() + bar.get_height()/2,
                   f' {val:.4f}', va='center')
        
        plt.tight_layout()
        return fig
    
    def plot_correlation_matrix(self, X: pd.DataFrame,
                                title: str = "Feature Correlation Matrix",
                                max_features: int = 20) -> plt.Figure:
        """Plot correlation matrix heatmap."""
        # Select numeric columns only
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) > max_features:
            # Select top features by variance
            variances = X[numeric_cols].var().sort_values(ascending=False)
            numeric_cols = variances.head(max_features).index
        
        if len(numeric_cols) < 2:
            fig, ax = plt.subplots(figsize=self.figsize)
            ax.text(0.5, 0.5, "Not enough numeric features for correlation matrix",
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title)
            return fig
        
        corr = X[numeric_cols].corr()
        
        fig, ax = plt.subplots(figsize=(max(self.figsize[0], len(numeric_cols)*0.8),
                                        max(self.figsize[1], len(numeric_cols)*0.6)))
        
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=len(numeric_cols) <= 10,
                   cmap='coolwarm', center=0, ax=ax, fmt='.2f',
                   square=True, linewidths=0.5)
        
        ax.set_title(title)
        plt.tight_layout()
        return fig
    
    def plot_model_comparison(self, results: Dict[str, Dict[str, float]],
                             metrics: List[str],
                             title: str = "Model Comparison") -> plt.Figure:
        """Plot model comparison as grouped bar chart."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        models = list(results.keys())
        n_models = len(models)
        n_metrics = len(metrics)
        
        x = np.arange(n_models)
        width = 0.8 / n_metrics
        
        for i, metric in enumerate(metrics):
            values = [results[model].get(metric, 0) for model in models]
            offset = (i - n_metrics/2 + 0.5) * width
            bars = ax.bar(x + offset, values, width, label=metric.replace('_', ' ').title(),
                         color=self.colors[i % len(self.colors)])
        
        ax.set_xlabel('Model')
        ax.set_ylabel('Score')
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend(loc='upper right')
        ax.set_ylim(0, 1.1)
        
        plt.tight_layout()
        return fig
    
    def plot_predictions_scatter(self, y_true: np.ndarray, y_pred: np.ndarray,
                                title: str = "Actual vs Predicted") -> plt.Figure:
        """Plot scatter plot of actual vs predicted values (regression)."""
        fig, axes = plt.subplots(1, 2, figsize=(self.figsize[0]*1.5, self.figsize[1]))
        
        # Scatter plot
        ax1 = axes[0]
        ax1.scatter(y_true, y_pred, alpha=0.5, color=self.colors[0])
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')
        
        ax1.set_xlabel('Actual Values')
        ax1.set_ylabel('Predicted Values')
        ax1.set_title(title)
        ax1.legend()
        
        # Residual plot
        ax2 = axes[1]
        residuals = y_true - y_pred
        ax2.scatter(y_pred, residuals, alpha=0.5, color=self.colors[1])
        ax2.axhline(y=0, color='r', linestyle='--')
        ax2.set_xlabel('Predicted Values')
        ax2.set_ylabel('Residuals')
        ax2.set_title('Residual Plot')
        
        plt.tight_layout()
        return fig
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                             labels: Optional[List] = None,
                             title: str = "Confusion Matrix") -> plt.Figure:
        """Plot confusion matrix heatmap."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        
        # Normalize by row (true class)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=labels if labels is not None else 'auto',
                   yticklabels=labels if labels is not None else 'auto')
        
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title(title)
        
        plt.tight_layout()
        return fig
    
    def plot_pca_biplot(self, pca_result, X_transformed: np.ndarray,
                       y: Optional[np.ndarray] = None,
                       feature_names: Optional[List[str]] = None,
                       title: str = "PCA Biplot") -> plt.Figure:
        """Plot PCA biplot showing samples and feature loadings."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Scatter plot of samples
        if y is not None and len(np.unique(y)) <= 10:
            scatter = ax.scatter(X_transformed[:, 0], X_transformed[:, 1],
                               c=y, cmap='tab10', alpha=0.6)
            plt.colorbar(scatter, ax=ax, label='Class')
        else:
            ax.scatter(X_transformed[:, 0], X_transformed[:, 1],
                      alpha=0.6, color=self.colors[0])
        
        # Get explained variance
        var_ratio = pca_result.explained_variance_ratio if hasattr(pca_result, 'explained_variance_ratio') else [0, 0]
        
        ax.set_xlabel(f'PC1 ({var_ratio[0]*100:.1f}% variance)')
        ax.set_ylabel(f'PC2 ({var_ratio[1]*100:.1f}% variance)')
        ax.set_title(title)
        
        # Add feature loadings as arrows (if available)
        if hasattr(pca_result, 'components') and feature_names:
            components = pca_result.components
            if components is not None and len(components) >= 2:
                # Scale arrows to plot
                scale = max(np.abs(X_transformed[:, :2]).max()) / np.abs(components[:2]).max()
                
                for i, (feat, loading1, loading2) in enumerate(zip(feature_names, 
                                                                    components[0],
                                                                    components[1])):
                    if i >= 5:  # Show top 5 features only
                        break
                    ax.arrow(0, 0, loading1*scale*0.5, loading2*scale*0.5,
                            head_width=0.05*scale, head_length=0.02*scale,
                            fc='red', ec='red', alpha=0.7)
                    ax.text(loading1*scale*0.55, loading2*scale*0.55, feat,
                           fontsize=8, color='red')
        
        plt.tight_layout()
        return fig
    
    def plot_metric_stability(self, train_metrics: List[float],
                             val_metrics: List[float],
                             test_metrics: List[float],
                             metric_name: str = "Metric",
                             title: str = "Metric Stability Across Splits") -> plt.Figure:
        """Plot metric stability across train/val/test splits."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        splits = ['Train', 'Validation', 'Test']
        
        # If single values, convert to lists
        if not isinstance(train_metrics, list):
            train_metrics = [train_metrics]
        if not isinstance(val_metrics, list):
            val_metrics = [val_metrics]
        if not isinstance(test_metrics, list):
            test_metrics = [test_metrics]
        
        means = [np.mean(train_metrics), np.mean(val_metrics), np.mean(test_metrics)]
        stds = [np.std(train_metrics), np.std(val_metrics), np.std(test_metrics)]
        
        x = np.arange(len(splits))
        ax.bar(x, means, yerr=stds, capsize=5, color=self.colors[:3], edgecolor='black')
        
        ax.set_xlabel('Data Split')
        ax.set_ylabel(metric_name)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(splits)
        
        # Add value labels
        for i, (mean, std) in enumerate(zip(means, stds)):
            ax.text(i, mean + std + 0.02, f'{mean:.3f}', ha='center')
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def save_figure(fig: plt.Figure, filepath: str, dpi: int = 150):
        """Save figure to file."""
        fig.savefig(filepath, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
    
    @staticmethod
    def close_all():
        """Close all figures."""
        plt.close('all')
