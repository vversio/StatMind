"""
Bias Analysis for Statistical Models.

Provides tools for analyzing model fairness and bias:
- Per-class performance metrics
- Class imbalance detection
- Performance gap analysis
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)


@dataclass
class PerClassMetrics:
    """Metrics for a single class."""
    class_label: Any
    support: int  # Number of samples
    precision: float
    recall: float
    f1_score: float


@dataclass
class BiasAnalysisResult:
    """Results from bias analysis."""
    per_class_metrics: List[PerClassMetrics] = field(default_factory=list)
    
    # Imbalance metrics
    is_imbalanced: bool = False
    imbalance_ratio: float = 1.0
    majority_class: Any = None
    minority_class: Any = None
    
    # Performance gaps
    performance_gap: float = 0.0
    best_performing_class: Any = None
    worst_performing_class: Any = None
    
    # Warnings
    warnings: List[str] = field(default_factory=list)


class BiasAnalyzer:
    """
    Analyzes model bias and fairness.
    
    Computes per-class metrics, detects imbalance, and identifies
    performance gaps that may indicate bias.
    """
    
    def __init__(self, 
                 imbalance_threshold: float = 3.0,
                 gap_warning_threshold: float = 0.20):
        """
        Initialize bias analyzer.
        
        Args:
            imbalance_threshold: Ratio threshold for imbalance warning
            gap_warning_threshold: Performance gap threshold for warning
        """
        self.imbalance_threshold = imbalance_threshold
        self.gap_warning_threshold = gap_warning_threshold
        self.result: Optional[BiasAnalysisResult] = None
    
    def analyze(self, y_true: np.ndarray, y_pred: np.ndarray,
                labels: Optional[List] = None) -> BiasAnalysisResult:
        """
        Perform bias analysis.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: Optional list of class labels
        
        Returns:
            BiasAnalysisResult with all metrics
        """
        self.result = BiasAnalysisResult()
        
        # Get unique classes
        if labels is None:
            labels = np.unique(np.concatenate([y_true, y_pred]))
        
        # Calculate per-class metrics
        self._calculate_per_class_metrics(y_true, y_pred, labels)
        
        # Detect class imbalance
        self._detect_imbalance(y_true)
        
        # Calculate performance gaps
        self._calculate_performance_gaps()
        
        # Generate warnings
        self._generate_warnings()
        
        return self.result
    
    def _calculate_per_class_metrics(self, y_true: np.ndarray, 
                                     y_pred: np.ndarray, labels: List):
        """Calculate precision, recall, F1 for each class."""
        for label in labels:
            # Binary mask for this class
            y_true_binary = (y_true == label).astype(int)
            y_pred_binary = (y_pred == label).astype(int)
            
            support = y_true_binary.sum()
            
            if support == 0:
                continue
            
            # Calculate metrics
            try:
                precision = precision_score(y_true_binary, y_pred_binary, zero_division=0)
                recall = recall_score(y_true_binary, y_pred_binary, zero_division=0)
                f1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)
            except Exception:
                precision = recall = f1 = 0.0
            
            metrics = PerClassMetrics(
                class_label=label,
                support=int(support),
                precision=precision,
                recall=recall,
                f1_score=f1
            )
            self.result.per_class_metrics.append(metrics)
    
    def _detect_imbalance(self, y_true: np.ndarray):
        """Detect class imbalance."""
        unique, counts = np.unique(y_true, return_counts=True)
        
        if len(counts) < 2:
            return
        
        max_count = counts.max()
        min_count = counts.min()
        
        self.result.imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
        self.result.is_imbalanced = self.result.imbalance_ratio > self.imbalance_threshold
        
        self.result.majority_class = unique[counts.argmax()]
        self.result.minority_class = unique[counts.argmin()]
    
    def _calculate_performance_gaps(self):
        """Calculate performance gaps between classes."""
        if not self.result.per_class_metrics:
            return
        
        f1_scores = [(m.class_label, m.f1_score) for m in self.result.per_class_metrics]
        
        if not f1_scores:
            return
        
        best = max(f1_scores, key=lambda x: x[1])
        worst = min(f1_scores, key=lambda x: x[1])
        
        self.result.best_performing_class = best[0]
        self.result.worst_performing_class = worst[0]
        self.result.performance_gap = best[1] - worst[1]
    
    def _generate_warnings(self):
        """Generate warnings based on analysis."""
        warnings = []
        
        # Imbalance warning
        if self.result.is_imbalanced:
            warnings.append(
                f"Severe class imbalance detected ({self.result.imbalance_ratio:.1f}:1 ratio). "
                f"Majority class: {self.result.majority_class}, "
                f"Minority class: {self.result.minority_class}. "
                "Consider using stratified sampling or class weights."
            )
        
        # Performance gap warning
        if self.result.performance_gap > self.gap_warning_threshold:
            warnings.append(
                f"Large performance gap ({self.result.performance_gap*100:.1f}%) between "
                f"best class ({self.result.best_performing_class}) and "
                f"worst class ({self.result.worst_performing_class}). "
                "Model may be biased toward certain classes."
            )
        
        self.result.warnings = warnings
    
    def get_summary_dataframe(self) -> pd.DataFrame:
        """Get per-class metrics as a DataFrame."""
        if not self.result or not self.result.per_class_metrics:
            return pd.DataFrame()
        
        return pd.DataFrame([
            {
                'Class': m.class_label,
                'Support': m.support,
                'Precision': m.precision,
                'Recall': m.recall,
                'F1-Score': m.f1_score
            }
            for m in self.result.per_class_metrics
        ])
    
    def get_summary_text(self) -> str:
        """Get analysis summary as text."""
        if not self.result:
            return "No analysis performed"
        
        lines = ["Bias Analysis Summary:", "-" * 40]
        
        # Per-class metrics
        lines.append("\nPer-Class Performance:")
        for m in self.result.per_class_metrics:
            lines.append(
                f"  Class {m.class_label}: F1={m.f1_score:.3f}, "
                f"Precision={m.precision:.3f}, Recall={m.recall:.3f} "
                f"(n={m.support})"
            )
        
        # Imbalance
        lines.append(f"\nClass Imbalance Ratio: {self.result.imbalance_ratio:.2f}:1")
        if self.result.is_imbalanced:
            lines.append("  [WARNING] Severe imbalance detected")
        
        # Performance gap
        lines.append(f"\nPerformance Gap: {self.result.performance_gap*100:.1f}%")
        if self.result.performance_gap > self.gap_warning_threshold:
            lines.append("  [WARNING] Large performance gap")
        
        # Warnings
        if self.result.warnings:
            lines.append("\nWarnings:")
            for w in self.result.warnings:
                lines.append(f"  - {w}")
        
        return "\n".join(lines)
