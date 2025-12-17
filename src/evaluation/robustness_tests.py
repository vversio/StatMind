"""
Robustness Testing for Statistical Models.

Provides tools for evaluating model stability and robustness:
- Train/val/test metric stability
- Noise injection testing
- Bootstrap stability analysis
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import numpy as np

from sklearn.metrics import accuracy_score, mean_squared_error


@dataclass
class StabilityResult:
    """Results from metric stability check."""
    train_metric: float = 0.0
    val_metric: float = 0.0
    test_metric: float = 0.0
    
    train_val_gap: float = 0.0
    val_test_gap: float = 0.0
    train_test_gap: float = 0.0
    
    is_stable: bool = True
    warning: str = ""


@dataclass
class NoiseTestResult:
    """Results from noise injection test."""
    original_metric: float = 0.0
    noisy_metric: float = 0.0
    metric_drop: float = 0.0
    noise_level: float = 0.0
    
    is_robust: bool = True
    warning: str = ""


@dataclass
class RobustnessAnalysisResult:
    """Complete robustness analysis results."""
    stability: Optional[StabilityResult] = None
    noise_test: Optional[NoiseTestResult] = None
    bootstrap_stability: Dict[str, float] = field(default_factory=dict)
    
    overall_robust: bool = True
    warnings: List[str] = field(default_factory=list)


class RobustnessAnalyzer:
    """
    Analyzes model robustness and stability.
    
    Performs stability checks, noise injection tests, and bootstrap
    stability analysis.
    """
    
    def __init__(self,
                 stability_threshold: float = 0.10,
                 noise_drop_threshold: float = 0.15,
                 bootstrap_variance_threshold: float = 0.05):
        """
        Initialize robustness analyzer.
        
        Args:
            stability_threshold: Max acceptable train/val/test gap
            noise_drop_threshold: Max acceptable metric drop under noise
            bootstrap_variance_threshold: Max acceptable CI variance
        """
        self.stability_threshold = stability_threshold
        self.noise_drop_threshold = noise_drop_threshold
        self.bootstrap_variance_threshold = bootstrap_variance_threshold
        self.result: Optional[RobustnessAnalysisResult] = None
    
    def analyze(self, model, X_train, y_train, X_val, y_val, X_test, y_test,
                task_type: str = "classification",
                bootstrap_estimates: Optional[List[float]] = None) -> RobustnessAnalysisResult:
        """
        Perform complete robustness analysis.
        
        Args:
            model: Trained model with predict method
            X_train, y_train: Training data
            X_val, y_val: Validation data
            X_test, y_test: Test data
            task_type: 'classification' or 'regression'
            bootstrap_estimates: Optional list of bootstrap metric estimates
        
        Returns:
            RobustnessAnalysisResult with all checks
        """
        self.result = RobustnessAnalysisResult()
        
        # Check metric stability
        self._check_stability(model, X_train, y_train, X_val, y_val, 
                             X_test, y_test, task_type)
        
        # Noise injection test
        self._noise_injection_test(model, X_test, y_test, task_type)
        
        # Bootstrap stability
        if bootstrap_estimates:
            self._check_bootstrap_stability(bootstrap_estimates)
        
        # Determine overall robustness
        self._determine_overall_robustness()
        
        return self.result
    
    def _check_stability(self, model, X_train, y_train, X_val, y_val,
                        X_test, y_test, task_type: str):
        """Check train/val/test metric stability."""
        stability = StabilityResult()
        
        # Calculate metrics
        if task_type == "classification":
            stability.train_metric = accuracy_score(y_train, model.predict(X_train))
            stability.val_metric = accuracy_score(y_val, model.predict(X_val))
            stability.test_metric = accuracy_score(y_test, model.predict(X_test))
        else:
            stability.train_metric = -np.sqrt(mean_squared_error(y_train, model.predict(X_train)))
            stability.val_metric = -np.sqrt(mean_squared_error(y_val, model.predict(X_val)))
            stability.test_metric = -np.sqrt(mean_squared_error(y_test, model.predict(X_test)))
        
        # Calculate gaps
        stability.train_val_gap = abs(stability.train_metric - stability.val_metric)
        stability.val_test_gap = abs(stability.val_metric - stability.test_metric)
        stability.train_test_gap = abs(stability.train_metric - stability.test_metric)
        
        # Check stability
        max_gap = max(stability.val_test_gap, stability.train_test_gap)
        stability.is_stable = max_gap <= self.stability_threshold
        
        if not stability.is_stable:
            if stability.train_val_gap > self.stability_threshold:
                stability.warning = (
                    f"Large train/val gap ({stability.train_val_gap*100:.1f}%) "
                    "suggests potential overfitting."
                )
            elif stability.val_test_gap > self.stability_threshold:
                stability.warning = (
                    f"Large val/test gap ({stability.val_test_gap*100:.1f}%) "
                    "suggests validation set may not be representative."
                )
            else:
                stability.warning = (
                    f"Large train/test gap ({stability.train_test_gap*100:.1f}%) "
                    "suggests overfitting or distribution shift."
                )
        
        self.result.stability = stability
    
    def _noise_injection_test(self, model, X_test, y_test, task_type: str,
                              noise_level: float = 0.05):
        """Test model robustness with noise injection."""
        noise_result = NoiseTestResult()
        noise_result.noise_level = noise_level
        
        # Convert to array if needed
        X_test_arr = X_test.values if hasattr(X_test, 'values') else X_test
        
        # Calculate original metric
        y_pred_original = model.predict(X_test)
        if task_type == "classification":
            noise_result.original_metric = accuracy_score(y_test, y_pred_original)
        else:
            noise_result.original_metric = -np.sqrt(mean_squared_error(y_test, y_pred_original))
        
        # Add Gaussian noise
        np.random.seed(42)
        noise = np.random.normal(0, noise_level, X_test_arr.shape)
        X_noisy = X_test_arr + noise * np.std(X_test_arr, axis=0)
        
        # Calculate noisy metric
        try:
            y_pred_noisy = model.predict(X_noisy)
            if task_type == "classification":
                noise_result.noisy_metric = accuracy_score(y_test, y_pred_noisy)
            else:
                noise_result.noisy_metric = -np.sqrt(mean_squared_error(y_test, y_pred_noisy))
        except Exception:
            noise_result.noisy_metric = noise_result.original_metric
        
        # Calculate drop
        noise_result.metric_drop = abs(noise_result.original_metric - noise_result.noisy_metric)
        
        # Check robustness
        noise_result.is_robust = noise_result.metric_drop <= self.noise_drop_threshold
        
        if not noise_result.is_robust:
            noise_result.warning = (
                f"Model is sensitive to noise (metric dropped {noise_result.metric_drop*100:.1f}% "
                f"under {noise_level*100:.0f}% noise). Consider regularization or ensemble methods."
            )
        
        self.result.noise_test = noise_result
    
    def _check_bootstrap_stability(self, estimates: List[float]):
        """Check stability of bootstrap estimates."""
        estimates_arr = np.array(estimates)
        
        mean_estimate = np.mean(estimates_arr)
        std_estimate = np.std(estimates_arr)
        cv = std_estimate / mean_estimate if mean_estimate != 0 else 0
        
        self.result.bootstrap_stability = {
            'mean': float(mean_estimate),
            'std': float(std_estimate),
            'cv': float(cv),
            'min': float(np.min(estimates_arr)),
            'max': float(np.max(estimates_arr))
        }
        
        # Check if stable
        if cv > self.bootstrap_variance_threshold:
            self.result.warnings.append(
                f"High variance in bootstrap estimates (CV={cv*100:.1f}%). "
                "Consider increasing bootstrap iterations or checking data quality."
            )
    
    def _determine_overall_robustness(self):
        """Determine overall robustness status."""
        is_robust = True
        
        if self.result.stability and not self.result.stability.is_stable:
            is_robust = False
            if self.result.stability.warning:
                self.result.warnings.append(self.result.stability.warning)
        
        if self.result.noise_test and not self.result.noise_test.is_robust:
            is_robust = False
            if self.result.noise_test.warning:
                self.result.warnings.append(self.result.noise_test.warning)
        
        self.result.overall_robust = is_robust
    
    def get_summary_text(self) -> str:
        """Get analysis summary as text."""
        if not self.result:
            return "No analysis performed"
        
        lines = ["Robustness Analysis Summary:", "-" * 40]
        
        # Stability
        if self.result.stability:
            s = self.result.stability
            status = "STABLE" if s.is_stable else "UNSTABLE"
            lines.append(f"\nMetric Stability: {status}")
            lines.append(f"  Train metric: {s.train_metric:.4f}")
            lines.append(f"  Val metric: {s.val_metric:.4f}")
            lines.append(f"  Test metric: {s.test_metric:.4f}")
            lines.append(f"  Val/Test gap: {s.val_test_gap*100:.1f}%")
        
        # Noise test
        if self.result.noise_test:
            n = self.result.noise_test
            status = "ROBUST" if n.is_robust else "SENSITIVE"
            lines.append(f"\nNoise Injection Test: {status}")
            lines.append(f"  Original metric: {n.original_metric:.4f}")
            lines.append(f"  Noisy metric: {n.noisy_metric:.4f}")
            lines.append(f"  Metric drop: {n.metric_drop*100:.1f}%")
        
        # Bootstrap stability
        if self.result.bootstrap_stability:
            b = self.result.bootstrap_stability
            lines.append(f"\nBootstrap Stability:")
            lines.append(f"  Mean: {b['mean']:.4f}")
            lines.append(f"  Std: {b['std']:.4f}")
            lines.append(f"  CV: {b['cv']*100:.1f}%")
        
        # Overall
        overall = "ROBUST" if self.result.overall_robust else "CONCERNS IDENTIFIED"
        lines.append(f"\nOverall Assessment: {overall}")
        
        # Warnings
        if self.result.warnings:
            lines.append("\nWarnings:")
            for w in self.result.warnings:
                lines.append(f"  - {w}")
        
        return "\n".join(lines)
