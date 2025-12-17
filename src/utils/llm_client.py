"""
Ollama LLM Client for generating natural language justifications.

This module handles all communication with the Ollama API.
The LLM is used ONLY for generating justifications - Python makes all decisions.
"""

import requests
import json
from typing import Optional
import sys
sys.path.insert(0, str(__file__).rsplit("src", 1)[0])
from config import OLLAMA_BASE_URL, MODEL_NAME


class OllamaClient:
    """Client for interacting with Ollama API to generate justifications."""
    
    def __init__(self, base_url: str = OLLAMA_BASE_URL, model: str = MODEL_NAME):
        self.base_url = base_url
        self.model = model
        self._connected = None
    
    def check_connection(self) -> tuple[bool, list[str]]:
        """Check if Ollama is running and return available models."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()
            models = [m["name"] for m in response.json().get("models", [])]
            self._connected = True
            return True, models
        except requests.exceptions.ConnectionError:
            self._connected = False
            return False, []
        except Exception:
            self._connected = False
            return False, []
    
    def is_model_available(self) -> bool:
        """Check if the configured model is available."""
        connected, models = self.check_connection()
        if not connected:
            return False
        return self.model in models
    
    def generate_justification(self, prompt: str, context: dict) -> str:
        """
        Generate a natural language justification for a decision.
        
        Args:
            prompt: The justification request (e.g., "Justify the 80/20 train/test split")
            context: Dictionary with dataset statistics to include
            
        Returns:
            Generated justification text, or template fallback if LLM unavailable
        """
        if self._connected is None:
            self.check_connection()
        
        if not self._connected:
            return self._fallback_justification(prompt, context)
        
        # Build structured prompt with context
        full_prompt = self._build_prompt(prompt, context)
        
        try:
            response = self._call_ollama(full_prompt)
            return response if response else self._fallback_justification(prompt, context)
        except Exception:
            return self._fallback_justification(prompt, context)
    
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
    
    def _call_ollama(self, prompt: str) -> Optional[str]:
        """Make API call to Ollama and return response text."""
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,  # Lower for more consistent output
                "num_predict": 150   # Limit response length
            }
        }
        
        try:
            response = requests.post(url, json=payload, timeout=30)
            response.raise_for_status()
            return response.json().get("response", "").strip()
        except Exception:
            return None
    
    def answer_question(self, question: str, analysis_context: str) -> str:
        """
        Answer a question about the analysis results using the LLM.
        
        Args:
            question: User's question about the analysis
            analysis_context: String containing analysis results and statistics
            
        Returns:
            Generated answer, or fallback response if LLM unavailable
        """
        if self._connected is None:
            self.check_connection()
        
        if not self._connected:
            return self._fallback_answer(question)
        
        # Build prompt for Q&A
        full_prompt = f"""You are a statistical analysis assistant helping a user understand their analysis results.

Analysis Results:
{analysis_context}

User Question: {question}

Provide a clear, informative answer based on the analysis results above. Be specific, reference the actual numbers and metrics when relevant, and explain concepts in an accessible way.

Answer:"""
        
        try:
            response = self._call_ollama_chat(full_prompt)
            return response if response else self._fallback_answer(question)
        except Exception:
            return self._fallback_answer(question)
    
    def _call_ollama_chat(self, prompt: str) -> Optional[str]:
        """Make API call to Ollama for chat/Q&A and return response text."""
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.5,  # Slightly higher for conversational responses
                "num_predict": 300   # Allow longer responses for Q&A
            }
        }
        
        try:
            response = requests.post(url, json=payload, timeout=45)
            response.raise_for_status()
            return response.json().get("response", "").strip()
        except Exception:
            return None
    
    def _fallback_answer(self, question: str) -> str:
        """Generate a fallback answer when LLM is unavailable."""
        question_lower = question.lower()
        
        if any(word in question_lower for word in ["accuracy", "performance", "good", "well"]):
            return "The model's performance can be evaluated by looking at the metrics provided, particularly the accuracy/RMSE values and the confidence intervals. A good model should show significant improvement over the baseline."
        
        if any(word in question_lower for word in ["confidence", "interval", "ci"]):
            return "The 95% confidence intervals indicate the range where we expect the true model performance to lie with 95% confidence. Narrower intervals suggest more reliable estimates."
        
        if any(word in question_lower for word in ["baseline", "comparison"]):
            return "The baseline model provides a simple benchmark for comparison. The main model should significantly outperform the baseline to demonstrate that the modeling approach adds value."
        
        if any(word in question_lower for word in ["feature", "important"]):
            return "Feature importance shows which features contribute most to the model's predictions. Higher values indicate features that are more influential in making predictions."
        
        if any(word in question_lower for word in ["why", "reason", "how"]):
            return "I'm currently running in offline mode. Please refer to the justifications in the Preprocessing tab and the metrics in the Evaluation tab for detailed explanations of the decisions and results."
        
        return "I'm currently running in offline mode with limited capabilities. Please check the analysis tabs above for detailed information about your results, or ensure the LLM service is running for interactive Q&A."
    
    def _fallback_justification(self, prompt: str, context: dict) -> str:
        """Generate template-based justification when LLM is unavailable."""
        # Extract common context values
        n_samples = context.get("n_samples", "unknown")
        n_features = context.get("n_features", "unknown")
        
        # Template-based fallbacks for common decisions
        if "split" in prompt.lower():
            if isinstance(n_samples, int) and n_samples < 1000:
                return f"An 80/20 train/test split was chosen due to the relatively small dataset size ({n_samples} samples). This ratio preserves sufficient training data while maintaining a meaningful test set for evaluation."
            return f"A 75/25 train/test split was applied to balance training data availability with test set reliability for {n_samples} samples."
        
        if "stratif" in prompt.lower():
            return "Stratified sampling was applied to maintain class proportions in both train and test sets, ensuring representative evaluation across all classes."
        
        if "missing" in prompt.lower() or "imputation" in prompt.lower():
            return "Missing values were handled using median imputation for numeric features (robust to outliers) and mode imputation for categorical features (preserves most common category)."
        
        if "encoding" in prompt.lower():
            return "One-hot encoding was applied to categorical features with low cardinality to preserve information without introducing ordinality assumptions."
        
        if "baseline" in prompt.lower():
            return "A baseline model establishes the minimum performance threshold that any meaningful model must exceed, providing context for evaluating the main model's improvement."
        
        if "confidence" in prompt.lower() or "bootstrap" in prompt.lower():
            return "Bootstrap resampling (1000 iterations) was used to estimate 95% confidence intervals, providing a robust measure of model performance variability."
        
        # Generic fallback
        return f"This decision was made based on dataset characteristics ({n_samples} samples, {n_features} features) following standard statistical best practices."
