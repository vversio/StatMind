"""
Autonomous Statistical Agent - Streamlit UI

One-click autonomous analysis: Upload CSV -> Click button -> Get complete report

Enhanced with:
- Multiple model comparison
- Train/Val/Test split visualization
- Bias analysis display
- Robustness evaluation display
- Interactive visualizations
"""

import streamlit as st
import pandas as pd
from datetime import datetime
from pathlib import Path
import sys
import re
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from config import MODEL_NAME, OUTPUT_DIR
from src.agent.agent_core import AutonomousAgent
from src.utils.llm_client import OllamaClient


def normalize_justification_text(text: str) -> str:
    """
    Normalize justification text by converting markdown headings to bold text.
    This ensures consistent formatting without large headings.
    """
    if not text:
        return text
    
    # Convert markdown headings (##, ###, ####, etc.) to bold text
    # Pattern: matches lines starting with 1-6 # followed by space and text
    def replace_heading(match):
        heading_text = match.group(1).strip()
        return f"**{heading_text}**"
    
    # Replace headings at start of line (with optional leading whitespace)
    # Matches: optional whitespace, 1-6 #, space, then the heading text
    text = re.sub(r'^\s*#{1,6}\s+(.+)$', replace_heading, text, flags=re.MULTILINE)
    
    return text


def build_analysis_context(agent) -> str:
    """
    Build a structured context string from analysis results for the chat assistant.
    """
    info = agent.dataset_info
    prep = agent.preprocessing
    baseline = agent.baseline_results
    main = agent.main_results
    confidence_intervals = agent.confidence_intervals
    
    context_parts = []
    
    # Dataset information
    context_parts.append("DATASET INFORMATION:")
    context_parts.append(f"- Total Samples: {info.n_samples}")
    context_parts.append(f"- Number of Features: {info.n_features}")
    context_parts.append(f"- Task Type: {info.task_type.title()}")
    context_parts.append(f"- Target Column: {info.target_column}")
    
    # Split information
    if prep.val_ratio > 0:
        split_str = f"{int(prep.train_ratio*100)}/{int(prep.val_ratio*100)}/{int(prep.test_ratio*100)}"
        context_parts.append(f"- Train/Val/Test Split: {split_str}")
    else:
        split_str = f"{int(prep.train_ratio*100)}/{int(prep.test_ratio*100)}"
        context_parts.append(f"- Train/Test Split: {split_str}")
    context_parts.append(f"- Stratified Sampling: {'Yes' if prep.stratify else 'No'}")
    context_parts.append("")
    
    # All baseline models
    context_parts.append("BASELINE MODELS:")
    for name, res in agent.all_baseline_results.items():
        if info.task_type == "classification":
            context_parts.append(f"- {res.model_name}: Accuracy={res.accuracy*100:.2f}%, F1={res.f1*100:.2f}%")
        else:
            context_parts.append(f"- {res.model_name}: RMSE={res.rmse:.4f}, R2={res.r2:.4f}")
    context_parts.append("")
    
    # All main models
    context_parts.append("MAIN MODELS:")
    for name, res in agent.all_main_results.items():
        is_best = " [BEST]" if res.model_name == main.model_name else ""
        if info.task_type == "classification":
            context_parts.append(f"- {res.model_name}{is_best}: Accuracy={res.accuracy*100:.2f}%, F1={res.f1*100:.2f}%")
        else:
            context_parts.append(f"- {res.model_name}{is_best}: RMSE={res.rmse:.4f}, R2={res.r2:.4f}")
    context_parts.append("")
    
    # Best model comparison
    context_parts.append("BEST MODEL PERFORMANCE:")
    if info.task_type == "classification":
        context_parts.append(f"- Best Baseline: {baseline.model_name} (Accuracy: {baseline.accuracy*100:.2f}%)")
        context_parts.append(f"- Best Main: {main.model_name} (Accuracy: {main.accuracy*100:.2f}%)")
        improvement = (main.accuracy - baseline.accuracy) * 100
        context_parts.append(f"- Improvement: +{improvement:.2f} percentage points")
    else:
        context_parts.append(f"- Best Baseline: {baseline.model_name} (RMSE: {baseline.rmse:.4f})")
        context_parts.append(f"- Best Main: {main.model_name} (RMSE: {main.rmse:.4f})")
        improvement = baseline.rmse - main.rmse
        context_parts.append(f"- RMSE Improvement: {improvement:.4f}")
    context_parts.append("")
    
    # Confidence intervals
    if confidence_intervals:
        context_parts.append("95% CONFIDENCE INTERVALS:")
        for ci in confidence_intervals:
            if ci.metric_name in ['accuracy', 'precision', 'recall', 'f1']:
                context_parts.append(
                    f"- {ci.metric_name.upper()}: {ci.point_estimate*100:.2f}% "
                    f"[{ci.ci_lower*100:.2f}%, {ci.ci_upper*100:.2f}%]"
                )
            else:
                context_parts.append(
                    f"- {ci.metric_name.upper()}: {ci.point_estimate:.4f} "
                    f"[{ci.ci_lower:.4f}, {ci.ci_upper:.4f}]"
                )
        context_parts.append("")
    
    # Bias analysis
    if agent.bias_results:
        context_parts.append("BIAS ANALYSIS:")
        context_parts.append(f"- Class Imbalance Ratio: {agent.bias_results.imbalance_ratio:.2f}:1")
        context_parts.append(f"- Performance Gap: {agent.bias_results.performance_gap*100:.1f}%")
        if agent.bias_results.warnings:
            for w in agent.bias_results.warnings:
                context_parts.append(f"- Warning: {w}")
        context_parts.append("")
    
    # Robustness
    if agent.robustness_results:
        context_parts.append("ROBUSTNESS EVALUATION:")
        if agent.robustness_results.stability:
            s = agent.robustness_results.stability
            context_parts.append(f"- Metric Stability: {'STABLE' if s.is_stable else 'UNSTABLE'}")
            context_parts.append(f"- Val/Test Gap: {s.val_test_gap*100:.1f}%")
        if agent.robustness_results.noise_test:
            n = agent.robustness_results.noise_test
            context_parts.append(f"- Noise Test: {'ROBUST' if n.is_robust else 'SENSITIVE'}")
        context_parts.append("")
    
    # Feature importance
    if main.feature_importance:
        context_parts.append("TOP FEATURE IMPORTANCE:")
        for i, (feature, importance) in enumerate(main.feature_importance.items(), 1):
            context_parts.append(f"- {i}. {feature}: {importance:.4f}")
    
    return "\n".join(context_parts)


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Autonomous Statistical Agent",
    page_icon="*",
    layout="wide"
)


# ============================================================================
# SIDEBAR - Instructions and Status
# ============================================================================
with st.sidebar:
    st.title("Statistical Agent")
    st.markdown("---")
    
    st.subheader("How to Use")
    st.markdown("""
    1. Upload a CSV dataset
    2. Select target column (or auto-detect)
    3. Click "Run Autonomous Analysis"
    4. Wait 30-60 seconds
    5. Download your report
    """)
    
    st.markdown("---")
    st.subheader("Connection Status")
    
    # Check Ollama connection
    llm_client = OllamaClient()
    connected, models = llm_client.check_connection()
    
    if connected:
        if MODEL_NAME in models:
            st.success("LLM Connected")
            st.caption(f"Model: {MODEL_NAME}")
        else:
            st.warning("LLM Connected (model not found)")
            st.caption(f"Available: {', '.join(models[:3])}")
            st.caption("Using template justifications")
    else:
        st.warning("LLM Offline")
        st.caption("Using template justifications")
    
    st.markdown("---")
    st.subheader("About")
    st.markdown("""
    This agent automatically:
    - Analyzes dataset structure
    - Applies feature engineering
    - Trains multiple baselines & models
    - Runs ANOVA/PCA analysis
    - Evaluates bias & robustness
    - Calculates 95% CIs
    - Generates visualizations
    - Creates rubric-compliant reports
    """)


# ============================================================================
# MAIN CONTENT
# ============================================================================
st.title("Autonomous Statistical Analysis Agent")
st.markdown("Upload a dataset and get a complete statistical analysis report in one click.")

# Initialize session state
if "analysis_complete" not in st.session_state:
    st.session_state.analysis_complete = False
if "report" not in st.session_state:
    st.session_state.report = ""
if "agent" not in st.session_state:
    st.session_state.agent = None
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []


# ============================================================================
# FILE UPLOAD SECTION
# ============================================================================
st.header("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"],
    help="Upload a CSV file with your dataset. The last column will be used as the target by default."
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Data Preview (First 5 Rows)")
            st.dataframe(df.head(), use_container_width=True)
        
        with col2:
            st.subheader("Dataset Info")
            st.metric("Samples", df.shape[0])
            st.metric("Features", df.shape[1] - 1)
            st.metric("Columns", df.shape[1])
        
        # ====================================================================
        # TARGET COLUMN SELECTION
        # ====================================================================
        st.header("2. Select Target Column")
        
        target_options = ["Auto-detect"] + list(df.columns)
        target_column = st.selectbox(
            "Target Column",
            options=target_options,
            index=0,
            help="The column to predict. 'Auto-detect' will select the last column or common target names."
        )
        
        if target_column == "Auto-detect":
            target_column = None
            st.info("Target will be auto-detected (last column or columns named 'target', 'label', 'class', etc.)")
        else:
            st.info(f"Target column: **{target_column}**")
        
        # ====================================================================
        # RUN ANALYSIS BUTTON
        # ====================================================================
        st.header("3. Run Analysis")
        
        if st.button("Run Autonomous Analysis", type="primary", use_container_width=True):
            st.session_state.analysis_complete = False
            st.session_state.report = ""
            
            # Progress container
            progress_container = st.empty()
            status_container = st.empty()
            
            # Create progress bar
            progress_bar = progress_container.progress(0)
            
            def update_progress(phase: str, pct: int):
                progress_bar.progress(pct / 100)
                status_container.info(f"{phase}")
            
            try:
                # Run analysis
                agent = AutonomousAgent(llm_client=llm_client)
                report = agent.run_analysis(
                    df=df,
                    target_column=target_column,
                    progress_callback=update_progress
                )
                
                st.session_state.report = report
                st.session_state.agent = agent
                st.session_state.analysis_complete = True
                
                # Clear progress
                progress_container.empty()
                status_container.empty()
                
                st.success("Analysis complete!")
                st.balloons()
                
            except Exception as e:
                progress_container.empty()
                status_container.empty()
                st.error(f"Analysis failed: {str(e)}")
                st.exception(e)
        
        # ====================================================================
        # RESULTS DISPLAY
        # ====================================================================
        if st.session_state.analysis_complete and st.session_state.report:
            st.header("4. Analysis Results")
            
            agent = st.session_state.agent
            report = st.session_state.report
            
            # Tabs for different report sections
            tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
                "Preprocessing",
                "Model Comparison", 
                "Evaluation",
                "Visualizations",
                "Full Report",
                "Chat Assistant"
            ])
            
            with tab1:
                st.subheader("Data Preprocessing Report")
                if agent.dataset_info:
                    info = agent.dataset_info
                    prep = agent.preprocessing
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("**Dataset Summary**")
                        st.write(f"- Samples: {info.n_samples}")
                        st.write(f"- Features: {info.n_features}")
                        st.write(f"- Task Type: {info.task_type.title()}")
                        st.write(f"- Target: {info.target_column}")
                    
                    with col2:
                        st.markdown("**Data Splits**")
                        if prep.val_ratio > 0:
                            st.write(f"- Train: {int(prep.train_ratio*100)}% ({len(agent._X_train)} samples)")
                            st.write(f"- Validation: {int(prep.val_ratio*100)}% ({len(agent._X_val)} samples)")
                            st.write(f"- Test: {int(prep.test_ratio*100)}% ({len(agent._X_test)} samples)")
                        else:
                            st.write(f"- Train: {int(prep.train_ratio*100)}%")
                            st.write(f"- Test: {int(prep.test_ratio*100)}%")
                        st.write(f"- Stratified: {'Yes' if prep.stratify else 'No'}")
                    
                    # Feature Engineering
                    if prep.feature_engineering_applied:
                        st.markdown("---")
                        st.markdown("**Feature Engineering**")
                        if prep.feature_engineering_summary:
                            st.code(prep.feature_engineering_summary)
                    
                    st.markdown("---")
                    st.markdown("**Justifications**")
                    
                    # Train/Val/Test Split Justification
                    with st.expander("Data Split Justification", expanded=True):
                        normalized_text = normalize_justification_text(prep.split_justification)
                        st.markdown(normalized_text)
                    
                    # Stratification Justification (if applicable)
                    if prep.stratify_justification:
                        with st.expander("Stratification Justification", expanded=True):
                            normalized_text = normalize_justification_text(prep.stratify_justification)
                            st.markdown(normalized_text)
                    
                    # Feature Engineering Justification
                    if prep.feature_engineering_justification:
                        with st.expander("Feature Engineering Justification", expanded=False):
                            normalized_text = normalize_justification_text(prep.feature_engineering_justification)
                            st.markdown(normalized_text)
            
            with tab2:
                st.subheader("Model Comparison Report")
                
                if agent.all_baseline_results and agent.all_main_results:
                    # Baseline Models Table
                    st.markdown("**Baseline Models**")
                    baseline_data = []
                    for name, res in agent.all_baseline_results.items():
                        if info.task_type == "classification":
                            baseline_data.append({
                                "Model": res.model_name,
                                "Accuracy": f"{res.accuracy*100:.2f}%",
                                "Precision": f"{res.precision*100:.2f}%",
                                "Recall": f"{res.recall*100:.2f}%",
                                "F1-Score": f"{res.f1*100:.2f}%"
                            })
                        else:
                            baseline_data.append({
                                "Model": res.model_name,
                                "RMSE": f"{res.rmse:.4f}",
                                "MAE": f"{res.mae:.4f}",
                                "R-squared": f"{res.r2:.4f}"
                            })
                    
                    st.dataframe(pd.DataFrame(baseline_data), use_container_width=True, hide_index=True)
                    
                    st.markdown("---")
                    
                    # Main Models Table
                    st.markdown("**Main Models**")
                    main_data = []
                    best_model_name = agent.main_results.model_name if agent.main_results else ""
                    
                    for name, res in agent.all_main_results.items():
                        is_best = res.model_name == best_model_name
                        if info.task_type == "classification":
                            main_data.append({
                                "Model": f"{res.model_name} {'[BEST]' if is_best else ''}",
                                "Accuracy": f"{res.accuracy*100:.2f}%",
                                "Precision": f"{res.precision*100:.2f}%",
                                "Recall": f"{res.recall*100:.2f}%",
                                "F1-Score": f"{res.f1*100:.2f}%",
                                "Val F1": f"{res.val_f1*100:.2f}%" if res.val_f1 > 0 else "N/A"
                            })
                        else:
                            main_data.append({
                                "Model": f"{res.model_name} {'[BEST]' if is_best else ''}",
                                "RMSE": f"{res.rmse:.4f}",
                                "MAE": f"{res.mae:.4f}",
                                "R-squared": f"{res.r2:.4f}",
                                "Val R2": f"{res.val_r2:.4f}" if res.val_r2 != 0 else "N/A"
                            })
                    
                    st.dataframe(pd.DataFrame(main_data), use_container_width=True, hide_index=True)
                    
                    st.markdown("---")
                    
                    # Improvement Summary
                    st.markdown("**Best Model vs Best Baseline**")
                    baseline = agent.baseline_results
                    main = agent.main_results
                    
                    col1, col2, col3 = st.columns(3)
                    
                    if info.task_type == "classification":
                        improvement = (main.accuracy - baseline.accuracy) * 100
                        with col1:
                            st.metric("Best Baseline", f"{baseline.accuracy*100:.2f}%", 
                                     help=baseline.model_name)
                        with col2:
                            st.metric("Best Main Model", f"{main.accuracy*100:.2f}%",
                                     delta=f"+{improvement:.2f}%",
                                     help=main.model_name)
                        with col3:
                            relative_imp = (improvement / (baseline.accuracy*100)) * 100 if baseline.accuracy > 0 else 0
                            st.metric("Relative Improvement", f"{relative_imp:.1f}%")
                    else:
                        improvement = baseline.rmse - main.rmse
                        with col1:
                            st.metric("Best Baseline RMSE", f"{baseline.rmse:.4f}",
                                     help=baseline.model_name)
                        with col2:
                            st.metric("Best Main RMSE", f"{main.rmse:.4f}",
                                     delta=f"-{improvement:.4f}",
                                     help=main.model_name)
                        with col3:
                            relative_imp = (improvement / baseline.rmse) * 100 if baseline.rmse > 0 else 0
                            st.metric("RMSE Reduction", f"{relative_imp:.1f}%")
                    
                    # ANOVA/PCA Analysis
                    if agent.analysis_results:
                        st.markdown("---")
                        st.markdown("**Statistical Analysis (ANOVA/PCA)**")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            if agent.analysis_results.anova_top_features:
                                st.markdown("*ANOVA Top Features:*")
                                for i, feat in enumerate(agent.analysis_results.anova_top_features[:5], 1):
                                    st.write(f"{i}. {feat}")
                        
                        with col2:
                            if agent.analysis_results.pca_variance_explained > 0:
                                st.markdown("*PCA Analysis:*")
                                st.write(f"- Variance Explained: {agent.analysis_results.pca_variance_explained*100:.1f}%")
                                st.write(f"- Components for 95%: {agent.analysis_results.pca_n_components_95}")
                    
                    # Feature Importance
                    if main.feature_importance:
                        st.markdown("---")
                        st.markdown("**Feature Importance (Best Model)**")
                        importance_df = pd.DataFrame(
                            list(main.feature_importance.items()),
                            columns=["Feature", "Importance"]
                        )
                        st.bar_chart(importance_df.set_index("Feature"))
            
            with tab3:
                st.subheader("Statistical Evaluation Report")
                
                # Confidence Intervals
                if agent.confidence_intervals:
                    st.markdown("**95% Confidence Intervals (Bootstrap, 1000 iterations)**")
                    st.markdown("---")
                    
                    # Display metrics in a structured grid
                    if agent.dataset_info.task_type == "classification":
                        col1, col2 = st.columns(2)
                        ci_dict = {ci.metric_name: ci for ci in agent.confidence_intervals}
                        #region agent log
                        try:
                            _payload = {
                                "sessionId": "debug-session",
                                "runId": "pre-fix",
                                "hypothesisId": "H1",
                                "location": "app.py:classification_ci",
                                "message": "render classification CI",
                                "data": {
                                    "metrics": list(ci_dict.keys()),
                                    "baseline_present": bool(agent.baseline_results)
                                },
                                "timestamp": int(datetime.now().timestamp() * 1000)
                            }
                            with open(r"c:\Users\vversio\stat-mind\.cursor\debug.log", "a", encoding="utf-8") as _f:
                                _f.write(json.dumps(_payload) + "\n")
                        except Exception:
                            pass
                        #endregion agent log
                        
                        with col1:
                            if "accuracy" in ci_dict:
                                ci = ci_dict["accuracy"]
                                st.metric(
                                    label="Accuracy",
                                    value=f"{ci.point_estimate*100:.2f}%",
                                    delta=f"CI: [{ci.ci_lower*100:.1f}%, {ci.ci_upper*100:.1f}%]"
                                )
                            if "precision" in ci_dict:
                                ci = ci_dict["precision"]
                                st.metric(
                                    label="Precision",
                                    value=f"{ci.point_estimate*100:.2f}%",
                                    delta=f"CI: [{ci.ci_lower*100:.1f}%, {ci.ci_upper*100:.1f}%]"
                                )
                        
                        with col2:
                            if "recall" in ci_dict:
                                ci = ci_dict["recall"]
                                st.metric(
                                    label="Recall",
                                    value=f"{ci.point_estimate*100:.2f}%",
                                    delta=f"CI: [{ci.ci_lower*100:.1f}%, {ci.ci_upper*100:.1f}%]"
                                )
                            if "f1" in ci_dict:
                                ci = ci_dict["f1"]
                                st.metric(
                                    label="F1-Score",
                                    value=f"{ci.point_estimate*100:.2f}%",
                                    delta=f"CI: [{ci.ci_lower*100:.1f}%, {ci.ci_upper*100:.1f}%]"
                                )
                    else:
                        col1, col2, col3 = st.columns(3)
                        ci_dict = {ci.metric_name: ci for ci in agent.confidence_intervals}
                        #region agent log
                        try:
                            _payload = {
                                "sessionId": "debug-session",
                                "runId": "pre-fix",
                                "hypothesisId": "H1",
                                "location": "app.py:regression_ci",
                                "message": "render regression CI",
                                "data": {
                                    "metrics": list(ci_dict.keys()),
                                    "baseline_present": bool(agent.baseline_results)
                                },
                                "timestamp": int(datetime.now().timestamp() * 1000)
                            }
                            with open(r"c:\Users\vversio\stat-mind\.cursor\debug.log", "a", encoding="utf-8") as _f:
                                _f.write(json.dumps(_payload) + "\n")
                        except Exception:
                            pass
                        #endregion agent log
                        
                        with col1:
                            if "rmse" in ci_dict:
                                ci = ci_dict["rmse"]
                                st.metric(
                                    label="RMSE",
                                    value=f"{ci.point_estimate:.4f}",
                                    delta=f"CI: [{ci.ci_lower:.4f}, {ci.ci_upper:.4f}]"
                                )
                        with col2:
                            if "mae" in ci_dict:
                                ci = ci_dict["mae"]
                                st.metric(
                                    label="MAE",
                                    value=f"{ci.point_estimate:.4f}",
                                    delta=f"CI: [{ci.ci_lower:.4f}, {ci.ci_upper:.4f}]"
                                )
                        with col3:
                            if "r2" in ci_dict:
                                ci = ci_dict["r2"]
                                st.metric(
                                    label="R-squared",
                                    value=f"{ci.point_estimate:.4f}",
                                    delta=f"CI: [{ci.ci_lower:.4f}, {ci.ci_upper:.4f}]"
                                )
                    
                    # Interpretation
                    st.markdown("---")
                    st.markdown("**Interpretation**")
                    if agent.dataset_info.task_type == "classification":
                        acc_ci = next((ci for ci in agent.confidence_intervals if ci.metric_name == "accuracy"), None)
                        if acc_ci and agent.baseline_results:
                            if acc_ci.ci_lower > agent.baseline_results.accuracy:
                                #region agent log
                                try:
                                    _payload = {
                                        "sessionId": "debug-session",
                                        "runId": "pre-fix",
                                        "hypothesisId": "H2",
                                        "location": "app.py:interpretation_classification",
                                        "message": "classification interpretation above baseline",
                                        "data": {
                                            "ci_lower": acc_ci.ci_lower,
                                            "baseline_acc": agent.baseline_results.accuracy
                                        },
                                        "timestamp": int(datetime.now().timestamp() * 1000)
                                    }
                                    with open(r"c:\Users\vversio\stat-mind\.cursor\debug.log", "a", encoding="utf-8") as _f:
                                        _f.write(json.dumps(_payload) + "\n")
                                except Exception:
                                    pass
                                #endregion agent log
                                st.success(
                                    f"We are 95% confident that the model's true accuracy lies between "
                                    f"{acc_ci.ci_lower*100:.2f}% and {acc_ci.ci_upper*100:.2f}%. "
                                    f"The lower bound exceeds the baseline ({agent.baseline_results.accuracy*100:.2f}%), "
                                    f"confirming robust performance."
                                )
                            else:
                                #region agent log
                                try:
                                    _payload = {
                                        "sessionId": "debug-session",
                                        "runId": "pre-fix",
                                        "hypothesisId": "H2",
                                        "location": "app.py:interpretation_classification",
                                        "message": "classification interpretation baseline not exceeded",
                                        "data": {
                                            "ci_lower": acc_ci.ci_lower,
                                            "baseline_acc": agent.baseline_results.accuracy
                                        },
                                        "timestamp": int(datetime.now().timestamp() * 1000)
                                    }
                                    with open(r"c:\Users\vversio\stat-mind\.cursor\debug.log", "a", encoding="utf-8") as _f:
                                        _f.write(json.dumps(_payload) + "\n")
                                except Exception:
                                    pass
                                #endregion agent log
                                st.info(
                                    f"The model's 95% confidence interval for accuracy is "
                                    f"[{acc_ci.ci_lower*100:.2f}%, {acc_ci.ci_upper*100:.2f}%]. "
                                    f"The baseline accuracy is {agent.baseline_results.accuracy*100:.2f}%."
                                )
                    else:
                        rmse_ci = next((ci for ci in agent.confidence_intervals if ci.metric_name == "rmse"), None)
                        if rmse_ci and agent.baseline_results:
                            #region agent log
                            try:
                                _payload = {
                                    "sessionId": "debug-session",
                                    "runId": "pre-fix",
                                    "hypothesisId": "H2",
                                    "location": "app.py:interpretation_regression",
                                    "message": "regression interpretation available",
                                    "data": {
                                        "ci_lower": rmse_ci.ci_lower,
                                        "ci_upper": rmse_ci.ci_upper,
                                        "baseline_present": True
                                    },
                                    "timestamp": int(datetime.now().timestamp() * 1000)
                                }
                                with open(r"c:\Users\vversio\stat-mind\.cursor\debug.log", "a", encoding="utf-8") as _f:
                                    _f.write(json.dumps(_payload) + "\n")
                            except Exception:
                                pass
                            #endregion agent log
                            st.info(
                                f"The model's 95% confidence interval for RMSE is "
                                f"[{rmse_ci.ci_lower:.4f}, {rmse_ci.ci_upper:.4f}]. "
                                f"Lower RMSE indicates better prediction accuracy."
                            )
                
                # Bias Analysis Section
                if agent.bias_results:
                    st.markdown("---")
                    st.markdown("**Bias Analysis**")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("*Class Imbalance*")
                        imbalance = agent.bias_results.imbalance_ratio
                        if agent.bias_results.is_imbalanced:
                            st.warning(f"Imbalance Ratio: {imbalance:.2f}:1 (Severe)")
                        else:
                            st.success(f"Imbalance Ratio: {imbalance:.2f}:1 (Acceptable)")
                    
                    with col2:
                        st.markdown("*Performance Gap*")
                        gap = agent.bias_results.performance_gap * 100
                        if gap > 20:
                            st.warning(f"Performance Gap: {gap:.1f}% (Large)")
                        else:
                            st.success(f"Performance Gap: {gap:.1f}% (Acceptable)")
                    
                    # Per-class metrics
                    if agent.bias_results.per_class_metrics:
                        st.markdown("*Per-Class Performance:*")
                        class_data = []
                        for m in agent.bias_results.per_class_metrics:
                            class_data.append({
                                "Class": str(m.class_label),
                                "Support": m.support,
                                "Precision": f"{m.precision:.3f}",
                                "Recall": f"{m.recall:.3f}",
                                "F1-Score": f"{m.f1_score:.3f}"
                            })
                        st.dataframe(pd.DataFrame(class_data), use_container_width=True, hide_index=True)
                    
                    # Warnings
                    if agent.bias_results.warnings:
                        st.markdown("*Warnings:*")
                        for w in agent.bias_results.warnings:
                            st.warning(w)
                
                # Robustness Evaluation Section
                if agent.robustness_results:
                    st.markdown("---")
                    st.markdown("**Robustness Evaluation**")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        if agent.robustness_results.stability:
                            s = agent.robustness_results.stability
                            st.markdown("*Metric Stability*")
                            if s.is_stable:
                                st.success(f"Status: STABLE")
                            else:
                                st.warning(f"Status: UNSTABLE")
                            st.write(f"- Train/Val Gap: {s.train_val_gap*100:.1f}%")
                            st.write(f"- Val/Test Gap: {s.val_test_gap*100:.1f}%")
                    
                    with col2:
                        if agent.robustness_results.noise_test:
                            n = agent.robustness_results.noise_test
                            st.markdown("*Noise Injection Test*")
                            if n.is_robust:
                                st.success(f"Status: ROBUST")
                            else:
                                st.warning(f"Status: SENSITIVE")
                            st.write(f"- Noise Level: {n.noise_level*100:.0f}%")
                            st.write(f"- Metric Drop: {n.metric_drop*100:.1f}%")
                    
                    # Warnings
                    if agent.robustness_results.warnings:
                        st.markdown("*Warnings:*")
                        for w in agent.robustness_results.warnings:
                            st.warning(w)
            
            with tab4:
                st.subheader("Visualizations")
                
                if agent.visualizations:
                    viz_tabs = st.tabs(list(agent.visualizations.keys()))
                    
                    for tab, (name, fig) in zip(viz_tabs, agent.visualizations.items()):
                        with tab:
                            st.pyplot(fig)
                else:
                    st.info("No visualizations generated. Enable visualizations in config.")
            
            with tab5:
                st.subheader("Complete Analysis Report")
                st.text_area("Report", report, height=500)
            
            with tab6:
                st.subheader("Chat with Analysis Assistant")
                st.markdown("Ask questions about the analysis results, model performance, or get clarifications.")
                st.markdown("---")
                
                # Chat container for messages
                chat_container = st.container()
                
                with chat_container:
                    # Display chat messages
                    for message in st.session_state.chat_messages:
                        with st.chat_message(message["role"]):
                            st.markdown(message["content"])
                
                # Chat input at the bottom
                if prompt := st.chat_input("Ask a question about the analysis..."):
                    # Add user message to chat
                    st.session_state.chat_messages.append({"role": "user", "content": prompt})
                    
                    # Build structured context from analysis results
                    analysis_context = build_analysis_context(agent)
                    
                    # Generate response using LLM
                    with st.spinner("Generating response..."):
                        response = llm_client.answer_question(prompt, analysis_context)
                        # Normalize any markdown headings in the response
                        response = normalize_justification_text(response)
                    
                    # Add assistant response to chat
                    st.session_state.chat_messages.append({"role": "assistant", "content": response})
                    st.rerun()
                
                # Control buttons
                col1, col2 = st.columns([1, 4])
                with col1:
                    if st.button("Clear Chat"):
                        st.session_state.chat_messages = []
                        st.rerun()
                
                # Example questions in sidebar-style expander
                with st.expander("Example Questions"):
                    st.markdown("""
- What does the accuracy tell us about the model?
- Why is the baseline model important?
- What do the confidence intervals mean?
- Which features are most important?
- How do the different models compare?
- Is there any bias in the model?
- Is the model robust?
- How can I improve the model's performance?
                    """)
            
            # ================================================================
            # RUBRIC CHECKLIST
            # ================================================================
            st.header("5. Rubric Compliance Checklist")
            
            checklist = agent.get_rubric_checklist()
            
            cols = st.columns(4)
            for i, (item, completed) in enumerate(checklist.items()):
                with cols[i % 4]:
                    if completed:
                        st.success(f"[x] {item}")
                    else:
                        st.error(f"[ ] {item}")
            
            # ================================================================
            # DOWNLOAD REPORT
            # ================================================================
            st.header("6. Download Report")
            
            timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
            filename = f"analysis_report_{timestamp}.txt"
            
            st.download_button(
                label="Download Report (TXT)",
                data=report,
                file_name=filename,
                mime="text/plain",
                use_container_width=True
            )
    
    except Exception as e:
        st.error(f"Error reading CSV file: {str(e)}")
        st.exception(e)

else:
    # No file uploaded yet
    st.info("Please upload a CSV file to begin analysis.")
    
    # Show sample usage
    with st.expander("Example Datasets"):
        st.markdown("""
        **Recommended test datasets:**
        
        1. **Heart Disease Dataset** (303 samples, binary classification)
           - Features: age, sex, chest_pain, blood_pressure, etc.
           - Target: 0 (no disease) or 1 (disease)
        
        2. **Titanic Dataset** (891 samples, binary classification)
           - Features: Pclass, Sex, Age, Fare, etc.
           - Target: Survived (0/1)
        
        3. **Diabetes Dataset** (768 samples, binary classification)
           - Features: Pregnancies, Glucose, BloodPressure, etc.
           - Target: Outcome (0/1)
        """)
