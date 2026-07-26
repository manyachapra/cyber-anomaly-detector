# src/explain.py
"""
Rule-based explainability module for detected anomalies.
Provides explanations for why an event was flagged based on simple threshold checks.
"""

def explain_anomaly(row, risk_score, attack_type):
    """
    Explain the reasons behind an anomaly based on threshold checks.
    
    Args:
        row (dict or pd.Series): The raw and engineered features of the event.
        risk_score (float): The computed risk score (0-100).
        attack_type (str): The predicted attack type.
        
    Returns:
        dict: Explanation containing risk_score, attack_type, and reasons.
    """
    reasons = []
    
    # Check 1: Failed attempts
    failed_attempts = row.get('failed_attempts', 0)
    if failed_attempts > 5:
        reasons.append(f'{failed_attempts} failed login attempts detected')
        
    # Check 2: Country change
    if row.get('country_change', 0) == 1:
        reasons.append('Login from a different country than usual')
        
    # Check 3: Unusual hours
    hour_of_day = row.get('hour_of_day', 12)
    if hour_of_day < 6 or hour_of_day > 22:
        reasons.append('Access outside normal working hours (late night/early morning)')
        
    # Check 4: New device
    if row.get('new_device', 0) == 1 or row.get('new_device_flag', 0) == 1:
        reasons.append('Login from a new/unrecognized device')
        
    # Check 5: Resource sensitivity
    resource_sensitivity = row.get('resource_sensitivity', 0.0)
    if resource_sensitivity > 0.7:
        reasons.append(f'Accessed high-sensitivity resource (sensitivity: {resource_sensitivity:.1f})')
        
    # Check 6 & 7: Session duration
    session_duration = row.get('session_duration', 1000)
    if session_duration < 60:
        reasons.append('Unusually short session duration')
    if session_duration > 10000:
        reasons.append('Unusually long session duration')
        
    # Check 8: Failed login ratio
    failed_login_ratio = row.get('failed_login_ratio', 0.0)
    if failed_login_ratio > 0.5:
        reasons.append('High ratio of failed login attempts')
        
    # Check 9: Device switching frequency
    device_switching_freq = row.get('device_switching_freq', 0.0)
    if device_switching_freq > 0.5:
        reasons.append('Frequent device switching detected')
        
    # Check 10: Login frequency
    login_frequency = row.get('login_frequency', 0)
    if login_frequency > 50:
        reasons.append('Abnormally high login frequency')
        
    # Check 11: VPN usage during unusual hours
    vpn_used = row.get('vpn_used', 0)
    if vpn_used == 1 and hour_of_day < 6:
        reasons.append('VPN usage during unusual hours')
        
    return {
        'risk_score': risk_score,
        'attack_type': attack_type,
        'reasons': reasons
    }

def generate_explanation_report(row, risk_score, attack_type):
    """
    Generate a formatted multi-line string report for the anomaly explanation.
    
    Args:
        row (dict or pd.Series): The raw and engineered features of the event.
        risk_score (float): The computed risk score (0-100).
        attack_type (str): The predicted attack type.
        
    Returns:
        str: Formatted report for display.
    """
    explanation = explain_anomaly(row, risk_score, attack_type)
    
    lines = []
    lines.append("🚨 ANOMALY DETECTED")
    lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    
    # Format risk score nicely
    if isinstance(risk_score, (int, float)):
        lines.append(f"Risk Score: {risk_score:.0f}/100")
    else:
        lines.append(f"Risk Score: {risk_score}/100")
        
    lines.append(f"Attack Type: {attack_type}")
    lines.append("")
    lines.append("Reasons:")
    
    if not explanation['reasons']:
        lines.append("  • Unknown anomalies detected by model.")
    else:
        for reason in explanation['reasons']:
            lines.append(f"  • {reason}")
            
    lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    
    return "\n".join(lines)

def explain_with_shap(classifier_model, X_sample, feature_names):
    """
    Explain a single prediction using SHAP TreeExplainer.
    
    Args:
        classifier_model: The trained Random Forest classifier.
        X_sample: A single sample to explain (should be 2D array or DataFrame with 1 row).
        feature_names: List of feature names.
        
    Returns:
        dict: Explanation containing shap_values, base_value, and feature_importance.
        None: If shap is not installed.
    """
    try:
        import shap
        import numpy as np
    except ImportError:
        print("SHAP is not installed. Cannot generate SHAP explanation.")
        return None
        
    try:
        explainer = shap.TreeExplainer(classifier_model)
        shap_values_full = explainer.shap_values(X_sample)
        
        # Extract explanation for positive class (index 1) for binary/multiclass trees
        if isinstance(shap_values_full, list):
            shap_values = shap_values_full[1][0] if len(shap_values_full) > 1 else shap_values_full[0][0]
            base_value = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) and len(explainer.expected_value) > 1 else explainer.expected_value[0]
        elif len(shap_values_full.shape) == 3:
            shap_values = shap_values_full[0, :, 1] if shap_values_full.shape[2] > 1 else shap_values_full[0, :, 0]
            base_value = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) and len(explainer.expected_value) > 1 else explainer.expected_value[0]
        else:
            if len(shap_values_full.shape) == 2:
                shap_values = shap_values_full[0]
                base_value = explainer.expected_value
            else:
                shap_values = shap_values_full
                base_value = explainer.expected_value

        if isinstance(base_value, (list, np.ndarray)):
            base_value = float(base_value[0] if len(base_value) > 0 else 0.0)
            
        importance = list(zip(feature_names, shap_values))
        importance.sort(key=lambda x: abs(x[1]), reverse=True)
        
        return {
            'shap_values': shap_values.tolist() if hasattr(shap_values, 'tolist') else shap_values,
            'base_value': float(base_value),
            'feature_importance': importance
        }
    except Exception as e:
        print(f"Error generating SHAP explanation: {e}")
        return None
