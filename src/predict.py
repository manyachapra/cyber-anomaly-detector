# src/predict.py
"""
Prediction pipeline for anomaly detection.
Ties together data processing, feature engineering, and inference using trained models.
"""

import os
import logging
import pandas as pd
import numpy as np
import joblib

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
from tensorflow import keras

from src.feature_engineering import engineer_features
from src.explain import explain_anomaly

def load_models(models_dir):
    """
    Load all saved models and artifacts.
    
    Args:
        models_dir (str): Path to the directory containing saved models.
        
    Returns:
        dict: A dictionary containing all loaded models and artifacts.
    """
    if not os.path.exists(models_dir):
        raise FileNotFoundError(f"Models directory not found at {models_dir}")
        
    try:
        autoencoder = keras.models.load_model(os.path.join(models_dir, 'autoencoder.keras'))
        threshold = joblib.load(os.path.join(models_dir, 'threshold.pkl'))
        classifier = joblib.load(os.path.join(models_dir, 'random_forest_classifier.pkl'))
        scaler = joblib.load(os.path.join(models_dir, 'scaler.pkl'))
        label_encoders = joblib.load(os.path.join(models_dir, 'label_encoders.pkl'))
        feature_columns = joblib.load(os.path.join(models_dir, 'feature_columns.pkl'))
    except Exception as e:
        logging.error(f"Error loading models from {models_dir}: {e}")
        raise
        
    return {
        'autoencoder': autoencoder,
        'threshold': threshold,
        'classifier': classifier,
        'scaler': scaler,
        'label_encoders': label_encoders,
        'feature_columns': feature_columns
    }

def _preprocess_data(df, models):
    """Internal helper to preprocess DataFrame before inference."""
    # Apply feature engineering
    df = engineer_features(df)
    
    label_encoders = models['label_encoders']
    feature_columns = models['feature_columns']
    scaler = models['scaler']
    
    # Label encoding for categorical variables
    categorical_cols = list(label_encoders.keys())
    for col in categorical_cols:
        if col in df.columns:
            le = label_encoders[col]
            classes = list(le.classes_)
            df[col] = df[col].apply(lambda x: le.transform([x])[0] if x in classes else -1)
            
    # Extract needed features, fill missing with 0
    X = df[feature_columns].fillna(0)
    
    # Scale features
    X_scaled = scaler.transform(X)
    
    return df, X_scaled

def predict_single(log_entry, models):
    """
    Predict anomaly and attack type for a single log entry.
    
    Args:
        log_entry (dict): Single event log entry.
        models (dict): Dictionary of loaded models.
        
    Returns:
        dict: Prediction results including risk score, attack type, and explanation.
    """
    # 1. Convert dict to single-row DataFrame
    df = pd.DataFrame([log_entry])
    
    # 2. Apply feature engineering, label encoding, and scaling
    df_engineered, X_scaled = _preprocess_data(df, models)
    
    # 3. Compute reconstruction error → risk score (2D input for Dense AE)
    X_pred = models['autoencoder'].predict(X_scaled, verbose=0)
    mse = np.mean(np.power(X_scaled - X_pred, 2), axis=1)[0]
    
    threshold = models['threshold']
    risk_score = min(100.0, (mse / threshold) * 50.0) if threshold > 0 else 0
    
    # 4. Check if anomaly based on risk score > 50
    is_anomaly = risk_score > 50.0
    
    # 5. If anomaly, run classifier to get attack type
    if is_anomaly:
        pred_class = models['classifier'].predict(X_scaled)[0]
        attack_type = str(pred_class)
    else:
        attack_type = 'Normal'
    
    explanation = explain_anomaly(df_engineered.iloc[0], risk_score, attack_type)
        
    return {
        'is_anomaly': bool(is_anomaly),
        'risk_score': float(risk_score),
        'attack_type': attack_type,
        'explanation': explanation
    }

def predict_batch(df, models):
    """
    Predict anomalies and attack types for a batch of logs.
    
    Args:
        df (pd.DataFrame): DataFrame of log entries.
        models (dict): Dictionary of loaded models.
        
    Returns:
        pd.DataFrame: Original dataframe with predictions added.
    """
    result_df = df.copy()
    
    if len(result_df) == 0:
        return result_df
        
    # 1. Preprocess data (engineer, encode, scale)
    df_engineered, X_scaled = _preprocess_data(result_df, models)
    
    # 2. Run Dense autoencoder to get risk scores (2D input)
    X_pred = models['autoencoder'].predict(X_scaled, verbose=0)
    mse = np.mean(np.power(X_scaled - X_pred, 2), axis=1)
    
    threshold = models['threshold']
    risk_scores = np.clip((mse / threshold) * 50.0, 0, 100) if threshold > 0 else np.zeros_like(mse)
    
    result_df['risk_score'] = risk_scores
    result_df['predicted_label'] = (risk_scores > 50.0).astype(int)
    result_df['predicted_attack_type'] = 'Normal'
    
    # 3. For anomalies, run classifier
    anomaly_indices = result_df['predicted_label'] == 1
    
    if anomaly_indices.any():
        X_anomalies = X_scaled[anomaly_indices]
        attack_preds = models['classifier'].predict(X_anomalies)
        result_df.loc[anomaly_indices, 'predicted_attack_type'] = attack_preds
        
    return result_df
