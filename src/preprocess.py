"""
Preprocessing module for encoding, scaling, and splitting the data.
"""
import os
import pickle
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from src.feature_engineering import engineer_features

def encode_categoricals(df, categorical_cols=None, encoders=None):
    """
    Label encodes categorical columns.
    """
    df_enc = df.copy()
    if categorical_cols is None:
        categorical_cols = ['device_type', 'browser', 'os', 'resource', 'login_status']
        
    if encoders is None:
        encoders = {}
        for col in categorical_cols:
            le = LabelEncoder()
            df_enc[col] = le.fit_transform(df_enc[col].astype(str))
            encoders[col] = le
    else:
        for col in categorical_cols:
            le = encoders[col]
            # Convert to string and handle unseen classes by transforming known classes only
            # Simple approach: handle with basic transform (assumes classes match for simplicity in this project)
            # In a robust system, unseen classes should be handled safely.
            df_enc[col] = df_enc[col].astype(str).map(lambda s: le.transform([s])[0] if s in le.classes_ else -1)
            
    return df_enc, encoders

def scale_features(df, feature_cols, scaler=None):
    """
    Applies StandardScaler to feature columns.
    """
    df_scaled = df.copy()
    if scaler is None:
        scaler = StandardScaler()
        df_scaled[feature_cols] = scaler.fit_transform(df_scaled[feature_cols])
    else:
        df_scaled[feature_cols] = scaler.transform(df_scaled[feature_cols])
        
    return df_scaled, scaler

def split_data(df, test_size=0.2, val_size=0.1, seed=42):
    """
    Splits data into train (normal only), val (mixed), test (mixed).
    """
    train_val_df, test_df = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df['label']
    )
    
    relative_val_size = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df, test_size=relative_val_size, random_state=seed, stratify=train_val_df['label']
    )
    
    # Train set only contains normal logs (label == 0) for anomaly detection models (like Autoencoders)
    train_df = train_df[train_df['label'] == 0].copy()
    
    return train_df, val_df, test_df

def preprocess_pipeline(raw_path, processed_dir, models_dir):
    """
    Full pipeline: load, engineer features, encode, scale, split, save.
    """
    print(f"Loading raw data from {raw_path}...")
    df = pd.read_csv(raw_path)
    
    print("Engineering features...")
    df = engineer_features(df)
    
    print("Encoding categoricals...")
    categorical_cols = ['device_type', 'browser', 'os', 'resource', 'login_status']
    df, encoders = encode_categoricals(df, categorical_cols)
    
    feature_cols = [
        'login_frequency', 'avg_session_duration', 'failed_login_ratio', 
        'country_change', 'hour_deviation', 'new_device_flag', 
        'resource_sensitivity', 'device_switching_freq',
        'device_type', 'browser', 'os', 'resource', 'login_status',
        'failed_attempts', 'session_duration', 'hour_of_day', 
        'day_of_week', 'new_device', 'vpn_used'
    ]
    
    print("Splitting data...")
    train_df, val_df, test_df = split_data(df)
    
    print("Scaling features...")
    train_df, scaler = scale_features(train_df, feature_cols)
    val_df, _ = scale_features(val_df, feature_cols, scaler=scaler)
    test_df, _ = scale_features(test_df, feature_cols, scaler=scaler)
    
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    
    print("Saving processed data...")
    train_df.to_csv(os.path.join(processed_dir, 'train.csv'), index=False)
    val_df.to_csv(os.path.join(processed_dir, 'val.csv'), index=False)
    test_df.to_csv(os.path.join(processed_dir, 'test.csv'), index=False)
    
    print("Saving models/metadata...")
    with open(os.path.join(models_dir, 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)
        
    with open(os.path.join(models_dir, 'label_encoders.pkl'), 'wb') as f:
        pickle.dump(encoders, f)
        
    with open(os.path.join(models_dir, 'feature_columns.pkl'), 'wb') as f:
        pickle.dump(feature_cols, f)
        
    print("Pipeline complete.")

if __name__ == '__main__':
    base_dir = '/Users/lenovo/Desktop/vsCode/Behavioral Anomaly Detection/cyber-anomaly-detector'
    raw_path = os.path.join(base_dir, 'data/raw/access_logs.csv')
    processed_dir = os.path.join(base_dir, 'data/processed')
    models_dir = os.path.join(base_dir, 'models')
    preprocess_pipeline(raw_path, processed_dir, models_dir)
