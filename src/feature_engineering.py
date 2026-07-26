"""
Feature engineering module for deriving numerical features from access logs.
"""
import pandas as pd
import numpy as np

def engineer_features(df):
    """
    Engineers 8 numerical features from raw access logs.
    """
    df_feat = df.copy()
    
    # 1. login_frequency
    login_counts = df_feat['user_id'].value_counts()
    df_feat['login_frequency'] = df_feat['user_id'].map(login_counts)
    
    # 2. avg_session_duration
    df_feat['avg_session_duration'] = df_feat.groupby('user_id')['session_duration'].transform('mean')
    
    # 3. failed_login_ratio
    df_feat['failed_login_ratio'] = df_feat['failed_attempts'] / (df_feat['failed_attempts'] + 1.0)
    df_feat['failed_login_ratio'] = df_feat['failed_login_ratio'].clip(upper=1.0)
    
    # 4. country_change
    # Most common country per user
    user_country_mode = df_feat.groupby('user_id')['country'].transform(lambda x: x.mode()[0])
    df_feat['country_change'] = (df_feat['country'] != user_country_mode).astype(int)
    
    # 5. hour_deviation
    user_mean_hour = df_feat.groupby('user_id')['hour_of_day'].transform('mean')
    df_feat['hour_deviation'] = (df_feat['hour_of_day'] - user_mean_hour).abs()
    
    # 6. new_device_flag
    df_feat['new_device_flag'] = df_feat['new_device']
    
    # 7. resource_sensitivity
    sensitivity_map = {
        'email': 0.1, 
        'dashboard': 0.2, 
        'reports': 0.3, 
        'calendar': 0.1, 
        'file_server': 0.5, 
        'admin_panel': 0.9, 
        'database': 0.95, 
        'ssh_server': 0.85, 
        'firewall_config': 1.0, 
        'vpn_gateway': 0.7
    }
    df_feat['resource_sensitivity'] = df_feat['resource'].map(sensitivity_map).fillna(0.3)
    
    # 8. device_switching_freq
    unique_devices = df_feat.groupby('user_id')['device_id'].transform('nunique')
    total_logs = df_feat.groupby('user_id')['user_id'].transform('count')
    df_feat['device_switching_freq'] = unique_devices / total_logs
    
    return df_feat
