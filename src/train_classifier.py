import os
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    roc_curve, 
    auc,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.preprocessing import label_binarize

def train_classifier(X_train, y_train):
    """
    Train a Random Forest classifier for attack type prediction.
    """
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    return model

def evaluate_classifier(model, X_test, y_test, reports_dir, label_encoder=None):
    """
    Evaluate the classifier and save metrics and plots to reports_dir.
    """
    print("Evaluating classifier...")
    os.makedirs(reports_dir, exist_ok=True)
    
    # Predict classes and probabilities
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    
    # Determine class names (decode if an encoder is provided)
    classes = model.classes_
    target_names = [str(c) for c in classes]
    if label_encoder is not None:
        try:
            target_names = label_encoder.inverse_transform(classes)
        except Exception as e:
            print(f"Warning: Could not decode labels: {e}")
        
    # 1. Classification Report
    report_str = classification_report(y_test, y_pred, target_names=target_names)
    print(report_str)
    
    report_path = os.path.join(reports_dir, 'classification_report.txt')
    with open(report_path, 'w') as f:
        f.write(report_str)
        
    # 2. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names)
    plt.title('Confusion Matrix - Attack Types')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    cm_path = os.path.join(reports_dir, 'confusion_matrix.png')
    plt.savefig(cm_path)
    plt.close()
    
    # 3. ROC Curve
    # Binarize labels for One-vs-Rest ROC curve
    y_test_bin = label_binarize(y_test, classes=classes)
    n_classes = y_test_bin.shape[1]
    
    plt.figure(figsize=(10, 8))
    
    if n_classes == 1:
        # Binary classification fallback
        fpr, tpr, _ = roc_curve(y_test, y_prob[:, 1])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'ROC curve (area = {roc_auc:0.2f})')
    else:
        # Multi-class ROC curves
        for i in range(n_classes):
            if np.sum(y_test_bin[:, i]) > 0: # Ensure class is present in test set
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
                roc_auc = auc(fpr, tpr)
                class_name = target_names[i]
                plt.plot(fpr, tpr, lw=2, label=f'{class_name} (area = {roc_auc:0.2f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic - Attack Types')
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_path = os.path.join(reports_dir, 'roc_curve.png')
    plt.savefig(roc_path)
    plt.close()
    
    # 4. Evaluation Metrics JSON
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision_macro': precision_score(y_test, y_pred, average='macro', zero_division=0),
        'recall_macro': recall_score(y_test, y_pred, average='macro', zero_division=0),
        'f1_macro': f1_score(y_test, y_pred, average='macro', zero_division=0)
    }
    
    metrics_path = os.path.join(reports_dir, 'evaluation_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
        
def run_classifier_training(processed_dir, models_dir, reports_dir):
    """
    Full training pipeline for the attack type classifier.
    """
    print("--- Starting Classifier Training Pipeline ---")
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    
    # 1. Load Data
    print("Loading processed data...")
    train_path = os.path.join(processed_dir, 'train.csv')
    val_path = os.path.join(processed_dir, 'val.csv')
    test_path = os.path.join(processed_dir, 'test.csv')
    
    # Load feature columns to ensure consistency
    features_path = os.path.join(models_dir, 'feature_columns.pkl')
    feature_columns = joblib.load(features_path)
    
    # Load label encoders
    encoders_path = os.path.join(models_dir, 'label_encoders.pkl')
    label_encoders = None
    attack_type_encoder = None
    if os.path.exists(encoders_path):
        label_encoders = joblib.load(encoders_path)
        attack_type_encoder = label_encoders.get('attack_type')
    
    # Combine all datasets to gather anomalies
    df_list = []
    for p in [train_path, val_path, test_path]:
        if os.path.exists(p):
            df_list.append(pd.read_csv(p))
            
    if not df_list:
        raise FileNotFoundError("No processed data files found!")
        
    full_df = pd.concat(df_list, ignore_index=True)
    
    # 2. Filter for anomalies only (label == 1)
    print("Filtering anomalies for classifier training...")
    anomalies = full_df[full_df['label'] == 1]
    
    if len(anomalies) == 0:
        raise ValueError("No anomalies found in the dataset to train the classifier.")
        
    X = anomalies[feature_columns]
    y = anomalies['attack_type']
    
    # 3. Train-test split (70/30) on the anomalies
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # 4. Train model
    model = train_classifier(X_train, y_train)
    
    # 5. Evaluate model
    evaluate_classifier(model, X_test, y_test, reports_dir, attack_type_encoder)
    
    # 6. Save model
    print("Saving classifier model...")
    model_path = os.path.join(models_dir, 'random_forest_classifier.pkl')
    joblib.dump(model, model_path)
    
    print("--- Classifier Training Pipeline Complete ---")
