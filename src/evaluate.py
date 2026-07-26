import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, classification_report
)

def run_evaluation(processed_dir="data/processed", models_dir="models", reports_dir="reports"):
    # Create reports directory if it doesn't exist
    os.makedirs(reports_dir, exist_ok=True)
    
    # 1. Load test data
    test_path = os.path.join(processed_dir, "test.csv")
    print(f"Loading test data from {test_path}...")
    df_test = pd.read_csv(test_path)
    
    # 2. Load trained models
    print(f"Loading models from {models_dir}...")
    try:
        from tensorflow.keras.models import load_model
        autoencoder = load_model(os.path.join(models_dir, "autoencoder.keras"))
    except Exception as e:
        print(f"Could not load autoencoder: {e}")
        autoencoder = None
        
    try:
        classifier = joblib.load(os.path.join(models_dir, "random_forest_classifier.pkl"))
    except Exception as e:
        print(f"Could not load classifier: {e}")
        classifier = None
        
    try:
        scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
    except Exception as e:
        scaler = None

    try:
        with open(os.path.join(models_dir, "feature_columns.json"), "r") as f:
            feature_cols = json.load(f)
    except:
        try:
            feature_cols = joblib.load(os.path.join(models_dir, "feature_columns.pkl"))
        except:
            feature_cols = [
                'login_frequency', 'avg_session_duration', 'failed_login_ratio', 
                'country_change', 'hour_deviation', 'new_device_flag', 
                'resource_sensitivity', 'device_switching_freq',
                'device_type', 'browser', 'os', 'resource', 'login_status',
                'failed_attempts', 'session_duration', 'hour_of_day', 
                'day_of_week', 'new_device', 'vpn_used'
            ]
            
    try:
        with open(os.path.join(models_dir, "threshold.json"), "r") as f:
            threshold = json.load(f)["threshold"]
    except:
        try:
            threshold = joblib.load(os.path.join(models_dir, "threshold.pkl"))
        except:
            threshold = 0.5 # default fallback
            
    # Prepare data
    X_test = df_test[feature_cols].copy()
    y_test_true = df_test['label'].values if 'label' in df_test.columns else None
    
    if scaler:
        X_test_scaled = scaler.transform(X_test)
    else:
        X_test_scaled = X_test.values
        
    metrics = {}
    
    # 3. Evaluate the LSTM Autoencoder
    print("Evaluating Autoencoder...")
    if autoencoder and y_test_true is not None:
        # Predict reconstruction
        X_pred = autoencoder.predict(X_test_scaled, verbose=0)

        # Reconstruction error
        mse = np.mean(np.square(X_test_scaled - X_pred), axis=1)

        # Detect anomalies
        y_pred_ae = (mse > threshold).astype(int)
        
        
        ae_roc_auc = roc_auc_score(y_test_true, mse)
        ae_precision = precision_score(y_test_true, y_pred_ae, zero_division=0)
        ae_recall = recall_score(y_test_true, y_pred_ae, zero_division=0)
        ae_f1 = f1_score(y_test_true, y_pred_ae, zero_division=0)
        
        metrics['autoencoder'] = {
            'roc_auc': ae_roc_auc,
            'precision': ae_precision,
            'recall': ae_recall,
            'f1_score': ae_f1
        }
        
        # We don't have access to training history directly in evaluate.py to plot training loss
        
    # 4. Evaluate the Random Forest Classifier
    print("Evaluating Classifier...")
    if classifier and y_test_true is not None:
        anomalies_idx = df_test['label'] == 1
        if 'attack_type' in df_test.columns and anomalies_idx.sum() > 0:
            X_clf = X_test_scaled[anomalies_idx]
            y_clf_true = df_test.loc[anomalies_idx, 'attack_type']
            
            # Predict
            y_clf_pred = classifier.predict(X_clf)
            
            # Proba for ROC if supported
            if hasattr(classifier, "predict_proba"):
                y_clf_proba = classifier.predict_proba(X_clf)
            else:
                y_clf_proba = None
                
            clf_acc = accuracy_score(y_clf_true, y_clf_pred)
            clf_prec = precision_score(y_clf_true, y_clf_pred, average='macro', zero_division=0)
            clf_rec = recall_score(y_clf_true, y_clf_pred, average='macro', zero_division=0)
            clf_f1 = f1_score(y_clf_true, y_clf_pred, average='macro', zero_division=0)
            
            metrics['classifier'] = {
                'accuracy': clf_acc,
                'precision_macro': clf_prec,
                'recall_macro': clf_rec,
                'f1_macro': clf_f1
            }
            
            # Plot Confusion Matrix
            cm = confusion_matrix(y_clf_true, y_clf_pred)
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                        xticklabels=np.unique(y_clf_true), yticklabels=np.unique(y_clf_true))
            plt.xlabel('Predicted')
            plt.ylabel('True')
            plt.title('Classifier Confusion Matrix')
            plt.tight_layout()
            plt.savefig(os.path.join(reports_dir, 'confusion_matrix.png'))
            plt.close()
            
            # Save classification report
            report = classification_report(y_clf_true, y_clf_pred, zero_division=0)
            with open(os.path.join(reports_dir, 'classification_report.txt'), 'w') as f:
                f.write(report)
                
            # Plot ROC curve for multiclass
            if y_clf_proba is not None:
                try:
                    from sklearn.preprocessing import label_binarize
                    classes = np.unique(y_clf_true)
                    y_clf_bin = label_binarize(y_clf_true, classes=classes)
                    n_classes = y_clf_bin.shape[1]
                    
                    if n_classes > 1:
                        plt.figure(figsize=(10, 8))
                        for i in range(n_classes):
                            fpr, tpr, _ = roc_curve(y_clf_bin[:, i], y_clf_proba[:, i])
                            plt.plot(fpr, tpr, lw=2, label=f'Class {classes[i]}')
                        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
                        plt.xlabel('False Positive Rate')
                        plt.ylabel('True Positive Rate')
                        plt.title('ROC Curve (One-vs-Rest)')
                        plt.legend(loc="lower right")
                        plt.tight_layout()
                        plt.savefig(os.path.join(reports_dir, 'roc_curve.png'))
                        plt.close()
                except Exception as e:
                    print(f"Could not generate ROC curve: {e}")
            
    # 5. SHAP Explainability
    print("Generating SHAP Explainability...")
    try:
        import shap
        
        sample_size = min(100, len(X_test_scaled))
        if classifier is not None:
            explainer = shap.TreeExplainer(classifier)
            X_sample = X_test_scaled[:sample_size]
            shap_values = explainer.shap_values(X_sample)
            
            # Depending on SHAP version and multiclass vs binary, shap_values might be a list
            if isinstance(shap_values, list):
                shap_values_plot = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            elif len(shap_values.shape) == 3:
                shap_values_plot = shap_values[:, :, 1] if shap_values.shape[2] > 1 else shap_values[:, :, 0]
            else:
                shap_values_plot = shap_values
                
            plt.figure()
            shap.summary_plot(shap_values_plot, X_test.iloc[:sample_size], feature_names=feature_cols, show=False)
            plt.tight_layout()
            plt.savefig(os.path.join(reports_dir, 'shap_summary.png'))
            plt.close()
            
            # Feature importance
            mean_abs_shap = np.abs(shap_values_plot).mean(axis=0)
            feature_importance = pd.DataFrame({
                'feature': feature_cols,
                'importance': mean_abs_shap
            }).sort_values('importance', ascending=False)
            
            with open(os.path.join(reports_dir, 'shap_feature_importance.json'), 'w') as f:
                json.dump(feature_importance.to_dict(orient='records'), f, indent=4)
                
    except ImportError:
        print("SHAP is not installed. Skipping SHAP explanations.")
    except Exception as e:
        print(f"Error during SHAP evaluation: {e}")
        
    # 6. Generate model_performance_report.md
    print("Generating model performance report...")
    report_md = f"# Model Performance Report\n\n## Evaluation Metrics\n\n| Model | Metric | Value |\n|-------|--------|-------|\n"
    
    if 'autoencoder' in metrics:
        ae_mets = metrics['autoencoder']
        report_md += f"| Autoencoder | ROC-AUC | {ae_mets['roc_auc']:.4f} |\n"
        report_md += f"| Autoencoder | Precision | {ae_mets['precision']:.4f} |\n"
        report_md += f"| Autoencoder | Recall | {ae_mets['recall']:.4f} |\n"
        report_md += f"| Autoencoder | F1 Score | {ae_mets['f1_score']:.4f} |\n"
        
        report_md += f"\n### Autoencoder Analysis\n"
        report_md += f"The autoencoder achieved an F1 score of {ae_mets['f1_score']:.4f}. The precision of {ae_mets['precision']:.4f} is important to note as it indicates the proportion of true anomalies among the flagged events. Monitoring the false positive rate (related to precision) is crucial, as a higher false positive rate can lead to alert fatigue in security systems.\n\n"

    if 'classifier' in metrics:
        clf_mets = metrics['classifier']
        report_md += f"| Classifier | Accuracy | {clf_mets['accuracy']:.4f} |\n"
        report_md += f"| Classifier | Precision (Macro) | {clf_mets['precision_macro']:.4f} |\n"
        report_md += f"| Classifier | Recall (Macro) | {clf_mets['recall_macro']:.4f} |\n"
        report_md += f"| Classifier | F1 Score (Macro) | {clf_mets['f1_macro']:.4f} |\n"
        
        report_md += f"\n### Classifier Analysis\n"
        report_md += "The random forest classifier isolates anomalies by attack type. Review the confusion matrix below to see class-level performance.\n\n"
        
    report_md += "## Visualizations\n\n"
    
    if os.path.exists(os.path.join(reports_dir, 'confusion_matrix.png')):
        report_md += "### Confusion Matrix\n![Confusion Matrix](confusion_matrix.png)\n\n"
        
    if os.path.exists(os.path.join(reports_dir, 'roc_curve.png')):
        report_md += "### ROC Curve\n![ROC Curve](roc_curve.png)\n\n"
        
    if os.path.exists(os.path.join(reports_dir, 'shap_summary.png')):
        report_md += "### SHAP Feature Importance\n![SHAP Summary](shap_summary.png)\n\n"
        
    with open(os.path.join(reports_dir, 'model_performance_report.md'), 'w') as f:
        f.write(report_md)
        
    # 7. Export all metrics to JSON
    with open(os.path.join(reports_dir, 'evaluation_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)
        
    print(f"Evaluation completed successfully. Results saved in {reports_dir}.")

if __name__ == "__main__":
    run_evaluation()
