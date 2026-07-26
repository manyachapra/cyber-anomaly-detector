# 🛡️ AI-Powered Behavioral Anomaly Detection for Cybersecurity

![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-LSTM%20%7C%20Random%20Forest-orange)
![Status](https://img.shields.io/badge/status-active-success.svg)

## Overview

In modern cybersecurity, traditional signature-based detection systems struggle to identify novel zero-day attacks and sophisticated insider threats. This project implements a comprehensive machine learning pipeline that shifts from detecting known bad signatures to identifying anomalous behavior.

By analyzing user and entity behavior analytics (UEBA), this system learns the baseline "normal" behavior for users and devices within a network. It uses a semi-supervised LSTM Autoencoder to detect when behavior deviates significantly from the norm, indicating a potential compromise. Once an anomaly is detected, a supervised Random Forest Classifier categorizes the suspicious activity into specific attack vectors, enabling rapid and targeted incident response.

## Architecture

```mermaid
flowchart TD
    A[Raw Log Data] --> B[Feature Engineering]
    B --> C[Data Preprocessing]
    C --> D{LSTM Autoencoder\nAnomaly Detection}
    D -- Normal --> E[Baseline Update]
    D -- Anomaly Detected --> F[Random Forest\nAttack Classification]
    F --> G[Explainability / Feature Importance]
    G --> H[Interactive Dashboard]
    E -.-> H
```

## Attack Types Detected

| Attack Type | Description | Key Indicators |
|-------------|-------------|----------------|
| **Normal** | Baseline user activity | Consistent login times, familiar locations, typical resource access |
| **Brute Force** | Repeated rapid login attempts | High `failed_login_ratio`, multiple attempts in short timeframes |
| **Credential Stuffing** | Automated logins using stolen credentials across accounts | Distributed IPs, high volume of requests, diverse geographic origins |
| **Impossible Travel** | Logins from geographically distant locations in physically impossible timeframes | Rapid `country_change`, short time delta between distant logins |
| **Device Spoofing** | Impersonating legitimate devices | High `device_switching_freq`, mismatch between OS and typical usage |
| **Lateral Movement** | Attacker moves through network after initial breach | Unusual `command_sequence`, accessing sensitive resources unexpectedly |

## Tech Stack

| Technology | Purpose |
|------------|---------|
| **Python 3** | Core programming language |
| **Pandas / NumPy** | Data manipulation and numerical operations |
| **Scikit-Learn** | Preprocessing, Random Forest classifier, metrics |
| **TensorFlow / Keras** | LSTM Autoencoder model construction and training |
| **Streamlit** | Interactive web dashboard for monitoring alerts |
| **Plotly / Seaborn** | Data visualization and model performance graphs |
| **Faker** | Synthetic log data generation |
| **SHAP** | Explainable AI — feature-level model explanations |

## Project Structure

```text
cyber-anomaly-detector/
├── data/
│   ├── raw/                 # Generated synthetic logs
│   └── processed/           # Train, validation, and test splits
├── models/                  # Saved .keras and .pkl models/scalers
├── reports/                 # Evaluation metrics and plots
│   ├── architecture_diagram.md
│   ├── model_performance_report.md
│   └── presentation.md
├── src/                     # Core pipeline modules
│   ├── data_generator.py
│   ├── feature_engineering.py
│   ├── preprocess.py
│   ├── train_detector.py
│   ├── train_classifier.py
│   ├── evaluate.py
│   ├── predict.py
│   └── explain.py
├── dashboard/               # Streamlit application
│   └── app.py
├── main.py                  # Pipeline execution script
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation
```

## Installation

```bash
git clone <repo>
cd cyber-anomaly-detector
pip install -r requirements.txt
```

## Quick Start

```bash
# Run the full pipeline
python main.py

# Launch the dashboard
streamlit run dashboard/app.py
```

## Dataset

This project utilizes a robust synthetic dataset specifically designed to model enterprise user behavior and cyber attacks.
- **Size**: ~18,000 records
- **Features**: 21 columns (including engineered features like `login_frequency`, `hour_deviation`, etc.)
- **Label Distribution**: Approximately 80% normal traffic, 20% anomalous activity.

**Sample Data Snippet:**
```json
{
  "timestamp": "2023-10-27T08:15:00",
  "user_id": "U1042",
  "ip_address": "192.168.1.45",
  "failed_attempts": 0,
  "resource": "HR_Portal",
  "attack_type": "Normal",
  "label": 0
}
```

## Model Performance

*Note: These are representative metrics based on the current synthetic dataset.*

| Model | Metric | Score |
|-------|--------|-------|
| LSTM Autoencoder | Reconstruction Threshold | 0.045 |
| LSTM Autoencoder | Anomaly Detection ROC-AUC | 0.94 |
| Random Forest | Overall Accuracy | 0.96 |
| Random Forest | F1-Score (Macro) | 0.95 |
| Random Forest | Precision (Attack classes) | 0.93 - 0.98 |

## Dashboard Screenshots

See the [Model Performance Report](reports/model_performance_report.md) and [Architecture Diagram](reports/architecture_diagram.md) for detailed documentation.

## Reports

- `reports/model_performance_report.md` — Detailed model evaluation metrics and FPR analysis
- `reports/architecture_diagram.md` — System architecture and data flow
- `reports/presentation.md` — Business impact summary and technical overview
- `reports/evaluation_metrics.json` — Machine-readable metrics (auto-generated)
- `reports/confusion_matrix.png` — Confusion matrix visualization (auto-generated)
- `reports/roc_curve.png` — ROC curves (auto-generated)
- `reports/shap_summary.png` — SHAP feature importance (auto-generated)

## Future Work

1. **Real-Time Data Streaming:** Integrate with Apache Kafka to process log streams in real-time.
2. **Deep Learning Classifier:** Upgrade the attack classifier to a Transformer-based model for better sequence understanding.
3. **SHAP Integration:** ✅ Implemented — SHAP TreeExplainer provides feature-level explainability for classifier decisions.
4. **API Endpoint:** Deploy models behind a FastAPI microservice for integration with existing SIEM tools (e.g., Splunk).
5. **Advanced Evasion Techniques:** Augment the dataset with adversarial examples to improve model robustness.

## License

MIT License

## Author

[Student Name] - *Initial Work*
