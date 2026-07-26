"""
Anomaly Detector: Dense Autoencoder trained on normal behaviour only.

The autoencoder learns to reconstruct normal network-access patterns.
When it encounters anomalous behaviour the reconstruction error spikes,
providing a natural anomaly score.
"""

import os
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping


# ── model ──────────────────────────────────────────────────────────

def build_autoencoder(n_features, encoding_dim=8):
    """
    Build a symmetric Dense Autoencoder.

    Architecture:  n_features → 32 → encoding_dim → 32 → n_features
    """
    inp = Input(shape=(n_features,))
    # Encoder
    x = Dense(32, activation='relu')(inp)
    x = Dense(encoding_dim, activation='relu')(x)
    # Decoder
    x = Dense(32, activation='relu')(x)
    out = Dense(n_features, activation='linear')(x)

    model = Model(inp, out)
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    return model


def train_autoencoder(model, X_train, X_val, epochs=30, batch_size=512):
    """Train the autoencoder on *normal-only* data."""
    early_stop = EarlyStopping(
        monitor='val_loss', patience=5,
        restore_best_weights=True, verbose=1
    )
    print("Training Dense Autoencoder...")
    history = model.fit(
        X_train, X_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, X_val),
        callbacks=[early_stop],
        verbose=2,
    )
    return history


# ── inference helpers ──────────────────────────────────────────────

def _reconstruction_error(model, X):
    """Return per-sample MSE between input and reconstruction."""
    recon = model.predict(X, verbose=0)
    return np.mean(np.square(X - recon), axis=1)


def compute_threshold(model, X_val, percentile=95):
    """95th-percentile of reconstruction error on the validation set."""
    mse = _reconstruction_error(model, X_val)
    return float(np.percentile(mse, percentile))


def compute_risk_scores(model, X, threshold):
    """Map reconstruction error to a 0-100 risk score."""
    mse = _reconstruction_error(model, X)
    return np.minimum(100, (mse / threshold) * 50)


def detect_anomalies(model, X, threshold):
    """Return (predictions, risk_scores) — 1 = anomaly."""
    mse = _reconstruction_error(model, X)
    preds = (mse > threshold).astype(int)
    risk  = np.minimum(100, (mse / threshold) * 50)
    return preds, risk


# ── training pipeline ─────────────────────────────────────────────

def run_detector_training(processed_dir, models_dir):
    """End-to-end: load data ➜ train ➜ compute threshold ➜ save."""
    print("--- Starting Detector Training Pipeline ---")
    os.makedirs(models_dir, exist_ok=True)

    # 1. Load processed splits
    train_df = pd.read_csv(os.path.join(processed_dir, 'train.csv'))
    val_df   = pd.read_csv(os.path.join(processed_dir, 'val.csv'))
    feature_columns = joblib.load(os.path.join(models_dir, 'feature_columns.pkl'))

    # 2. Normal-only data for autoencoder
    X_train = train_df[train_df['label'] == 0][feature_columns].values
    X_val   = val_df[val_df['label'] == 0][feature_columns].values
    print(f"Training samples (normal): {X_train.shape[0]}, "
          f"Validation samples (normal): {X_val.shape[0]}")

    # 3. Build & train
    model = build_autoencoder(X_train.shape[1])
    train_autoencoder(model, X_train, X_val, epochs=30, batch_size=512)

    # 4. Threshold
    threshold = compute_threshold(model, X_val, percentile=95)
    print(f"Anomaly threshold (95th pct): {threshold:.6f}")

    # 5. Save
    model.save(os.path.join(models_dir, 'autoencoder.keras'))
    joblib.dump(threshold, os.path.join(models_dir, 'threshold.pkl'))
    print("--- Detector Training Pipeline Complete ---")

