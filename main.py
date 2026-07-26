#!/usr/bin/env python3
"""
Main entry point for the Cyber Anomaly Detection pipeline.
Orchestrates data generation, preprocessing, model training, and evaluation.
"""

import os
import sys
import time

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from src.data_generator import generate_dataset, save_dataset
    from src.preprocess import preprocess_pipeline
    from src.train_detector import run_detector_training
    from src.train_classifier import run_classifier_training
    from src.evaluate import run_evaluation
except ImportError as e:
    print(f"\033[91mError importing modules: {e}\033[0m")
    sys.exit(1)

# ── ANSI colour codes ──────────────────────────────────────────────
GREEN  = '\033[92m'
YELLOW = '\033[93m'
RED    = '\033[91m'
RESET  = '\033[0m'


def print_banner():
    """Print the startup banner."""
    print(f"{GREEN}")
    print("=" * 65)
    print("  🛡️  AI-Powered Behavioral Anomaly Detection for Cybersecurity")
    print("=" * 65)
    print(f"{RESET}")


def run_pipeline():
    """Run the full ML pipeline end-to-end with timing for each step."""
    print_banner()

    # ── Resolve paths relative to this file ────────────────────────
    BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
    RAW_DATA_PATH = os.path.join(BASE_DIR, 'data', 'raw', 'access_logs.csv')
    PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
    MODELS_DIR    = os.path.join(BASE_DIR, 'models')
    REPORTS_DIR   = os.path.join(BASE_DIR, 'reports')

    # Create directories if they don't exist
    for d in [os.path.dirname(RAW_DATA_PATH), PROCESSED_DIR, MODELS_DIR, REPORTS_DIR]:
        os.makedirs(d, exist_ok=True)

    total_start = time.time()

    try:
        # ── Step 1: Generate Synthetic Data ────────────────────────
        print(f"\n{YELLOW}[1/5] Generating synthetic data...{RESET}")
        t0 = time.time()
        df = generate_dataset(n_samples=18000, anomaly_ratio=0.03, seed=42)
        save_dataset(df, RAW_DATA_PATH)
        n_anomalies = int(df['label'].sum())
        print(f"       Generated {len(df):,} rows  "
              f"({len(df) - n_anomalies:,} normal, {n_anomalies:,} anomalies)")
        print(f"{GREEN}  ✓ Data generation complete ({time.time() - t0:.2f}s){RESET}")

        # ── Step 2: Feature Engineering + Preprocessing ────────────
        print(f"\n{YELLOW}[2/5] Preprocessing data & engineering features...{RESET}")
        t0 = time.time()
        preprocess_pipeline(RAW_DATA_PATH, PROCESSED_DIR, MODELS_DIR)
        print(f"{GREEN}  ✓ Preprocessing complete ({time.time() - t0:.2f}s){RESET}")

        # ── Step 3: Train LSTM Autoencoder ─────────────────────────
        print(f"\n{YELLOW}[3/5] Training Dense Autoencoder (anomaly detector)...{RESET}")
        t0 = time.time()
        run_detector_training(PROCESSED_DIR, MODELS_DIR)
        print(f"{GREEN}  ✓ Autoencoder training complete ({time.time() - t0:.2f}s){RESET}")

        # ── Step 4: Train Random Forest Classifier ─────────────────
        print(f"\n{YELLOW}[4/5] Training Random Forest Classifier (attack classifier)...{RESET}")
        t0 = time.time()
        run_classifier_training(PROCESSED_DIR, MODELS_DIR, REPORTS_DIR)
        print(f"{GREEN}  ✓ Classifier training complete ({time.time() - t0:.2f}s){RESET}")

        # ── Step 5: Evaluate Models & Generate Reports ─────────────
        print(f"\n{YELLOW}[5/5] Running evaluation & generating reports...{RESET}")
        t0 = time.time()
        run_evaluation(PROCESSED_DIR, MODELS_DIR, REPORTS_DIR)
        print(f"{GREEN}  ✓ Evaluation complete ({time.time() - t0:.2f}s){RESET}")

        # ── Summary ───────────────────────────────────────────────
        elapsed = time.time() - total_start
        print(f"\n{GREEN}{'=' * 65}")
        print(f"  🎉  Pipeline completed successfully in {elapsed:.1f}s")
        print(f"{'=' * 65}{RESET}")

        print(f"\n  📁  Raw data      → {RAW_DATA_PATH}")
        print(f"  📁  Processed     → {PROCESSED_DIR}/")
        print(f"  📁  Models        → {MODELS_DIR}/")
        print(f"  📁  Reports       → {REPORTS_DIR}/")
        print(f"\n  To launch the monitoring dashboard, run:")
        print(f"  {YELLOW}streamlit run dashboard/app.py{RESET}\n")

    except Exception as e:
        print(f"\n{RED}❌  Pipeline failed: {e}{RESET}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    run_pipeline()
