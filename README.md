# Hospital Readmission Prediction - Project Package

This project is a complete package for a demonstration AI pipeline that predicts 30-day readmission risk.
It includes synthetic data, preprocessing, model training, evaluation, and a Flask API for serving predictions.

## Contents
- `data/synthetic_readmission.csv` - synthetic dataset (n=2000)
- `data/processed/` - generated after running preprocess
- `src/preprocess.py` - preprocessing script
- `src/train_model.py` - training script (uses GridSearchCV)
- `src/evaluate.py` - evaluation script (prints confusion matrix & metrics)
- `src/deploy_api.py` - simple Flask app for predictions
- `report.pdf` - formatted assignment report
- `requirements.txt` - Python dependencies

## Quickstart (local)
1. Create virtualenv and install requirements:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Preprocess data:
   ```bash
   python src/preprocess.py data/synthetic_readmission.csv data/processed models/scaler.joblib
   ```
3. Train model:
   ```bash
   python src/train_model.py
   ```
4. Evaluate:
   ```bash
   python src/evaluate.py
   ```
5. Run API (requires trained model and scaler in `models/`):
   ```bash
   python src/deploy_api.py
   ```

## Notes
- This is a demonstrative example for the assignment. For real hospital data, follow strict HIPAA and institutional protocols.
