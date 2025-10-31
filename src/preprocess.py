import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

def load_data(path):
    return pd.read_csv(path)

def preprocess(df, scaler_path=None):
    # Simple preprocessing: one-hot encode categorical, scale numerical
    df = df.copy()
    y = df.pop('readmit_30days')
    ids = df.pop('patient_id')
    df = pd.get_dummies(df, drop_first=True)
    numeric_cols = ['age','num_prior_adm','length_of_stay','comorbidity_score','lab_abnormal_count']
    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    if scaler_path:
        joblib.dump(scaler, scaler_path)
    return df, y, ids

def split_and_save(X, y, out_dir):
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    os.makedirs(out_dir, exist_ok=True)
    X_train.to_csv(os.path.join(out_dir, 'X_train.csv'), index=False)
    X_val.to_csv(os.path.join(out_dir, 'X_val.csv'), index=False)
    X_test.to_csv(os.path.join(out_dir, 'X_test.csv'), index=False)
    y_train.to_csv(os.path.join(out_dir, 'y_train.csv'), index=False)
    y_val.to_csv(os.path.join(out_dir, 'y_val.csv'), index=False)
    y_test.to_csv(os.path.join(out_dir, 'y_test.csv'), index=False)

if __name__ == '__main__':
    import sys, os
    csv = sys.argv[1] if len(sys.argv)>1 else '../data/synthetic_readmission.csv'
    out = sys.argv[2] if len(sys.argv)>2 else '../data/processed'
    scaler_path = sys.argv[3] if len(sys.argv)>3 else '../models/scaler.joblib'
    df = load_data(csv)
    X, y, ids = preprocess(df, scaler_path=scaler_path)
    split_and_save(X, y, out)
    print('Preprocessing done. Processed files in', out)
