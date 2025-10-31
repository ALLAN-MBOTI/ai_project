from flask import Flask, request, jsonify
import joblib, pandas as pd, os

app = Flask(__name__)
MODEL_PATH = os.environ.get('MODEL_PATH','models/model.joblib')
SCALER_PATH = os.environ.get('SCALER_PATH','models/scaler.joblib')

model = None
scaler = None

def load_artifacts():
    global model, scaler
    model = joblib.load(MODEL_PATH)
    try:
        scaler = joblib.load(SCALER_PATH)
    except:
        scaler = None

@app.route('/predict', methods=['POST'])
def predict():
    payload = request.json
    df = pd.DataFrame([payload])
    # For demo assume the incoming payload already matches training features
    pred = int(model.predict(df)[0])
    prob = float(model.predict_proba(df)[0,1]) if hasattr(model, 'predict_proba') else None
    return jsonify({'readmit_30days': pred, 'probability': prob})

if __name__ == '__main__':
    load_artifacts()
    app.run(host='0.0.0.0', port=5000)
