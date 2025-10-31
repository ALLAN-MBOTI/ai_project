import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score

def evaluate(model_path='../models/model.joblib'):
    model = joblib.load(model_path)
    X_test = pd.read_csv('../data/processed/X_test.csv')
    y_test = pd.read_csv('../data/processed/y_test.csv').squeeze()
    preds = model.predict(X_test)
    print('Confusion Matrix:')
    print(confusion_matrix(y_test, preds))
    print('\nClassification Report:')
    print(classification_report(y_test, preds))
    print('\nPrecision:', precision_score(y_test, preds))
    print('Recall:', recall_score(y_test, preds))

if __name__ == '__main__':
    evaluate()
