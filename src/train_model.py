import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
import joblib, os

def train(out_dir='../models'):
    os.makedirs(out_dir, exist_ok=True)
    X_train = pd.read_csv('data/processed/X_train.csv')
    X_test = pd.read_csv('data/processed/X_test.csv')
    y_train = pd.read_csv('data/processed/y_train.csv').squeeze()
    y_test = pd.read_csv('data/processed/y_test.csv')
    # X_train = pd.read_csv('../data/processed/X_train.csv')
    # y_train = pd.read_csv('../data/processed/y_train.csv').squeeze()
    model = LogisticRegression(max_iter=1000)
    params = {'C':[0.01,0.1,1,10]}
    gs = GridSearchCV(model, params, cv=3, scoring='recall', n_jobs=1)
    gs.fit(X_train, y_train)
    best = gs.best_estimator_
    joblib.dump(best, os.path.join(out_dir, 'model.joblib'))
    print('Trained model saved to', out_dir)
    print('Best params:', gs.best_params_)

if __name__ == '__main__':
    train()
