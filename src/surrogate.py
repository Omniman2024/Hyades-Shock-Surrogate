import os
import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


def compute_oob_curve(X_train, y_train, max_trees=200, step=5, random_state=42):
    """Computes OOB fraction of variance unexplained (1 - R^2) as trees increase"""
    n_trees_list = list(range(1, max_trees + 1, step))
    oob_errors = []
    rf = RandomForestRegressor(oob_score=True, warm_start=True, random_state=random_state)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in n_trees_list:
            rf.set_params(n_estimators=n)
            rf.fit(X_train, y_train)
            oob_errors.append(1.0 - rf.oob_score_)
    return np.array(n_trees_list), np.array(oob_errors)

def train_forest(X_train, y_train, n_estimators=200, random_state=42):
    """Fits the final Random Forest surrogate model"""
    model = RandomForestRegressor(n_estimators=n_estimators,oob_score=True,random_state=random_state)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_train, y_train, X_test, y_test):
    """Computes train/test MAE, MAPE, and test residual std (sigma)"""
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    train_mae = float(np.mean(np.abs(y_train_pred - y_train)))
    test_mae = float(np.mean(np.abs(y_test_pred - y_test)))
    train_mape = float(100.0 * np.mean(np.abs(y_train_pred - y_train) / np.abs(y_train)))
    test_mape = float(100.0 * np.mean(np.abs(y_test_pred - y_test) / np.abs(y_test)))
    test_sigma = float(np.std(y_test_pred - y_test))
    return {"train_mae": train_mae,"test_mae": test_mae,"train_mape": train_mape,"test_mape": test_mape,"test_sigma": test_sigma,"oob_error": float(1.0 - model.oob_score_)}

def get_feature_importances(model, feature_names):
    """Returns a DataFrame of variable importances matching Table 3.2"""
    return pd.DataFrame({"Variable": feature_names,"Importance": model.feature_importances_})

def save_model(model, filepath):
    """Deletes any existing model file and saves the trained model using pickle"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if os.path.exists(filepath):
        os.remove(filepath)
    with open(filepath, "wb") as f:
        pickle.dump(model, f)

def load_model(filepath):
    """Loads a saved model from disk using pickle"""
    with open(filepath, "rb") as f:
        return pickle.load(f)