import pickle
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

def train_linear_regression(X_train, y_train):
    """
    Train Linear Regression model.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train, n_estimators=100, random_state=42):
    """
    Train Random Forest Regressor model.
    """
    model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """
    Evaluate the model using RMSE and R2 score.
    """
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    return rmse, r2

def save_model(model, file_path):
    """
    Save the trained model using pickle.
    """
    with open(file_path, 'wb') as f:
        pickle.dump(model, f)

def save_scaler(scaler, file_path):
    """
    Save the scaler using pickle.
    """
    with open(file_path, 'wb') as f:
        pickle.dump(scaler, f)