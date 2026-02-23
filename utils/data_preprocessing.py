import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(file_path):
    """
    Load the student data from CSV file.
    """
    df = pd.read_csv(file_path)
    return df

def handle_missing_values(df):
    """
    Handle missing values by filling with mean for numeric columns.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
    return df

def preprocess_data(df, target_column='final_grade'):
    """
    Preprocess the data: handle missing values, normalize features.
    """
    df = handle_missing_values(df)
    features = df.drop(columns=[target_column])
    target = df[target_column]

    # Normalize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    return features_scaled, target, scaler

def split_data(features, target, test_size=0.2, random_state=42):
    """
    Split data into train and test sets.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test