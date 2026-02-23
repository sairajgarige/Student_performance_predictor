from utils.data_preprocessing import load_data, preprocess_data, split_data
from utils.train_model import train_linear_regression, train_random_forest, evaluate_model, save_model, save_scaler

# Load data
df = load_data('data/student_data.csv')

# Preprocess
features, target, scaler = preprocess_data(df)

# Split
X_train, X_test, y_train, y_test = split_data(features, target)

# Train models
lr_model = train_linear_regression(X_train, y_train)
rf_model = train_random_forest(X_train, y_train)

# Evaluate
print("Linear Regression:")
rmse_lr, r2_lr = evaluate_model(lr_model, X_test, y_test)
print(f"RMSE: {rmse_lr:.2f}, R2: {r2_lr:.2f}")

print("Random Forest:")
rmse_rf, r2_rf = evaluate_model(rf_model, X_test, y_test)
print(f"RMSE: {rmse_rf:.2f}, R2: {r2_rf:.2f}")

# Choose the best model (e.g., Random Forest)
best_model = rf_model if r2_rf > r2_lr else lr_model

# Save model and scaler
save_model(best_model, 'models/student_model.pkl')
save_scaler(scaler, 'models/scaler.pkl')

print("Model and scaler saved successfully.")