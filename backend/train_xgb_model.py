import pickle
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes  # Replace this with your actual dataset

# Load your dataset
data = load_diabetes()  # Replace with your actual dataset loading code
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.2, random_state=42)

# Train XGBoost model
xgb_model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100)
xgb_model.fit(X_train, y_train)

# Save the model
xgb_model_path = "C:/Users/prave/OneDrive/Desktop/diabetes-prediction-app/backend/model_xgb.pkl"

with open(xgb_model_path, 'wb') as f:
    pickle.dump(xgb_model, f)

print(f"XGBoost model saved successfully at {xgb_model_path}")
