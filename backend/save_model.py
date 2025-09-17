import pickle

# Dummy PSO model for testing – replace it with your actual PSO model
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# Create a test model
X = np.random.rand(100, 5)
y = np.random.randint(0, 2, 100)
pso_model = RandomForestClassifier()
pso_model.fit(X, y)

# Save the model correctly
pso_model_path = r"C:\Users\prave\OneDrive\Desktop\diabetes-prediction-app\backend\model_pso.pkl"

with open(pso_model_path, "wb") as file:
    pickle.dump(pso_model, file)

print("✅ Model saved successfully!")
