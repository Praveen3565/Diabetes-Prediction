import pickle

pso_model_path = r"C:\Users\prave\OneDrive\Desktop\diabetes-prediction-app\backend\model_pso.pkl"

# Load the model to verify it works
with open(pso_model_path, "rb") as file:
    model = pickle.load(file)

print("✅ Model loaded successfully!")
