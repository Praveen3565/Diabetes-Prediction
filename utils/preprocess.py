import numpy as np
from sklearn.preprocessing import StandardScaler

# Load scaler (if already trained, else create a new one)
scaler = StandardScaler()

def preprocess_input(data):
    return scaler.fit_transform(data)  # Scale input for models
