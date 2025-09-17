import os
import pickle
import numpy as np
import tensorflow as tf

# Update the paths to correctly point to the backend folder
dnn_model_path = os.path.join(os.path.dirname(__file__), '../backend/dnn_model.h5')
pso_model_path = os.path.join(os.path.dirname(__file__), '../backend/model_pso.pkl')
xgb_model_path = os.path.join(os.path.dirname(__file__), '../backend/model_xgb.pkl')

# Load the models
dnn_model = tf.keras.models.load_model(dnn_model_path)

with open(pso_model_path, 'rb') as f:
    pso_model = pickle.load(f)

with open(xgb_model_path, 'rb') as f:
    xgb_model = pickle.load(f)

def predict_diabetes(input_data):
    """ Function to make predictions using all three models """
    dnn_pred = dnn_model.predict(input_data)
    pso_pred = pso_model.predict(input_data)
    xgb_pred = xgb_model.predict(input_data)

    # Averaging predictions (ensemble technique)
    final_prediction = (dnn_pred + pso_pred + xgb_pred) / 3
    return "Diabetic" if final_prediction > 0.5 else "Non-Diabetic"
