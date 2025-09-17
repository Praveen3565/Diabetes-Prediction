import tensorflow as tf

# Update the path if you save in .h5 or .keras format
dnn_model_path = r"C:\Users\prave\OneDrive\Desktop\diabetes-prediction-app\backend\dnn_model.h5"

# Load the DNN model
try:
    model = tf.keras.models.load_model(dnn_model_path)
    print("✅ DNN model loaded successfully!")
    print(model.summary())  # Print model summary to verify the layers
except Exception as e:
    print(f"❌ Error loading DNN model: {e}")
