import tensorflow as tf

# Dummy model for testing (replace this with your actual model if needed)
model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(8,)),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Save the model
model.save(r"C:\Users\prave\OneDrive\Desktop\diabetes-prediction-app\backend\dnn_model.h5")

print("✅ DNN model saved successfully!")
