import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import numpy as np
import matplotlib.pyplot as plt
# Load the trained CNN model
model = load_model('best_cnn_model.h5')

# Define the class names in the same order as your model
class_names = ['Tomato_Early_blight', 'Tomato_Healthy', 'Tomato_leaf_late_blight']
# Ask user for image path
img_path = input("Enter relative path of the image (from project root): ")
# Load the image with target size 224x224
img = image.load_img(img_path, target_size=(224, 224))

# Convert image to array
img_array = image.img_to_array(img)

# Scale pixel values (0–1)
img_array = img_array / 255.0

# Add batch dimension (model expects shape: 1, 224, 224, 3)
img_array = np.expand_dims(img_array, axis=0)
# Make prediction
pred_probs = model.predict(img_array)

# Get the index of the class with highest probability
pred_class_idx = np.argmax(pred_probs[0])

# Get class name and probability
pred_class = class_names[pred_class_idx]
pred_prob = pred_probs[0][pred_class_idx] * 100

# Print result
print("\nPredictions:")
for i, cls in enumerate(class_names):
    print(f"{cls}: {pred_probs[0][i]*100:.2f}%")
print(f"\nTop class: {pred_class} ({pred_prob:.2f}%)")
# Display the image with predicted class as title
plt.imshow(img)
plt.axis('off')  # hide axes
plt.title(f"Predicted: {pred_class} ({pred_prob:.2f}%)")
plt.show()