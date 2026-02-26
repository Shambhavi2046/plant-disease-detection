import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# Load the trained model
model = load_model('best_cnn_model.h5')

# Class mapping (same as training)
class_dict = {0: 'Tomato_Early_blight', 1: 'Tomato_Healthy', 2: 'Tomato_leaf_late_blight'}

# Path to your test image
img_path = 'data/split_data/test/Tomato_leaf_late_blight/Gls80_mirror_vertical_aug_207_aug_7.jpg' # replace with your image path

# Load and preprocess image
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = img_array / 255.0  # normalize
img_array = np.expand_dims(img_array, axis=0)  # add batch dimension

# Predict
pred = model.predict(img_array)
pred_class = np.argmax(pred, axis=1)[0]
pred_prob = pred[0][pred_class]

# Print result
print(f"Predicted class: {class_dict[pred_class]}")
print(f"Probability: {pred_prob*100:.2f}%")