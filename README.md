# Plant Disease Detection using Deep Learning

## Overview
This project detects tomato leaf diseases using a Convolutional Neural Network (CNN).
It classifies leaf images into:
- Tomato Healthy
- Tomato Early Blight
- Tomato Late Blight

## Dataset
The dataset contains tomato leaf images split into:
- Training set
- Validation set
- Test set

## Tech Stack
- Python 3.10
- TensorFlow / Keras
- NumPy
- OpenCV
- Matplotlib

## Project Structure
plant_disease_dl/
- data/
- models/
- notebooks/
- src/
  - training/
    - train.py
    - predict.py
    - predict_interactive.py
- best_cnn_model.h5
- README.md

## How to Run

Activate virtual environment:
```bash
source venv/bin/activate
```

Run interactive prediction:
```bash
python src/training/predict_interactive.py
```

When prompted, enter image path like:
```
data/split_data/test/Tomato_Early_blight/100_46341_aug_644.jpg
```

## Results
The model achieves high accuracy on test images:
- Tomato Healthy: ~99%
- Tomato Early Blight: ~85%
- Tomato Late Blight: ~99%

## Author
Shambhavi Sinha  
Second Year Engineering Student (4th Semester)