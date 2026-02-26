import os
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from cnn_model import build_cnn_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
# Paths to your dataset
train_dir = 'data/split_data/train'
val_dir   = 'data/split_data/val'
test_dir  = 'data/split_data/test'
# Image data generators (augmentation for training)
train_datagen = ImageDataGenerator(
    rescale=1./255,         # normalize pixel values
    rotation_range=20,      # rotate images randomly
    width_shift_range=0.1,  # shift horizontally
    height_shift_range=0.1, # shift vertically
    shear_range=0.1,        # shear transform
    zoom_range=0.1,         # zoom in/out
    horizontal_flip=True,   # flip horizontally
    fill_mode='nearest'     # fill empty pixels after transforms
)

val_test_datagen = ImageDataGenerator(rescale=1./255)  # only normalize for val/test

# Load images from directories
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

val_generator = val_test_datagen.flow_from_directory(
    val_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

test_generator = val_test_datagen.flow_from_directory(
    test_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)
# Build the CNN model
model = build_cnn_model(input_shape=(224, 224, 3), num_classes=3)

# Show model summary
model.summary()
# Callbacks
checkpoint = ModelCheckpoint(
    'best_cnn_model.h5',   # file to save best model
    monitor='val_accuracy', # metric to monitor
    verbose=1,
    save_best_only=True,
    mode='max'
)

early_stop = EarlyStopping(
    monitor='val_loss',  # stop if val loss doesn't improve
    patience=5,          # wait 5 epochs before stopping
    verbose=1,
    restore_best_weights=True
)

# Train the model
history = model.fit(
    train_generator,
    steps_per_epoch=len(train_generator),
    validation_data=val_generator,
    validation_steps=len(val_generator),
    epochs=20,            # can increase later if needed
    callbacks=[checkpoint, early_stop]
)
# Evaluate on test data
test_loss, test_acc = model.evaluate(test_generator, steps=len(test_generator))
print(f"\nTest Accuracy: {test_acc*100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

# Plot training & validation accuracy/loss
plt.figure(figsize=(12, 5))

# Accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# Loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.show()