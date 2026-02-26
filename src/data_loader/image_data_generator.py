from tensorflow.keras.preprocessing.image import ImageDataGenerator

def create_data_generators(data_dir, img_size=(224, 224), batch_size=32):
    """
    Creates train, validation, and test data generators
    """

    # Training data generator (with augmentation)
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True
    )

    # Validation & Test data generator (NO augmentation)
    test_val_datagen = ImageDataGenerator(
        rescale=1.0 / 255
    )

    train_generator = train_datagen.flow_from_directory(
        directory=f"{data_dir}/train",
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical"
    )

    val_generator = test_val_datagen.flow_from_directory(
        directory=f"{data_dir}/val",
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical"
    )

    test_generator = test_val_datagen.flow_from_directory(
        directory=f"{data_dir}/test",
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False
    )

    return train_generator, val_generator, test_generator