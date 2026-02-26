import os
import shutil
import random

# Paths
SOURCE_DIR = "data/selected_data"
DEST_DIR = "data/split_data"

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(42)

def make_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def split_and_copy(class_name):
    class_path = os.path.join(SOURCE_DIR, class_name)
    images = os.listdir(class_path)
    random.shuffle(images)

    total = len(images)
    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split, files in splits.items():
        split_class_dir = os.path.join(DEST_DIR, split, class_name)
        make_dir(split_class_dir)

        for file in files:
            src = os.path.join(class_path, file)
            dst = os.path.join(split_class_dir, file)
            shutil.copy(src, dst)

    print(f"✅ Done splitting class: {class_name}")

def main():
    for class_name in os.listdir(SOURCE_DIR):
        split_and_copy(class_name)

    print("🎉 Dataset split completed successfully!")

if __name__ == "__main__":
    main()