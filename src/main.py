from data_loader.image_data_generator import create_data_generators

# Path to split dataset
DATA_DIR = "data/split_data"

def main():
    train_gen, val_gen, test_gen = create_data_generators(DATA_DIR)

    print("Classes found:")
    print(train_gen.class_indices)

    print("\nNumber of training samples:", train_gen.samples)
    print("Number of validation samples:", val_gen.samples)
    print("Number of test samples:", test_gen.samples)

if __name__ == "__main__":
    main()