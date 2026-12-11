import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# Reuse the model, functions and settings from Questions 7-9.
from q7_8_9 import ( 
    DigitCNN,
    train_model,
    accuracy,
    DEVICE,
    BATCH_SIZE,
    SEED
)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/mnist-varres"))
    args = parser.parse_args()

    train_path = args.data / "train"
    test_path = args.data / "test"

    if not train_path.is_dir() or not test_path.is_dir():
        parser.error("--data must point to the folder containing train/ and test/")

    torch.manual_seed(SEED)

    # Convert the images to one channel and resize them
    # to the input size required by the CNN from Question 8.
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
    ])

    # Load the images and their labels from the class folders.
    train_full = datasets.ImageFolder(train_path, transform=transform)
    test_set = datasets.ImageFolder(test_path, transform=transform)

    if train_full.class_to_idx != test_set.class_to_idx:
        raise ValueError("The training and test folders have different class mappings.")

    # Split the original training set into training and validation.
    val_size = len(train_full) // 6
    train_size = len(train_full) - val_size

    train_set, val_set = random_split(
        train_full,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED),
    )

    # Shuffle the training images at the start of each epoch.
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE)

    # Create a new iterator each time the function is called.
    def train_batches():
        return iter(train_loader)

    def val_batches():
        return iter(val_loader)

    # Use the same CNN architecture as in Question 8.
    model = DigitCNN().to(DEVICE)

    # Reuse the training function from Questions 8 and 9.
    train_model(model, train_batches, val_batches)

    # Evaluate the model on the test set.
    test_acc = accuracy(model, test_loader)
    print(f"Final test accuracy: {test_acc * 100:.2f}%")


if __name__ == "__main__":
    main()