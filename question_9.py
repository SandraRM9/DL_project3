import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import question_7 as q7
from question_8 import DigitCNN


BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(model, train_loader, optimizer, loss_fn):
    model.train()

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        scores = model(images)
        loss = loss_fn(scores, labels)
        loss.backward()
        optimizer.step()


@torch.no_grad() #durante accuracy() haga las predicciones sin guardar la información necesaria para calcular gradientes. E
def accuracy(model, loader):
    model.eval()
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        scores = model(images)
        predictions = scores.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += len(labels)

    return 100 * correct / total


def main():
    train_indices = q7.train_indices.tolist()
    val_indices = q7.val_indices.tolist()

    # Original MNIST images for the baseline, validation, and test.
    baseline_train = Subset(q7.train_dataset, train_indices)
    validation = Subset(q7.train_dataset, val_indices)

    # Training images with a random rotation of up to 10 degrees.
    augmented_mnist = datasets.MNIST(
        root=q7.train_dataset.root,
        train=True,
        download=False,
        transform=transforms.Compose([
            transforms.RandomRotation(10),
            transforms.ToTensor(),
        ]),
    )
    augmented_train = Subset(augmented_mnist, train_indices)

    val_loader = DataLoader(validation, batch_size=BATCH_SIZE)
    test_loader = DataLoader(q7.test_dataset, batch_size=BATCH_SIZE)

    experiments = [
        ("Baseline", baseline_train),
        ("Random rotation", augmented_train),
    ]

    models = {}

    for name, train_dataset in experiments:
        print(f"\n{name}")

        # Start both models with the same initial weights.
        torch.manual_seed(42)
        model = DigitCNN().to(DEVICE)

        train_loader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=True
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        loss_fn = nn.CrossEntropyLoss()

        for epoch in range(1, EPOCHS + 1):
            train(model, train_loader, optimizer, loss_fn)
            val_acc = accuracy(model, val_loader)
            print(f"Epoch {epoch} | validation accuracy: {val_acc:.2f}%", flush=True)

        models[name] = model

    print("\nFinal test results")
    for name, model in models.items():
        test_acc = accuracy(model, test_loader)
        print(f"{name}: {test_acc:.2f}%")


if __name__ == "__main__":
    main()