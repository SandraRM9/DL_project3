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

#Same structure as in question_8.py, but with the addition of the train() function that takes a model, 
# a DataLoader for the training data, an optimizer, and a loss function as input.
#  It trains the model for one epoch by iterating over the training data in batches, computing the loss, performing backpropagation, and updating the model's parameters using the optimizer.
def train(model, train_loader, optimizer, loss_fn):
    model.train()

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad() #Clears the gradients of all optimized tensors. This is necessary because by default, gradients are accumulated in PyTorch.
        scores = model(images)
        loss = loss_fn(scores, labels)
        loss.backward()
        optimizer.step()


@torch.no_grad() #durante accuracy() haga las predicciones sin guardar la información necesaria para calcular gradientes. 

# We evaluate the accuracy of the model on a given dataset. 
# We set the model to evaluation mode using model.eval(), which disables certain layers like dropout and batch normalization that behave differently during training and evaluation.
def accuracy(model, loader):
    model.eval()
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        scores = model(images)
        predictions = scores.argmax(dim=1)
        #Once all scores are computed, we compare the predicted labels 
        # with the true labels and count the number of correct predictions.
        correct += (predictions == labels).sum().item()
        total += len(labels)

    return 100 * correct / total


def main():
    
    train_indices = q7.train_indices.tolist()
    val_indices = q7.val_indices.tolist()

    # Original MNIST images for the baseline, validation, and test.
    baseline_train = Subset(q7.train_dataset, train_indices)
    validation = Subset(q7.train_dataset, val_indices)

    # First, we create a dataset of training images with a random rotation of up to 10 degrees.
    # Second, we create a DataLoader for the validation and test datasets, which will be used to evaluate the performance of the models after training.
    augmented_mnist = datasets.MNIST(
        root=q7.train_dataset.root,  #It takes the training dataset's root directory 
        train=True,
        download=False, #It uses the training dataset's already downloaded
        transform=transforms.Compose([
            
             # Randomly shift the digit by up to about 2 pixels along each axis.
            transforms.RandomAffine(degrees=0, translate=(0.07, 0.07)),
            # transforms.RandomRotation(10), #It takes a random rotation of up to 10 degrees. The rotation is applied to the images in the training dataset, which helps to augment the dataset and improve the model's ability to generalize to new data.
            transforms.ToTensor(), #It transforms the images to tensor of size (1, 28, 28) and normalizes the pixel values to the range [0, 1].
        ]),
    )
    augmented_train = Subset(augmented_mnist, train_indices) 

    val_loader = DataLoader(validation, batch_size=BATCH_SIZE)
    test_loader = DataLoader(q7.test_dataset, batch_size=BATCH_SIZE)

    experiments = [
        ("Baseline", baseline_train),
         #This must change between experiments to test the effect of data augmentation on the model's performance (Translation or Rotation). The first experiment uses the original MNIST images, while the second experiment uses the augmented images with random affine transformations.
        ("Random affine transformation", augmented_train),
    ]

    models = {}

    for name, train_dataset in experiments:
        print(f"\n{name}")

        # Start both models with the same initial weights.
        torch.manual_seed(42)
        model = DigitCNN().to(DEVICE)
        #We train our model first on the original MNIST images and then on the augmented images with random affine transformations, one epoch at a time.
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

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