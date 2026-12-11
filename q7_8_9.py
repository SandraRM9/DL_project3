
"""
I used the repo : https://github.com/pytorch/examples/blob/main/mnist/main.py?utm_source=chatgpt.com
"""

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import matplotlib.pyplot as plt   #Plot the evolution of the validation accuracy for each experiment in a single graph, with different markers and labels for each experiment.

# Configuration
SEED = 42
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 0.001


"""
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
"""
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(SEED)
# -------------------------------------------------------------
# QUESTION 7 - Loading the dataset
# -------------------------------------------------------------

#load the data into tensors, so that we can easily split it into training and validation sets
def load_into_tensors(dataset):
    loader = DataLoader(dataset, batch_size=1024, shuffle=False)
    images = []
    labels = []

    for x, y in loader:
        images.append(x)
        labels.append(y)

    return torch.cat(images), torch.cat(labels)


def create_batches(images, labels, shuffle=False):
    if shuffle: #if you want to shuffle the images every epoch, you can set shuffle=True
        order = torch.randperm(len(images))
    else: #you keep the order of the images the same every epoch, you can set shuffle=False
        order = torch.arange(len(images))

    #in the for loop, we iterate over the images in batches of size BATCH_SIZE
    for start in range(0, len(images), BATCH_SIZE):   
        batch_indices = order[start:start + BATCH_SIZE]
        yield images[batch_indices], labels[batch_indices]


# -------------------------------------------------------------
# QUESTION 8 - CNN model
# -------------------------------------------------------------

#Create the CNN model for MNIST classification. 
#The model consists of three convolutional layers followed by ReLU activations and max pooling layers. 
# After the convolutional layers, the output is flattened and passed through a fully connected layer to produce the final class scores.
class DigitCNN(nn.Module):

    def __init__(self):
        super().__init__() # Execute the nn.Module constructor

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),#First we apply convolution 2D layer with 16 filters, kernel size of 3x3, stride of 1 and padding of 1. This will output a feature map of size 28x28x16
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), ## Subsampling layer S2: 2x2 grid, purely functional,

            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.flatten = nn.Flatten()  # Flatten 64 feature maps of size 3x3 into 576 values per image        
        self.classifier = nn.Linear(64 * 3 * 3, 10) #module that applies a linear transformation on the input using its stored weights and biases. --> nn.Linear:  an affine operation: y = Wx + b

    #This function defines the forward pass of the model. It takes an input tensor x, passes it through the feature extraction layers, flattens the output, and then passes it through the classifier to obtain the final class scores.
    def forward(self, x):
        x = self.features(x)
        x = self.flatten(x)
        return self.classifier(x)


# -------------------------------------------------------------
# COMMON FUNCTIONS FOR Q8 AND Q9
# -------------------------------------------------------------

@torch.no_grad()
def accuracy(model, batches):

    model.eval()
    correct = 0
    total = 0

    for images, labels in batches:

        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()  # Compare the predictions with the real labels. If they are equal, you sum one (result of the boolean comparison))
        total += len(labels)

    return correct / total


def train_model(model, train_batches, val_batches):

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    validation_accuracies = []
    
    for epoch in range(EPOCHS):

        model.train()

        for images, labels in train_batches():

            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        # Evaluate the model after each epoch
        val_acc = accuracy(model, val_batches())

        # Save the validation accuracy for plotting later
        validation_accuracies.append(val_acc*100) #Check if is correct to multiply by 100 to get percentage

        print(
            f"Epoch {epoch + 1}: "
            f"Validation accuracy = {val_acc:.2%}"
        )

    #return model
    return validation_accuracies


# -------------------------------------------------------------
# MAIN
# -------------------------------------------------------------

def main():

    # QUESTION 7 - Data preparation

    train_dataset = datasets.MNIST(
        root="data", train=True, download=True,
        transform=transforms.ToTensor()
    )

    test_dataset = datasets.MNIST(
        root="data", train=False, download=True,
        transform=transforms.ToTensor()
    )

    # Load the datasets into tensors
    images, labels = load_into_tensors(train_dataset)
    X_test, y_test = load_into_tensors(test_dataset)

    # Split the original training dataset
    indices = torch.randperm(len(train_dataset))

    train_indices = indices[:50000]
    val_indices = indices[50000:]

    X_train = images[train_indices]
    y_train = labels[train_indices]

    X_val = images[val_indices]
    y_val = labels[val_indices]

    print("Training set:", X_train.shape)
    print("Validation set:", X_val.shape)
    print("Test set:", X_test.shape)

    # Functions to create new batches when needed
    def train_batches():
        return create_batches(X_train, y_train, shuffle=True)

    def val_batches():
        return create_batches(X_val, y_val)

    def test_batches():
        return create_batches(X_test, y_test)


    # -------------------------------------------------------------
    # QUESTION 8 - Baseline experiment
    # -------------------------------------------------------------

    print("\nQ8 - Baseline model")

    torch.manual_seed(SEED)
    model = DigitCNN().to(DEVICE)
    baseline_results = train_model( model, train_batches, val_batches)
    test_acc = accuracy(model, test_batches())

    print(f"Test accuracy = {test_acc:.2%}")


    # -------------------------------------------------------------
    # QUESTION 9 - Data augmentation
    # -------------------------------------------------------------

    augmentations = {
        "RandomRotation": transforms.RandomRotation(10),
        "RandomAffine": transforms.RandomAffine(degrees=0, translate=(0.08, 0.08))
    }
    # 
    # Store the results of each augmentation experiment.
    augmentation_results = {}

    for name, augmentation in augmentations.items():

        print(f"\nQ9 - {name}")
        torch.manual_seed(SEED)

        # Apply a random transformation to training images
        augmented_transform = transforms.Compose([
            augmentation,
            transforms.ToTensor()
        ])

        augmented_dataset = datasets.MNIST(root="data", train=True, transform=augmented_transform)

        # Use the same training split as in Q8
        augmented_train = Subset(augmented_dataset, train_indices.tolist())
        train_loader = DataLoader( augmented_train,batch_size=BATCH_SIZE,shuffle=True)

        # Create a new iterator for each epoch
        def augmented_batches():
            return iter(train_loader)

        # Train a new model for each experiment
        model = DigitCNN().to(DEVICE)

        augmentation_results[name] = train_model(
            model, augmented_batches, val_batches
        )

        test_acc = accuracy(model, test_batches())

        print(f"Test accuracy = {test_acc:.2%}")


    # -------------------------------------------------------------
    # Plotting the validation accuracy
    # -------------------------------------------------------------

    # Plot the validation accuracy of each model.
    epochs = range(1, EPOCHS + 1)

    plt.figure(figsize=(7, 4))

    plt.plot(epochs, baseline_results, marker="o", label="Baseline")

    for name, results in augmentation_results.items():
        plt.plot(epochs, results, marker="o", label=name)

    plt.xlabel("Epoch")
    plt.ylabel("Validation accuracy (%)")
    plt.xticks(epochs)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig("validation_accuracy.pdf")
    plt.show()


if __name__ == "__main__":
    main()
