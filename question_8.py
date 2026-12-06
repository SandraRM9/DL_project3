
import question_7 as q

import torch
from torch import nn
# from torch.utils.data import DataLoader, Subset
# from torchvision import datasets, transforms

torch.manual_seed(42)

BATCH_SIZE = 16 #As it is required in the question, we set the batch size to 16. 



# --------------------------- Question 8 ------------------------------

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


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(model, optimizer, loss_fn):
    model.train()
    total_loss = 0.0

    for images, labels in q.tensor_batches(q.train_x, q.train_y, shuffle=True):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        scores = model(images)
        loss = loss_fn(scores, labels)
        loss.backward()
        optimizer.step()
        
        # mean loss of the batch as a number. Then the mean loss is multiplied by the number of images in the batch to get the total loss for that batch.
        #  This is done to accumulate the total loss across all batches
        total_loss += loss.item() * len(labels)

    return total_loss / len(q.train_y)  #the total loss for the epoch is divided by the total number of images in the training set (50000)to get the average loss per image for the entire epoch.


@torch.no_grad()
def validation_accuracy(model):
    model.eval()
    correct = 0

    for images, labels in q.tensor_batches(q.val_x, q.val_y):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        scores = model(images)
        predictions = scores.argmax(dim=1)
        correct += (predictions == labels).sum().item()

    return 100 * correct / len(q.val_y)


if __name__ == "__main__":
    baseline = DigitCNN().to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(baseline.parameters(), lr=0.001)

    for epoch in range(1, 4):
        loss = train_one_epoch(baseline, optimizer, loss_fn)
        val_acc = validation_accuracy(baseline)

        print(
            f"Epoch {epoch} | loss: {loss:.4f} "
            f"| validation accuracy: {val_acc:.2f}%",
            flush=True,
        )