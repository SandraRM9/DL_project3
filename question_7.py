"""
I used the repo : https://github.com/pytorch/examples/blob/main/mnist/main.py?utm_source=chatgpt.com
"""


import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

torch.manual_seed(42)

BATCH_SIZE = 16 #As it is required in the question, we set the batch size to 16. 

"""
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
"""
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_dataset = datasets.MNIST(
    root="data", train=True, download=True,
    transform=transforms.ToTensor()
)

test_dataset = datasets.MNIST(
    root="data", train=False, download=True,
    transform=transforms.ToTensor()
)

#load the data into tensors, so that we can easily split it into training and validation sets
def load_into_tensors(dataset):
    loader = DataLoader(dataset, batch_size=1024, shuffle=False)
    images = []
    labels = []

    for x, y in loader:
        images.append(x)
        labels.append(y)

    return torch.cat(images), torch.cat(labels)


all_x, all_y = load_into_tensors(train_dataset)
test_x, test_y = load_into_tensors(test_dataset)

# Mix the indices before splitting.
indices = torch.randperm(len(all_x))
train_indices = indices[:50_000]
val_indices = indices[50_000:]

train_x, train_y = all_x[train_indices], all_y[train_indices]
val_x, val_y = all_x[val_indices], all_y[val_indices]


def tensor_batches(images, labels, shuffle=False):

    if shuffle: #if you want to shuffle the images every epoch, you can set shuffle=True
        order = torch.randperm(len(images))
    else: #you keep the order of the images the same every epoch, you can set shuffle=False
        order = torch.arange(len(images))

    #in the for loop, we iterate over the images in batches of size BATCH_SIZE
    for start in range(0, len(images), BATCH_SIZE):   
        batch_indices = order[start:start + BATCH_SIZE]
        yield images[batch_indices], labels[batch_indices]



# --------------------------- Question 8 ------------------------------

#Create the CNN model for MNIST classification. 
#The model consists of three convolutional layers followed by ReLU activations and max pooling layers. 
# After the convolutional layers, the output is flattened and passed through a fully connected layer to produce the final class scores.
# class DigitCNN(nn.Module):

#     def __init__(self):
#         super().__init__() # Execute the nn.Module constructor

#         self.features = nn.Sequential(
#             nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),#First we apply convolution 2D layer with 16 filters, kernel size of 3x3, stride of 1 and padding of 1. This will output a feature map of size 28x28x16
#             nn.ReLU(),
#             nn.MaxPool2d(kernel_size=2, stride=2), ## Subsampling layer S2: 2x2 grid, purely functional,

#             nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(),
#             nn.MaxPool2d(kernel_size=2, stride=2),

#             nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(),
#             nn.MaxPool2d(kernel_size=2, stride=2),
#         )

#         self.flatten = nn.Flatten() #convert each 2D 28x28 image into a contiguous array of 784 pixel values 
#         self.classifier = nn.Linear(64 * 3 * 3, 10) #module that applies a linear transformation on the input using its stored weights and biases. --> nn.Linear:  an affine operation: y = Wx + b

#     #This function defines the forward pass of the model. It takes an input tensor x, passes it through the feature extraction layers, flattens the output, and then passes it through the classifier to obtain the final class scores.
#     def forward(self, x):
#         x = self.features(x)
#         x = self.flatten(x)
#         return self.classifier(x)



# # --------------------------- Question 9 ------------------------------


# def train_one_epoch(model, batches, optimizer, loss_fn):
#     model.train()
#     total_loss = 0.0
#     total_images = 0

#     for images, labels in batches:
#         images = images.to(DEVICE)
#         labels = labels.to(DEVICE)

#         optimizer.zero_grad()
#         scores = model(images)
#         loss = loss_fn(scores, labels)
#         loss.backward()
#         optimizer.step()

#         total_loss += loss.item() * len(labels)
#         total_images += len(labels)

#     return total_loss / total_images


# @torch.no_grad()
# def accuracy(model, batches):
#     model.eval()
#     correct = 0
#     total = 0

#     for images, labels in batches:
#         images = images.to(DEVICE)
#         labels = labels.to(DEVICE)

#         scores = model(images)
#         predictions = scores.argmax(dim=1)

#         correct += (predictions == labels).sum().item()
#         total += len(labels)

#     return 100 * correct / total


# def fit(model, get_train_batches, get_val_batches, epochs, learning_rate):
#     model = model.to(DEVICE)
#     optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
#     loss_fn = nn.CrossEntropyLoss()

#     for epoch in range(epochs):
#         loss = train_one_epoch(
#             model, get_train_batches(), optimizer, loss_fn
#         )
#         val_acc = accuracy(model, get_val_batches())

#         print(
#             f"Epoch {epoch + 1} | loss: {loss:.4f} "
#             f"| validation accuracy: {val_acc:.2f}%"
#         )

#     return model


# def mnist_train_batches():
#     return tensor_batches(train_x, train_y, shuffle=True)


# def mnist_val_batches():
#     return tensor_batches(val_x, val_y)


# baseline = fit( DigitCNN(), mnist_train_batches, mnist_val_batches, epochs=3, learning_rate=0.001)