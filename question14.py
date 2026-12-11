
import random
from pathlib import Path
import torch
from torch import nn
from torchvision import datasets, transforms
# Reuse the model, functions and settings from Questions 7-9.
from q7_8_9 import (DigitCNN, train_model, accuracy, create_batches, DEVICE, SEED)

# Load  images into memory group by resolution, each batch is then built from images of a single resolution
def load_into_tensors(root, transform):
    dataset = datasets.ImageFolder(root, transform=transform)
    by_res = {}
    for img, lab in dataset:
        r = img.shape[-1]
        by_res.setdefault(r, ([], []))
        by_res[r][0].append(img)
        by_res[r][1].append(lab)
    tensors = {r: (torch.stack(v[0]), torch.as_tensor(v[1], dtype=torch.long))
               for r, v in by_res.items()}
    return tensors, dataset.class_to_idx

# Split resolution groups into training and validation (1/6)
def split_group(X, y, seed=SEED):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(X), generator=g)
    n_val = len(X) // 6
    return (
        X[perm[n_val:]],
        y[perm[n_val:]],
        X[perm[:n_val]],
        y[perm[:n_val]],
    )

# keep the same convolutional layers from the fixed resolution network but add a global max pool
# for each resolution group so the output of the conv layers is reduced to a single vector per image
class VarResCNN(nn.Module):

    def __init__(self):
        super().__init__()
        self.features = DigitCNN().features       # taking conv layers from fixed resolution network
        self.global_pool = nn.AdaptiveMaxPool2d(1) # global max pool
        self.flatten = nn.Flatten()                
        self.classifier = nn.Linear(64, 10)

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = self.flatten(x)
        return self.classifier(x)

# build all batches from all res groups and shuffle between groups
def mixed_batches(by_res, shuffle=False, rng=None):
    batches = []
    for r in sorted(by_res.keys()):
        batches.extend(create_batches(*by_res[r], shuffle=shuffle))
    if shuffle:
        rng.shuffle(batches)
    return batches

def main():

    train_path = Path("data/mnist-varres/train")
    test_path = Path("data/mnist-varres/test")

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
    ])
    train_by_res, train_classes = load_into_tensors(train_path, transform)
    test_by_res, test_classes = load_into_tensors(test_path, transform)

    if train_classes != test_classes:
        raise ValueError("The training and test folders have different class mappings.")

    val_by_res = {}
    for r in sorted(train_by_res.keys()):
        train_X, train_y, val_X, val_y = split_group(*train_by_res[r])
        train_by_res[r] = (train_X, train_y)
        val_by_res[r] = (val_X, val_y)

    for name, groups in [("Training", train_by_res), ("Validation", val_by_res), ("Test", test_by_res)]:
        sizes = ", ".join(f"{r}x{r}: {len(groups[r][0])}" for r in sorted(groups))
        print(f"{name} set: {sizes}")

    rng = random.Random(SEED)

    # create new iterators for each epoch so the batches are reshuffled each time
    def train_batches():
        return mixed_batches(train_by_res, shuffle=True, rng=rng)

    def val_batches():
        return mixed_batches(val_by_res)

    def test_batches():
        return mixed_batches(test_by_res)

    torch.manual_seed(SEED)
    model = VarResCNN().to(DEVICE)
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters())}")

    train_model(model, train_batches, val_batches)

    test_acc = accuracy(model, test_batches())
    print(f"Test accuracy = {test_acc:.2%}")

if __name__ == "__main__":
    main()
