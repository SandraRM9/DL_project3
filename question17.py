import copy
import random
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from torch import nn
from torchvision import transforms
from torchvision.transforms.functional import resize
# Reuse code
from q7_8_9 import DigitCNN, accuracy, DEVICE, SEED
from question14 import load_into_tensors, split_group, mixed_batches
from question15 import VarResCNN, count_params

N = 81                          # q15
POOL = "max"                    # q16
LEARNING_RATES = [3e-4, 1e-3, 3e-3]   # different learning rates to try for each network
EPOCHS = 5                      # we keep the epoch with the best validation accuracy
FIXED_RES = 28                 

# resize every resolution group to 28x28 for the fixed resolution network
def resize_groups(by_res, size=FIXED_RES):
    return {r: (resize(X, [size, size], antialias=True), y) for r, (X, y) in by_res.items()}

# train model withlearning rate, compute val accuracy and keep the weights of the best epoch 
def train(make_model, train_by_res, val_by_res, lr, seed=SEED):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = make_model().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    history = []
    best_acc, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in mixed_batches(train_by_res, shuffle=True, rng=rng):
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_acc = accuracy(model, mixed_batches(val_by_res))
        history.append(val_acc)
        print(f"  lr={lr:g}, epoch {epoch}: validation accuracy = {val_acc:.2%}")

        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, best_acc, best_epoch, history

# try every learning rate and return the model with the best validation accuracy
def tune(name, make_model, train_by_res, val_by_res):
    print(f"\nTuning {name}")
    best = None
    for lr in LEARNING_RATES:
        model, val_acc, epoch, history = train(make_model, train_by_res, val_by_res, lr)
        if best is None or val_acc > best["val_acc"]:
            best = {"model": model, "val_acc": val_acc, "lr": lr,
                    "epoch": epoch, "history": history}
    print(f"Best {name}: lr={best['lr']:g}, epoch {best['epoch']}, "
          f"validation accuracy = {best['val_acc']:.2%}")
    return best

def evaluate(model, by_res):
    model.eval()
    with torch.no_grad():
        total = accuracy(model, mixed_batches(by_res))
        per_res = {r: accuracy(model, mixed_batches({r: by_res[r]})) for r in sorted(by_res)}
    return total, per_res

# validation accuracy per epoch of the best configuration of each network and test accuracy per original input resolution for those configurations
def plot_results(runs, filename="q17_comparison"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3))

    for name, run in runs.items():
        curve = [100 * a for a in run["history"]]
        epochs = list(range(1, len(curve) + 1))
        ax1.plot(epochs, curve, marker="o", markersize=5,
                 label=f"{name}, lr={run['lr']:g}")
        for epoch, accuracy in zip(epochs, curve):
            ax1.annotate(f"{accuracy:.2f}%",
                         (epoch, accuracy),
                         xytext=(0, 7),
                         textcoords="offset points",
                         ha="center",
                         fontsize=8)
    ax1.set_xticks(epochs)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation accuracy (%)")
    ax1.set_title("Validation accuracy per epoch (best lr)")

    for name, run in runs.items():
        resolutions = sorted(run["test_per_res"])
        accs = [100 * run["test_per_res"][r] for r in resolutions]
        ax2.plot(range(len(resolutions)), accs,
                 marker="o", markersize=5)
        for index, accuracy in zip(range(len(resolutions)), accs):
            ax2.annotate(f"{accuracy:.2f}%",
                         (index, accuracy),
                         xytext=(0, 7),
                         textcoords="offset points",
                         ha="center",
                         fontsize=8)
    ax2.set_xticks(range(len(resolutions)))
    ax2.set_xticklabels([f"{r}x{r}" for r in resolutions])
    ax2.set_xlabel("Original input resolution")
    ax2.set_ylabel("Test accuracy (%)")
    ax2.set_title("Test accuracy per resolution")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.01), frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(f"{filename}.png", dpi=200, bbox_inches="tight")
    print(f"\nSaved figure to {filename}.png")


def main():

    train_path = Path("data/mnist-varres/train")
    test_path = Path("data/mnist-varres/test")

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
    ])

    # load the data grouped by original resolution
    train_by_res, _ = load_into_tensors(train_path, transform)
    test_by_res, _ = load_into_tensors(test_path, transform)

    val_by_res = {}
    for r in sorted(train_by_res.keys()):
        train_X, train_y, val_X, val_y = split_group(*train_by_res[r])
        train_by_res[r] = (train_X, train_y)
        val_by_res[r] = (val_X, val_y)

    # 28x28 versions of the same splits for the fixed-resolution network
    train_28, val_28, test_28 = (resize_groups(d) for d in (train_by_res, val_by_res, test_by_res))

    setups = {
        "Fixed resolution (28x28)": (DigitCNN, train_28, val_28, test_28),
        "Variable resolution": (lambda: VarResCNN(N=N, pool=POOL),
                                train_by_res, val_by_res, test_by_res),
    }

    runs = {}
    for name, (make_model, train_d, val_d, test_d) in setups.items():
        best = tune(name, make_model, train_d, val_d)
        # test set for tuned model
        best["test_acc"], best["test_per_res"] = evaluate(best["model"], test_d)
        best["params"] = count_params(best["model"])
        runs[name] = best

    print("\nFinal comparison")
    for name, run in runs.items():
        per_res = ", ".join(f"{r}x{r}: {a:.2%}" for r, a in run["test_per_res"].items())
        print(f"{name}: {run['params']} parameters, lr={run['lr']:g}, epoch {run['epoch']}, "
              f"validation {run['val_acc']:.2%}, test {run['test_acc']:.2%} | {per_res}")

    plot_results(runs)


if __name__ == "__main__":
    main()
