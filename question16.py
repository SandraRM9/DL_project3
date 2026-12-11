import random
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from torchvision import transforms
# Reuse the training code
from q7_8_9 import train_model, accuracy, DEVICE, SEED
from question14 import load_into_tensors, split_group, mixed_batches
from question15 import VarResCNN

N = 81                 # q15
SEEDS = [SEED]       
POOLINGS = ["max", "mean"]

# plot val accuracy each epoch per resolution
def plot_results(histories, per_res, filename="q16_pooling"):
    have_history = all(h is not None for hs in histories.values() for h in hs)
    if have_history:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3))
        for pool in POOLINGS:
            # avg over seeds each epoch %
            curve = [sum(v) / len(v) for v in zip(*histories[pool])]
            epochs = list(range(1, len(curve) + 1))
            ax1.plot(epochs, curve, marker="o", markersize=5,
                     label=f"Global {pool} pooling")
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
        ax1.set_title("Validation accuracy per epoch")
    else:
        fig, ax2 = plt.subplots(1, 1, figsize=(5, 3.6))

    resolutions = sorted(per_res[POOLINGS[0]].keys())
    for pool in POOLINGS:
        accs = [100 * sum(per_res[pool][r]) / len(per_res[pool][r]) for r in resolutions]
        ax2.plot(range(len(resolutions)), accs,
                 marker="o", markersize=5, label=f"Global {pool} pooling")
        for index, accuracy in zip(range(len(resolutions)), accs):
            ax2.annotate(f"{accuracy:.2f}%",
                         (index, accuracy),
                         xytext=(0, 7),
                         textcoords="offset points",
                         ha="center",
                         fontsize=8)
    ax2.set_xticks(range(len(resolutions)))
    ax2.set_xticklabels([f"{r}x{r}" for r in resolutions])
    ax2.set_xlabel("Input resolution")
    ax2.set_ylabel("Validation accuracy (%)")
    ax2.set_title("Validation accuracy per resolution (final)")

    handles, labels = (ax1 if have_history else ax2).get_legend_handles_labels()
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

    # load data, variant is chosen on validation accuracy
    # test set is only used to report the final accuracy of both variants.
    train_by_res, _ = load_into_tensors(train_path, transform)
    test_by_res, _ = load_into_tensors(test_path, transform)

    val_by_res = {}
    for r in sorted(train_by_res.keys()):
        train_X, train_y, val_X, val_y = split_group(*train_by_res[r])
        train_by_res[r] = (train_X, train_y)
        val_by_res[r] = (val_X, val_y)

    results = {pool: [] for pool in POOLINGS}
    test_results = {pool: [] for pool in POOLINGS}
    histories = {pool: [] for pool in POOLINGS}
    per_res = {pool: {r: [] for r in sorted(val_by_res)} for pool in POOLINGS}

    for seed in SEEDS:
        for pool in POOLINGS:
            print(f"\nGlobal {pool} pooling, N={N}, seed {seed}")

            # same seed for both
            torch.manual_seed(seed)
            rng = random.Random(seed)

            def train_batches():
                return mixed_batches(train_by_res, shuffle=True, rng=rng)

            def val_batches():
                return mixed_batches(val_by_res)

            model = VarResCNN(N=N, pool=pool).to(DEVICE)
            # train_model should return the validation accuracy per epoch
            history = train_model(model, train_batches, val_batches)
            histories[pool].append(list(history) if history is not None else None)

            val_acc = accuracy(model, val_batches())
            results[pool].append(val_acc)
            print(f"Validation accuracy ({pool}): {val_acc:.2%}")

            # Accuracy per resolution
            for r in sorted(val_by_res):
                acc_r = accuracy(model, mixed_batches({r: val_by_res[r]}))
                per_res[pool][r].append(acc_r)
                print(f"  {r}x{r}: {acc_r:.2%}")

            # test accuracy = only reported
            test_acc = accuracy(model, mixed_batches(test_by_res))
            test_results[pool].append(test_acc)
            print(f"Test accuracy ({pool}): {test_acc:.2%}")

    print("\nSummary (val accuracy)")
    for pool in POOLINGS:
        accs = torch.tensor(results[pool])
        line = f"Global {pool:<4} pooling: mean {accs.mean():.2%}"
        if len(accs) > 1:
            line += f" (std {accs.std():.2%}, over {len(accs)} seeds)"
        res_line = ", ".join(f"{r}x{r}: {sum(v) / len(v):.2%}" for r, v in per_res[pool].items())
        print(f"{line} | {res_line}")

    best = max(POOLINGS, key=lambda p: sum(results[p]) / len(results[p]))
    print(f"\nChosen pooling variant: global {best} pooling (based on val acc)")

    print("\nTest accuracy")
    for pool in POOLINGS:
        accs = torch.tensor(test_results[pool])
        line = f"Global {pool:<4} pooling: {accs.mean():.2%}"
        if len(accs) > 1:
            line += f" (std {accs.std():.2%})"
        print(line)

    plot_results(histories, per_res)

if __name__ == "__main__":
    main()