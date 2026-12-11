from torch import nn
# Reuse the fixed-resolution network from Questions 7-9.
from q7_8_9 import DigitCNN

# Varres network from q14 but with N as a parameter and global pooling type as a parameter
# setup for q16 to switch between max and mean pooling
class VarResCNN(nn.Module):

    def __init__(self, N=64, pool="max"):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, N, kernel_size=3, stride=1, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )

        if pool == "max":
            self.global_pool = nn.AdaptiveMaxPool2d(1)
        elif pool == "mean":
            self.global_pool = nn.AdaptiveAvgPool2d(1)
        else:
            raise ValueError(f"Unknown pooling: {pool}")
        self.flatten = nn.Flatten()              
        self.classifier = nn.Linear(N, 10)

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = self.flatten(x)
        return self.classifier(x)

# number of parameters calculated by summing the number of elements in each parameter 
def count_params(model):
    return sum(p.numel() for p in model.parameters())

#find the value of N for which both networks have roughly the same number of parameters
def find_N(target, max_N=200):
    return min(range(1, max_N + 1),
               key=lambda n: abs(count_params(VarResCNN(N=n)) - target))

def main():
    fixed = count_params(DigitCNN())
    print(f"Fixed-resolution network: {fixed} parameters")

    var64 = count_params(VarResCNN(N=64))
    print(f"Variable-resolution network, N=64: {var64} parameters")

    best_N = find_N(fixed)
    best = count_params(VarResCNN(N=best_N))
    print(f"Variable-resolution network, N={best_N}: {best} parameters "
          f"(difference {best - fixed:+d}, {abs(best - fixed) / fixed:.2%})")

    # show per layer
    for name, model in [("Fixed", DigitCNN()), (f"Variable N={best_N}", VarResCNN(N=best_N))]:
        print(f"\n{name}:")
        for pname, p in model.named_parameters():
            print(f"  {pname:<25} {str(tuple(p.shape)):<20} {p.numel()}")

if __name__ == "__main__":
    main()