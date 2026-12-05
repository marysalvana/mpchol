# Matern 3/2 covariance on a regular grid in the unit square, with a nugget.
# Checks ||L L^T - Sigma||_F <= tau * m and the log determinant against FP64.
import math
import torch
from mpchol import mpchol

dev = "cuda" if torch.cuda.is_available() else "cpu"
side, nb, eta, tau = 64, 256, 1e-4, 0.99
rng = math.sqrt(3) * 0.10 / 4.744       # correlation 0.05 at distance 0.10

g = (torch.arange(side, dtype=torch.float64) + 0.5) / side
s = torch.cartesian_prod(g, g).to(dev)
N = side * side
bounds = list(range(0, N, nb)) + [N]


def cov(i, j):
    a, c = s[bounds[i]:bounds[i + 1]], s[bounds[j]:bounds[j + 1]]
    h = math.sqrt(3) * torch.cdist(a, c) / rng
    K = (1 + h) * torch.exp(-h)
    if i == j:
        K = K + eta * torch.eye(len(a), dtype=K.dtype, device=K.device)
    return K


L, logdet, kept = mpchol(cov, bounds, m=eta, tau=tau)

nB = len(bounds) - 1
Lfull = torch.zeros(N, N, dtype=torch.float64, device=dev)
for (i, k), blk in L.items():
    Lfull[bounds[i]:bounds[i + 1], bounds[k]:bounds[k + 1]] = blk.double()
h = math.sqrt(3) * torch.cdist(s, s) / rng
Sigma = (1 + h) * torch.exp(-h) + eta * torch.eye(N, dtype=torch.float64, device=dev)

err = float(torch.linalg.norm(Lfull @ Lfull.T - Sigma))
print(f"N = {N}, {nB} x {nB} blocks")
print(f"||LL' - Sigma||_F = {err:.3e}   (tau * m = {tau * eta:.3e})")
print(f"log det: {logdet:.6f}   FP64: {float(torch.logdet(Sigma)):.6f}")
print(f"TF32 sums kept: {len(kept)} of {nB * (nB + 1) // 2 - nB}")
names = {torch.float8_e4m3fn: "FP8", torch.bfloat16: "bfloat16", torch.float32: "FP32", torch.float64: "FP64"}
off = [blk.dtype for (i, k), blk in L.items() if i > k]
for d, name in names.items():
    print(f"{name}: {100 * sum(o == d for o in off) / len(off):.1f}%")
