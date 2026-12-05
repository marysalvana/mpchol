# Block Cholesky factorization with adaptive arithmetic and storage precision
# (Algorithm 1 of the paper). Reference implementation for small problems.
import math
import torch

FP64 = torch.float64
LADDER = [torch.float8_e4m3fn, torch.bfloat16, torch.float32]


def storage_format(A, norm_kk, budget):
    # lowest format whose rounding error, scaled by ||L_kk||_2, fits in the budget
    for fmt in LADDER:
        Ar = A.to(fmt).to(FP64)
        if not torch.isfinite(Ar).all():
            continue
        if torch.linalg.norm(Ar - A) * norm_kk <= budget:
            return fmt
    return FP64


def block_sum(L, i, k, tf32):
    S = 0
    for j in range(k):
        if tf32:
            S = S + L[i, j].float() @ L[k, j].float().T
        else:
            S = S + L[i, j].double() @ L[k, j].double().T
    return S


def mpchol(cov, bounds, m, tau=0.99, q=128, x=1 / 3, tf32=True, seed=0):
    """cov(i, j) returns block (i, j) of Sigma in FP64, bounds the block limits,
    m a lower bound on the smallest eigenvalue of Sigma.
    Returns the blocks of the factor, log det, and the blocks whose TF32 sum was kept."""
    nB = len(bounds) - 1
    N = bounds[-1]
    b = tau * m / nB
    g = torch.Generator().manual_seed(seed)
    Z = torch.randn(N, q, dtype=FP64, generator=g).to(cov(0, 0).device)
    L, kept, logdet = {}, set(), 0.0
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True

    for k in range(nB):
        Zk = Z[bounds[k]:bounds[k + 1]]
        W = [L[k, j].double().T @ Zk for j in range(k)]
        eps = {}
        for i in range(k, nB):
            Sig = cov(i, k)
            eps[i] = 0.0
            if k == 0:
                T = Sig
            else:
                S = block_sum(L, i, k, tf32).double() if tf32 else None
                ok = False
                if tf32 and torch.isfinite(S).all():
                    if i == k:
                        S = (S + S.T) / 2
                    r = S @ Zk
                    for j in range(k):
                        r = r - L[i, j].double() @ W[j]
                    e = float(torch.linalg.norm(r)) / math.sqrt(x * q)
                    ok = e <= b
                if ok:
                    eps[i] = e
                    kept.add((i, k))
                else:
                    S = block_sum(L, i, k, False)
                T = Sig - S
            if i == k:
                Lkk = torch.linalg.cholesky(T)
                L[k, k] = Lkk
                norm_kk = float(torch.linalg.eigvalsh(T)[-1]) ** 0.5     # ||L_kk||_2
                logdet += 2 * float(torch.log(torch.diagonal(Lkk)).sum())
            else:
                A = torch.linalg.solve_triangular(Lkk.T, T, upper=True, left=False)
                L[i, k] = A.to(storage_format(A, norm_kk, b - eps[i]))
    torch.backends.cuda.matmul.allow_tf32 = previous
    return L, logdet, kept
