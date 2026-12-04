# mpchol

Reference implementation of the block Cholesky factorization with adaptive arithmetic and storage
precision.

- `mpchol.py`: the factorization (Algorithm 1)
- `example.py`: Matern covariance on a 64 x 64 grid

Requires PyTorch 2.1 or later. TF32 products need an NVIDIA GPU with tensor cores; on other
devices the products run in single precision.

    python example.py
