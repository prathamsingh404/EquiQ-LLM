# Quantum Feature Encodings & Dimensionality Mapping

## Automatic Qubit Scaling
Qubit allocation follows:
$$n = \lceil \log_2(\max(d_{\text{in}}, d_{\text{out}})) \rceil$$
Vectors $h \in \mathbb{R}^d$ are zero-padded to dimension $2^n$ and $\ell_2$-normalized so $\sum_i |x_i|^2 = 1$.
