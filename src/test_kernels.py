import torch
from utils.GP import MahalanobisLaplaceKernel
from utils.RFM_class import MahalanobisLaplaceKernel_ARD

torch.manual_seed(0)
n, d = 400, 10
X = torch.randn(n, d, dtype=torch.float64); X[200:240] = X[:40]          # duplicate rows
Q, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
M = Q @ torch.diag(torch.rand(d, dtype=torch.float64) * 3 + 0.01) @ Q.T
M = M * d / torch.trace(M)

# 1) fixed-metric kernel (used by get_gpy_model): new vs old formula
for squared in [False, True]:
    k = MahalanobisLaplaceKernel(input_dim=d, full_metric=True, M_true=M, squared=squared).double()
    with torch.no_grad():
        K_new = k.forward(X, X)
        diff = X.unsqueeze(-2) - X.unsqueeze(-3)
        q = torch.einsum('...i,ij,...j->...', diff, M, diff)
        K_old = torch.exp(-k.gamma * (q if squared else torch.sqrt(q + 1e-12)))
    print(f"M_true, squared={squared}: max|dK| = {(K_new - K_old).abs().max():.1e}")

# 2) ARD kernel (trained inside RFM-ARD): values and gradients, new vs old
R = torch.randn(n, n, dtype=torch.float64)
ka = MahalanobisLaplaceKernel_ARD(input_dim=d).double()
K_new = ka.forward(X, X); (K_new * R).sum().backward()
g_new = (ka.raw_w.grad.clone(), ka.raw_ls.grad.clone()); ka.zero_grad()
Xs = X * ka.w
K_old = torch.exp(-torch.linalg.vector_norm(Xs.unsqueeze(-2) - Xs.unsqueeze(-3), dim=-1) / ka.ls)
(K_old * R).sum().backward()
g_old = (ka.raw_w.grad, ka.raw_ls.grad)
print(f"ARD: max|dK| = {(K_new - K_old).abs().max().item():.1e}")
print(f"ARD: grad finite = {all(torch.isfinite(g).all().item() for g in g_new)}, "
      f"rel.diff grad w = {((g_new[0]-g_old[0]).norm()/g_old[0].norm()).item():.1e}, "
      f"rel.diff grad ls = {((g_new[1]-g_old[1]).abs()/g_old[1].abs()).item():.1e}")