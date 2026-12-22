import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from scripts.core.finetune_ctc import DomainHeads, grad_reverse

torch.manual_seed(0)
h0 = DomainHeads(5, 256, 256, 0.0)
torch.manual_seed(0)
h1 = DomainHeads(5, 256, 256, 0.0, norm=True)
torch.manual_seed(0)
hv = DomainHeads(5, 256, 256, 0.0)
f_s = torch.randn(300, 256) * 3
k = torch.randint(0, 5, (300,))
f_t = torch.randn(200, 256) * 3 + 0.5
# norm=False is the default
assert all(torch.equal(a, b) for a, b in zip(h0.parameters(), hv.parameters()))
assert torch.equal(h0.loss(f_s, k, f_t)[0], hv.loss(f_s, k, f_t)[0])
# with norm the loss ignores the scale of each frame
l1 = h1.loss(f_s, k, f_t)[0]
l2 = h1.loss(f_s * 1e6, k, f_t * 37)[0]
print("scale invariance", float(l1), float(l2))
assert torch.allclose(l1, l2, atol=1e-5)
# no gradient along each centred frame
x = f_s.clone().requires_grad_()
xt = f_t.clone().requires_grad_()
h1.loss(grad_reverse(x, 0.7), k, grad_reverse(xt, 0.7))[0].backward()
xc = f_s - f_s.mean(1, keepdim=True)
radial = (x.grad * xc).sum(1).abs().max() / (x.grad.norm(dim=1) * xc.norm(dim=1)).max()
print("max radial / norm product", float(radial))
assert radial < 1e-4
# the gradient shrinks like 1/scale
x2 = (f_s * 1e6).clone().requires_grad_()
h1.zero_grad()
h1.loss(grad_reverse(x2, 0.7), k, f_t)[0].backward()
print("grad norm ratio at 1e6 scale", float(x2.grad.norm() / x.grad.norm()))
# head and all_heads agree
z_all = h1.all_heads(f_s)
for j in range(5):
    assert torch.allclose(h1.head(f_s, j), z_all[j], atol=1e-5)
print("all ok")
