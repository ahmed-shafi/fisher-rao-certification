"""
1201-node grid robustness row.  Identical model/seeds/task to certificate_pilot.py
(deterministic retrain); the certificate evaluation is run once at the
released 121-node grid (control, must reproduce the pilot exactly) and once
at m = 1201 nodes (10x denser, same +-15 deg family).

Run:  python grid1201.py
Out:  run/grid1201_results.json
"""

import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
np.random.seed(0)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run")
os.makedirs(OUT_DIR, exist_ok=True)

K = 3
ANGLES = torch.tensor([0.0, 2 * math.pi / 3, 4 * math.pi / 3])
RAD, SIG = 2.5, 0.7
N_TRAIN, N_TEST = 3000, 600
THETA_MAX = math.radians(15.0)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(),
                                 nn.Linear(64, K))

    def forward(self, x):
        return F.softmax(self.net(x), dim=-1)


def sample(n):
    y = torch.randint(0, K, (n,))
    mu = RAD * torch.stack([torch.cos(ANGLES), torch.sin(ANGLES)], dim=1)[y]
    x = mu + SIG * torch.randn(n, 2)
    return x, y


def d_fr(p, q):
    return torch.arccos((p.sqrt() * q.sqrt()).sum(-1).clamp(-1 + 1e-12, 1 - 1e-12))


def boundary_delta(p):
    y = int(p.argmax())
    u = p.sqrt()
    d = (u[y] - u).abs()[torch.arange(len(p)) != y] / math.sqrt(2.0)
    return torch.arcsin(d.clamp_max(1.0)).min()


def evaluate(model, x, y, m_grid):
    thetas = torch.linspace(-THETA_MAX, THETA_MAX, m_grid)
    rots = torch.stack([torch.tensor([[math.cos(float(t)), -math.sin(float(t))],
                                      [math.sin(float(t)), math.cos(float(t))]])
                        for t in thetas])
    cert_pass, flips, n = 0, 0, 0
    cbf, ncnf = 0, 0
    rs, deltas = [], []
    max_R_flipped = 0.0
    with torch.no_grad():
        for i in range(N_TEST):
            xi = x[i:i + 1]
            xr = torch.einsum("mab,b->ma", rots, xi.squeeze(0))
            logits = model.net(xr).double()
            ps = F.softmax(logits, dim=-1)
            p0 = ps[m_grid // 2]
            yhat = int(p0.argmax())
            if yhat != int(y[i]):
                continue
            n += 1
            R = d_fr(p0.unsqueeze(0), ps).max().item()
            delta = boundary_delta(p0).item()
            rs.append(R)
            deltas.append(delta)
            flipped = (ps.argmax(-1) != yhat).any().item()
            certified = R < delta
            cert_pass += int(certified)
            flips += int(flipped)
            if flipped:
                max_R_flipped = max(max_R_flipped, R)
            if certified and flipped:
                cbf += 1
            if (not certified) and (not flipped):
                ncnf += 1
    return {"n_grid": m_grid, "n_eval": n,
            "cert_pass_rate": cert_pass / n, "empirical_flip_rate": flips / n,
            "cert_but_flipped": cbf, "notcert_noflip": ncnf,
            "mean_R": float(np.mean(rs)), "mean_delta": float(np.mean(deltas)),
            "max_R": float(np.max(rs)), "max_R_flipped": max_R_flipped}


def main():
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    xtr, ytr = sample(N_TRAIN)
    for _ in range(600):
        opt.zero_grad()
        loss = F.nll_loss(torch.log(model(xtr) + 1e-12), ytr)
        loss.backward()
        opt.step()
    model.eval()
    x, y = sample(N_TEST)

    control = evaluate(model, x, y, 121)
    print("control (121 nodes):", {k: control[k] for k in
                                   ("cert_pass_rate", "empirical_flip_rate",
                                    "cert_but_flipped")}, flush=True)
    dense = evaluate(model, x, y, 1201)
    print("dense (1201 nodes):", {k: dense[k] for k in
                                  ("cert_pass_rate", "empirical_flip_rate",
                                   "cert_but_flipped")}, flush=True)

    assert dense["cert_but_flipped"] == 0, \
        "grid soundness violated at 1201 nodes -- investigate before any claim"
    with open(os.path.join(OUT_DIR, "grid1201_results.json"), "w") as f:
        json.dump({"control_121": control, "dense_1201": dense}, f, indent=2)
    print("saved run/grid1201_results.json", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
