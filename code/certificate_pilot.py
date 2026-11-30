"""
Pilot experiment of the article: deterministic Fisher-Rao trajectory certificates
on a synthetic 3-class problem with rotation as the semantic transformation.

Pilot demonstrates end-to-end on CPU:
  1. Train a small MLP classifier on 2D Gaussian blobs.
  2. For each correctly classified test point, sweep the rotation family T_t
     on a dense grid and compute
       R     = max_t d_FR(p_0, f(T_t x))            (trajectory displacement)
       delta = min_{k != y} arcsin(|sqrt p_y - sqrt p_k| / sqrt 2)
                                                    (boundary distance)
        Sufficient certificate: prediction is stable at every resolved node if
        R < delta.
  3. Report certificate pass rate vs empirical flip rate on the same grid.
  4. One-step attack comparison at identical L2 budget:
     random direction vs L2-gradient vs Fisher-Rao steepest direction
      (top eigenvector of the probability-Jacobian Fisher pullback metric).

Out: run/pilot_results.json + printed table.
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
THETA_MAX = math.radians(15.0)   # semantic sweep: +-15 degrees
M_GRID = 121
N_ATK = 200
EPS_LIST = [0.05, 0.1, 0.2, 0.3, 0.5]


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


def rot(t):
    c, s = math.cos(t), math.sin(t)
    return torch.tensor([[c, -s], [s, c]])


def d_fr(p, q):
    # clamp floors d_fr at arccos(1-1e-12) ~ 1.4e-6: immaterial at this
    # benchmark's margins (smallest certificate-relevant margin 7e-3), but
    # not scale-relative -- revisit for tiny-displacement trajectories
    return torch.arccos((p.sqrt() * q.sqrt()).sum(-1).clamp(-1 + 1e-12, 1 - 1e-12))


def boundary_delta(p):
    y = int(p.argmax())
    u = p.sqrt()
    d = (u[y] - u).abs()[torch.arange(len(p)) != y] / math.sqrt(2.0)
    # clamp_max(1.0) is a dead guard: the argument is <= 1/sqrt(2) by Cauchy-Schwarz
    return torch.arcsin(d.clamp_max(1.0)).min()


def pullback_top_eig(model, x):
    """Top eigenvector of the Fisher pullback through probability outputs."""
    xi = x.clone().requires_grad_(True)
    logits = model.net(xi)
    p = F.softmax(logits, dim=-1).squeeze()
    J_logits = torch.autograd.functional.jacobian(lambda z: model.net(z), xi).squeeze()
    S = torch.diag(p) - torch.outer(p, p)
    J_prob = S @ J_logits
    G = (J_prob.T @ torch.diag(1.0 / p) @ J_prob) / 4.0
    evals, evecs = torch.linalg.eigh(G)
    return evecs[:, -1].detach()


def main():
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    xtr, ytr = sample(N_TRAIN)
    for _ in range(600):
        opt.zero_grad()
        loss = F.nll_loss(torch.log(model(xtr) + 1e-12), ytr)
        loss.backward()
        opt.step()
    train_loss = loss.item()
    model.eval()

    x, y = sample(N_TEST)
    thetas = torch.linspace(-THETA_MAX, THETA_MAX, M_GRID)
    rots = torch.stack([rot(float(t)) for t in thetas])   # (M, 2, 2)

    cert_pass, flips, n = 0, 0, 0
    deltas, rs = [], []
    max_R_flipped = 0.0      # largest displacement among flipped trajectories
    min_margin_certified = float("inf")  # smallest (delta - R) among certified points
    min_R_minus_delta_flipped = float("inf")  # smallest (R - delta) among flipped points
    tie_points = 0            # delta == 0 within tolerance (p_y ties runner-up at t=0)
    cert_but_flipped = 0      # unsound on grid (should be impossible up to numerics)
    notcert_noflip = 0        # R >= delta but argmax never changed: near-boundary paths
    refusal_evidence = []     # for refusals without flip: R-delta and min class margin
    center = M_GRID // 2      # node index of theta = 0
    with torch.no_grad():
        for i in range(N_TEST):
            xi = x[i:i + 1]
            xr = torch.einsum("mab,b->ma", rots, xi.squeeze(0))  # (M, 2)
            logits = model.net(xr).double()                      # float64 probs
            ps = F.softmax(logits, dim=-1)                       # (M, K)
            p0 = ps[center]                                      # base point: theta = 0
            yhat = int(p0.argmax())
            if yhat != int(y[i]):
                continue
            n += 1
            R = d_fr(p0.unsqueeze(0), ps).max().item()
            delta = boundary_delta(p0).item()
            rs.append(R)
            deltas.append(delta)
            if delta < 1e-9:
                tie_points += 1
            flipped = (ps.argmax(-1) != yhat).any().item()
            certified = R < delta
            cert_pass += int(certified)
            flips += int(flipped)
            if flipped:
                max_R_flipped = max(max_R_flipped, R)
                min_R_minus_delta_flipped = min(min_R_minus_delta_flipped, R - delta)
            if certified:
                min_margin_certified = min(min_margin_certified, delta - R)
            if certified and flipped:
                cert_but_flipped += 1
            if (not certified) and (not flipped):
                notcert_noflip += 1
                # direct evidence: how close does the trajectory get to the boundary?
                margin = (ps[:, yhat] - torch.where(
                    torch.arange(ps.shape[1]) == yhat,
                    torch.full((ps.shape[1],), -1.0), ps).max(dim=-1).values)
                refusal_evidence.append({
                    "R_minus_delta": R - delta,
                    "min_margin_over_grid": margin.min().item(),
                })

    # ---- one-step attacks at identical L2 budget ----
    succ = {"random": [], "l2_grad": [], "fisher_rao": []}
    idx = [i for i in range(N_TEST) if int(model(x[i:i + 1]).argmax()) == int(y[i])][:N_ATK]
    for eps in EPS_LIST:
        counts = {"random": 0, "l2_grad": 0, "fisher_rao": 0}
        for i in idx:
            xi = x[i:i + 1].clone().requires_grad_(True)
            y0 = int(model(xi).argmax())
            g = torch.autograd.grad(
                F.cross_entropy(model.net(xi), torch.tensor([y0])), xi)[0]
            v_rand = F.normalize(torch.randn(2), dim=0)
            v_grad = F.normalize(g, dim=1)   # g is (1,2): dim 0 is the batch dim
                # (pre-2026-09-24 audit fix: dim=0 normalized the batch axis and
                #  emitted the sign vector, norm sqrt(2) -- a 41% larger budget for
                #  the l2_grad arm; caught by an integrity audit)
            v_fr = pullback_top_eig(model, xi).reshape(1, 2)
            for name, v in [("random", v_rand), ("l2_grad", v_grad),
                            ("fisher_rao", v_fr)]:
                for sign in (+1.0, -1.0):
                    if name == "random":
                        sign = 1.0
                    xp = xi + sign * eps * v
                    if int(model(xp).argmax()) != y0:
                        counts[name] += 1
                        break
        for k in counts:
            succ[k].append(counts[k] / len(idx))

    results = {
        "train_loss": train_loss,
        "n_eval": n,
        "grid_resolution": M_GRID,
        "theta_max_deg": math.degrees(THETA_MAX),
        "cert_pass_rate": cert_pass / n,
        "empirical_flip_rate": flips / n,
        "cert_but_flipped": cert_but_flipped,
        "notcert_noflip": notcert_noflip,
        "refusal_evidence": refusal_evidence,
        "tie_points_delta_zero": tie_points,
        "mean_delta": float(np.mean(deltas)),
        "mean_R": float(np.mean(rs)),
        "max_R": float(np.max(rs)),
        "max_R_flipped": max_R_flipped,
        "min_margin_certified": min_margin_certified,
        "min_R_minus_delta_flipped": min_R_minus_delta_flipped,
        "attack_success": {"eps": EPS_LIST, **succ},
    }
    with open(os.path.join(OUT_DIR, "pilot_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
