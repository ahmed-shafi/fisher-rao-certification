"""
Certificate operating-characteristic curve on the synthetic benchmark.

EXPERIMENT SPEC.

1. Claim it serves.
   Section 5 of the article (benchmark results) and the tightness-study thread of
   the discussion. Sentences strengthened: "the certificate's operating
   characteristic traces pass rate against empirical flip rate as the
   semantic-family budget grows; grid soundness holds exactly at every
   budget" -- the embryo of the certificate-tightness (operating
   characteristic) study flagged in the development plan.

2. Hypothesis (falsifiable).
   As the semantic-family budget theta_max grows, (i) the empirical flip rate
   increases monotonically (more of the rotation circle is resolved), (ii)
   the certificate pass rate decreases (trajectories travel farther), (iii)
   the certificate remains exactly sound on the resolved grid at EVERY budget
   (cert_but_flipped = 0 always, by Theorem 1's node argument).

3. Prediction with numbers / kill criteria.
   theta_max = 15 deg row must reproduce the released pilot exactly
   (cert_pass_rate 97.8%, flip rate 1.7%, identical counts) -- control arm.
   Soundness gate: cert_but_flipped == 0 at every theta_max.
   KILL: any cert_but_flipped > 0 -> Theorem 1's grid-soundness contradicted
   -> STOP, investigate numerics before any claim (expected outcome: none;
   soundness is structural).

4. Design.
   Model/task: identical to the released pilot (MLP 2-64-64-3, Gaussian-blob
   3-class task, seed 0, Adam lr 1e-2, 600 epochs, NLL loss; retrained here
   deterministically -- same weights as the released run).  Control arm: the
   released 121-node / +-15 deg statistics.  Sweep: theta_max in
   {2, 5, 10, 15, 20, 25, 30} degrees at a FIXED angular step of 0.25 deg
   (grid sizes 17..241), same 600 test points, same certificate rule
   (R < delta on the resolved grid), same flip statistic.  One seed (flagged).

5. Compute budget.
   7 grid evaluations over ~597 correctly classified points, <= 241 nodes
   each; minutes on CPU.  No training beyond the one deterministic retrain.

6. Output schema.
   run/operating_curve.json:
     {"theta_max_deg": [...], "n_grid": [...], "n_eval": ...,
      "cert_pass_rate": [...], "empirical_flip_rate": [...],
      "cert_but_flipped": [...], "notcert_noflip": [...],
      "mean_R": [...], "mean_delta": [...], "max_R_flipped": [...]}
   run/figure_operating_curve.png: 300 DPI, no in-image title; pass rate and
   flip rate vs theta_max (twin axes), the 15 deg operating point marked.

7. Use in the article.
   Figure S1 of the Supplementary Materials and Section 5; every number
   quoted is computed from this JSON.

8. Honesty plan.
   Single model/seed/synthetic task, flagged; grid-scoped reading (the curve
   characterizes the certificate family vs family budget, not architecture
   generality); conservatism (refusals without flips) reported alongside.

Run:  python operating_curve.py
Out:  run/operating_curve.json, run/figure_operating_curve.png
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
STEP_DEG = 0.25
THETA_LIST = [2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]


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

    rows = {"theta_max_deg": [], "n_grid": [], "n_eval": None,
            "cert_pass_rate": [], "empirical_flip_rate": [],
            "cert_but_flipped": [], "notcert_noflip": [],
            "mean_R": [], "mean_delta": [], "max_R_flipped": []}
    n_eval_total = None
    for theta_deg in THETA_LIST:
        theta_max = math.radians(theta_deg)
        m = int(round(2 * theta_deg / STEP_DEG)) + 1
        thetas = torch.linspace(-theta_max, theta_max, m)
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
                p0 = ps[m // 2]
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
        rows["theta_max_deg"].append(theta_deg)
        rows["n_grid"].append(m)
        rows["n_eval"] = n
        rows["cert_pass_rate"].append(cert_pass / n)
        rows["empirical_flip_rate"].append(flips / n)
        rows["cert_but_flipped"].append(cbf)
        rows["notcert_noflip"].append(ncnf)
        rows["mean_R"].append(float(np.mean(rs)))
        rows["mean_delta"].append(float(np.mean(deltas)))
        rows["max_R_flipped"].append(max_R_flipped)
        n_eval_total = n
        print(f"theta={theta_deg:5.1f}deg m={m:3d} pass={cert_pass/n:.4f} "
              f"flip={flips/n:.4f} cert_but_flipped={cbf}", flush=True)

    assert rows["cert_but_flipped"] == [0] * len(THETA_LIST), \
        "grid soundness violated -- investigate before any claim"
    with open(os.path.join(OUT_DIR, "operating_curve.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print("saved run/operating_curve.json", flush=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax1 = plt.subplots(figsize=(7, 4.5))
        ax1.plot(rows["theta_max_deg"], [100 * r for r in rows["cert_pass_rate"]],
                 "o-", color="#1f77b4", label="certificate pass rate")
        ax1.plot(rows["theta_max_deg"], [100 * r for r in rows["empirical_flip_rate"]],
                 "s-", color="#d62728", label="empirical flip rate")
        ax1.axvline(15.0, color="grey", ls=":", lw=0.8)
        ax1.annotate("released pilot\noperating point", xy=(15.0, 62),
                     xytext=(18, 55), fontsize=8,
                     arrowprops=dict(arrowstyle="->", lw=0.7))
        ax1.set_xlabel(r"semantic-family budget $\theta_{\max}$ (degrees)")
        ax1.set_ylabel("rate (%)")
        ax1.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "figure_operating_curve.png"), dpi=300)
        print("saved run/figure_operating_curve.png", flush=True)
    except Exception as e:
        print(f"[figure skipped] {e}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
