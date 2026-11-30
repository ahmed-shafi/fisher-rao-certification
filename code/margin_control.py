"""
Controls for the continuum certificate (registered, with the amendment of item 6, before this
script ran).  Descriptive; no falsification criterion.

Same retrained pilot model as continuum_certificate.py (bitwise tie-in asserted), float64.
For grids m in {121, 1201} it compares, point by point on the 597 evaluation points:
  fr_ball      the paper's certificate  R_grid + L||x|| dtheta / (4 sqrt2) < delta(p_x)
  fr_node      per-node Fisher-Rao:     every node keeps y_hat and
               delta(p(t_j)) > 1/2 max(rho_{j-1}, rho_j),  rho = L||x|| dtheta / (2 sqrt2)
               (sound: delta is the distance to a set, hence 1-Lipschitz in d_FR)
  margin       logit-margin Lipschitz:  min_j min_{k != y_hat} (z_yhat - z_k)(t_j) > L||x|| dtheta / sqrt2
               (z_yhat - z_k is sqrt2 L-Lipschitz; every input on a segment is within
               ||x|| dtheta / 2 of a node)
  node_test    argmax at every node equals y_hat (exact at the nodes; no continuum claim)
plus (c) a temperature sweep of fr_ball and margin at 121 nodes (logits / T) and (d) label
preservation of the benchmark: Bayes-optimal (nearest-mean) labels along the +-15 and +-30 deg
families.  Output: run/margin_control.json.

Run:  python margin_control.py
"""
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import certificate_pilot as cp  # noqa: E402
import continuum_certificate as cc  # noqa: E402


def rotate(xi, thetas):
    c, s = torch.cos(thetas), torch.sin(thetas)
    return torch.stack([c * xi[0] - s * xi[1], s * xi[0] + c * xi[1]], dim=1)


def delta_vec(P):
    """delta(p) for every row p (boundary distance against its own argmax)."""
    U = P.sqrt()
    y = U.argmax(-1)
    uy = U.gather(1, y[:, None])
    d = (uy - U).abs() / math.sqrt(2)
    d[torch.arange(len(P)), y] = float("inf")
    return torch.arcsin(d.min(-1).values.clamp_max(1.0))


def main():
    model, x, y = cc.retrain_released_pilot()
    released = json.load(open(os.path.join(cp.OUT_DIR, "pilot_results.json")))
    tie = cc.node_stats_float32(model, x, y)
    assert all(tie[k] == released[k] for k in tie), "retrain does not reproduce the pilot"
    net64 = torch.nn.Sequential(*[m for m in model.net]).double()
    lins = [m for m in net64 if isinstance(m, torch.nn.Linear)]
    L = math.prod(float(torch.linalg.matrix_norm(m.weight.detach(), ord=2)) for m in lins)
    x64 = x.double()
    with torch.no_grad():
        z_base = net64(x64)
    eval_idx = [i for i in range(cp.N_TEST) if int(z_base[i].argmax()) == int(y[i])]

    def certify(m, T=1.0):
        thetas = torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, m, dtype=torch.float64)
        dth = 2 * cp.THETA_MAX / (m - 1)
        LT = L / T
        sets = {k: set() for k in ("fr_ball", "fr_node", "margin", "node_test")}
        for i in eval_idx:
            xi = x64[i]
            with torch.no_grad():
                Z = net64(rotate(xi, thetas)) / T
                z0 = net64(xi[None]) / T
            P, p0 = F.softmax(Z, -1), F.softmax(z0, -1)[0]
            yh = int(p0.argmax())
            nx = float(xi.norm())
            rho = LT * nx * dth / (2 * math.sqrt(2))
            R = float(cp.d_fr(p0[None], P).max())
            d0 = float(cp.boundary_delta(p0))
            keep = bool((P.argmax(-1) == yh).all())
            if R + rho / 2 < d0:
                sets["fr_ball"].add(i)
            if keep and float(delta_vec(P).min()) > rho / 2:
                sets["fr_node"].add(i)
            marg = (Z[:, yh:yh + 1] - Z).clone()
            marg[:, yh] = float("inf")
            if float(marg.min()) > LT * nx * dth / math.sqrt(2):
                sets["margin"].add(i)
            if keep:
                sets["node_test"].add(i)
        return sets

    grids = {}
    for m in (121, 1201):
        s = certify(m)
        fr, mg = s["fr_ball"], s["margin"]
        grids[str(m)] = {
            "n_eval": len(eval_idx),
            **{k: len(v) for k, v in s.items()},
            "fr_ball_only_vs_margin": len(fr - mg), "margin_only_vs_fr_ball": len(mg - fr),
            "fr_node_only_vs_margin": len(s["fr_node"] - mg),
            "margin_only_vs_fr_node": len(mg - s["fr_node"]),
        }
    temps = {}
    for T in (0.5, 1.0, 2.0):
        s = certify(121, T)
        temps[str(T)] = {"fr_ball": len(s["fr_ball"]), "margin": len(s["margin"]),
                         "node_test": len(s["node_test"])}

    # (d) label preservation: Bayes-optimal labels (nearest mean; equal priors, isotropic sigma)
    mu = (cp.RAD * torch.stack([torch.cos(cp.ANGLES), torch.sin(cp.ANGLES)], dim=1)).double()
    bayes = {}
    for deg in (15.0, 30.0):
        th = torch.linspace(-math.radians(deg), math.radians(deg), 241, dtype=torch.float64)
        changed = 0
        for i in eval_idx:
            X = rotate(x64[i], th)
            lab = torch.cdist(X, mu).argmin(-1)
            changed += int(bool((lab != lab[len(th) // 2]).any()))
        bayes[f"{deg:g}"] = changed

    out = {
        "config": {"spec": "registered, with the amendment of item 6, before the run",
                   "L": L, "grids": [121, 1201], "temperatures": [0.5, 1.0, 2.0],
                   "arithmetic": "float64 forward of the trained (float32) weights"},
        "tie_in": {"released": {k: released[k] for k in tie}, "retrain": tie},
        "grids": grids, "temperature_121": temps,
        "bayes_label_changes_along_family": bayes,
        "prediction_margin_ge_fr_ball": all(g["margin"] >= g["fr_ball"] for g in grids.values()),
    }
    with open(os.path.join(cp.OUT_DIR, "margin_control.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in ("grids", "temperature_121", "bayes_label_changes_along_family",
                                          "prediction_margin_ge_fr_ball")}, indent=2))


if __name__ == "__main__":
    main()
