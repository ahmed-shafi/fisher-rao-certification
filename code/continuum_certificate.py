"""
Continuum certificate for the released pilot via a logit-Lipschitz remainder.

Registered on 2026-10-03, before this script ran.

1. Claim served.  Proposition 2 of the article in its max-over-segments form plus the lemma
       Fisher-Rao speed <= ||J_z xdot|| / (2 sqrt 2),
   where J_z is the Jacobian of the LOGITS.  Proof sketch: G_f = 1/4 J_f^T diag(1/p) J_f with
   J_f = S J_z, S = diag(p) - p p^T, and S diag(1/p) S = S, so G_f = 1/4 J_z^T S J_z; and
   lambda_max(S) <= 1/2 (Popoviciu: Var_p(v) <= (max v - min v)^2 / 4 <= 1/2 for ||v|| = 1).
   With a global Lipschitz bound L of the logit map and a rotation path of input speed ||x||
   per radian, every point of a grid segment of width dtheta is within L ||x|| dtheta / (4 sqrt 2)
   (half the segment's Fisher-Rao length bound) of a grid node, so
       R_grid + L ||x|| dtheta / (4 sqrt 2) < delta
   certifies the prediction for the WHOLE continuous family, not only at the nodes.
2. Design.  Identical retrain of the released pilot (seed 0, same construction order as
   certificate_pilot.py).  TIE-IN asserted against run/pilot_results.json (node n_eval, pass and
   flip counts, mean R and mean delta, float32 forward exactly as released); abort on mismatch.
   The continuum check recomputes node probabilities in float64 (trained weights cast to
   float64).  L = ||W1||_2 ||W2||_2 ||W3||_2 (ReLU is 1-Lipschitz), float64 spectral norms.
   Grids m in {121, 1201, 12001}.
3. H1 (implementation soundness): no continuum-certified point flips on a 24001-node dense
   evaluation.  KILL: any violation -> bug; nothing enters the paper.
4. H2 (non-vacuity): predicted L in [20, 2000] and continuum pass rate at m=1201 >= 50% of
   n_eval.  NULL: < 10% at m=1201 -> reported plainly as vacuous at this benchmark;
   10-50% -> partial upgrade.  Descriptive: pass rate per grid, smallest grid with continuum
   pass >= 90% of node pass, empirical max ||J_z||_2 along the trajectories (looseness of L).
5. One model, one seed (the released pilot) -- flagged.  CPU, seconds to minutes.
6. Output: run/continuum_certificate.json.
7. Honesty: the global spectral product is loose; scoped to this benchmark; vacuous at
   deep-network scale without Lipschitz-constrained models or local bounds.

Run:  python continuum_certificate.py
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import certificate_pilot as cp  # noqa: E402  (seeds 0 at import; main() is NOT called)

GRIDS = [121, 1201, 12001]
M_DENSE = 24001


def retrain_released_pilot():
    """Exact replica of certificate_pilot.main()'s training and test draw (RNG parity)."""
    torch.manual_seed(0)
    np.random.seed(0)
    model = cp.MLP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    xtr, ytr = cp.sample(cp.N_TRAIN)
    for _ in range(600):
        opt.zero_grad()
        loss = F.nll_loss(torch.log(model(xtr) + 1e-12), ytr)
        loss.backward()
        opt.step()
    model.eval()
    x, y = cp.sample(cp.N_TEST)
    return model, x, y


def node_stats_float32(model, x, y):
    """certificate_pilot's evaluation loop, verbatim arithmetic, for the bitwise tie-in."""
    thetas = torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, cp.M_GRID)
    rots = torch.stack([cp.rot(float(t)) for t in thetas])
    center = cp.M_GRID // 2
    n = cert = flips = 0
    rs, ds = [], []
    with torch.no_grad():
        for i in range(cp.N_TEST):
            xr = torch.einsum("mab,b->ma", rots, x[i])
            ps = F.softmax(model.net(xr).double(), dim=-1)
            p0 = ps[center]
            yhat = int(p0.argmax())
            if yhat != int(y[i]):
                continue
            n += 1
            R = cp.d_fr(p0.unsqueeze(0), ps).max().item()
            d = cp.boundary_delta(p0).item()
            rs.append(R)
            ds.append(d)
            cert += int(R < d)
            flips += int((ps.argmax(-1) != yhat).any().item())
    return {"n_eval": n, "cert_pass_rate": cert / n, "empirical_flip_rate": flips / n,
            "mean_R": float(np.mean(rs)), "mean_delta": float(np.mean(ds))}


def main():
    model, x, y = retrain_released_pilot()
    released = json.load(open(os.path.join(cp.OUT_DIR, "pilot_results.json")))
    tie = node_stats_float32(model, x, y)
    tie_ok = {k: tie[k] == released[k] for k in tie}
    assert all(tie_ok.values()), f"retrain does not reproduce pilot_results.json: {tie} vs released"

    # float64 copy of the trained weights (exact cast) for all continuum arithmetic
    net64 = torch.nn.Sequential(*[m for m in model.net]).double()
    lins = [m for m in net64 if isinstance(m, torch.nn.Linear)]
    norms = [float(torch.linalg.matrix_norm(m.weight.detach(), ord=2)) for m in lins]
    L = float(np.prod(norms))

    x64 = x.double()
    y_list = [int(t) for t in y]

    def probs(xs):
        with torch.no_grad():
            return F.softmax(net64(xs), dim=-1)

    def rotate(xi, thetas):
        c, s = torch.cos(thetas), torch.sin(thetas)
        return torch.stack([c * xi[0] - s * xi[1], s * xi[0] + c * xi[1]], dim=1)

    # evaluation set: correctly classified at the unrotated input (float64 forward)
    p_base = probs(x64)
    eval_idx = [i for i in range(cp.N_TEST) if int(p_base[i].argmax()) == y_list[i]]

    grids_out = {}
    cont_cert_sets = {}
    for m in GRIDS:
        thetas = torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, m, dtype=torch.float64)
        dtheta = 2 * cp.THETA_MAX / (m - 1)
        node_pass = cont_pass = 0
        rem = []
        cset = set()
        for i in eval_idx:
            xi = x64[i]
            p0 = p_base[i]
            ps = probs(rotate(xi, thetas))
            R = float(cp.d_fr(p0.unsqueeze(0), ps).max())
            delta = float(cp.boundary_delta(p0))
            r = L * float(xi.norm()) * dtheta / (4 * math.sqrt(2))
            rem.append(r)
            node_pass += int(R < delta)
            if R + r < delta:
                cont_pass += 1
                cset.add(i)
        cont_cert_sets[m] = cset
        grids_out[str(m)] = {
            "dtheta_rad": dtheta, "n_eval": len(eval_idx), "node_pass": node_pass,
            "node_pass_rate": node_pass / len(eval_idx), "cont_pass": cont_pass,
            "cont_pass_rate": cont_pass / len(eval_idx),
            "remainder_mean": float(np.mean(rem)), "remainder_max": float(np.max(rem)),
        }

    # H1: dense-sample soundness check of every continuum-certified point (union over grids)
    thetas_d = torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, M_DENSE, dtype=torch.float64)
    union = set().union(*cont_cert_sets.values())
    violations = []
    for i in sorted(union):
        ps = probs(rotate(x64[i], thetas_d))
        if bool((ps.argmax(-1) != int(p_base[i].argmax())).any()):
            violations.append(i)

    # descriptive: empirical max ||J_z||_2 along the evaluated trajectories (m = 1201 nodes)
    thetas_e = torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, 1201, dtype=torch.float64)
    jac = torch.func.vmap(torch.func.jacrev(lambda z: net64(z)))
    emp = 0.0
    for i in eval_idx:
        J = jac(rotate(x64[i], thetas_e))                    # (1201, K, 2)
        emp = max(emp, float(torch.linalg.matrix_norm(J, ord=2).max()))

    r1201 = grids_out["1201"]["cont_pass_rate"]
    h2 = "PASS" if r1201 >= 0.5 else ("PARTIAL" if r1201 >= 0.1 else "NULL")
    smallest = next((int(m) for m in map(str, GRIDS)
                     if grids_out[m]["cont_pass"] >= 0.9 * grids_out[m]["node_pass"]), None)
    out = {
        "config": {"grids": GRIDS, "m_dense": M_DENSE, "theta_max_deg": math.degrees(cp.THETA_MAX),
                   "bound": "R_grid + L*||x||*dtheta/(4*sqrt(2)) < delta; L = prod ||W_i||_2 (ReLU)",
                   "arithmetic": "float64 forward of the trained (float32) weights",
                   "spec": "registered 2026-10-03 before the run"},
        "tie_in": {"released": {k: released[k] for k in tie}, "retrain": tie, "equal": tie_ok},
        "lipschitz": {"per_layer_spectral_norm": norms, "product_L": L,
                      "within_predicted_range_20_2000": 20 <= L <= 2000},
        "empirical_max_jz_spectral_norm": emp,
        "looseness_L_over_empirical": L / emp,
        "grids": grids_out,
        "smallest_grid_cont_ge_90pct_node": smallest,
        "dense_check": {"m_dense": M_DENSE, "n_checked": len(union),
                        "cont_certified_flipped": len(violations), "violations": violations},
        "verdicts": {"H1_soundness": "PASS" if not violations else "KILL",
                     "H2_non_vacuity_at_1201": h2},
    }
    path = os.path.join(cp.OUT_DIR, "continuum_certificate.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in ("lipschitz", "empirical_max_jz_spectral_norm", "grids",
                                          "dense_check", "verdicts")}, indent=2))
    assert not violations, "H1 KILL: a continuum-certified point flips on the dense grid"


if __name__ == "__main__":
    main()
