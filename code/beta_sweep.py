"""
Trace-regularizer beta sweep: the regularizer's first empirical
test, at pilot scale on the released synthetic benchmark.

EXPERIMENT SPEC.

1. Claim it serves.
   The trace regularizer of the article (Supplementary Definition S2: L + beta * R(f),
   R(f) = E_x tr G_f(x)) and a planned evaluation that fixed exactly this grid in
   advance: beta in {0, 1e-4, 1e-3, 1e-2}, certified pass rate vs beta.  This run
   executes it at pilot scale on the released benchmark; the CIFAR/ResNet scale
   is not run.

2. Hypothesis (falsifiable).
   The trace penalty reduces the model's local Fisher-Rao output speed
   (tr G_f), which the certificate budgets against; at the released
   protocol this should not degrade -- and may improve -- the certificate
   pass rate at essentially unchanged classification accuracy.

3. Prediction with numbers / KILL criterion (registered).
   PASS: max over beta > 0 of (pass rate - pass rate at beta = 0, same
   seed) is > 0 in >= 2 of 3 seeds, with that beta's test accuracy within
   2 percentage points of the same seed's beta = 0 arm.
   KILL (the expected-honest outcome is also a null): if no beta clears
   both bars, the null is reported plainly in-paper ("the trace
   regularizer does not improve the certificate pass rate on the synthetic
   benchmark at pilot scale"); no re-tuning, no metric shopping.

4. Design.
   Released benchmark verbatim (certificate_pilot.py): 3-class Gaussian
   blobs (radius 2.5, spread 0.7), MLP 2-64-64-3 (softmax output), Adam
   1e-2, 600 full-batch epochs on 3000 points, 600 test points, rotation
   family +-15 degrees on a 121-node grid, float32 model with float64
   certificate evaluation, soundness check cert_but_flipped = 0.
   Added training term: beta * mean_x tr G_f(x) with G_f the paper's
   pullback (convention of Supplementary Proposition S4: G_f = (1/4) J_f^T diag(1/p) J_f), so
   tr G_f = (1/4) sum_i ||d p_i / d x||^2 / p_i, computed by
   vmap(jacrev) on the training batch (p clamped at 1e-12 in the 1/p --
   disclosed here; CORRECTION 2026-10-09: the clamp DOES bind on saturated
   coordinates -- measured min training-batch probability 2.8e-44, zero by
   float32 underflow in 4 of 12 arms, now emitted per arm as
   min_penalized_probability / clamp_binds; a bound coordinate's penalty
   contribution is <= 1e-12 x its squared Jacobian row, negligible against
   the smallest arm mean 6e-3).  At beta = 0 the term is not computed at
   all, so the beta = 0 / seed-0 arm follows the released code path exactly.
   Seeds {0, 1, 2} x beta grid = 12 runs, seconds each.
   Bitwise tie-in: the beta = 0 / seed-0 arm's certificate statistics must
   equal run/pilot_results.json digit-for-digit (pass 97.8..., flip
   1.6750, mean_delta, mean_R) -- assert; a mismatch aborts (do not
   integrate on a broken tie-in).
   Emitted per arm: test accuracy, n_eval, cert pass rate, flip rate,
   cert_but_flipped (soundness), mean delta, mean R, mean tr G_f over the
   test points (the mechanism check), Wilson 95% intervals for the rates.

5. Compute budget.
   ~1-2 min per run incl. the Jacobian trace; < 20 min total.  CPU.

6. Output schema.
   code/run/beta_sweep.json:
     {"config": {...},
      "arms": {"beta1e-04_seed1": {"beta":..., "seed":..., "test_acc":...,
        "n_eval":..., "cert_pass_rate":..., "empirical_flip_rate":...,
        "cert_but_flipped":..., "mean_delta":..., "mean_R":...,
        "mean_tr_g":..., "wilson_pass": [lo, hi], "wilson_flip": [lo, hi]}},
      "tie_in": {"pilot_match": true},
      "verdict": {"per_seed_gain": ..., "pass": bool}}

7. Use in the article.
   Supplementary Section S8 reports the pilot-scale evaluation (pass rate vs
   beta, mechanism check), scoped to the synthetic benchmark.

8. Honesty plan.
   Scoped to the synthetic benchmark and this MLP; single architecture;
   the null is registered and reported if it lands; the accuracy bar
   (2 pp) is stated so a degenerate "perfect certificate on a broken
   classifier" cannot masquerade as a win; soundness (cert_but_flipped =
   0) asserted per arm; Wilson intervals quoted for headline rates.

Run:   python beta_sweep.py
Out:   run/beta_sweep.json

STATUS (2026-09-24): run/beta_sweep.json is the run of the corrected script.
A first run (not released) had a disconnected regularizer (tr_g_mean returned
a detached float; all beta arms were bitwise identical to beta=0).

ADDENDUM (2026-09-24, integrity audit; development-role, not part
of the registered criterion): evaluate() additionally emits per-point flags
(base-correct / certified / flipped for all 600 test points) and main()
computes a PAIRED robustness check -- per seed, the certificate pass rate of
every arm on the INTERSECTION of the four arms' base-correct points (the
test draw is identical across arms within a seed, so the intersection is
exactly the paired set).  This neutralizes the evaluation-set shift (n_eval
597-599) that the registered criterion inherits.  Existing fields are
bitwise unchanged.
"""

import copy
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import vmap, jacrev

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import certificate_pilot as cp   # released benchmark (module seeds at import)

OUT_DIR = os.path.join(_HERE, "run")
BETAS = [0.0, 1e-4, 1e-3, 1e-2]
SEEDS = [0, 1, 2]
P_CLAMP = 1e-12

os.makedirs(OUT_DIR, exist_ok=True)


def tr_g_mean(model, x):
    """mean_x (1/4) sum_i ||dp_i/dx||^2 / p_i (paper's G_f convention).
    Returns a TENSOR in the graph -- a detached float here disconnected the
    regularizer from the gradient in the v1 run (all beta arms came out
    bitwise identical to beta = 0; caught by inspecting the values)."""
    def f(xi):
        return F.softmax(model.net(xi), dim=-1)
    J = vmap(jacrev(f))(x)                              # (n, K, d)
    p = f(x)
    return (0.25 * (J * J).sum(-1) / p.clamp_min(P_CLAMP)).sum(-1).mean()


def train_arm(beta, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = cp.MLP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    xtr, ytr = cp.sample(cp.N_TRAIN)
    for _ in range(600):
        opt.zero_grad()
        loss = F.nll_loss(torch.log(model(xtr) + 1e-12), ytr)
        if beta > 0.0:
            loss = loss + beta * tr_g_mean(model, xtr)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        # the smallest probability the penalty's 1/p saw in training (the actual batch)
        model.min_p_train = float(F.softmax(model(xtr), dim=-1).min())
    return model


def evaluate(model):
    """Released evaluation protocol, verbatim (float64, 121-node +-15 deg).
    Also emits per-point flags for the paired common-set robustness check."""
    x, y = cp.sample(cp.N_TEST)
    thetas = torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, cp.M_GRID)
    rots = torch.stack([cp.rot(float(t)) for t in thetas])
    cert_pass, flips, n = 0, 0, 0
    deltas, rs, trgs = [], [], []
    cert_but_flipped = 0
    acc0 = 0
    center = cp.M_GRID // 2
    point_flags = []   # [i, base_correct, certified, flipped]
    with torch.no_grad():
        for i in range(cp.N_TEST):
            xi = x[i:i + 1]
            base_correct = int(int(model(xi).argmax()) == int(y[i]))
            acc0 += base_correct
            certified = flipped = 0
            xr = torch.einsum("mab,b->ma", rots, xi.squeeze(0))
            logits = model.net(xr).double()
            ps = F.softmax(logits, dim=-1)
            p0 = ps[center]
            yhat = int(p0.argmax())
            if yhat == int(y[i]):
                n += 1
                R = cp.d_fr(p0.unsqueeze(0), ps).max().item()
                delta = cp.boundary_delta(p0).item()
                rs.append(R)
                deltas.append(delta)
                flipped = int((ps.argmax(-1) != yhat).any().item())
                certified = int(R < delta)
                cert_pass += certified
                flips += flipped
                cert_but_flipped += int(certified and flipped)
            point_flags.append([i, base_correct, certified, flipped])
    x_all = x
    with torch.no_grad():
        # mechanism check: mean tr G_f over all test points (float64 copy --
        # the released model trains in float32; the diagnostic is float64)
        model64 = copy.deepcopy(model).double()
        J = vmap(jacrev(lambda zi: F.softmax(model64.net(zi), dim=-1)))(x_all.double())
        p = F.softmax(model64.net(x_all.double()), dim=-1)
        mean_trg = float((0.25 * (J * J).sum(-1) / p.clamp_min(1e-300)).sum(-1).mean())
        # evidence for the paper's "the clamp never binds on this benchmark" --
        # the smallest probability the penalty's 1/p could see: the actual training
        # batch (recorded in train_arm) and the test points, in the training dtype.
        min_p = float(min(model.min_p_train, F.softmax(model.net(x_all), dim=-1).min()))
    return {"test_acc": acc0 / cp.N_TEST, "n_eval": n,
            "cert_pass_rate": cert_pass / n, "empirical_flip_rate": flips / n,
            "cert_but_flipped": cert_but_flipped,
            "mean_delta": float(np.mean(deltas)), "mean_R": float(np.mean(rs)),
            "mean_tr_g": mean_trg, "point_flags": point_flags,
            "min_penalized_probability": min_p,
            "clamp_binds": int(min_p <= P_CLAMP)}


def wilson(rate, n):
    z = 1.959963984540054
    p = rate
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [100 * (c - h), 100 * (c + h)]


def main():
    arms = {}
    tie = None
    for seed in SEEDS:
        for beta in BETAS:
            key = f"beta{beta:g}_seed{seed}"
            model = train_arm(beta, seed)
            res = evaluate(model)
            res["beta"] = beta
            res["seed"] = seed
            res["wilson_pass"] = wilson(res["cert_pass_rate"], res["n_eval"])
            res["wilson_flip"] = wilson(res["empirical_flip_rate"], res["n_eval"])
            assert res["cert_but_flipped"] == 0, \
                f"soundness violated at {key}: {res['cert_but_flipped']} certified flips"
            arms[key] = res
            print(f"[{key}] acc={res['test_acc']:.4f} n={res['n_eval']} "
                  f"pass={100 * res['cert_pass_rate']:.2f}% "
                  f"flip={100 * res['empirical_flip_rate']:.2f}% "
                  f"trG={res['mean_tr_g']:.4g}", flush=True)
            if beta == 0.0 and seed == 0:
                with open(os.path.join(OUT_DIR, "pilot_results.json")) as f:
                    pilot = json.load(f)
                tie = {
                    "pass": res["cert_pass_rate"] == pilot["cert_pass_rate"],
                    "flip": res["empirical_flip_rate"] == pilot["empirical_flip_rate"],
                    "mean_delta": res["mean_delta"] == pilot["mean_delta"],
                    "mean_R": res["mean_R"] == pilot["mean_R"],
                    "n_eval": res["n_eval"] == pilot["n_eval"],
                }
                assert all(tie.values()), \
                    f"beta0/seed0 does not reproduce pilot_results.json bitwise: {tie}"

    per_seed_gain = {}
    for seed in SEEDS:
        base = arms[f"beta0_seed{seed}"]
        best = None
        for beta in BETAS[1:]:
            r = arms[f"beta{beta:g}_seed{seed}"]
            acc_ok = r["test_acc"] >= base["test_acc"] - 0.02
            gain = r["cert_pass_rate"] - base["cert_pass_rate"]
            if acc_ok and (best is None or gain > best[1]):
                best = (beta, gain, acc_ok)
        per_seed_gain[seed] = {"best_beta": best[0] if best else None,
                               "gain": best[1] if best else None}
    passed = sum(1 for v in per_seed_gain.values() if v["gain"] is not None and v["gain"] > 0)
    verdict = {"per_seed": {str(k): v for k, v in per_seed_gain.items()},
               "seeds_with_gain": f"{passed}/3",
               "hypothesis_pass": bool(passed >= 2)}

    # paired common-set robustness (audit addendum, development-role)
    paired = {}
    for seed in SEEDS:
        flags = {b: arms[f"beta{b:g}_seed{seed}"]["point_flags"] for b in BETAS}
        common = [row[0] for row in flags[0.0] if
                  all(dict((r[0], r[1]) for r in flags[b])[row[0]] == 1 for b in BETAS)]
        per_arm = {}
        for b in BETAS:
            cert = {r[0]: r[2] for r in flags[b]}
            per_arm[f"{b:g}"] = sum(cert[i] for i in common) / len(common)
        base_rate = per_arm["0"]
        best = max((per_arm[f"{b:g}"] - base_rate) for b in BETAS[1:])
        paired[seed] = {"n_common": len(common), "pass": per_arm,
                        "best_gain": best}
    n_paired_gain = sum(1 for v in paired.values() if v["best_gain"] > 0)
    out = {"config": {"betas": BETAS, "seeds": SEEDS,
                      "benchmark": "released certificate_pilot.py benchmark verbatim",
                      "regularizer": "L + beta * mean_x tr G_f, "
                                     "G_f = 1/4 J_f^T diag(1/p) J_f (paper convention)",
                      "p_clamp": P_CLAMP,
                      "accuracy_bar": "acc within 2pp of the same seed's beta=0 arm",
                      "paired_note": "paired common-set pass rates: per seed, on the "
                                     "intersection of the four arms' base-correct points "
                                     "(audit addendum, development-role)"},
           "tie_in": tie, "arms": arms, "verdict": verdict,
           "paired_common_set": {"per_seed": paired,
                                 "seeds_with_gain": f"{n_paired_gain}/{len(SEEDS)}"}}
    path = os.path.join(OUT_DIR, "beta_sweep.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {path}")
    print(f"VERDICT: {json.dumps(verdict)}")
    print("BETA SWEEP DONE", flush=True)


if __name__ == "__main__":
    main()
