"""
Natural-image node-level certificates on a public pretrained CIFAR-10 model.

Registered 2026-10-04 00:32, before any code or download.
Resumable: one unit per (budget, 1000-image chunk), checkpointed atomically
with run_provenance.ArmCheckpoint; --smoke uses separate file names.

1. Claims served.  The article's node-level statements on real outputs: the Fisher-Rao ball certificate at
   the grid nodes (sound by Proposition 2(i)) and its conservatism against node testing; the
   near-vertex premise of the sharpness results (confidence u = 1 - p_max); Le Cam's first-order loss
   (sin R against the exact node total variation); and the vacuity of the global continuum remainder
   for a deep network.
2. Model and data.  chenyaofo/pytorch-cifar-models cifar10_resnet20 (published top-1 92.60%), the
   architecture transcribed below (BSD-3, from torchvision's ResNet), weights downloaded from the
   release URL and checked against the 8-hex hash prefix in the file name; no remote code executed.
   CIFAR-10 test set (10,000 images) via torchvision, cached in ~/.cache/ig-data.
3. Tie-in (gating; STOP): the normalization is whichever of the two standard CIFAR-10 normalizations
   reproduces the published 92.60% within 0.1 percentage points on the unrotated test set.
4. Family.  Rotation of the raw image about its centre by theta (bilinear, zero fill), then
   normalization; budgets 15 and 30 degrees; 121 nodes on [-budget, budget].  Evaluation set:
   test images classified correctly at theta = 0.
5. Quantities per budget: node FR-ball count (R_grid < delta), node-testing count (argmax constant at
   every node), certified-but-flipped count (must be 0); u = 1 - p_max at 0 (median, p10, p90);
   over node-certified points, median of sin(min(R, pi/2)) / max_j TV(p_x, p_j) and of the vertex
   bound (u_x + max_j u_j) / max_j TV; delta (median, p10).  Continuum: a power-iteration LOWER
   estimate L_lo of the layer-norm product a continuum certificate would use (BN folded into the
   convolutions; residual blocks bounded by ||downsample|| + ||conv2|| ||conv1||; average pooling
   1/sqrt(HW); the head's spectral norm), and the number of points with R_121 + L_lo max_j c_j /
   (4 sqrt2) < delta, where c_j is the chord between consecutive normalized rotated images on the
   1201-node grid (<= the segment's arc length) and R_121 <= R_1201 (the 121-node grid is a subset):
   every quantity is a lower estimate, so a point failing this test cannot be certified at 1201
   nodes by any certificate built on the layer-norm product.  (This says nothing about certificates
   with a tighter Lipschitz bound than the layer-norm product.)  Descriptive: the factor by which the
   1201-node remainder exceeds the slack delta - R for node-certified points.
6. H1 (KILL): no node-certified point flips at a node.  H2: median u <= 1e-2.  H3: median ratio
   sin(R)/max TV >= 10 at 15 degrees over node-certified points.  H4: 0 points certified by the global
   continuum remainder with L_lo at 1201 nodes.
7. Output: run/cifar_pretrained_nodes.json (smoke: cifar_pretrained_nodes.smoke.json).
8. Honesty: one public model and dataset; node-level statements only; zero fill alters corners.

Run:  python cifar_pretrained_nodes.py [--smoke] [--force-restart]
"""
import argparse
import hashlib
import json
import math
import os
import sys
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import run_provenance as RP  # noqa: E402

OUT_DIR = os.path.join(HERE, "run")
CACHE = os.path.join(os.path.expanduser("~"), ".cache", "ig-data")
WEIGHTS_URL = ("https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/"
               "cifar10_resnet20-4118986f.pt")
PUBLISHED_ACC = 0.9260
NORMS = {"std_a": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
         "std_b": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))}
BUDGETS = [15.0, 30.0]
M_GRID = 121
M_CONT = 1201
CHUNK = 1000
SQ2 = math.sqrt(2.0)


# ---------------------------------------------------------------- architecture (BSD-3, torchvision)
def conv3x3(i, o, s=1):
    return nn.Conv2d(i, o, kernel_size=3, stride=s, padding=1, bias=False)


def conv1x1(i, o, s=1):
    return nn.Conv2d(i, o, kernel_size=1, stride=s, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1, self.bn1 = conv3x3(inplanes, planes, stride), nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2, self.bn2 = conv3x3(planes, planes), nn.BatchNorm2d(planes)
        self.downsample, self.stride = downsample, stride

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        idt = self.downsample(x) if self.downsample is not None else x
        return self.relu(out + idt)


class CifarResNet(nn.Module):
    def __init__(self, layers=(3, 3, 3), num_classes=10):
        super().__init__()
        self.inplanes = 16
        self.conv1, self.bn1 = conv3x3(3, 16), nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(16, layers[0])
        self.layer2 = self._make_layer(32, layers[1], stride=2)
        self.layer3 = self._make_layer(64, layers[2], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def _make_layer(self, planes, blocks, stride=1):
        down = None
        if stride != 1 or self.inplanes != planes:
            down = nn.Sequential(conv1x1(self.inplanes, planes, stride), nn.BatchNorm2d(planes))
        layers = [BasicBlock(self.inplanes, planes, stride, down)]
        self.inplanes = planes
        layers += [BasicBlock(planes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.fc(torch.flatten(self.avgpool(x), 1))


# ---------------------------------------------------------------- assets
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch_weights():
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, os.path.basename(WEIGHTS_URL))
    if not os.path.exists(path):
        tmp = path + ".tmp"
        urllib.request.urlretrieve(WEIGHTS_URL, tmp)
        os.replace(tmp, path)
    digest = sha256(path)
    prefix = os.path.basename(WEIGHTS_URL).rsplit("-", 1)[1].split(".")[0]
    assert digest.startswith(prefix), f"weights hash {digest[:12]} does not match the published prefix {prefix}"
    return path, digest


def load_test_set():
    import torchvision
    ds = torchvision.datasets.CIFAR10(root=CACHE, train=False, download=True)
    x = torch.tensor(np.asarray(ds.data), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    return x, torch.tensor(ds.targets)


def normalize(x, norm):
    mean, std = (torch.tensor(v, dtype=x.dtype).view(1, 3, 1, 1) for v in NORMS[norm])
    return (x - mean) / std


def rotate_batch(x, deg):
    import torchvision.transforms.functional as TF
    return TF.rotate(x, deg, interpolation=TF.InterpolationMode.BILINEAR, fill=0.0)


# ---------------------------------------------------------------- geometry (as in the pilot)
def log_probs(model, x, norm):
    with torch.no_grad():
        return F.log_softmax(model(normalize(x, norm)).double(), dim=-1)


def chord_angle(lp1, lp2):
    """Fisher-Rao angle between rows (log-probabilities), via the chord of sqrt(p)."""
    d = ((0.5 * lp1).exp() - (0.5 * lp2).exp()).pow(2).sum(-1).sqrt()
    return 2 * torch.arcsin((d / 2).clamp(max=1.0))


def boundary_delta(lp):
    sq = (0.5 * lp).exp()
    top2 = sq.topk(2, dim=-1).values
    return torch.arcsin(((top2[..., 0] - top2[..., 1]) / SQ2).clamp(max=1.0))


def minor_mass(lp, c):
    return torch.cat([lp[..., :c], lp[..., c + 1:]], -1).exp().sum(-1)


def tv_exact(lp_ref, lp, c):
    pm = torch.cat([lp_ref[..., :c], lp_ref[..., c + 1:]], -1).exp()
    qm = torch.cat([lp[..., :c], lp[..., c + 1:]], -1).exp()
    return 0.5 * ((pm - qm).abs().sum(-1) + (qm.sum(-1) - pm.sum(-1)).abs())


def lipschitz_lower(model, shape=(1, 3, 32, 32), iters=50, seed=0):
    """Power-iteration LOWER estimate of the product of layer operator norms (BN folded).  A lower
    estimate is enough to show that the global remainder is vacuous: the true L can only be larger."""
    g = torch.Generator().manual_seed(seed)

    def op_norm(fn, in_shape):
        v = torch.randn(in_shape, generator=g, dtype=torch.float64)
        v /= v.norm()
        s = 0.0
        for _ in range(iters):
            v.requires_grad_(True)
            u = fn(v)
            s = float(u.norm())
            (grad,) = torch.autograd.grad(0.5 * u.pow(2).sum(), v)
            v = (grad / grad.norm()).detach()
        return s

    def folded(conv, bn):
        scale = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).double().view(-1, 1, 1, 1)
        w = conv.weight.double() * scale
        return lambda v: F.conv2d(v, w, stride=conv.stride, padding=conv.padding)

    m = model.double().eval()
    L, shp = 1.0, shape
    f = folded(m.conv1, m.bn1)
    L *= op_norm(f, shp)
    shp = f(torch.zeros(shp, dtype=torch.float64)).shape
    for layer in (m.layer1, m.layer2, m.layer3):
        for blk in layer:
            f1, f2 = folded(blk.conv1, blk.bn1), folded(blk.conv2, blk.bn2)
            n1 = op_norm(f1, shp)
            mid = f1(torch.zeros(shp, dtype=torch.float64)).shape
            n2 = op_norm(f2, mid)
            if blk.downsample is not None:
                fd = folded(blk.downsample[0], blk.downsample[1])
                nd = op_norm(fd, shp)
            else:
                nd = 1.0
            L *= max(nd, 1e-12) + n1 * n2
            shp = f2(torch.zeros(mid, dtype=torch.float64)).shape
    pool = 1.0 / math.sqrt(shp[-1] * shp[-2])        # average pooling: operator norm 1/sqrt(HW) per channel
    L *= pool * float(torch.linalg.matrix_norm(m.fc.weight.double(), ord=2))
    model.float()
    return L


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force-restart", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0)
    wpath, wsha = fetch_weights()
    x_all, y_all = load_test_set()
    model = CifarResNet()
    model.load_state_dict(torch.load(wpath, map_location="cpu"))
    model.eval()
    # tie-in: the normalization that reproduces the published accuracy
    accs = {}
    for name in NORMS:
        correct = 0
        for i in range(0, len(x_all), 1000):
            with torch.no_grad():
                correct += int((model(normalize(x_all[i:i + 1000], name)).argmax(-1) == y_all[i:i + 1000]).sum())
        accs[name] = correct / len(x_all)
    ok = {k: abs(v - PUBLISHED_ACC) <= 0.001 for k, v in accs.items()}
    assert any(ok.values()), f"no standard normalization reproduces the published accuracy: {accs}"
    norm = next(k for k in NORMS if ok[k])
    n_images = 200 if a.smoke else len(x_all)
    config = {"model": "cifar10_resnet20 (chenyaofo)", "weights_sha256": wsha, "normalization": norm,
              "published_acc": PUBLISHED_ACC, "measured_acc": accs, "budgets_deg": BUDGETS, "m_grid": M_GRID,
              "m_cont": M_CONT, "n_images": n_images, "chunk": CHUNK if not a.smoke else 100,
              "spec": "registered 2026-10-04 00:32 before the run",
              "smoke": a.smoke}
    ck = RP.ArmCheckpoint(RP.ckpt_path(OUT_DIR, "cifar_pretrained_nodes", a.smoke), config, a.force_restart)
    RP.attach_provenance(ck.results, __file__)
    units = ck.results.setdefault("units", {})
    L_lo = ck.results.get("L_lower")
    if L_lo is None:
        L_lo = lipschitz_lower(model)
        ck.results["L_lower"] = L_lo
        ck.save()
    chunk = config["chunk"]
    for budget in BUDGETS:
        thetas = np.linspace(-budget, budget, M_GRID)
        dth = math.radians(2 * budget / (M_CONT - 1))
        for start in range(0, n_images, chunk):
            key = f"b{budget:g}_{start}"
            if key in units:
                continue
            xb, yb = x_all[start:start + chunk], y_all[start:start + chunk]
            lp0 = log_probs(model, xb, norm)
            keep = (lp0.argmax(-1) == yb).nonzero().flatten()
            xb, lp0 = xb[keep], lp0[keep]
            yhat = lp0.argmax(-1)
            lpn = torch.stack([log_probs(model, rotate_batch(xb, float(t)), norm) for t in thetas], 1)  # B x m x K
            R = torch.stack([chord_angle(lp0, lpn[:, j]) for j in range(M_GRID)], 1).max(1).values
            delta = boundary_delta(lp0)
            cert = R < delta
            flips = (lpn.argmax(-1) != yhat.unsqueeze(1)).any(1)
            rec = {"n_eval": int(len(keep)), "node_cert": int(cert.sum()),
                   "node_test": int((~flips).sum()), "cert_flipped": int((cert & flips).sum())}
            u0 = torch.stack([minor_mass(lp0[i], int(yhat[i])) for i in range(len(keep))]) if len(keep) else torch.zeros(0)
            tvmax = torch.stack([tv_exact(lp0[i], lpn[i], int(yhat[i])).max() for i in range(len(keep))]) \
                if len(keep) else torch.zeros(0)
            uj = torch.stack([minor_mass(lpn[i], int(yhat[i])).max() for i in range(len(keep))]) \
                if len(keep) else torch.zeros(0)
            # Continuum vacuity with LOWER estimates only: the chord between consecutive rotated (normalized)
            # images is <= the arc length of that segment, so L_lo * max_j chord_j / (4 sqrt2) is <= the
            # remainder of any certificate built on the layer-norm product; and the 121-node R is <= the
            # 1201-node R (the coarse grid is a subset).  If R + that remainder >= delta, no such certificate
            # can certify the point at 1201 nodes.
            cmax = torch.zeros(len(keep), dtype=torch.float64)
            prev = None
            for t in np.linspace(-budget, budget, M_CONT):
                cur = normalize(rotate_batch(xb, float(t)), norm).flatten(1).double()
                if prev is not None:
                    cmax = torch.maximum(cmax, (cur - prev).norm(dim=1))
                prev = cur
            rem = L_lo * cmax / (4 * SQ2)
            rec["cont_cert_with_L_lower"] = int(((R + rem) < delta).sum())
            slack = (delta - R).clamp(min=1e-300)
            rec["refinement_needed"] = (rem / slack)[cert].tolist()   # factor by which 1201 nodes fall short
            rec["u0"] = u0.tolist()
            rec["delta"] = delta.tolist()
            rec["lecam_ratio"] = (torch.sin(R.clamp(max=math.pi / 2)) / tvmax.clamp(min=1e-300))[cert].tolist()
            rec["vertex_ratio"] = ((u0 + uj) / tvmax.clamp(min=1e-300))[cert].tolist()
            units[key] = rec
            ck.save()
            print(key, json.dumps({k: v for k, v in rec.items() if not isinstance(v, list)}), flush=True)
    # summary
    summ = {}
    for budget in BUDGETS:
        recs = [units[k] for k in units if k.startswith(f"b{budget:g}_")]
        cat = lambda f: [v for r in recs for v in r[f]]
        u0, lec, vtx, dl = cat("u0"), cat("lecam_ratio"), cat("vertex_ratio"), cat("delta")
        rf = cat("refinement_needed")
        summ[f"{budget:g}"] = {
            "n_eval": sum(r["n_eval"] for r in recs), "node_cert": sum(r["node_cert"] for r in recs),
            "node_test": sum(r["node_test"] for r in recs), "cert_flipped": sum(r["cert_flipped"] for r in recs),
            "cont_cert_with_L_lower": sum(r["cont_cert_with_L_lower"] for r in recs),
            "u0": {"median": float(np.median(u0)), "p10": float(np.percentile(u0, 10)),
                   "p90": float(np.percentile(u0, 90))},
            "delta": {"median": float(np.median(dl)), "p10": float(np.percentile(dl, 10))},
            "lecam_ratio_median": float(np.median(lec)) if lec else None,
            "vertex_ratio_median": float(np.median(vtx)) if vtx else None,
            "refinement_needed_median": float(np.median(rf)) if rf else None}
    s15 = summ["15"]
    ck.results["summary"] = summ
    ck.results["verdicts"] = {
        "H1_soundness": "PASS" if all(v["cert_flipped"] == 0 for v in summ.values()) else "KILL",
        "H2_median_u_le_1e-2": s15["u0"]["median"] <= 1e-2,
        "H3_lecam_ratio_ge_10_at_15deg": (s15["lecam_ratio_median"] or 0) >= 10,
        "H4_continuum_vacuous": all(v["cont_cert_with_L_lower"] == 0 for v in summ.values())}
    out = RP.output_path(OUT_DIR, "cifar_pretrained_nodes", a.smoke)
    if os.path.exists(out) and not a.smoke:
        raise RuntimeError(f"{out} exists: rename it before a rerun")
    ck.finish(out, a.smoke)
    print(json.dumps({"L_lower": L_lo, "summary": summ, "verdicts": ck.results["verdicts"]}, indent=2))
    assert ck.results["verdicts"]["H1_soundness"] == "PASS", "H1 KILL"


if __name__ == "__main__":
    main()
