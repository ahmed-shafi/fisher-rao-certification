"""
Shared helpers for the experiment scripts: run provenance, atomic writes,
smoke/real path separation, and arm-level resume.

Why this exists: before this module only one of
the experiment scripts could resume, none recorded the software/hardware/code
that produced a result, four wrote a single non-atomic JSON at the very end,
and a `--smoke` run wrote to the same path as a real run (so a smoke
run after real results existed would have overwritten them).

Contract
--------
* `output_path` / `ckpt_path`: smoke and real runs NEVER share a file.
* `ArmCheckpoint`: results dict that is written atomically after every unit of
  work and reloaded on rerun. A checkpoint whose full config differs (any
  field) is NOT resumed; it is moved to `*.superseded_<utc>` -- never deleted,
  never overwritten.
* `attach_provenance`: records who/what/where produced the numbers. A resumed
  run appends a new session record, and flags it if the script's source hash
  changed between sessions (arms in one JSON produced by different code is an
  audit problem the reader must be able to see).
* `finish`: writes the final JSON atomically. A pre-existing REAL output is
  moved aside, not overwritten; the finished checkpoint is renamed to
  `*.ckpt.finished_<utc>.json`, never deleted.
* `UnitCheckpoint` (2026-10-05): epoch-level checkpoint INSIDE one long unit
  (a training arm): model, optimizer, scheduler and every RNG stream after each
  epoch, so a rerun continues the same computation (units longer than ~30 min
  checkpoint internally). Kill-and-resume tested bitwise on CPU.
"""
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time

_T0 = time.time()
_CURRENT_REC = None


def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _stamp():
    return time.strftime("%Y%m%d_%H%M%S")


def run_tag():
    """Optional IG_RUN_TAG environment variable: makes a DIRECT script run
    write `<stem>.<tag>.json` / `<stem>.<tag>.ckpt.json` instead of the real
    names. For real-scale pilots (e.g. 1 epoch) that must not be mistaken for,
    or resume into, a real run."""
    t = os.environ.get("IG_RUN_TAG", "").strip()
    if t and not re.fullmatch(r"[A-Za-z0-9_-]+", t):
        raise ValueError(f"IG_RUN_TAG={t!r}: use only letters, digits, _ and -")
    return t


def _suffix(smoke):
    t = run_tag()
    return ("." + "smoke" if smoke else "") + (f".{t}" if t else "")


def output_path(out_dir, stem, smoke):
    return os.path.join(out_dir, f"{stem}{_suffix(smoke)}.json")


def ckpt_path(out_dir, stem, smoke):
    return os.path.join(out_dir, f"{stem}{_suffix(smoke)}.ckpt.json")


def atomic_json_dump(obj, path, retries=20, wait=0.25):
    """Write to a temp file then os.replace (atomic on POSIX and Windows), so a
    kill mid-write cannot leave a truncated, unparseable file.  On Windows the
    replace can fail transiently with PermissionError while another process
    (a file-sync client, an indexer, antivirus) holds the target open: retry with a
    growing wait (~48 s in total) before giving up.  Found 2026-10-04 in a
    smoke run inside a synced folder."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    _replace_with_retry(tmp, path, retries, wait)


def _replace_with_retry(tmp, path, retries=20, wait=0.25):
    for attempt in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(wait * (1 + attempt))


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(cwd, *args):
    try:
        r = subprocess.run(["git", *args], cwd=cwd, capture_output=True,
                           text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def collect_provenance(script_file, extra_files=()):
    """Environment + code identity for one session of a script. Deliberately
    omits absolute paths and user names (these JSONs are meant to be released).
    Source hashes matter more than the git commit: the new scripts are often
    untracked or dirty, so a bare commit id would not identify the code."""
    import numpy as np
    import torch

    script_file = os.path.abspath(script_file)
    here = os.path.dirname(script_file)
    files = [script_file] + [os.path.abspath(f) for f in extra_files]
    rec = {
        "utc_start": _utc_now(),
        "argv": [os.path.basename(sys.argv[0])] + sys.argv[1:],
        "run_tag": run_tag() or None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hostname": platform.node(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": bool(torch.cuda.is_available()),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "default_dtype": str(torch.get_default_dtype()),
        # thread settings change CPU reduction order, hence float results (a re-verification
        # on 2026-10-03 could not be matched to its released record without this information)
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                       "OPENBLAS_NUM_THREADS", "MKL_DYNAMIC")},
        "source_sha256": {os.path.basename(f): _sha256(f)
                          for f in files if os.path.exists(f)},
        "git_commit": _git(here, "rev-parse", "HEAD"),
        "git_script_status": None,
    }
    st = _git(here, "status", "--porcelain", "--", script_file)
    if st is not None:   # status code only ("??" untracked, "M" modified, "clean")
        rec["git_script_status"] = st.split()[0] if st.strip() else "clean"
    try:
        import torchvision
        rec["torchvision"] = torchvision.__version__
    except Exception:
        rec["torchvision"] = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        rec["gpu"] = {"name": props.name,
                      "capability": f"{props.major}.{props.minor}",
                      "total_memory_gb": round(props.total_memory / 2**30, 2),
                      "device_count": torch.cuda.device_count()}
    else:
        rec["gpu"] = None
    return rec


def attach_provenance(results, script_file, extra_files=()):
    """Store this session's record in `results`: the first session under
    "provenance", later (resumed) sessions appended to "provenance_resumes"."""
    global _CURRENT_REC
    rec = collect_provenance(script_file, extra_files)
    prev = results.get("provenance")
    if prev is None:
        results["provenance"] = rec
    else:
        name = os.path.basename(script_file)
        if prev.get("source_sha256", {}).get(name) != rec["source_sha256"].get(name):
            rec["code_changed_since_first_session"] = True
            print(f"WARNING: resuming with a DIFFERENT {name} than the session "
                  f"that started this run -- arms in one JSON come from two "
                  f"code versions; recorded in provenance_resumes.", flush=True)
        results.setdefault("provenance_resumes", []).append(rec)
    _CURRENT_REC = rec
    return rec


def _touch_provenance():
    if _CURRENT_REC is not None:
        _CURRENT_REC["utc_last_save"] = _utc_now()
        _CURRENT_REC["elapsed_s_this_session"] = round(time.time() - _T0, 1)


def finish_output(results, out_path, is_smoke):
    """Stamp the session end, then write `results` atomically. A pre-existing
    REAL output is moved aside instead of overwritten (smoke outputs are
    simply replaced -- they are disposable)."""
    _touch_provenance()
    if _CURRENT_REC is not None:
        _CURRENT_REC["utc_end"] = _utc_now()
        _CURRENT_REC["elapsed_s_this_session"] = round(time.time() - _T0, 1)
    if os.path.exists(out_path) and not is_smoke:
        aside = out_path[:-len(".json")] + f".superseded_{_stamp()}.json"
        os.replace(out_path, aside)
        print(f"existing real output moved aside to {os.path.basename(aside)}",
              flush=True)
    atomic_json_dump(results, out_path)
    print(f"saved {out_path}", flush=True)


class ArmCheckpoint:
    """Arm-level resume. `results` starts as {"config": config}; the caller
    adds its own containers with setdefault and skips finished units."""

    def __init__(self, path, config, force_restart=False):
        self.path = path
        self.results = None
        norm = lambda o: json.loads(json.dumps(o))
        if os.path.exists(path) and not force_restart:
            try:
                with open(path) as f:
                    loaded = json.load(f)
                if norm(loaded.get("config")) == norm(config):
                    self.results = loaded
                    print(f"RESUMED from {os.path.basename(path)}", flush=True)
                else:
                    print(f"checkpoint {os.path.basename(path)} has a different "
                          f"config -- not resuming it", flush=True)
            except (json.JSONDecodeError, OSError) as e:
                print(f"checkpoint {os.path.basename(path)} unreadable ({e}) -- "
                      f"not resuming it", flush=True)
        if self.results is None and os.path.exists(path):
            aside = f"{path}.superseded_{_stamp()}"
            os.replace(path, aside)
            print(f"existing checkpoint NOT resumed -- moved aside to "
                  f"{os.path.basename(aside)} (not deleted; rename it back to "
                  f"recover it)", flush=True)
        if self.results is None:
            self.results = {"config": config}

    def save(self):
        _touch_provenance()
        atomic_json_dump(self.results, self.path)

    def finish(self, out_path, is_smoke):
        """Write the authoritative output (see finish_output), then move the
        checkpoint aside to *.ckpt.finished_<utc>.json (kept, never deleted)."""
        finish_output(self.results, out_path, is_smoke)
        if os.path.exists(self.path):
            os.replace(self.path, self.path[:-len(".json")] + f".finished_{_stamp()}.json")


def _get_rng():
    import random
    import numpy as np
    import torch
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng(st):
    import random
    import numpy as np
    import torch
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


class UnitCheckpoint:
    """Epoch-level checkpoint inside ONE long unit (e.g. one training arm).

    After every epoch `save` writes, atomically (temp file + replace), the model,
    optimizer and scheduler state, every RNG stream (python, numpy, torch CPU, all
    CUDA devices) and caller extras. `load` resumes after the last saved epoch when
    the stored key (unit name + hash of the run's full config) matches; a file
    with another key is moved aside (*.superseded_<utc>.pt), never resumed or
    deleted. Restoring the RNG streams makes the resumed computation the same as an
    uninterrupted one: bitwise on CPU, and on GPU up to the usual cuDNN/cuBLAS
    reduction-order nondeterminism. `finish` renames the file to *.final_<utc>.pt,
    which keeps the trained weights. Use `unit_checkpoint` to build one."""

    def __init__(self, path, key):
        self.path, self.key = path, key

    def load(self, model, opt, sched):
        """Restore state into model/opt/sched; return (epochs_done, extras)."""
        import torch
        if not os.path.exists(self.path):
            return 0, {}
        try:
            st = torch.load(self.path, map_location="cpu", weights_only=False)
        except Exception as e:  # noqa: BLE001 -- unreadable: keep it aside, start fresh
            print(f"unit checkpoint {os.path.basename(self.path)} unreadable ({e})", flush=True)
            st = None
        if st is None or st.get("key") != self.key:
            aside = self.path[:-len(".pt")] + f".superseded_{_stamp()}.pt"
            os.replace(self.path, aside)
            print(f"unit checkpoint NOT resumed (other run) -- moved aside to "
                  f"{os.path.basename(aside)}", flush=True)
            return 0, {}
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        if sched is not None:
            sched.load_state_dict(st["sched"])
        _set_rng(st["rng"])
        print(f"RESUMED unit {os.path.basename(self.path)} after epoch {st['epochs_done']}", flush=True)
        return st["epochs_done"], st.get("extras", {})

    def save(self, epochs_done, model, opt, sched, extras=None):
        import torch
        st = {"key": self.key, "epochs_done": epochs_done, "model": model.state_dict(),
              "opt": opt.state_dict(), "sched": sched.state_dict() if sched is not None else None,
              "rng": _get_rng(), "extras": extras or {}, "utc": _utc_now()}
        tmp = self.path + ".tmp"
        with open(tmp, "wb") as f:
            torch.save(st, f)
            f.flush()
            os.fsync(f.fileno())
        _replace_with_retry(tmp, self.path)

    def finish(self):
        if os.path.exists(self.path):
            os.replace(self.path, self.path[:-len(".pt")] + f".final_{_stamp()}.pt")


def unit_checkpoint(out_dir, stem, smoke, unit, config):
    """UnitCheckpoint at <stem>[.smoke][.<tag>].unit_<unit>.pt, keyed to the unit and the run's full config."""
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return UnitCheckpoint(os.path.join(out_dir, f"{stem}{_suffix(smoke)}.unit_{unit}.pt"), f"{unit}|{digest}")
