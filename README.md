# Fisher-Rao certification: code and results

Code and result files for the article

> Ahmed Abdal Shafi Rasel and Muhammad Ali Nayeem, "What Fisher-Rao Geometry Does and Does Not Certify for
> Classifiers under Input Transformations", submitted to *Mathematics* (MDPI).

Every experimental number in the article and its Supplementary Materials is computed from the result files in
`code/run/`. The scripts in `code/` produce those files.

## Result files

| Result file | Script | Contents |
|---|---|---|
| `code/run/pilot_results.json` | `code/certificate_pilot.py` | Synthetic three-class benchmark: trains the ReLU network and computes the node certificates under rotation (121-node grid). |
| `code/run/grid1201_results.json` | `code/grid1201.py` | The same benchmark on the 1201-node grid. |
| `code/run/continuum_certificate.json` | `code/continuum_certificate.py` | Certificates for every rotation through a logit-Lipschitz remainder, checked on a dense grid. |
| `code/run/margin_control.json` | `code/margin_control.py` | Controls: the Lipschitz-margin certificate, temperature scaling, Bayes-label changes along the family. |
| `code/run/confidence_adaptive.json` | `code/confidence_adaptive.py` | The confidence-adaptive remainder: label and total-variation certificates. |
| `code/run/dense_check_control.json` | `code/dense_check_control.py` | Negative control of the dense check of confidence_adaptive.py: it detects an under-estimated remainder. |
| `code/run/matched_comparators.json` | `code/matched_comparators.py` | Matched comparators for the total-variation certificates, single model and ensemble. |
| `code/run/comparators_ext.json` | `code/comparators_ext.py` | Further comparators: the logistic and logistic vertex bounds. |
| `code/run/exact_conversion.json` | `code/exact_conversion.py` | The exact conversion of a Fisher-Rao ball (Theorem 3) as a certificate on the benchmark, with its high-precision self-test. |
| `code/run/interval_comparator.json` | `code/interval_comparator.py` | Interval bound propagation over exact arc boxes (a comparator that uses the network's weights). |
| `code/run/ensemble_certificate.json` | `code/ensemble_certificate.py` | Total-variation certificate for a probability-averaged ensemble. |
| `code/run/operating_curve.json` | `code/operating_curve.py` | Operating curve of the benchmark certificate as the rotation budget grows (Figure S1). |
| `code/run/beta_sweep.json` | `code/beta_sweep.py` | Trace-regularizer sweep on the benchmark. |
| `code/run/cifar_pretrained_nodes.json` | `code/cifar_pretrained_nodes.py` | Node certificates for a public pretrained CIFAR-10 ResNet-20 under rotation. |
| `code/run/cifar_nodes_exact.json` | `code/cifar_nodes_exact.py` | The exact conversion at the grid nodes of pretrained CIFAR-10 and CIFAR-100 ResNet-20 networks (Figure 2). |
| `code/run/cifar_runnerup.json` | `code/cifar_runnerup.py` | CIFAR-10: the runner-up's share of the probability outside the predicted class. |

`code/plot_cifar_ratios.py` draws Figure 2 from `code/run/cifar_nodes_exact.json` with the shared style in
`code/fig_style.py`, and `code/plot_operating_curve.py` draws Figure S1 from `code/run/operating_curve.json`.
`code/run_provenance.py` provides the atomic writes, checkpoints and provenance records that several experiment
scripts share.

## Running the scripts

The runs used Python 3.13.5 on a CPU (`pip install -r requirements.txt`). From `code/`, each script runs with
`python <script>.py`; its docstring describes the claim it tests, its design, its checks and its output, and, for the
registered experiments, the date on which the design was fixed before the run. `--smoke`, where offered, runs a small
configuration into separately named files.

- Copy `code/run/` before rerunning anything: the newer scripts refuse to overwrite their result file, but
  certificate_pilot.py, grid1201.py, operating_curve.py, beta_sweep.py, continuum_certificate.py and
  margin_control.py overwrite theirs. Several scripts compare their output with other result files (tie-in checks),
  so keep those in place.
- The benchmark network is trained in single precision; the certificates and the realized changes are computed from
  its weights in double precision, with log-domain probabilities and cancellation-free formulas. Scripts that retrain
  the network check that they reproduce it bit for bit, which can depend on the hardware and the library versions.
- The CIFAR scripts download the CIFAR-10 and CIFAR-100 test sets through torchvision and the pretrained ResNet-20
  weights from https://github.com/chenyaofo/pytorch-cifar-models, checked against their published hashes, into
  `~/.cache/ig-data`. Neither the datasets nor the weights are redistributed here.
- Result files carry a `provenance` block where the run recorded one: library versions, hardware, timings and the
  SHA-256 of the scripts as they ran. For this release, notes about the authors' working files were removed from the
  scripts' comments, docstrings and text fields and from the matching text fields of the result files, and two
  scripts no longer add a folder outside the repository to Python's import path. No computation and no number
  changed, but the recorded SHA-256 values refer to the scripts as they ran.

## Licence

The code (`code/*.py`) is released under the MIT licence (`LICENSE`). The result files (`code/run/*.json`) and this
documentation are released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/). Copyright (c) 2026 Ahmed Abdal Shafi Rasel and Muhammad Ali Nayeem.

## Citation

If you use this code or these results, please cite the article.
