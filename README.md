# Stokes waves near the highest wave: all turning points and the law of Longuet-Higgins and Fox

Programs, results, logs and LaTeX source for the paper
*Stokes Waves Near the Highest Wave: All Turning Points and the Law of Longuet-Higgins and Fox*
(Marcos Hernanz, 2026). The PDF is [paper.pdf](paper.pdf).

Stokes waves are the periodic traveling gravity waves on deep water. An earlier paper
([github.com/marcoshernanz/stokes-waves-turning-points](https://github.com/marcoshernanz/stokes-waves-turning-points))
treated their branch from the flat surface up to a wave that computations place within a relative distance of
$3.4 \times 10^{-14}$ in height of the highest wave. This paper treats the rest of the branch, from a
reference wave on that part to the highest wave. In terms of the reciprocal $a$ of Nekrasov's parameter it proves:

- **Folds.** Every singular point of the branch is a nondegenerate fold. The folds beyond the tenth form a sequence
  $a_{11} > a_{12} > \dots \to 0$ with $a_n/a_{n+1} \in [72.46, 91.21]$ and $a_n/a_{n+1} \to e^{\pi/\kappa}$.
- **The law of Longuet-Higgins and Fox.** The squared speed is $\lambda^* + \mathcal{A}\, a \cos(\kappa \log a + \varphi) + o(a)$
  with $\mathcal{A} > 0$; the energy and the momentum obey the same law with another phase.
- **Spectrum.** The Morse index increases by one at every fold, no waves of the same period bifurcate, and the
  number of real unstable eigenvalues for perturbations of the same period is at least the number of folds
  passed, hence at least $(\kappa/\pi)\log(1/a) - C$.
- **Waves of larger period.** Waves of period $2\pi q$ that do not have the period $2\pi$ bifurcate from the branch for every $q \ge 2$, and for
  perturbations of twice the period the number of real unstable eigenvalues is at least $(2\kappa/\pi)\log(1/a) - C$.

The proofs use interval (ball) arithmetic with [python-flint](https://github.com/flintlib/python-flint) (Arb),
mostly at 128 bits. The only input is the last disc of the certified curve of the earlier paper.

## Layout

| Path           | Contents |
| -------------- | -------- |
| `paper.pdf`    | the paper |
| `paper/`       | LaTeX source, `check_numbers.py` (compares the numbers listed in it with `data/`), `make_figures.py` |
| `rig/`         | the programs of the proofs, and `run_all.sh`, which runs them in order |
| `num/`         | floating point solvers, used only by `experiments/` |
| `experiments/` | floating point computations that check identities and produce the figures; not part of any proof |
| `data/`        | the input certificate, the results of the programs, `logs/` with the output of every step of the last run, and `float/` with floating point waves |

## Setup

Python 3.12:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The runs of the paper used Python 3.12.16, python-flint 0.9.0 and numpy 2.5.5 on macOS (Apple M4).
Activate the environment (`source .venv/bin/activate`) and run every command from the repository root.

## Checks

| Command | Checks or produces | Time |
| ------- | ------------------ | ---- |
| `python paper/check_numbers.py` | the numbers of the paper listed in it (about 150) are the stored results in `data/` rounded to the printed digits or, where they are bounds, lie on the right side of the stored result and close to it (within two units of the last printed digit or 2 %; the rounder numbers of the introduction within 30 %), and the inequalities that the text derives from printed numbers hold | 1 s |
| `python rig/table.py 6600 2` | the enclosures of the reference wave on 6600 cells from the certificate (written to `data/table_6600.pkl`, which is not stored) | about 1 minute |
| after the previous line: `python rig/fold.py 6600 1e5 && python rig/general.py 6600 && python rig/pair.py 6600`, then `git diff --stat data` | the last three steps again from the table and the stored results of the steps between: the sign of the fold integral, the closing for all waves, and the two-wave identity. `git diff` prints nothing | 2 s |
| `rig/run_all.sh 2` | the whole chain from the certificate, with two processes: rewrites every result of the programs of `rig/` in `data/` and every log in `data/logs/`, and ends with `paper/check_numbers.py`. `git diff --stat data` then shows only the logs, whose times differ | about 35 minutes; at most 1.5 GB of memory |

The enclosure tables `data/table_*.pkl` (7 MB, 29 MB and 114 MB) are not stored; `rig/run_all.sh` writes them
first. On another system the last digits of the results may differ.

## Which program proves what

The programs in the order of their main runs in `rig/run_all.sh` (`refwave.py` and `mellin.py` are modules
that others import; `tube.py`, `rowsum.py` and `deriv.py` run in the order weights, row sums, final). The numbers
refer to the paper.

| Program | Computes | Used in |
| ------- | -------- | ------- |
| `refwave.py` | reads the certificate `data/disc_0142.json.gz` and its radius from `data/bounds_disc_0142.json` | all |
| `table.py N` | enclosures of the reference wave on N cells (N = 6600, 26400, 105600) | all |
| `rowsum.py` | weighted row sums of the linearized operator at the reference wave | Lemma 1 |
| `tube.py` | contraction constant, residual and radius of the tube | Theorem 8, Theorem 1 |
| `deriv.py` | bounds for the derivatives of the waves in the tube; enclosure of the maximal slope | Proposition 1, Theorem 1 |
| `mellin.py` | the constants of the corner flow (imported by `inner.py`, `neck.py`, `general.py` and `pair.py`) | Lemma 6 |
| `inner.py` | the inner zone: the moment, the constants from which `fold.py` and `general.py` form $d_1$, and the inner part of the fold integral | Section 5.2, Appendix A |
| `neck.py` | the constants of the neck | Section 5.3, Appendix A |
| `outer.py` | inverse bounds on the outer region and the decay at the trough | Proposition 2 |
| `fold.py` | the closing at a fold and the sign of the fold integral | Theorem 9, Theorem 2 |
| `general.py` | the closing for all waves | Proposition 3 |
| `pair.py` | the error $e_0$ of the two-wave identity and the set of the moments | Proposition 4, Theorems 2 and 3 |

Theorems 2–7 follow from these constants and from the theorems of the earlier paper by the arguments of
Sections 6 and 7. The floating point computations of `experiments/` (Newton's method for the waves,
`experiments/sweep_float.py` and `experiments/inner_float.py`, which made the files in `data/float/`) were used
to check the identities and to draw the figures; `python experiments/float_law.py` writes `data/float_law.json`
and `python paper/make_figures.py` the figures. Some experiments write intermediate files to `scratch/`
(create it first).

## Building the paper

```bash
cd paper && latexmk
```

The PDF is written to `paper/build/main.pdf`, and `paper.pdf` is a copy of it.

## Citation

```bibtex
@misc{hernanz2026foldlaw,
  title  = {Stokes Waves Near the Highest Wave: All Turning Points and the Law of Longuet-Higgins and Fox},
  author = {Hernanz, Marcos},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/marcoshernanz/stokes-fold-law}
}
```

## License

MIT License, in [LICENSE](LICENSE).
