# Lymphocyte trafficking as a learned policy

Code for the revised manuscript *"Reinforcement learning reveals emergent regulation of
lymphocyte migration, clonal expansion, and memory differentiation"* (S.-Y. Woo).
One simulator, one configuration file and one training script produce every result.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest                                   # checks the model's built-in assumptions
python train.py --condition control --seed 0       # ~10 min on one CPU core
python evaluate.py --runs runs --out results/metrics.csv
```

Conditions: `control`, `no_expansion` (ablation without clonal expansion), `fty720`
(policy trained under FTY720; optional). The main FTY720 analysis evaluates the
control-trained policy with the drug applied, as when the drug is given to an organism.
`python summarize.py` turns `results/metrics.csv` into seed-level statistics. Every run writes `runs/<condition>/seed_<n>/` containing the
trained model, the training curve (`monitor.csv`) and a copy of the configuration used.

## Layout

| File | Contents |
|---|---|
| `config.yaml` | Every parameter (source of the manuscript's parameter table) |
| `lymphrl/env.py` | Simulator: compartments, migration, antigen, priming, expansion, contraction, memory, reward |
| `lymphrl/vec_env.py` | Adapter that exposes each clone to Stable-Baselines3 as one agent (shared policy) |
| `lymphrl/policies.py` | Comparison policies: random, textbook rules, trained PPO |
| `lymphrl/metrics.py` | Episode read-outs compared with experimental data |
| `train.py` / `evaluate.py` | Training (one condition, one seed) / evaluation of all runs and baselines |
| `run_all.py` | Trains every condition and seed, evaluates, writes statistics (resumable) |
| `sensitivity.py` | FTY720 dose/timing grid and retrained parameter variants |
| `figures/` | `timecourses.py` collects time courses; `make_figures.py` draws every figure |
| `trace_cell.py` | One clone's full trajectory (Supplementary Table 2 / Data 1) |
| `make_tables.py` | Supplementary Table 1, generated from `config.yaml` |
| `tests/test_env.py` | Tests that each stated assumption is enforced |

## Model summary

- **Timestep** 6 h; **episode** 21 days (84 steps): priming, expansion, contraction, early memory.
- **Agents**: 32 antigen-specific naive precursor clones. Each clone carries a size counter
  (no population cap), a phenotype, and its cumulative antigen stimulation. All clones share one
  policy, and each acts on its own observation.
- **Compartments**: draining LN, non-draining lymphoid organs, blood, tissue. A cell perceives
  only "LN / blood / tissue" plus the antigen signal in its current compartment.
- **Observation** (13 values): location type, phenotype, local antigen signal, time in current
  compartment, time since priming, cumulative stimulation, log clone size, plus one systemic
  signal, the circulating inflammation level. The history variables keep the process Markov in
  an augmented state. Without the systemic signal, training collapsed to "naive cells never
  leave the LN" in 3 of 5 seeds, because a naive cell cannot tell an infection is under way.
- **Actions**: target compartment (LN, blood, tissue). Impossible moves are masked.
- **Reward** per clone and step: `-A_t/K + killed_i,t/K` (shared pathogen burden + own killing).
- **Algorithm**: Maskable PPO (sb3-contrib), discount γ = 0.99 (effective horizon 1/(1−γ) = 100 steps ≈ 25 days,
  i.e. the whole episode).

## What is imposed and what is learned

| Imposed by the model (assumption) | Learned by the policy (result) |
|---|---|
| Anatomical routes: LN→blood→tissue→afferent lymph→draining LN, blood→LN | Whether and when to attempt each possible move |
| Phenotype capabilities: naive cells cannot enter tissue; effector/EM cells cannot enter LN through HEV | Naive-cell LN dwell time (recirculation speed) |
| Blood is transit only (no "stay" action) | Timing of effector egress from the LN after priming |
| Priming only in the draining LN, rate set by antigen presentation | Retention of effectors in inflamed tissue |
| Programmed expansion of 4000-fold over 5 days; 95% contraction over 3 days | Consequences for clearance time, antigen burden and memory composition |
| CM vs EM fate set by cumulative antigen stimulation, never by location | Through the trajectory: how much stimulation each clone accumulates |
| FTY720 = 95% reduction of LN egress probability | Response of the learned policy to that perturbation |
| Cells sense local antigen and systemic inflammation only | How these signals are combined into migration decisions |

Behaviour in the absence of antigen (before infection, after clearance, memory phase) earns no
reward and is therefore not shaped by learning; it is not interpreted.

## Reproducibility

Each condition is trained with 10 independent seeds (0–9); the seed is the statistical unit.
Evaluation episodes use seeds from 100000 upward, disjoint from training. Package versions are pinned
in `requirements.txt`.

### Included outputs

The repository contains the outputs behind the manuscript, so the figures can be redrawn
without retraining:

- `runs/` and `runs_sensitivity/`: trained policies (`model.zip`), the configuration used, and
  training logs (gzipped as `monitor.csv.gz`; a new training run writes plain `monitor.csv`).
- `results/`: per-episode metrics, seed-level statistics, FTY720 and parameter sensitivity
  results, time courses, and the example clone trajectory.
- `figures/`: Figures 1–3 and Supplementary Figures 1–2 (PDF and 600-dpi TIFF).

### Reproducing everything from scratch

```bash
python run_all.py                    # train 2 conditions x 10 seeds, evaluate, summarize
python sensitivity.py fty            # FTY720 dose/timing grid
python sensitivity.py params         # retrained parameter variants (5 seeds each)
python -m figures.timecourses        # time courses for Figs 2-3 and Supplementary Fig. 2
python -m figures.make_figures       # all figures
python trace_cell.py                 # Supplementary Table 2 / Data 1
python make_tables.py --out supplementary_table1.md   # Supplementary Table 1
```

Runs whose `model.zip` already exists are skipped; delete `runs/` to retrain.

## License

MIT (see `LICENSE`).
