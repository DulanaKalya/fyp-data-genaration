# mMTC option A: training handoff (stages S, S2, F)

**Who:** the teammate with the GPU laptop. **Where:** this repo, branch **`mmtc-option-a`**.
**What:** one command trains new mMTC demand models with a longer history (lookback 120 / 180 s instead of 60 s),
lets the frozen rule pick the best one, checks it with 3 seeds, and fine-tunes it on our lab recordings.
**Time:** about 5–8 h of GPU time (overnight). **Then:** commit and push `runs/MMTC_A/` (§5).

You don't need to make any decision yourself: the rule decides, and the script stops cleanly if option A fails.

---

## 1. Why

On the lab dashboard, the mMTC forecasts "echo" every traffic spike 5 / 8 / 12 s after it has happened and never
forecast the real spike. The diagnosis (rApp repo `lab/checks/2026-12-05/mmtc_phase0/README.md`): lab mMTC waves
come about every 50 s, but the model only sees the last 60 s, so it cannot learn their timing. Option A gives it
120 or 180 s. Nothing else changes: same model, same target (demand at t+h), same +5 / +8 / +12 s outputs, so the
DDQN interface stays the same.

The rule was frozen **before** any training: rApp repo `rApp/horizon_pretraining/docs/MMTC_OPTION_A_RULE.md`
(machine copy `configs/mmtc_option_a_rule.json`, sha256 `f481e87c…`). Please don't change it, the training
arguments or the seeds, and don't re-run a stage to get a different result: that would make the study invalid.

## 2. Setup

Two repos are needed (the same as for the 4 Dec fine-tune). They do **not** have to be side by side; you pass the
rApp path with `--rapp`.

| Repo | Branch | Why |
|---|---|---|
| `fyp-data-genaration` (this one) | `mmtc-option-a` | training code, simulator data `data/raw_v2`, deployed runs E12 / E13, this driver |
| `fyp-5g-network-slicing` | `lstm-train` (contains commit `e5d7cf9` or later) | the frozen rule, `mmtc_study.py` (scoring and decisions), the 10 lab sessions |

```bash
cd <path>/fyp-data-genaration && git fetch && git checkout mmtc-option-a && git pull
cd <path>/fyp-5g-network-slicing && git fetch && git checkout lstm-train && git pull
```

Python: the same environment as the 4 Dec fine-tune (PyTorch with CUDA, numpy, pandas, pyarrow, scipy,
matplotlib) plus `pytest` (`pip install pytest` if missing). Check the GPU is seen:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Run

All commands from the root of **this** repo. Set the rApp path once:

```bash
RAPP=<path>/fyp-5g-network-slicing/rApp/horizon_pretraining
```

**Step 1: smoke test (~5 min).** Runs the whole pipeline with 1-epoch models in a temporary copy and deletes it.
Nothing is kept. It must end with `SMOKE OK`.

```bash
python experiments/mmtc_option_a.py --rapp "$RAPP" --smoke
```

**Step 2: the real run (5–8 h).** Run it so that it survives a closed terminal:

```bash
mkdir -p runs/MMTC_A
nohup python experiments/mmtc_option_a.py --rapp "$RAPP" > runs/MMTC_A/driver.log 2>&1 &
tail -f runs/MMTC_A/driver.log        # Ctrl+C stops watching, not the run
```

Before training, the script checks that the rule's sha256 matches, the data and the deployed runs are present, and the
rApp unit tests pass.

**If it stops** (crash, reboot, power): run the same command again. Finished trainings (those with a
`metrics.json`) are skipped; an interrupted one restarts from scratch.

## 4. What it does

| Stage | Trainings | Time (estimate, RTX 4060-class) | Decision (by `mmtc_study.py`) |
|---|---|---|---|
| **S** | DL and UL × lookback 120, 180, seed 0 = 4 runs | 3–5 h | per direction: a winner, or "fails at stage S" |
| **S2** | the winner with seeds 1 and 2 = 2 runs per direction with a winner | 2–3 h | "continue to stage F" or "fails at stage S2" |
| **F** | per direction that passed: fine-tune the winner + fine-tune the deployed 60 s model (control) on the lab sessions, and calibrate confidence | 10–20 min | none here; the lab confirmation (stage C) comes later |

Training settings are the deployed model's (lr 0.001, batch 32, up to 200 epochs, early stop after 20 without
improvement); fine-tuning is lr 0.0001, up to 50 epochs, patience 10, as on 4 Dec.

Possible endings, all fine:
- **Both directions pass S2:** 8 pre-training runs + 4 fine-tuned runs.
- **One direction fails S or S2:** that direction stops there; the other continues to F.
- **Both fail:** the script says "option A fails; nothing to fine-tune". That is a valid result: we then go to
  option B. Please still push (§5), because the decision files are the result.

## 5. Commit and push

Everything is under `runs/MMTC_A/`. Push all of it except the fine-tune dataset's parquet files (they are rebuilt
from the lab sessions; the manifest is kept):

```bash
git add MMTC_OPTION_A_HANDOFF.md experiments/mmtc_option_a.py   # if not already on the branch
git add runs/MMTC_A ':(exclude)runs/MMTC_A/finetune_dataset/*.parquet'
git commit -m "mMTC option A: stages S, S2, F (<GPU name>)"
git push origin mmtc-option-a
```

What should be in it:

| Path | Content |
|---|---|
| `runs/MMTC_A/mmtc_<dl\|ul>_L<120\|180>_s<seed>/` + `.log` | pre-trained models and training logs |
| `runs/MMTC_A/ft_mmtc_<dl\|ul>_L<winner\|60>/` + `.log` | fine-tuned models (with `confidence.json`) |
| `runs/MMTC_A/decision/selection.json` | the rule's decision with all scores (stages S and S2) |
| `runs/MMTC_A/decision/mmtc_study.log` | output of every decision call |
| `runs/MMTC_A/summary.json` | winners, what passed, timings, both repos' commits, GPU and versions |
| `runs/MMTC_A/driver.log` | the full console log |
| `runs/MMTC_A/finetune_dataset/manifest.json`, `mmtc_option_a.json`, `trace_*.json` | how the lab data was cut (parquet excluded) |

Nothing needs to be committed in `fyp-5g-network-slicing`.

## 6. Tell us

- The last ~20 lines of `runs/MMTC_A/driver.log` (the winners and the stage S2 result per direction).
- The GPU name and the total time (also in `summary.json`).
- Anything unexpected: an error, a re-run after a crash, a warning you are unsure about.

## 7. Troubleshooting

| Message | Fix |
|---|---|
| `rule sha256 … != frozen …` | `git pull` the rApp repo on `lstm-train`; never edit the rule file |
| `is not fyp-5g-network-slicing/rApp/horizon_pretraining …` | `--rapp` must point to that folder, not the repo root |
| `rApp tests/test_mmtc_study.py failed` | `pip install pytest`; otherwise send us the output |
| `missing data/raw_v2/manifest.json` | you are not on this repo's root, or the checkout is incomplete |
| `training … failed; see runs/…log` | read the end of that log; re-run the same command after fixing (finished runs are kept) |
| CUDA out of memory | unlikely (44 k parameters); close other GPU programs and re-run |
