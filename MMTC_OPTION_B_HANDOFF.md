# mMTC option B (DL): training handoff

**Who:** the teammate with the GPU laptop. **Where:** this repo, branch **`mmtc-option-a`** (same branch as option A).
**What:** one command pre-trains a new mMTC **downlink** model that forecasts *average* demand over the next
5 / 8 / 12 s, fine-tunes it and the deployed model on our lab recordings, and lets the frozen rule pick one.
**Time:** about 20–30 min on the GPU. **Then:** commit and push `runs/MMTC_B/` (§5).

You don't need to make any decision: the rule decides. "Option B fails at the val gate" is a valid result.

---

## 1. Why

The mMTC DL forecasts can't time the traffic spikes in the lab. Options A, A2 and A3 (forecasting demand at
exactly +h) didn't beat a simple spike-timing baseline. Option B forecasts the *average* demand over the next h
seconds instead. Rule: rApp repo `rApp/horizon_pretraining/docs/MMTC_OPTION_B_RULE.md` (machine copy
`configs/mmtc_option_b_rule.json`, sha256 `4d6aff4b…`). Please don't change the rule, the training arguments or
the seed, and don't re-run anything to get a different result.

## 2. Setup

Same two repos as for option A:

| Repo | Branch |
|---|---|
| `fyp-data-genaration` (this one) | `mmtc-option-a` (must contain `experiments/mmtc_option_b.py`) |
| `fyp-5g-network-slicing` | `lstm-train` (must contain `configs/mmtc_option_b_rule.json`) |

```bash
cd <path>/fyp-data-genaration && git checkout mmtc-option-a && git pull
cd <path>/fyp-5g-network-slicing && git checkout lstm-train && git pull
```

Same Python environment as option A (PyTorch with CUDA, pytest). Check the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Run

From the root of **this** repo:

```bash
RAPP=<path>/fyp-5g-network-slicing/rApp/horizon_pretraining

# step 1: smoke test (~2 min, nothing kept); must end with "SMOKE OK"
python experiments/mmtc_option_b.py --rapp "$RAPP" --smoke

# step 2: the real run (~20-30 min)
mkdir -p runs/MMTC_B
nohup python experiments/mmtc_option_b.py --rapp "$RAPP" > runs/MMTC_B/driver.log 2>&1 &
tail -f runs/MMTC_B/driver.log        # Ctrl+C stops watching, not the run
```

The script first checks that the rule is committed and unchanged, the data and the deployed DL model are present,
and the rApp tests pass. **If it stops** (crash, reboot): run the same command again; finished trainings are
skipped.

## 4. What it does

| Step | What | Time (RTX 4060) |
|---|---|---|
| Pre-training | one DL mMTC model on simulator data: average-demand target, MAE loss, lookback 60 | 10–20 min |
| Fine-tune "pre" | that model on the lab sessions | 1–2 min |
| Fine-tune "switch" | the deployed DL model on the lab sessions, switched to the average-demand target | 1–2 min |
| Stage V | scores both on the 3 lab validation sessions, picks one, checks it against the baselines | ~2 min |

The last lines of the log say the winner and **val gate PASS or FAIL**. Both are fine.

## 5. Commit and push

```bash
git add runs/MMTC_B ':(exclude)runs/MMTC_B/finetune_dataset/*.parquet'
git commit -m "mMTC option B (DL): pre-train, fine-tune, stage V (<GPU name>)"
git push origin mmtc-option-a
```

It should contain: `runs/MMTC_B/mmtc_dl_mean_L60_s0/`, `ft_mmtc_dl_pre/`, `ft_mmtc_dl_switch/` (each with its `.log`),
`decision/selection.json`, `decision/mmtc_study.log`, `summary.json`, `driver.log`, and the `finetune_dataset`
manifest / JSON files (no parquet). Nothing is committed in `fyp-5g-network-slicing`.

## 6. Tell us

- The last ~10 lines of `runs/MMTC_B/driver.log` (winner, val trio-mean MAE, gate PASS/FAIL).
- The GPU name and the total time (in `summary.json`).
- Anything unexpected (an error, a re-run after a crash).

## 7. Troubleshooting

| Message | Fix |
|---|---|
| `B rule sha256 … != frozen …` | `git pull` the rApp repo on `lstm-train`; never edit the rule |
| `the option B rule is not committed …` | the rApp repo has local changes to the rule: `git status` there; send us the output |
| `rApp tests/test_mmtc_study.py failed` | `pip install pytest`; otherwise send us the output |
| `training … failed; see runs/…log` | read the end of that log and send it to us; re-running the same command keeps finished runs |
