# Target-form study: pre-training handoff

**Who:** the teammate with the GPU laptop. **Where:** this repo, branch **`mmtc-option-a`**.
**What:** one command pre-trains 10 new forecasting models that predict the *average* demand over the next
1–15 s, for eMBB DL/UL, URLLC DL/UL and mMTC UL, each with a 60 s and a 180 s history window.
**Time:** about 2–3 h on the GPU. **Then:** commit and push `runs/TGT/` (§5). The fine-tuning is done afterwards
on the other laptop (a Mac). You only pre-train.

There are no decisions to make, and there is no pass/fail in this step.

---

## 1. Why

Today's models predict the demand at exactly +5 / +8 / +12 s. For eMBB and URLLC UL they mostly repeat the current
value. This study tests, for every slice, whether forecasting the average demand over the next seconds works
better. Rule: rApp repo `rApp/horizon_pretraining/docs/TARGET_FORM_STUDY_RULE.md` (machine copy
`configs/target_form_rule.json`, sha256 `a129e729…`). Please don't change it, the training arguments or the seed,
and don't re-run anything to get a different result.

## 2. Setup

| Repo | Branch | Must contain |
|---|---|---|
| `fyp-data-genaration` (this one) | `mmtc-option-a` | `experiments/target_study.py` |
| `fyp-5g-network-slicing` | `lstm-train` | `rApp/horizon_pretraining/configs/target_form_rule.json`, `target_study.py` |

```bash
cd <path>/fyp-data-genaration && git checkout mmtc-option-a && git pull
cd <path>/fyp-5g-network-slicing && git checkout lstm-train && git pull
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Run

From the root of **this** repo:

```bash
RAPP=<path>/fyp-5g-network-slicing/rApp/horizon_pretraining

# step 1: smoke test (~5 min; runs pre-training AND fine-tuning with 1-epoch models in a temporary copy,
# keeps nothing); must end with "SMOKE OK"
python experiments/target_study.py --stage pretrain --rapp "$RAPP" --smoke

# step 2: the real pre-training (~2-3 h)
mkdir -p runs/TGT
nohup python experiments/target_study.py --stage pretrain --rapp "$RAPP" > runs/TGT/driver_pretrain.log 2>&1 &
tail -f runs/TGT/driver_pretrain.log        # Ctrl+C stops watching, not the run
```

The script first checks that the rule is committed and unchanged, the data and deployed models are present, and the
rApp tests pass. **If it stops** (crash, reboot): run the same command again; finished trainings are skipped.

## 4. What it trains

10 runs, `runs/TGT/<series>_mean_L<60|180>_s0`, for the series `embb_dl`, `embb_ul`, `urllc_dl`, `urllc_ul`,
`mmtc_ul`. The settings are the deployed models', except: average-demand target, MAE loss, and lookback 60 or 180.
The 180 s runs take longer.

## 5. Commit and push

```bash
git add runs/TGT
git commit -m "Target-form study: 10 pre-trainings (<GPU name>)"
git push origin mmtc-option-a
```

It should contain the 10 run folders with their `.log` files, `summary_pretrain.json`, `driver_pretrain.log` and
`decision/` (it may be empty). Nothing is committed in `fyp-5g-network-slicing`.

## 6. Tell us

- The last ~15 lines of `runs/TGT/driver_pretrain.log`, the GPU name and the total time (in `summary_pretrain.json`).
- Anything unexpected (an error, a re-run after a crash).

## 7. Troubleshooting

| Message | Fix |
|---|---|
| `rule sha256 … != frozen …` | `git pull` the rApp repo on `lstm-train`; never edit the rule |
| `the target-form rule is not committed …` | the rApp repo has local changes: `git status` there, send us the output |
| `missing in …` | pull this repo on `mmtc-option-a` (the deployed runs and option A3's models must be present) |
| `rApp tests failed` | `pip install pytest`; otherwise send us the output |
| `training … failed; see runs/…log` | send us the end of that log; re-running the same command keeps finished runs |
