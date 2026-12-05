"""mMTC option B (DL only, average-demand target): pre-train, lab fine-tune, stage V pick (MMTC_OPTION_B_HANDOFF.md).

Rule: fyp-5g-network-slicing/rApp/horizon_pretraining/configs/mmtc_option_b_rule.json (docs/MMTC_OPTION_B_RULE.md).
The forecast for +h becomes mean(demand over t+1 .. t+h), trained with MAE loss. Two candidates:
  pre     pre-train a mean-target DL model on simulator data (data/raw_v2), then fine-tune it on the lab sessions
  switch  fine-tune the deployed DL model (runs/E12) on the lab sessions with the target switched to mean

    # from the root of this repo (fyp-data-genaration)
    python experiments/mmtc_option_b.py --rapp <path>/fyp-5g-network-slicing/rApp/horizon_pretraining --smoke
    python experiments/mmtc_option_b.py --rapp <path>/fyp-5g-network-slicing/rApp/horizon_pretraining

Then mmtc_study.py b-select scores both on the lab val split, picks one and applies the val gate. The real run
refuses to start unless the rule is committed unchanged in the rApp repo. Outputs under runs/MMTC_B/. Resumable:
finished trainings (metrics.json) are skipped. --smoke: 1 epoch, 2 traces, temporary copy, deleted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmtc_option_a import FT_ARGS, TRAIN_ARGS, Driver, environment, git_state, log  # noqa: E402

PEER = Path(__file__).resolve().parents[1]
RULE_REL = "configs/mmtc_option_b_rule.json"
RULE_SHA256 = "4d6aff4b6c4306351d90ab8e8336010a8b15ae9c8bfc835347a3a2268484acac"
DEPLOYED = "E12/predp_final_point_s0"
PRETRAIN = "MMTC_B/mmtc_dl_mean_L60_s0"
MEAN_MAE = ["--target", "mean", "--loss", "quantile", "--quantile", "0.5"]
FINETUNES = {"pre": ("MMTC_B/ft_mmtc_dl_pre", PRETRAIN, []),             # target and loss inherited
             "switch": ("MMTC_B/ft_mmtc_dl_switch", DEPLOYED, MEAN_MAE)}  # retarget the deployed model


class DriverB(Driver):
    def __init__(self, peer: Path, rapp: Path, smoke: bool, device: str | None):
        super().__init__(peer, rapp, smoke, device)
        self.out = peer / "runs" / "MMTC_B"
        self.decision = self.out / "decision"

    def precheck(self) -> None:
        rule = self.rapp / RULE_REL
        if not rule.is_file() or not (self.rapp / "mmtc_study.py").is_file():
            raise SystemExit(f"{self.rapp}: no {RULE_REL}; pull fyp-5g-network-slicing (branch lstm-train)")
        sha = hashlib.sha256(rule.read_bytes()).hexdigest()
        if sha != RULE_SHA256:
            raise SystemExit(f"B rule sha256 {sha[:12]}… != frozen {RULE_SHA256[:12]}…: edited rule or wrong commit")
        g = lambda *a: subprocess.run(["git", *a], cwd=self.rapp, capture_output=True, text=True)  # noqa: E731
        committed = g("ls-files", "--error-unmatch", RULE_REL).returncode == 0 and not g(
            "status", "--porcelain", "--", RULE_REL).stdout.strip()
        if not committed:
            if not self.smoke:
                raise SystemExit("the option B rule is not committed in the rApp repo: commit it first (that freezes it)")
            log("smoke: the B rule is not committed yet (the real run will refuse)")
        for p in ("data/raw_v2/manifest.json", f"runs/{DEPLOYED}/config.json"):
            if not (self.peer / p).is_file():
                raise SystemExit(f"missing {p} in {self.peer}")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_mmtc_study.py"], cwd=self.rapp,
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"rApp tests/test_mmtc_study.py failed:\n{r.stdout[-1500:]}{r.stderr[-500:]}")
        log("pre-checks passed: B rule sha256 matches" + (" and is committed" if committed else "")
            + ", data and deployed DL model present, rApp tests pass")

    def run(self) -> dict:
        self.precheck()
        self.decision.mkdir(parents=True, exist_ok=True)
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")

        log("=== pre-training: DL mMTC, average-demand target, MAE loss, lookback 60, simulator data ===")
        args = list(TRAIN_ARGS)                       # the deployed model's settings, then:
        args[args.index("--target") + 1] = "mean"     # point -> average demand over (t, t+h]
        j = args.index("--loss")
        args[j:j + 2] = ["--loss", "quantile", "--quantile", "0.5"]   # MSE -> MAE
        self.train(PRETRAIN, [*args, "--direction", "dl", "--lookback", "60", "--seed", "0"])

        log("=== stage F: lab fine-tune of both candidates ===")
        data = self.out / "finetune_dataset"
        if not (data / "manifest.json").is_file():
            self.study("export-finetune", "--out", str(data), "--study", "b")
        for cand, (name, base, extra) in FINETUNES.items():
            self.train(name, ["--data", str(data), "--init-from", f"runs/{base}", *FT_ARGS, *extra])
            self.calibrate(name, data)

        log("=== stage V: pick one on the lab val split, val gate ===")
        self.study("b-select", "--peer", str(self.peer), "--data", str(data), "--out-dir", str(self.decision))
        e = json.loads((self.decision / "selection.json").read_text())["directions"]["dl"]
        result = {"schema": "mmtc-option-b-run/1", "rule_sha256": RULE_SHA256, "started_utc": started,
                  "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "smoke": self.smoke,
                  "device": self.device or "train.py default", "peer_git": git_state(self.peer),
                  "rapp_git": git_state(self.rapp), "environment": environment(),
                  "pretrained": f"runs/{PRETRAIN}",
                  "finetuned": {c: {"run": f"runs/{n}", "init_from": f"runs/{b}"} for c, (n, b, _) in FINETUNES.items()},
                  "winner_stage_V": e["winner"], "val_trio_mean_mae": e["trio_mean_mae"],
                  "stage_V_gate": e["stage_V_gate"], "next": e["next"],
                  "selection": "runs/MMTC_B/decision/selection.json", "train_seconds": self.timings}
        (self.out / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
        log(f"DL: stage V winner = {e['winner']}; val trio-mean MAE {e['trio_mean_mae']}")
        log(f"DL: val gate {'PASS' if e['stage_V_gate']['pass'] else 'FAIL'}; next: {e['next']}")
        log(f"summary: {(self.out / 'summary.json').relative_to(self.peer)}")
        return result


def smoke_copy(peer: Path) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="mmtc_option_b_smoke_"))
    for item in ("train.py", "predictor.py", "confidence.py", "models", "prep", "data"):
        (tmp / item).symlink_to(peer / item)
    dst = tmp / "runs" / DEPLOYED
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(peer / "runs" / DEPLOYED)
    return tmp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rapp", type=Path, required=True,
                    help="path to fyp-5g-network-slicing/rApp/horizon_pretraining (branch lstm-train)")
    ap.add_argument("--smoke", action="store_true", help="1-epoch dry run in a temporary copy; nothing is kept")
    ap.add_argument("--device", default=None, help="passed to train.py (default: cuda if available, else cpu)")
    a = ap.parse_args()
    rapp = a.rapp.resolve()
    if not a.smoke:
        DriverB(PEER, rapp, False, a.device).run()
        log("finished. Commit and push runs/MMTC_B/ as MMTC_OPTION_B_HANDOFF.md §5 says.")
        return
    tmp = smoke_copy(PEER)
    log(f"smoke run in {tmp}")
    try:
        DriverB(tmp, rapp, True, a.device).run()
        log("SMOKE OK: pre-training, both fine-tunes and stage V ran end to end. Start the real run (without --smoke).")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)   # removes the symlinks, never their targets


if __name__ == "__main__":
    main()
