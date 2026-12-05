"""mMTC option A: stages S, S2 and F of the frozen rule, in one run (MMTC_OPTION_A_HANDOFF.md).

The rule lives in the rApp repo: fyp-5g-network-slicing/rApp/horizon_pretraining/configs/mmtc_option_a_rule.json
(docs/MMTC_OPTION_A_RULE.md). This driver only trains and calls that repo's mmtc_study.py for every decision, so
the rule is applied by one piece of code on every machine.

    # from the root of this repo (fyp-data-genaration), branch mmtc-option-a
    python experiments/mmtc_option_a.py --rapp <path>/fyp-5g-network-slicing/rApp/horizon_pretraining --smoke
    python experiments/mmtc_option_a.py --rapp <path>/fyp-5g-network-slicing/rApp/horizon_pretraining

Stages:
  S   train mMTC lookback 120 and 180, seed 0, DL and UL (4 runs); mmtc_study.py select picks a winner per direction
  S2  train the winner with seeds 1 and 2 (2 runs per direction with a winner); select again: seed check
  F   only for directions that pass S2: export the lab fine-tune dataset (mmtc_study.py export-finetune), fine-tune
      the seed-0 winner and the lookback-60 control (deployed model), calibrate confidence on the lab val split

Resumable: a run whose runs/<name>/metrics.json exists is not trained again. Every output is under runs/MMTC_A/.
--smoke runs the whole pipeline with 1-epoch models on 2 traces in a temporary copy (symlinks), forcing a winner so
that S2 and F are exercised, then deletes it. Nothing it produces is a result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

PEER = Path(__file__).resolve().parents[1]
RULE_SHA256 = "f481e87c6696e421c91b5ded8e393bf68d0461280fe7fd32ae27081cd01cfca5"
DIRECTIONS = ("dl", "ul")
LOOKBACKS = (120, 180)
SEEDS_S2 = (1, 2)
DEPLOYED = {"dl": "E12/predp_final_point_s0", "ul": "E13/predp_ul_point_s0"}
TRAIN_ARGS = ["--data", "data/raw_v2", "--features", "uni", "--slices", "mmtc", "--model", "predp",
              "--horizon-mode", "all", "--hidden", "64", "--dropout", "0", "--lr", "0.001", "--batch-size", "32",
              "--max-epochs", "200", "--patience", "20", "--median-filter", "0", "--target-mode", "level",
              "--target", "point", "--loss", "mse"]
FT_ARGS = ["--slices", "mmtc", "--lr", "0.0001", "--patience", "10", "--max-epochs", "50", "--seed", "0"]


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def run_name(d: str, L: int, seed: int) -> str:
    return f"MMTC_A/mmtc_{d}_L{L}_s{seed}"


def ft_name(d: str, L: int) -> str:
    return f"MMTC_A/ft_mmtc_{d}_L{L}"


def git_state(path: Path) -> dict:
    def g(*args):
        r = subprocess.run(["git", *args], cwd=path, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    return {"commit": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(g("status", "--porcelain", "--untracked-files=no"))}


def environment() -> dict:
    import torch
    return {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
            "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


class Driver:
    def __init__(self, peer: Path, rapp: Path, smoke: bool, device: str | None):
        self.peer, self.rapp, self.smoke, self.device = peer, rapp, smoke, device
        self.out = peer / "runs" / "MMTC_A"
        self.decision = self.out / "decision"
        self.timings: dict[str, float] = {}

    # -- helpers ---------------------------------------------------------------------------------------------
    def train(self, name: str, args: list[str]) -> None:
        if (self.peer / "runs" / name / "metrics.json").is_file():
            log(f"skip {name} (already trained)")
            return
        extra = ["--max-epochs", "1", "--train-traces", "2"] if self.smoke else []
        if self.device:
            extra += ["--device", self.device]
        cmd = [sys.executable, "-W", "ignore", "train.py", *args, "--run-name", name, *extra]
        logfile = self.peer / "runs" / f"{name}.log"
        logfile.parent.mkdir(parents=True, exist_ok=True)
        log(f"train {name} -> {logfile.relative_to(self.peer)}")
        t0 = time.time()
        with logfile.open("w") as fh:
            fh.write("$ " + " ".join(cmd) + "\n")
            fh.flush()
            rc = subprocess.run(cmd, cwd=self.peer, stdout=fh, stderr=subprocess.STDOUT).returncode
        self.timings[name] = round(time.time() - t0, 1)
        if rc != 0 or not (self.peer / "runs" / name / "metrics.json").is_file():
            raise SystemExit(f"training {name} failed (rc={rc}); see {logfile}")
        log(f"done {name} in {self.timings[name] / 60:.1f} min")

    def study(self, *args: str) -> None:
        cmd = [sys.executable, "-W", "ignore", "mmtc_study.py", *args]
        log("mmtc_study.py " + " ".join(args))
        r = subprocess.run(cmd, cwd=self.rapp, capture_output=True, text=True)
        with (self.decision / "mmtc_study.log").open("a") as fh:
            fh.write(f"$ {' '.join(cmd)}\n{r.stdout}{r.stderr}\n")
        if r.returncode != 0:
            raise SystemExit(f"mmtc_study.py {args[0]} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        print(r.stdout, end="", flush=True)

    def select(self) -> dict:
        self.study("select", "--peer", str(self.peer), "--out-dir", str(self.decision))
        return json.loads((self.decision / "selection.json").read_text())

    # -- checks ----------------------------------------------------------------------------------------------
    def precheck(self) -> None:
        rule = self.rapp / "configs" / "mmtc_option_a_rule.json"
        if not rule.is_file() or not (self.rapp / "mmtc_study.py").is_file():
            raise SystemExit(f"{self.rapp} is not fyp-5g-network-slicing/rApp/horizon_pretraining with the mMTC study "
                             "(pull branch lstm-train)")
        sha = hashlib.sha256(rule.read_bytes()).hexdigest()
        if sha != RULE_SHA256:
            raise SystemExit(f"rule sha256 {sha[:12]}… != frozen {RULE_SHA256[:12]}…: wrong rApp commit or edited rule")
        for p in ("data/raw_v2/manifest.json", f"runs/{DEPLOYED['dl']}/config.json", f"runs/{DEPLOYED['ul']}/config.json"):
            if not (self.peer / p).is_file():
                raise SystemExit(f"missing {p} in {self.peer}")
        if not (self.rapp / "lab" / "finetune_sessions.json").is_file():
            raise SystemExit("rApp lab/finetune_sessions.json missing (lab sessions are needed for stage F)")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_mmtc_study.py"], cwd=self.rapp,
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"rApp tests/test_mmtc_study.py failed:\n{r.stdout[-1500:]}{r.stderr[-500:]}")
        log("pre-checks passed: rule sha256 matches, data and deployed runs present, rApp tests pass")

    # -- stages ----------------------------------------------------------------------------------------------
    def run(self) -> dict:
        self.precheck()
        self.decision.mkdir(parents=True, exist_ok=True)
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")

        log("=== stage S: lookback 120 and 180, seed 0, DL and UL ===")
        for d in DIRECTIONS:
            for L in LOOKBACKS:
                self.train(run_name(d, L, 0), [*TRAIN_ARGS, "--direction", d, "--lookback", str(L), "--seed", "0"])
        sel = self.select()

        winners = {}
        for d in DIRECTIONS:
            w = sel["directions"][d]["winner_lookback_s"]
            if w is None and self.smoke:
                w = LOOKBACKS[0]
                log(f"smoke: no real winner for {d.upper()}; forcing lookback {w} to exercise S2 and F")
            winners[d] = w
            log(f"{d.upper()}: stage S winner = {w}")

        log("=== stage S2: seeds 1 and 2 of each winner ===")
        for d, w in winners.items():
            if w is None:
                log(f"{d.upper()}: no winner, option A fails at stage S for this direction")
                continue
            for seed in SEEDS_S2:
                self.train(run_name(d, w, seed), [*TRAIN_ARGS, "--direction", d, "--lookback", str(w),
                                                  "--seed", str(seed)])
        sel = self.select()

        passed = {}
        for d in DIRECTIONS:
            s2 = sel["directions"][d].get("stage_S2", {}).get("status")
            ok = s2 == "pass" or (self.smoke and winners[d] is not None)
            passed[d] = winners[d] if ok else None
            log(f"{d.upper()}: {sel['directions'][d]['option_a']}" + (" (smoke: continuing anyway)" if self.smoke and s2 != "pass" else ""))

        result = {"schema": "mmtc-option-a-run/1", "rule_sha256": RULE_SHA256, "started_utc": started,
                  "smoke": self.smoke, "peer_git": git_state(self.peer), "rapp_git": git_state(self.rapp),
                  "environment": environment(), "selection": "runs/MMTC_A/decision/selection.json",
                  "winners_stage_S": winners, "passed_stage_S2": passed, "finetuned": {}}

        if any(passed.values()):
            log("=== stage F: lab fine-tuning (winner and lookback-60 control) ===")
            data = self.out / "finetune_dataset"
            if not (data / "manifest.json").is_file():
                self.study("export-finetune", "--out", str(data))
            for d, w in passed.items():
                if w is None:
                    continue
                for L, base in ((w, run_name(d, w, 0)), (60, DEPLOYED[d])):
                    name = ft_name(d, L)
                    self.train(name, ["--data", str(data), "--init-from", f"runs/{base}", *FT_ARGS])
                    self.calibrate(name, data)
                    result["finetuned"][f"{d}_L{L}"] = {"run": f"runs/{name}", "init_from": f"runs/{base}",
                                                        "role": "candidate" if L == w else "control (report only)"}
        else:
            log("no direction passed stage S2: option A fails; nothing to fine-tune (go to option B)")

        result["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        result["train_seconds"] = self.timings
        (self.out / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
        log(f"summary: {(self.out / 'summary.json').relative_to(self.peer)}")
        return result

    def calibrate(self, name: str, data: Path) -> None:
        run = self.peer / "runs" / name
        if (run / "confidence.json").is_file() and not self.smoke:
            log(f"skip confidence for {name} (already calibrated)")
            return
        code = ("import sys; sys.path.insert(0, '.'); from confidence import calibrate_run; "
                f"calibrate_run({str(run)!r}, data={str(data)!r}, quiet=True)")
        r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=self.peer, capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"confidence calibration of {name} failed:\n{r.stderr[-1500:]}")
        log(f"confidence calibrated for {name} on the lab val split")


def smoke_copy(peer: Path) -> Path:
    """Temporary peer root: code, data and the deployed runs as symlinks, an empty runs/ of its own."""
    tmp = Path(tempfile.mkdtemp(prefix="mmtc_option_a_smoke_"))
    for item in ("train.py", "predictor.py", "confidence.py", "models", "prep", "data"):
        (tmp / item).symlink_to(peer / item)
    for d, run in DEPLOYED.items():
        dst = tmp / "runs" / run
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(peer / "runs" / run)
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
        Driver(PEER, rapp, False, a.device).run()
        log("finished. Push the outputs listed in MMTC_OPTION_A_HANDOFF.md §5.")
        return
    tmp = smoke_copy(PEER)
    log(f"smoke run in {tmp}")
    try:
        Driver(tmp, rapp, True, a.device).run()
        log("SMOKE OK: S, S2 and F ran end to end. Start the real run (without --smoke).")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)   # removes the symlinks, never their targets


if __name__ == "__main__":
    main()
