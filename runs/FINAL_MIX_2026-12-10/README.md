# Mixed configuration: peak for eMBB, average for the rest (10 December 2026)

An alternative to `../FINAL_AVG_2026-12-10/` for analysis. eMBB DL and UL forecast the **peak** demand over the
next h seconds (max of t+1..t+h); the other four series forecast the **average** demand over the next h seconds
(the same files as the final average models). +5, +8 and +12 s are published. Byte-identical copies of the source
runs; sha256 in `manifest.json`.

Unseen gain: 6 lab sessions of 10 Dec, each model against persistence of its own quantity. A peak gain is measured
against the peak truth, an average gain against the average truth, so the two kinds are not directly comparable.

| Series | Form | Model | Lookback | Unseen gain +5/+8/+12 s | Source run |
|---|---|---|---|---|---|
| eMBB DL | peak | `embb_dl/model_embb.pt` | 60 s | +0.12 / +0.14 / +0.16 | `runs/PK/ft_embb_dl_max_L60` |
| eMBB UL | peak | `embb_ul/model_embb.pt` | 60 s | +0.10 / +0.13 / +0.16 | `runs/PK/ft_embb_ul_max_L60` |
| URLLC DL | average | `urllc_dl/model_urllc.pt` | 180 s | +0.12 / +0.36 / +0.53 | `runs/TGT/ft_urllc_dl_mean_L180` |
| URLLC UL | average | `urllc_ul/model_urllc.pt` | 60 s | +0.06 / +0.27 / +0.45 | `runs/TGT/ft_urllc_ul_mean_L60` |
| mMTC DL | average | `mmtc_dl/model_mmtc.pt` | 60 s | +0.34 / +0.41 / +0.46 | `runs/MMTC_B/ft_mmtc_dl_pre` |
| mMTC UL | average | `mmtc_ul/model_mmtc.pt` | 60 s | +0.25 / +0.31 / +0.44 | `runs/TGT/ft_mmtc_ul_mean_L60` |

Replay on the dashboard: `fyp-5g-network-slicing/rApp/horizon_pretraining/run_replay_dashboard.sh` with
`REGISTRY=configs/peer_model_registry_final_mix.json`. Not a deployment decision (that is the average models).
