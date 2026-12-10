# Final forecast models: average demand, all six series (10 December 2026)

Decision: `fyp-5g-network-slicing/rApp/horizon_pretraining/docs/FINAL_FORECAST_METHOD_DECISION.md`.
Each model forecasts the **average demand over the next h seconds** (h = 1..15; +5, +8 and +12 s are published),
in requested PRBs. Copies of the source runs below (byte-identical models and scalers; sha256 in `manifest.json`).

| Series | Model | Lookback | Inputs | Source run |
|---|---|---|---|---|
| eMBB DL | `embb_dl/model_embb.pt` | 60 s | uni | `runs/TGT/ft_embb_dl_mean_L60` |
| eMBB UL | `embb_ul/model_embb.pt` | 60 s | uni | `runs/TGT/ft_embb_ul_mean_L60` |
| URLLC DL | `urllc_dl/model_urllc.pt` | 180 s | pair | `runs/TGT/ft_urllc_dl_mean_L180` |
| URLLC UL | `urllc_ul/model_urllc.pt` | 60 s | uni | `runs/TGT/ft_urllc_ul_mean_L60` |
| mMTC DL | `mmtc_dl/model_mmtc.pt` | 60 s | uni | `runs/MMTC_B/ft_mmtc_dl_pre` |
| mMTC UL | `mmtc_ul/model_mmtc.pt` | 60 s | uni | `runs/TGT/ft_mmtc_ul_mean_L60` |

Load one with the peer `Predictor`: `Predictor("runs/FINAL_AVG_2026-12-10/<series>")`.
Not yet live: needs the DDQN team's agreement, a live-contract change (target `mean`; lookback 180 for URLLC DL)
and a new registry composed from these folders.
