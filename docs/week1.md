# Week 1: what is here and what is left

Built and tested on synthetic data (no torch, no checkpoints, no SoccerNet data
were available where this was written). 11 tests pass: `python -m pytest -q tests`.

## What is done
| File | Purpose |
|---|---|
| `tools/inspect_checkpoint.py` | Prints keys, shapes, parameter count, class-output size (12/13 or 17/18), team/displacement keys. `compare_with_model()` lists missing/unexpected/shape-mismatched keys against the rebuilt model. |
| `src/predictions.py` | The predictions JSON format, validation, and export to SoccerNet `results_spotting.json` entries. |
| `src/postprocess.py` | Per-class peak picking + NMS: scores `[T, C]` -> events. |
| `src/infer_pipeline.py` | Video -> frames (streamed) -> overlapping windows -> averaged scores -> events JSON. The model plugs in as `predict(clip[T,H,W,3]) -> [T,C]`. `--dummy` uses a stand-in. |
| `data/class_*.txt` | Class order, identical to the T-DEED `class.txt` files (checked). |

## Member 2 (model): still to do
Needs the real checkpoints and torch (not available when this was written).
1. Run `inspect_checkpoint.py` on all 5 `.pt` files, with `--out` and `--keys`. Save the outputs in the repo (small text). Work out which file is which: check last-layer size and parameter count against `rny002_gsf` vs `rny008_gsf`.
2. Clone the original T-DEED repo **outside** our repo. Use it only as the reference.
3. Rebuild the model for `SoccerNetBall_challenge1` (`rny002_gsf`, `ed_sgp_mixer`, n_layers 2, sgp_ks 9, sgp_r 4, clip_len 100). Use `compare_with_model()` until nothing differs, then `load_state_dict(strict=True)`.
4. Equivalence test: same random clip through reference and rebuild; outputs should match (allclose). Put it in `tests/`.
5. Write `predict(clip)` for the model (check the original inference code for the exact preprocessing: normalisation, channel order, input size) and pass it to `run_video`.
6. Day-4 decision: if the rebuild is not matching, copy the model files with attribution (check the license first).
7. Measure the pretrained SNBAS model at 224p vs a higher resolution: it was trained at 796x448.

## Member 3 (inference/integration): still to do
1. Agree the Phase 1 interface: per-frame ball position, player positions, team id, same frame indexing (25 fps, zero-based). Write it in `docs/phase1_interface.md`.
2. Write `assign_team(event, tracking) -> "home"/"away"/None` (nearest player to the ball at the event frame), tested on a hand-made example. Fill `Event.team` with it after `run_video`.
3. Visualization: overlay event labels on the video around each event frame.
4. Tune `threshold` and `nms_window` on the validation games once the model works (not on test).
5. Real input check: run `run_video` on one real SoccerNet half at 224p and look at the timing and memory.

## Known gaps / assumptions
- Windows average where they overlap; edge frames of a window may be less reliable. If the real model shows edge artefacts, trim a few frames at each window edge.
- `nms_window=10` frames is a placeholder, not a tuned value.
- The SoccerNet export format is written from memory; check it once with the official evaluator.
