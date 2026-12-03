# Belief-Question Memory: verification runs

Private. A first test of belief-question memory: beliefs stored as typed questions,
re-answered by Jev on every view, with a critic that keeps only views that change or
add to a belief, organised as object → category → time. Each camera-checkable belief has its own 3D point
and is asked only when that point is in view.

- Run outputs: https://huggingface.co/datasets/Appendix0/belief-question-memory-runs

## Layout

| Folder | Step in the blueprint |
| --- | --- |
| `pilot/` | Step 0: Jev calibration (go / no-go); 0b: the critic's novelty question (failed; dropped) |
| `bqm/store.py` | Memory: object → category → time in SQLite; timelines, trails and areas derived on read |
| `bqm/writer.py` | Step 1: visibility check per belief point, Jev, critic, LLM author |
| `bqm/answer.py` | Step 2: find anchors, read the needed categories, compute, answer |
| `demo/` | The writing process on a real RGB-D walk (TUM freiburg1_room) |
| `tests/` | The sketch's worked example replayed through writer and reader (`python -m unittest`) |
| `eval/` | Step 3: scoring and comparison (after the benchmark's format is known) |
| `configs/` | Frozen prompts and thresholds (frozen before the questions are opened) |
| `data/` | Benchmark recordings, local only, never committed |
| `runs/` | Run outputs, local; pushed to the HF dataset, never committed |

## Setup

```sh
cp .env.example .env   # fill in keys; .env is gitignored
```

The benchmark is unreleased and was obtained from its authors. Do not commit it,
upload it, or share it.
