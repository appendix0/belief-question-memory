# Belief-Question Memory: verification runs

Private. A first test of belief-question memory: beliefs stored as typed questions,
re-answered by Jev on every view, with a critic that keeps only views that change or
add to a belief, organised as anchor → category → time.

- Run outputs: https://huggingface.co/datasets/Appendix0/belief-question-memory-runs

## Layout

| Folder | Step in the blueprint |
| --- | --- |
| `pilot/` | Step 0: Jev calibration (go / no-go); 0b: the critic's novelty question |
| `bqm/store.py` | Memory: anchor → category → time in SQLite; timelines and trails derived on read |
| `bqm/writer.py` | Step 1: visibility check, Jev, critic, LLM author |
| `bqm/answer.py` | Step 2: find anchors, read the needed categories, compute, answer |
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
