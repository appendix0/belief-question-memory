# Belief-Question Memory: verification runs

Private. A first test of belief-question memory: beliefs stored as typed questions,
re-answered by Jev on every view, with a critic that keeps only views that change or
add to a belief, organised as anchor → category → time.

- Run outputs: https://huggingface.co/datasets/Appendix0/belief-question-memory-runs

## Layout

| Folder | Step in the blueprint |
| --- | --- |
| `pilot/` | Step 0: Jev calibration on benchmark frames (go / no-go) |
| `writer/` | Step 1: visibility check, Jev, critic, LLM author → SQLite + images |
| `answer/` | Step 2: find anchors, read categories, compute, answer |
| `eval/` | Step 3: scoring and comparison |
| `configs/` | Frozen prompts and thresholds (frozen before the questions are opened) |
| `data/` | Benchmark recordings, local only, never committed |
| `runs/` | Run outputs, local; pushed to the HF dataset, never committed |

## Setup

```sh
cp .env.example .env   # fill in keys; .env is gitignored
```

The benchmark is unreleased and was obtained from its authors. Do not commit it,
upload it, or share it.
