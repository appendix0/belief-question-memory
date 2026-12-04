# Belief-Question Memory

A memory for a robot that lives for weeks in a changing space and has to answer people's questions
about it at any moment.

The robot stores what it knows as yes/no questions it keeps asking ("Is the headset on the corner
desk?"), each tied to a 3D point in the world. On every camera view, a calibrated typed-question model
(Jev, from TypeSafe) re-answers the beliefs whose points are in view, in one call. A critic keeps an image
only when a belief changes, something new appears, or a person speaks. Memory is organised as
object → category → time, and an answer cites the records it used.

This repository is the code for testing that idea, and the record of what has been tested.

## Status

| Step | What | State |
| --- | --- | --- |
| 0 | Is Jev calibrated on real indoor frames? (`pilot/run.py`) | Done (NYU Depth v2) |
| 0b | One open "anything new here?" question as the critic's novelty check (`pilot/novelty.py`) | Failed; dropped |
| 0c–0e | Probe questions ("A cup is visible", 80 COCO kinds) as the view-finder (`pilot/probe*.py`, `pilot/viewfinder.py`) | Done (COCO, TUM RGB-D); adopted |
| 1 | Writer on real RGB-D walks (`demo/view_anchor.py`) | Done (TUM RGB-D walks) |
| 2 | OC-NaVQA, CODa sequence 0: memory vs. every 32nd frame, 3 runs per arm | Preregistered; not yet run |

Results, logs and run outputs (ids, probabilities and logs only, no images) are in the Hugging Face
dataset [Appendix0/belief-question-memory-runs](https://huggingface.co/datasets/Appendix0/belief-question-memory-runs).

## Layout

| Path | What |
| --- | --- |
| `bqm/writer.py` | Writing process per view: visibility check per belief point, one Jev call (beliefs in view + probes), critic, LLM author |
| `bqm/store.py` | The memory: object → category → time in SQLite; timelines, trails and areas derived on read |
| `bqm/answer.py` | Answer process: find the objects, read the needed categories, compute, answer with citations |
| `bqm/geometry.py`, `bqm/jev.py`, `bqm/llm.py` | Back-projection and reprojection; Jev client; LLM client |
| `configs/` | Frozen prompts and the probe vocabulary |
| `pilot/` | Step 0 experiments, each with its frozen config |
| `demo/` | The writer on TUM RGB-D walks |
| `eval/oc_navqa/` | OC-NaVQA harness: CODa loader, runner (both arms), scorer; see its README |
| `preregistrations/` | Sealed preregistration for the OC-NaVQA runs, with its amendments |
| `tests/` | Worked example, review regressions, harness checks (`python -m unittest discover -s tests`) |
| `HISTORY_REWRITE.md` | Old → new commit ids after two history rewrites before publication |

## Setup

```sh
pip install -r requirements.txt
cp .env.example .env   # TYPESAFE_API_KEY (Jev), OPENAI_API_KEY (author, answerer, judge); .env is gitignored
```

Datasets are downloaded into `data/` and never committed or uploaded: CODa (CC BY-NC-SA 4.0), TUM RGB-D,
NYU Depth v2 and COCO images stay local. OC-NaVQA questions are copied from
[MIT-SPARK/DAAAM](https://github.com/MIT-SPARK/DAAAM) (BSD-3-Clause).
