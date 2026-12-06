# Belief-Question Memory

A memory for a robot that lives for weeks in a changing space and has to answer people's questions
about it at any moment.

The robot stores what it knows as yes/no questions it keeps asking ("Is the headset on the corner
desk?"), each tied to a 3D point in the world. On every camera view, a calibrated typed-question model
(Jev, from TypeSafe) re-answers the beliefs whose points are in view, in one call. A critic keeps an image
only when a belief changes, something new appears, or a person speaks. Memory is organised as
object → category → time, and an answer cites the records it used.

The robot also remembers itself. Every view is logged with its time, its pose and the place it was in.
A place is a label, like the time: Jev checks the current place's statement ("This picture was taken in an
office.") on every view, two confident "no" in a row mean the robot left, and nearby known places are checked
before a new one is named. Movement (standing still, turning, going up or down) is derived from the pose log
when read.

This repository is the code for testing that idea, and the record of what has been tested.

## Status

| Step | What | State |
| --- | --- | --- |
| 0 | Is Jev calibrated on real indoor frames? (`pilot/run.py`) | Done (NYU Depth v2) |
| 0b | One open "anything new here?" question as the critic's novelty check (`pilot/novelty.py`) | Failed; dropped |
| 0c–0e | Probe questions ("A cup is visible", 80 COCO kinds) as the view-finder (`pilot/probe*.py`, `pilot/viewfinder.py`) | Done (COCO, TUM RGB-D); adopted |
| 1 | Writer on real RGB-D walks (`demo/view_anchor.py`) | Done (TUM RGB-D walks) |
| 2 | OC-NaVQA, CODa sequence 0: memory vs. every 32nd frame, 3 runs per arm | Done: null result (memory lost; mostly questions about the robot's own path) |
| 3 | Places as view labels, movement from the pose log, Jev check of images at question time | Built; tested on TUM |
| 4 | Hybrid reader (records + frames) on OC-NaVQA, CODa sequences 3, 4, 6, 16, 21, 22 | Draft preregistration; building |

Results, logs and run outputs (ids, probabilities and logs only, no images) are in the Hugging Face
dataset [Appendix0/belief-question-memory-runs](https://huggingface.co/datasets/Appendix0/belief-question-memory-runs).

## Layout

| Path | What |
| --- | --- |
| `bqm/writer.py` | Writing process per view: visibility check per belief point, one Jev call (beliefs in view + probes), critic, LLM author |
| `bqm/store.py` | The memory: object → category → time in SQLite; the view log (time, pose, place label); timelines, visits, trails and areas derived on read |
| `bqm/movement.py` | The robot's movement from the pose log: positions, standing still, turns, going up or down |
| `bqm/answer.py` | Answer process: find the objects, read the needed categories, check images with Jev, answer with the robot's path and places, citing records |
| `bqm/geometry.py`, `bqm/jev.py`, `bqm/llm.py` | Back-projection and reprojection; Jev client; LLM client |
| `configs/` | Frozen prompts and the probe vocabulary |
| `pilot/` | Step 0 experiments, each with its frozen config |
| `demo/` | The writer on TUM RGB-D walks |
| `eval/oc_navqa/` | OC-NaVQA harness: CODa loader, runner (both arms), scorer; see its README |
| `preregistrations/` | Preregistrations: sequence 0 (sealed, with amendments) and the hybrid-reader study (draft) |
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
