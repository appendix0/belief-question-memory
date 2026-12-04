# OC-NaVQA harness

Belief-question memory on OC-NaVQA: questions about a long CODa robot walk (position, time, duration,
yes/no, free text), each asked at a time point and answered from the memory as of that time.

| File | What |
|---|---|
| `coda.py` | CODa sequence → 1 Hz views: ZED left colour (cam3), its depth, camera pose in the `dense_global` world frame |
| `run.py` | Build the memory over the walk, answer each question at its time; writes `runs/oc_navqa/<run_id>/` |
| `score.py` | Score a run directory (DAAAM's per-question errors, plus medians and threshold shares) |
| `primary.py` | The preregistered primary outcome: share correct over non-text questions, a missing answer wrong; mean per arm |
| `questions_0.json`, `oc-navqa_data.csv` | OC-NaVQA annotations, copied unchanged from [MIT-SPARK/DAAAM](https://github.com/MIT-SPARK/DAAAM) `data/` (BSD-3-Clause); derived from ReMEmbR's NaVQA |

## Data (not in git)

- `data/coda/zips/depthonly_0.zip`: CODa sequence 0 RGB-D archive, `https://web.corral.tacc.utexas.edu/texasrobotics/web_CODa/depthonly/0.zip` (13.9 GB).
- `data/coda/0/{poses,timestamps,metadata,calibrations}/`: extracted from `.../web_CODa/sequences/0.zip`.
- CODa: [UT Campus Object Dataset](https://amrl.cs.utexas.edu/coda/), CC BY-NC-SA 4.0 (non-commercial). Frames are never uploaded.

Only sequence 0 of OC-NaVQA's seven has an RGB-D archive; the others ship only as full sequence zips
without the ZED colour frames.

## Run

```
python eval/oc_navqa/run.py --seq 0                                  # full: ~820 views, 30 questions
python eval/oc_navqa/run.py --seq 0 --limit-views 20 --limit-questions 2   # smoke
python eval/oc_navqa/score.py runs/oc_navqa/<run_id>
python eval/oc_navqa/primary.py runs/oc_navqa/<run_a1> <run_a2> ... # preregistered primary outcome (missing = wrong)
```
