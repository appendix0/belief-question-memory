# Preregistration (DRAFT, NOT SEALED): hybrid reader over belief-question memory on OC-NaVQA, six CODa sequences

- **Style:** agent (local adaptation; the git commit is the timestamp authority)
- **Version:** v1, 2026-12-06. Built (place labels, movement, thumbnails, Jev scan, hybrid reader, LiDAR-depth
  loader), code-reviewed (10 findings fixed), Step 0 run (§14), every open item resolved. Order from here:
  seal → /preflight → campaign.
- **Author:** Roy (study owner); drafted by Claude Code. Roy's decisions of 2026-12-06: arms = hybrid,
  records-only, every-32-s frames; frame search = Jev scan; thumbnails every 4 s; data = OC-NaVQA on CODa
  sequences 3, 4, 6, 16, 21, 22 with depth from the LiDAR; ablations are a later, separate study.
- **Supersedes nothing.** Follows `2026-12-04_oc-navqa-seq0.md` (sequence 0, null result), whose sequence is
  excluded here because its outcomes were inspected.

## 1. Question — SHOULD

Does a reader that can use both the description memory (belief timelines, events, place labels, the robot's
path) and the frame memory (kept frames and 4-s thumbnails, searched by Jev) answer OC-NaVQA questions more
often correctly than the same memory read once through its records, and than a reader shown a frame every 32 s?

## 2. Hypotheses — MUST

- **H1 (primary):** the hybrid arm's mean share correct over 3 runs is higher than the records-only arm's.
- **H2 (secondary):** the hybrid arm's mean share correct is higher than the every-32-s arm's.
- **H3 (descriptive):** image storage per hour of the memory (full frames + thumbnails) is reported.

## 3. Model identity — MUST

| Role | Model id | Snapshot |
|---|---|---|
| Jev: per-view beliefs, probes, place statement; question-time check; frame scan | `jev-latest` (TypeSafe System One) | each run records the version Jev reports (last seen `jev-1.14.0`) |
| Author (writer) | `gpt-5.6-luna` | `model` field of every response recorded |
| Reader, all arms | `gpt-5.6-luna` | as above |
| Text judge (secondary metric only) | `gpt-5-mini`, DAAAM's judge prompt | the model each response reports is recorded in scores.json (`judge_models_reported`) |

## 4. Decoding settings and tools — MUST

- LLM calls: chat completions, `response_format: json_object`; temperature, top_p, max_tokens unset
  (provider defaults); reasoning effort not set (the provider's default, the same for every reader and the author); unseeded; up to 4 retries on
  429/5xx/network errors.
- Jev: calibrated yes/no (`noul`) questions only.
- **Hybrid reader tools** (JSON tool calls, no code execution), all refusing anything recorded after t_q:
  `books`/`read` (records), `places`, `path`, `where` (place and movement logs), `frames` (by time, place,
  event, book), `scan` (Jev over frames and thumbnails), `look` (images, small/large/crop), `point`
  (pixel → 3D, full frames only), `answer`.
- **Budget per question:** 6 rounds, 20 small + 6 large images, 4 scans (Roy, 2026-12-06). A question that
  hits the budget answers with what it has.
- **Records-only arm:** bqm/answer.py one-shot answerer with the robot path and places, question-time Jev
  check on, up to 6 images.
- **Every-32-s arm:** eval/oc_navqa/frames.py (one call, the frame at each multiple of 32 s up to t_q).

## 5. Prompt provenance — MUST

- Frozen before Step 0 ends: `configs/author_prompt.md`, `configs/answer_prompt.md`,
  `configs/frames_answer_prompt.md`, `configs/probe_kinds.json`, `configs/hybrid_prompt.md`, and the
  answer-format strings in `eval/oc_navqa/run.py` (`FORMAT`).
- History since the sequence-0 seal (TUM walks and scripted tests only, never these sequences): author prompt —
  places section added, place statements shortened after the TUM long_office smoke (long statements gave
  unsure answers), identity checks no longer scored; answer prompt — robot path, places and image checks
  described; router — `look_for` added and its wording tightened.
- Hybrid prompt (`configs/hybrid_prompt.md`) and reader (`bqm/hybrid.py`), developed 2026-12-06 on a writer
  smoke of the first 40 views of sequence 3 with three questions of my own (never OC-NaVQA questions):
  v1 (no "JSON" word: the API refused json mode) → v2 answered without searching → v3 adds a memory overview
  in round 1 and "never say the memory does not settle it before searching" → v4 shows rounds left and "look
  at candidates before answering; point into a full frame for positions" (still answered without looking) →
  code guard: an answer after scan/frames with no image looked at, or with no value, goes back once per
  question → records show each belief's 3D point ("about the point (x, y, z)"), for both readers. Further
  variants before the seal are listed here.

## 6. Pilot history — MUST

| Pilot | N | On these sequences? | Outcomes inspected |
|---|---|---|---|
| Step 0 Jev calibration, NYU Depth v2 | 150 images, 895 answers | no | yes |
| 0c/0d/0e probe view-finder (NYU, TUM, COCO) | 98 + 300 images, TUM streams | no | yes |
| Writer walks on TUM v1–v4 | 45 and 84 views | no | yes |
| OC-NaVQA sequence 0 campaign (preregistered, 6 runs) | 30 questions × 6 | no (sequence 0) | yes, null result |
| Place/movement smokes, TUM long_office (3 runs) | 84 views each, 2 live questions | no | yes |
| Other memory systems' published OC-NaVQA results | aggregate scores over all 7 sequences; per-question rows read for sequence 0 only | aggregate only | aggregate scores seen; no per-question outcome of sequences 3–22 read |
| CODa sequence 3 zip listing | file list only | yes | no images, no questions answered |
| Loader check, sequence 3 | question positions vs poses (median 0.14 m, max 2.4 m); one depth overlay looked at | yes | geometry only, no answer |
| Hybrid development smoke, sequence 3 | writer on the first 40 views; 3 questions of my own (where was I, bicycles, door colour) | yes (first 40 s of frames) | yes, my questions only; no OC-NaVQA question read or answered |

## 7. Condition grid — MUST

Per run r = 1..3, per sequence:
1. Build the memory once over the walk at 1 Hz (writer with places, movement, thumbnails every 4 s).
2. **Records-only:** answer every question with bqm/answer.py on that memory.
3. **Hybrid:** answer every question with the hybrid reader on the same memory (paired with 2).
4. **Every-32-s:** answer every question from the frame at each multiple of 32 s (no memory).

## 8. Task set — MUST

OC-NaVQA, CODa sequences 3, 4, 6, 16, 21, 22: 30 questions each (`questions/<seq>/human_qa_fullseq_v2_seconds.json`
and the current corrected `oc-navqa_data.csv` from MIT-SPARK/DAAAM `data/`, pinned by sha256 at seal).
Frames: the rectified left camera (`2d_rect/cam0`), one per second (the first frame at or after each second).
Depth: the LiDAR scan (`3d_comp/os1`) nearest in time, projected into cam0 with CODa's `calib_os1_to_cam0`,
holes filled with the smallest depth within 3 px (`coda_rect.fill`, the OS1-128 beams fall about 5 px apart in
cam0); thumbnails are 320 px on their short side (Jev refuses images whose short side is under about 300 px).
Poses: `dense_global`, as DAAAM evaluates. Fetched by HTTP range from the CODa server; frames are never uploaded.

## 9. Referee protocol — MUST

Deterministic scorer `eval/oc_navqa/score.py` (DAAAM's per-question errors) and `eval/oc_navqa/primary.py`.
Text answers judged for the secondary metric only. The scorer never sees the arm. No human labels.

## 10. Stopping rule — MUST

3 full runs, every arm, every sequence, every question; no early stop; every run reported.

## 11. Primary outcome — MUST

**Share correct over the non-text questions** of the six sequences, pooled: position within 15 m of the
ground truth, time or duration within 2 min, yes/no exact; a missing answer is wrong (`primary.py`, as in the
sequence-0 study). Estimator: per arm, the mean over its 3 runs of the per-run pooled share. H1 holds if the
hybrid's mean > records-only's mean (Roy, 2026-12-06, the same kind of rule as the sequence-0 study). The paired
per-question bootstrap 95% CI of the difference is reported beside it but is not part of the decision. Per-run, per-sequence, per-type and per-question outcomes are reported.

Secondary (reported, not tested): DAAAM's mean and median errors; judged text accuracy; rounds, tool calls,
images, scans, tokens, cost and seconds per question; storage per hour; which questions the hybrid answered
from records, frames, or both.

## 12. What a null means — MUST

(Approved by Roy, 2026-12-06.) If the hybrid does not beat records-only: "Letting the reader open and search
frames did not add accuracy over reading the verified records once, on these six outdoor walks. We report, per
question type, whether the frame tools were used and whether a kept frame or thumbnail held the answer, and do
not tune on these sequences."

## 13. Exclusions — MUST

- No question is excluded. An answer whose call raises an error is kept and scored as missing.
- A run that crashes before all answers are written is restarted with a new run id; the crashed run is kept,
  listed, never pooled.
- Every view the loader yields is used. cam0 and the LiDAR share CODa's frame index, so no time pairing is
  needed; a selected frame whose image or depth file is missing is skipped (manifest: `selected_frames` vs
  `views`). All six sequences were fetched completely (9,069 views).

## 14. Step 0 — Jev scan pilot (before the seal)

Goal: measure whether a Jev scan finds the frames that show a named thing, on these walks, without answering
any OC-NaVQA question. Ground truth: CODa's 3D object labels (`3d_bbox/os1`), projected into cam0 to mark the
frames where each labelled object is in view and within 15 m. For 20 objects (up to 2 per class, from the 10
most frequent labelled object classes, terrain and vegetation excluded), scan every kept frame and thumbnail
with "This picture shows <class>."
Measures: share of in-view stretches with at least one frame at p ≥ 0.85 (recall), frames at p ≥ 0.85
outside every stretch per scan (false hits), cost and seconds per scan. Go if recall ≥ 0.7 and ≤ 3 false hits
per scan (Roy, 2026-12-06).

**Step 0 result (run 2026-12-06, before the seal; `runs/scan_pilot/results.json`).** CODa labels only about two
~25-s windows per sequence (none for 21 and 22), so the pilot scored by class over the labelled 1 Hz frames of
sequences 3, 4, 6 and 16 (722 frames, 10 classes, full frame and thumbnail, 13,070 Jev checks, `jev-1.14.0`).
Per-stretch recall 0.646 (full) and 0.533 (thumbnail); false hits per 400-frame scan 7.6 and 4.8. **The gate
was missed.** In 9 sampled false hits the object was visible but unlabelled (poles, parked cars, bins), so the
false-hit figure overstates Jev's errors; the recall shortfall is real and concentrated on small or distant
things (emergency phone 2/9 stretches, railing 5/21, traffic sign 15/34), worse on thumbnails.
**Roy's decision (2026-12-06): go anyway.** The scan stays one of the hybrid's tools, unchanged; this shortfall
is a known limit of the study: a frame the scan misses can still be reached by time, place or an
object's book, and the reader looks at the scan's best hits itself. No reader prompt is tuned on this pilot; it uses sequence 3, which stays in the
task set (the pilot reads no question or answer).

## 15. Sealed file set (declared; hashed at seal)

`bqm/answer.py bqm/geometry.py bqm/jev.py bqm/llm.py bqm/movement.py bqm/store.py bqm/writer.py`, `bqm/hybrid.py bqm/scan.py`, `configs/author_prompt.md configs/answer_prompt.md configs/frames_answer_prompt.md
configs/probe_kinds.json configs/hybrid_prompt.md`, `eval/oc_navqa/{coda.py, coda_rect.py, frames.py, run.py,
score.py, primary.py}`,
and the question files.

## 16. Later (not in this study)

Ablations: frames-only reader; thumbnails off; Jev check off; places off; movement off; Jev scan vs author captions.
