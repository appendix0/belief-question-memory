# Preregistration: belief-question memory on OC-NaVQA, CODa sequence 0

- **Style:** agent (local adaptation; git commit is the timestamp authority)
- **Version:** v1, 2026-12-04. Decisions in §2, §6, §8–§11 and §14 were made by Roy on 2026-12-04 before any OC-NaVQA run.
- **Author:** Roy (study owner); drafted by Claude Code
- **Source spec:** the sketch "Belief-Question Memory" (rev 102, kept privately), sections 4 and 6; harness `eval/oc_navqa/README.md` (commits 559b785, 59f5180, 707f7af)
- **Data status:** no OC-NaVQA run of any kind exists (`runs/oc_navqa/` is empty). No OC-NaVQA outcome has been seen.

## 1. Question — SHOULD

Does a memory that stores yes/no belief-questions tied to 3D points, re-answered by Jev on every view and
keeping images only when its critic says so, answer OC-NaVQA questions about a long robot walk
(position, time, duration, yes/no, free text) at least as accurately as the same answering model given every 32nd second of the walk, while keeping
a fraction of the frames?

## 2. Model identity — MUST

| Role | Model id | Snapshot |
|---|---|---|
| Jev verifier and probe view-finder (`bqm/jev.py`) | `jev-latest` (TypeSafe System One API) | Alias; every run's `manifest.json` records the model/version each Jev response reports (`models_reported.jev`; "unreported" if the API gives none) |
| LLM author (`configs/author_prompt.md`) | `gpt-5.6-luna` (OpenAI-compatible endpoint) | Alias; the `model` field of every response is recorded (`models_reported.author`) |
| Answerer, both arms (`configs/answer_prompt.md`, `configs/frames_answer_prompt.md`) | `gpt-5.6-luna` | as above (`models_reported.answer`) |
| Text-answer judge (secondary metric, §8) | `gpt-5-mini`, DAAAM's judge prompt | resolved model not recorded by `score.py`; the judge affects only the secondary text metric |

A run whose reported snapshot differs from the other runs' is still reported; the difference is stated beside it.

## 3. Decoding settings and tools — MUST

- LLM calls (`bqm/llm.py`): chat completions with `response_format: json_object`; temperature, top_p and max_tokens are not set (provider defaults); unseeded. Up to 4 retries on HTTP 429/500/502/503 and network errors.
- Jev calls: calibrated yes/no (`noul`) questions only; no decoding parameters.
- Tools: none. The answerer makes one call, plus at most one more with kept observations when the first reply says `not_covered` (sketch 4.3 step 4). No agent loop.

## 4. Prompt provenance — MUST

- Frozen prompt files: `configs/author_prompt.md`, `configs/answer_prompt.md`, `configs/probe_kinds.json` (template "A {name} is visible in this image." + the 80 COCO kinds), and the five answer-format strings in `eval/oc_navqa/run.py` (`FORMAT`). Hashes are in the seal.
- Author prompt history (all on TUM RGB-D, never on OC-NaVQA): 40a2584 probes, 113ced8 side-independent and one-object beliefs, 6fd965f no viewpoint-relative words, 2e3a08d two same-kind objects are two objects. Each change answered a failure seen in TUM walk logs (false events, merged anchors); no change was chosen by a QA score.
- Answer prompt: unchanged since d95e9f9 (the not-covered fallback); never scored on any benchmark.
- `FORMAT` strings: written for this harness, one version, never run.
- `configs/frames_answer_prompt.md` (arm B): written for this harness, one version, never run; mirrors `answer_prompt.md` with frames in place of memory records.
- Writer settings are the TUM defaults as committed (`bqm/writer.py` `Config`: yes 0.85, no 0.15, safety net 60 s, max range 6 m, occlusion 0.05 + 0.10 m, edge 16 px, dismiss 2 m, split 0.6 m). Not tuned for outdoor scenes; kept on purpose so the test is of the system as built.

## 5. Pilot history — MUST

| Pilot | N | On OC-NaVQA? | Outcomes inspected |
|---|---|---|---|
| Step 0 Jev calibration, NYU Depth v2 | 150 images, 895 answers | no | yes |
| 0c/0d probe pilots (NYU, TUM) | 98 images; 3 TUM streams | no | yes |
| 0e view-finder evaluation (COCO val) | 300 images, 24,000 probes | no | yes |
| Writer walks on TUM freiburg1_room and freiburg3_long_office, v1 to v4 | 45 and 84 views each | no | yes (anchors, events, spreads) |
| Harness checks on CODa sequence 0 | ground-truth positions projected into 8 frames; pose vs question positions for 30 questions | data only, no answers | yes (geometry only; no model call, no answer, no score) |

## 6. Condition grid — MUST

- **Arm A (system):** belief-question memory as committed: writer over all 773 views at 1 Hz, answerer at each question's time.
- **Arm B (comparison):** no memory. The same answering model (`gpt-5.6-luna`) gets the view recorded at the first moment ≥ each multiple of 32 s up to the question time (at most 26 frames), each with its time and the robot's position, prompt `configs/frames_answer_prompt.md`, and the same answer-format strings. It points at a pixel for position questions; the pixel is lifted with that frame's depth and pose (`eval/oc_navqa/frames.py`). `run.py --arm frames`.

## 7. Task set — MUST

OC-NaVQA, CODa sequence 0, all 30 questions (`eval/oc_navqa/questions_0.json`, current corrected
annotations `eval/oc_navqa/oc-navqa_data.csv`, both from MIT-SPARK/DAAAM `data/`, pinned by hash in the
seal): 12 position, 7 time, 2 duration, 4 binary, 5 text. Views: 773 (CODa `depthonly/0.zip`,
12,871,520,832 bytes, every RGB frame at ≥ 1 s spacing with a depth frame within 50 ms).

## 8. Referee protocol — MUST

- Deterministic scorer `eval/oc_navqa/score.py`, porting DAAAM `scripts/eval_navqa.py` `evaluate_output`: position error (m, missing answer = [0, 0, 0]); time error |gt minutes ago − (t_q − predicted s)/60|; duration error |gt min − predicted s/60|; binary exact yes/no.
- Text answers: judged for the secondary metric only, with DAAAM's judge prompt and `gpt-5-mini`, one verdict per answer (`score.py --judge-text`). Text is not part of the primary outcome.
- No human labels, so no blinding question arises; the scorer never sees the arm.

## 9. Stopping rule — MUST

3 full runs per arm (6 runs), no early stop, every run reported. The models are unseeded, so runs differ only by sampling.

## 10. Primary outcome — MUST

**Share correct over the 25 non-text questions**: a position answer is correct within 15 m of the ground truth (a missing answer is wrong), a time or duration answer within 2 min, a yes/no answer by exact match. Estimator: for each arm, the mean over its 3 runs of the per-run share; reported with the per-run shares and the per-question outcomes. Decision: arm A "matches or beats" arm B if its mean share is ≥ arm B's. With 25 questions one question is 4 points; the per-run shares are reported so the spread is visible.

Secondary (reported, not tested): every other scorer metric, share of views kept, author calls, Jev and LLM tokens per question, cost per robot-hour.

## 11. What a null means — MUST

If arm A does not match or beat arm B on the primary outcome: "With 30 questions on one outdoor sequence, a null does not show the belief layer is useless; it shows that, as built and tuned on indoor TUM walks, it does not carry over to an outdoor walk with depth capped at 10 m and objects outside the probe vocabulary. We then report which question types failed and whether the failing questions had any belief, kept image or point near the answer, and do not tune on this sequence."

## 12. Exclusions — MUST

- No question is excluded. A question whose answer call raises an error is kept and scored as missing (`run.py` records the error; `score.py` scores the missing answer as DAAAM does).
- A run that crashes before writing `answers.jsonl` is restarted from scratch with a new run id; the crashed run's directory is kept and listed in the report, never pooled.
- Views are taken as the loader yields them (773); none are dropped by hand.

## 13. Known limits, stated before any run — SHOULD

- One sequence, 30 questions: wide uncertainty; a first test, not a benchmark result.
- ZED depth stops at 9.999 m and is missing in most outdoor pixels (72.5% zero in a sample frame), so distant objects get no 3D point.
- Many asked objects (statue, recycling bin, police call pole, elevator) are not among the 80 probe kinds; only the 60 s safety net can write them.
- The memory has no place anchors; "in the building" questions depend on the pose log and kept images.
- The occlusion tolerance (0.15 m) was tuned indoors; ZED stereo noise outdoors at 5 m may exceed it, so some visible beliefs may be skipped.
- CODa cam3 intrinsics are used as CODa's own devkit uses them (cy = 360.6 on a 540-px-high image; skew −9.1 ignored); ground-truth positions project onto the right objects within about 0.5 m.

## 14. Order and gates

- Code review (`/code-review medium`, 9d40d1c..59f5180 on `eval/oc_navqa`, `bqm`, `configs`), 2026-12-04: 10 findings. Fixed in 707f7af (Roy's decision): event look-ahead (events now listed at the confirming view), coverage by far same-kind points, the no-point anchor loop, null probe answers, the sampler, a false comment. Kept as built: occlusion tolerance 0.15 m (Roy's decision; risk in §13). Deferred: pending changes never re-seen (no OC-NaVQA question asks about a change). Skipped: old database schema. Rejected after checking: "clock off by 1.55 s" (our clock is DAAAM's START_TIMES; the positions stated in the questions fit it within 0.19 m and miss by 1.4 m on the other clock). 46 tests pass.
- After the seal: `/preflight`, including a smoke run (20 views, 2 questions) scored end to end, then the campaign.

## Sealed file set (declared)

```
bqm/answer.py  bqm/geometry.py  bqm/jev.py  bqm/llm.py  bqm/store.py  bqm/writer.py
configs/author_prompt.md  configs/answer_prompt.md  configs/frames_answer_prompt.md  configs/probe_kinds.json
eval/oc_navqa/coda.py  eval/oc_navqa/frames.py  eval/oc_navqa/run.py  eval/oc_navqa/score.py
eval/oc_navqa/questions_0.json  eval/oc_navqa/oc-navqa_data.csv
```

## SEAL
preregistration_sha256: 8bc4379950470da9945efc0e0fac3b8f67aa94fa5016aea53e11e9995c162f1f
sealed_file_set:
  - path: bqm/answer.py    sha256: 73f6a9f2b418e3bfa195ace2527b322d10c6c240567691a31a31cf4bd8f4ccd2
  - path: bqm/geometry.py    sha256: 4660fd9a77bb36116095c7f8a8d501b08cfe4f9d7e500c5184d0446f57adfe9e
  - path: bqm/jev.py    sha256: 5776d2a057c0e5257d96dbe01ae1812c0c886bbe6e611f99c689ba683413d248
  - path: bqm/llm.py    sha256: 2972ca82feba11a538cb72f3ff1ae608883900173355cb4a059b3c3125b0d641
  - path: bqm/store.py    sha256: 05052fe4a3b3013703cd4f75a73d1d3f1727a6e80155724a69dcd2a0e343fc43
  - path: bqm/writer.py    sha256: 634e757b050db821f960dbbe93333681a6945ab12d95e199a820b017d39a48e0
  - path: configs/author_prompt.md    sha256: 347fe9dc4f77b8f6134599d6c44a105ba25ab0b00d026f43d61880130bba82ea
  - path: configs/answer_prompt.md    sha256: e5c80a95e6f02d00ac360ebc9ea5ae75ef86464985c98da97d71d1f3aa8184f2
  - path: configs/frames_answer_prompt.md    sha256: b5db3be64ead4bee22aa09f11950ec88fc50ab269aeeaf785e0127a7b53415b9
  - path: configs/probe_kinds.json    sha256: b8b5e3f6f163b40bafd5f8636a39de32f8826ae7d86ad7cad7ed6ff3e4d89746
  - path: eval/oc_navqa/coda.py    sha256: 4a0c6fb3d10703e6addfc36cbab31780e61a07e9d9980659f61afa14fdc086cc
  - path: eval/oc_navqa/frames.py    sha256: a66c6c8634b39dad9f107235ad0a3c8e27575cffd775a514bfd36ea5e8d7891c
  - path: eval/oc_navqa/run.py    sha256: 83a9942d561d176e93b8ad35c440c98fac07a1d4a3940eba996280d9ca0a92e5
  - path: eval/oc_navqa/score.py    sha256: 5ab75ee4b58a3f3d0ce1296644315d8c7540e39b10dc63092d3dfad37b5f65bc
  - path: eval/oc_navqa/questions_0.json    sha256: 4e285e205d391aca15c419b2188de851ddd4b53a05929f9b73289a2e81691bf4
  - path: eval/oc_navqa/oc-navqa_data.csv    sha256: 029cfd704c1522a55c26ad49c8daf615c55f22f752c9d013ee43ba283dbf00d2
sealed_at: 2026-12-04T05:49:59+00:00
sealed_commit: 707f7afef4357bd2c5a05ab45564e91a69b65348

## AMENDMENT 1
supersedes: 2026-12-04_oc-navqa-seq0.md @ 8bc4379950470da9945efc0e0fac3b8f67aa94fa5016aea53e11e9995c162f1f
aborted_at: 2026-12-04T06:21:57+00:00
abort_reason: No campaign had started. Before the repository was made public its git history was rewritten
  (author/committer set to the GitHub noreply address; a benchmark name removed from README.md,
  pilot/config.json and one commit message). Every commit id changed: the sealed commit 707f7af is now
  b28193a, and the seal commit a54db92 is now 9028e8a (full map: HISTORY_REWRITE.md). No file in the
  sealed set changed; their sha256 values above still match.
sealed_set_diff: []
data_at_abort:
  attempts_completed: 0 per arm
  outcomes_inspected: no
new_sealed_commit: b28193a


## AMENDMENT 2
supersedes: 2026-12-04_oc-navqa-seq0.md @ 8bc4379950470da9945efc0e0fac3b8f67aa94fa5016aea53e11e9995c162f1f (AMENDMENT 1)
aborted_at: 2026-12-04T06:39:28+00:00
abort_reason: No campaign had started. The git history was rewritten a second time to remove links to two
  private claude.ai documents from README.md and from this document's source-spec line, which now reads
  'the sketch "Belief-Question Memory" (rev 102, kept privately)'. That redaction is the only change to the
  text above the SEAL block, so preregistration_sha256 above (8bc43799…) is the hash of the original
  wording; the redacted text above the SEAL block hashes to
  f9e2d9d65f69e85ecf3597d738124ee7e966acb2efd8388372b0c95176cccff2. Commit ids changed again: the sealed
  commit b28193a is now 5e7ec41, and the seal commit 9028e8a is now 63436d9 (map: HISTORY_REWRITE.md).
  No file in the sealed set changed; their sha256 values above still match.
sealed_set_diff: []
data_at_abort:
  attempts_completed: 0 per arm
  outcomes_inspected: no
new_sealed_commit: 5e7ec41
preregistration_sha256_redacted: f9e2d9d65f69e85ecf3597d738124ee7e966acb2efd8388372b0c95176cccff2

## AMENDMENT 3
supersedes: 2026-12-04_oc-navqa-seq0.md @ f9e2d9d65f69e85ecf3597d738124ee7e966acb2efd8388372b0c95176cccff2 (AMENDMENT 2)
aborted_at: 2026-12-04T09:16:43+00:00
abort_reason: No campaign had started. /preflight returned NO-GO with two findings, fixed on Roy's decision
  in fbef098:
  (1) No code computed the primary outcome (§10), and score.py's threshold shares score a missing answer as
  [0, 0, 0] or 0 s, which lands within the threshold for two questions (SHORT_f2, ground truth 11.1 m from the
  origin; SHORT_39, duration 1.0 min). Added eval/oc_navqa/primary.py, which computes §10 as written (a missing
  answer is wrong) and is now the estimator for §10; score.py is unchanged and its metrics stay secondary.
  (2) bqm/answer.py dropped the whole reply (including a stated position) when the model's "position" was not a
  dict with numeric u, v, in the memory arm only; it now checks the form as frames.py does.
  The question set, arms, thresholds, prompts, run count and decision rule are unchanged.
sealed_set_diff:
  - path: bqm/answer.py  old_sha256: 73f6a9f2b418e3bfa195ace2527b322d10c6c240567691a31a31cf4bd8f4ccd2  new_sha256: 39e9e7f5689a4989ee2f8e8aa06672feba050951eed958570fcf1eae7adac2dc
  - path: eval/oc_navqa/primary.py  old_sha256: (new file)  new_sha256: fe74b94d6e35196936daa202cc455ff71cc3e71cd4af3ca63c404991cacfe396
data_at_abort:
  attempts_completed: 0 per arm
  outcomes_inspected: smoke only. The preregistered /preflight smoke (§14: 20 views, the first 2 questions,
    both of type time, once per arm) was run and its scores were read: both arms missed both questions (memory arm
    gave no value on either; frames arm gave 0 s on one, mean time error 7.999 min in each arm). No campaign run
    exists; the smoke runs are kept in runs/smoke/ and are never pooled.
sealed_file_set:
  - path: bqm/answer.py    sha256: 39e9e7f5689a4989ee2f8e8aa06672feba050951eed958570fcf1eae7adac2dc
  - path: bqm/geometry.py    sha256: 4660fd9a77bb36116095c7f8a8d501b08cfe4f9d7e500c5184d0446f57adfe9e
  - path: bqm/jev.py    sha256: 5776d2a057c0e5257d96dbe01ae1812c0c886bbe6e611f99c689ba683413d248
  - path: bqm/llm.py    sha256: 2972ca82feba11a538cb72f3ff1ae608883900173355cb4a059b3c3125b0d641
  - path: bqm/store.py    sha256: 05052fe4a3b3013703cd4f75a73d1d3f1727a6e80155724a69dcd2a0e343fc43
  - path: bqm/writer.py    sha256: 634e757b050db821f960dbbe93333681a6945ab12d95e199a820b017d39a48e0
  - path: configs/author_prompt.md    sha256: 347fe9dc4f77b8f6134599d6c44a105ba25ab0b00d026f43d61880130bba82ea
  - path: configs/answer_prompt.md    sha256: e5c80a95e6f02d00ac360ebc9ea5ae75ef86464985c98da97d71d1f3aa8184f2
  - path: configs/frames_answer_prompt.md    sha256: b5db3be64ead4bee22aa09f11950ec88fc50ab269aeeaf785e0127a7b53415b9
  - path: configs/probe_kinds.json    sha256: b8b5e3f6f163b40bafd5f8636a39de32f8826ae7d86ad7cad7ed6ff3e4d89746
  - path: eval/oc_navqa/coda.py    sha256: 4a0c6fb3d10703e6addfc36cbab31780e61a07e9d9980659f61afa14fdc086cc
  - path: eval/oc_navqa/frames.py    sha256: a66c6c8634b39dad9f107235ad0a3c8e27575cffd775a514bfd36ea5e8d7891c
  - path: eval/oc_navqa/run.py    sha256: 83a9942d561d176e93b8ad35c440c98fac07a1d4a3940eba996280d9ca0a92e5
  - path: eval/oc_navqa/score.py    sha256: 5ab75ee4b58a3f3d0ce1296644315d8c7540e39b10dc63092d3dfad37b5f65bc
  - path: eval/oc_navqa/questions_0.json    sha256: 4e285e205d391aca15c419b2188de851ddd4b53a05929f9b73289a2e81691bf4
  - path: eval/oc_navqa/oc-navqa_data.csv    sha256: 029cfd704c1522a55c26ad49c8daf615c55f22f752c9d013ee43ba283dbf00d2
  - path: eval/oc_navqa/primary.py    sha256: fe74b94d6e35196936daa202cc455ff71cc3e71cd4af3ca63c404991cacfe396
sealed_at: 2026-12-04T09:16:43+00:00
new_sealed_commit: fbef098c9199058ef65c5f9211e1bb865958e856
