# History rewrite, 2026-12-04

Before the repository was made public, its history was rewritten: commit author and committer set to
the GitHub noreply address, and one benchmark name removed from README.md, pilot/config.json and one
commit message. No other file changed in any commit. Older notes cite the old ids; this maps them.

| old | new | commit |
|---|---|---|
| a54db92 | 9028e8a | Seal preregistration: OC-NaVQA CODa sequence 0, memory vs every-32-s frames, 3 runs per arm |
| 707f7af | b28193a | Review fixes before the OC-NaVQA seal |
| 59f5180 | 4e26a29 | OC-NaVQA: every-32-s frames comparison arm; record reported model versions |
| 559b785 | c090b73 | OC-NaVQA harness: CODa loader, runner, scorer (no scored runs) |
| 2e3a08d | e5aacc5 | Split far reuse into another object of the same kind |
| 6fd965f | e0a6ccc | Tighter occlusion (0.15 m) and no viewpoint-relative words in beliefs |
| 113ced8 | b218dec | Writer fixes after the probe walks |
| 40a2584 | bce1a28 | Adopt the probe view-finder in the writer |
| e18f94d | 5b482b0 | Step 0e amendment 1: upscale COCO images under Jev's 280 px minimum (no answers written before) |
| 65dbb17 | 4e72a03 | Step 0e: probe view-finder evaluation design (frozen before first call) |
| a87b192 | abafd0f | Step 0d: validate probe questions (frozen before first call) |
| 50ac409 | fd74ce9 | Step 0c: probe questions in place of the novelty question (frozen before first call) |
| 9d40d1c | 616eb2d | Object-only anchors with a 3D point per belief (sketch rev 98) |
| 93a0de2 | 452864a | Demo: writing process on a real RGB-D walk (TUM freiburg1_room) at 1 Hz |
| d95e9f9 | 73ccc8a | Answer: read kept observations when no record covers the question (sketch 4.3 step 4) |
| 46b9562 | f53e917 | Fix Jev key read from a copied .env.example; no retries on an empty OpenAI balance |
| 6fac791 | 8165863 | Review fixes: evidence citations, valid-depth grounding, long timelines, author output, retries |
| e9798c3 | dcd28a3 | README: current layout |
| 7c553e2 | 01f519a | Memory store, writer, answer process, worked-example test; step 0b novelty config |
| 1b137da | d7b16cb | Step 0 pilot: frozen config, Jev image client, pilot script |
| bf1589b | 40035bc | Set up the verification repo |


# Second history rewrite, 2026-12-04

Before the work continued, links to two private claude.ai documents (the method sketch and the experiment
blueprint) were removed from README.md in every commit and from the source-spec line of the preregistration.
No other file changed. The two documents are kept privately outside the repository. This maps the ids of the
first rewrite (above) to the current ones.

| first rewrite | current | commit |
|---|---|---|
| 57a0bae | d3d28fa | Map old to new commit ids after the history rewrite; preregistration amendment 1 (no sealed file changed) |
| 9028e8a | 63436d9 | Seal preregistration: OC-NaVQA CODa sequence 0, memory vs every-32-s frames, 3 runs per arm |
| b28193a | 5e7ec41 | Review fixes before the OC-NaVQA seal |
| 4e26a29 | c59c362 | OC-NaVQA: every-32-s frames comparison arm; record reported model versions |
| c090b73 | 4ad1640 | OC-NaVQA harness: CODa loader, runner, scorer (no scored runs) |
| e5aacc5 | c094037 | Split far reuse into another object of the same kind |
| e0a6ccc | ef40a9c | Tighter occlusion (0.15 m) and no viewpoint-relative words in beliefs |
| b218dec | 738a948 | Writer fixes after the probe walks |
| bce1a28 | d1d5fba | Adopt the probe view-finder in the writer |
| 5b482b0 | 2d5cc5a | Step 0e amendment 1: upscale COCO images under Jev's 280 px minimum (no answers written before) |
| 4e72a03 | f87ddf7 | Step 0e: probe view-finder evaluation design (frozen before first call) |
| abafd0f | 82195b1 | Step 0d: validate probe questions (frozen before first call) |
| fd74ce9 | 2f46f9e | Step 0c: probe questions in place of the novelty question (frozen before first call) |
| 616eb2d | 02b97fd | Object-only anchors with a 3D point per belief (sketch rev 98) |
| 452864a | 8212e66 | Demo: writing process on a real RGB-D walk (TUM freiburg1_room) at 1 Hz |
| 73ccc8a | 202fdf0 | Answer: read kept observations when no record covers the question (sketch 4.3 step 4) |
| f53e917 | 96263a9 | Fix Jev key read from a copied .env.example; no retries on an empty OpenAI balance |
| 8165863 | de26f3a | Review fixes: evidence citations, valid-depth grounding, long timelines, author output, retries |
| dcd28a3 | 7a9ab3d | README: current layout |
| 01f519a | 379a171 | Memory store, writer, answer process, worked-example test; step 0b novelty config |
| d7b16cb | 3343ac5 | Step 0 pilot: frozen config, Jev image client, pilot script |
| 40035bc | e587175 | Set up the verification repo |
