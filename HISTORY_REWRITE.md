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
