"""OC-NaVQA on one CODa sequence: build the memory from the 1 Hz walk, then answer each question at its time.

    python eval/oc_navqa/run.py [--arm memory|frames] [--readers records,hybrid] [--seq 0] [--limit-views N]
                                [--limit-questions N] [--out DIR]

Sequence 0 is read from its ZED archive (coda.py); every other sequence from the rectified left camera with
LiDAR depth (coda_rect.py; fetch it first). Arm "memory" builds the memory once and answers every question with
each reader in --readers on that same memory: "records" (bqm/answer.py, one call) and/or "hybrid"
(bqm/hybrid.py, rounds of tool calls). Each reader writes <run>/<reader>/answers.jsonl and manifest.json; score a memory run per reader
(score.py <run>/records, score.py <run>/hybrid). Arm "frames" writes answers.jsonl in the run directory itself.

Arm "memory" (the system): the memory is built once over the whole walk; each question is answered with the memory as of its time
(the Answerer reads nothing recorded after t_q). Arm "frames" (the comparison): no memory; the same
answering model gets the frames recorded every 32 s up to t_q (frames.py). Writes, per run directory:
    manifest.json     run id, commit, dirty flag, config, input hashes, counts
    memory.sqlite     the memory; img/ kept observations
    writer_log.jsonl  one line per view (as in demo/view_anchor.py)
    answers.jsonl     one line per question: id, type, question, prediction, raw answer, read stats, tokens
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import coda  # noqa: E402
import coda_rect  # noqa: E402
import frames  # noqa: E402
from bqm import jev as jev_api  # noqa: E402
from bqm.answer import Answerer  # noqa: E402
from bqm.hybrid import HybridReader  # noqa: E402
from bqm.llm import LLM  # noqa: E402
from bqm.store import Memory  # noqa: E402
from bqm.writer import Config, LLMAuthor, Writer  # noqa: E402

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE / "questions_{seq}.json"           # DAAAM data/oc-navqa/questions/<seq>/human_qa_fullseq_v2_seconds.json
CORRECTED = HERE / "oc-navqa_data.csv"               # DAAAM data/oc-navqa_data.csv (current annotations)
PREFIX = re.compile(r"current time is ([\d.]+) seconds from start and you are located at \[([\d\., -]+)\]")
LLM_MODEL = "gpt-5.6-luna"
FRAMES_STRIDE_S = 32.0      # comparison arm: 820 s / 32 s = at most 26 frames in one answer call

# Appended to each question: the benchmark's answer format, in the benchmark's units.
FORMAT = {
    "position": 'Also return "value": [x, y, z], the position in metres, in the same frame as "you are located at".',
    "time": 'Also return "value": the moment, as seconds from the start of the recording (one number).',
    "duration": 'Also return "value": the duration in seconds (one number).',
    "binary": 'Also return "value": "yes" or "no".',
    "text": 'Also return "value": a short answer.',
}


def load_questions(seq):
    """The question file, with the current corrected question text and position ground truth (as DAAAM's eval)."""
    import csv
    with open(CORRECTED, encoding="utf-8") as f:
        rows = {r[0]: r for r in list(csv.reader(f))[1:] if len(r) >= 9}   # as DAAAM: question = col 2, GT = col 8
    out = []
    for q in json.loads(Path(str(QUESTIONS).format(seq=seq)).read_text())["data"]:
        r = rows[q["id"]]
        m = PREFIX.search(q["question"])
        t_q, at = float(m.group(1)), [float(v) for v in m.group(2).replace(",", " ").split()]
        q["question"] = f"The current time is {t_q:.2f} seconds from start and you are located at {at}. \n {r[2]}"
        gt = r[8].strip()
        if q["type"] == "position" and gt.startswith("["):
            q["answers"] = {"position": [float(v) for v in gt.strip("[]").split()]}
        q["t_q"], q["at"] = t_q, at
        out.append(q)
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()


def prediction(q, r):
    """The answer in the benchmark's form: position [x,y,z], time/duration seconds, binary yes/no, text."""
    v = r.get("value")
    if q["type"] == "position":
        if r.get("position_xyz"):
            return r["position_xyz"], "pointed"          # pixel in a kept observation, lifted by depth and pose
        ok = isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v)
        return (v, "stated") if ok else (None, "none")
    if q["type"] in ("time", "duration"):
        try:
            return float(v), "stated"
        except (TypeError, ValueError):
            return None, "none"
    if q["type"] == "binary":
        s = str(v).strip().lower()
        return (s, "stated") if s in ("yes", "no") else (None, "none")
    return (str(v) if v is not None else r.get("answer")), "stated"


def check_readers(arm, readers):
    """The memory arm's readers: records and/or hybrid; the frames arm has its own one."""
    if arm == "frames":
        return ["frames"]
    rs = [r for r in readers.split(",") if r]
    if not rs or not all(r in ("records", "hybrid") for r in rs):
        raise SystemExit(f"--readers for the memory arm: records and/or hybrid, not {readers!r}")
    return rs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("memory", "frames"), default="memory")
    ap.add_argument("--readers", default="records")
    ap.add_argument("--seq", type=int, default=0)
    ap.add_argument("--limit-views", type=int)
    ap.add_argument("--limit-questions", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    out = Path(a.out) if a.out else ROOT / "runs/oc_navqa" / run_id
    out.mkdir(parents=True, exist_ok=False)
    dirty = git("status", "--porcelain", "--", "bqm", "configs", "eval/oc_navqa")
    readers = check_readers(a.arm, a.readers)
    seqd = coda.Sequence(a.seq) if a.seq == 0 else coda_rect.RectSequence(a.seq)
    questions = load_questions(a.seq)[: a.limit_questions]
    cfg = Config(probe_kinds=tuple(json.loads((ROOT / "configs/probe_kinds.json").read_text())["kinds"]),
                 probe_template=json.loads((ROOT / "configs/probe_kinds.json").read_text())["template"])
    manifest = {"run_id": run_id, "commit": git("rev-parse", "HEAD"), "dirty": bool(dirty), "dirty_files": dirty,
                "arm": a.arm, "readers": readers, "frames_stride_s": FRAMES_STRIDE_S if a.arm == "frames" else None,
                "seq": a.seq, "limit_views": a.limit_views, "limit_questions": a.limit_questions,
                "author_model": LLM_MODEL, "answer_model": LLM_MODEL, "jev_model": cfg.jev_model,
                "writer_config": cfg.__dict__ | {"probe_kinds": len(cfg.probe_kinds)},
                "inputs": {p.name: sha256(p) for p in (Path(str(QUESTIONS).format(seq=a.seq)), CORRECTED,
                                                        seqd.dir / "poses/dense_global" / f"{a.seq}.txt")}
                | ({"zip_bytes": seqd.zip_path.stat().st_size} if a.seq == 0
                   else {"members.json": sha256(seqd.dir / "members.json"), "selected_frames": len(seqd.selected())}),
                "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    n_views, author_llm, w, mem = 0, LLM(LLM_MODEL), None, None
    llms = {r: LLM(LLM_MODEL) for r in readers}
    jev_check = lambda stmt, jpeg: jev_api.check(stmt, jpeg, cfg.jev_model)   # noqa: E731
    if a.arm == "memory":
        # Write: the whole walk at 1 Hz.
        mem = Memory(out / "memory.sqlite", gap_s=1.5)
        w = Writer(mem, LLMAuthor(author_llm, ROOT / "configs/author_prompt.md"), cfg, image_dir=out / "img")
        with open(out / "writer_log.jsonl", "w") as f:
            for v in seqd.views(limit=a.limit_views):
                n_views += 1
                rec = w.process(v)
                f.write(json.dumps({k: rec.get(k) for k in ("view", "t", "beliefs", "author", "created", "keep",
                                                            "jev_calls", "probes_yes", "uncovered", "dismissed", "place",
                                                            "left_place", "returned_to")}
                                   | {"events": [list(e[:3]) for e in rec["events"]]}) + "\n")
        answerers = {}
        if "records" in readers:
            answerers["records"] = Answerer(mem, llms["records"], ROOT / "configs/answer_prompt.md", jev=jev_check)
        if "hybrid" in readers:
            answerers["hybrid"] = HybridReader(mem, llms["hybrid"], ROOT / "configs/hybrid_prompt.md", jev_check)
    else:
        fa = frames.FramesAnswerer(llms["frames"], ROOT / "configs/frames_answer_prompt.md", FRAMES_STRIDE_S)
        for v in seqd.views(limit=a.limit_views):
            n_views += 1
            fa.offer(v)
        answerers = {"frames": fa}

    # Answer: each question at its own time, by each reader (frames arm: in the run directory itself).
    for name, answerer in answerers.items():
        d = out / name if a.arm == "memory" else out
        d.mkdir(exist_ok=True)
        llm = llms[name]
        with open(d / "answers.jsonl", "w") as f:
            for q in questions:
                before = dict(llm.usage)
                try:
                    kw = {"qtype": q["type"]} if name == "hybrid" else {}
                    r = answerer.answer(q["question"] + "\n" + FORMAT[q["type"]], q["t_q"], at=q["at"], **kw)
                    err = None
                except Exception as e:                     # recorded, scored as no answer
                    r, err = {}, f"{type(e).__name__}: {e}"
                pred, how = prediction(q, r)
                f.write(json.dumps({"id": q["id"], "type": q["type"], "t_q": q["t_q"], "question": q["question"],
                                    "answers": q["answers"], "prediction": pred, "prediction_from": how,
                                    "raw": {k: v for k, v in r.items() if k != "_read"}, "read": r.get("_read"),
                                    "error": err, "tokens": {k: llm.usage[k] - before[k] for k in before}},
                                   ensure_ascii=False, default=str) + "\n")
        if a.arm == "memory":
            (d / "manifest.json").write_text(json.dumps(manifest | {"arm": name, "run_id": f"{run_id}_{name}",
                                                                    "answer_llm": llm.usage}, indent=2))

    manifest |= {"finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "views": n_views, "questions": len(questions),
                 "memory": mem.stats() if mem else None, "author_llm": author_llm.usage,
                 "answer_llm": {r: llms[r].usage for r in readers},
                 "author_calls": sum(1 for r in w.log if r["author"]) if w else 0,
                 "kept": sum(1 for r in w.log if r["keep"]) if w else len(answerers["frames"].frames),
                 "models_reported": {"jev": sorted(jev_api.MODELS_SEEN), "author": sorted(author_llm.models_seen),
                                     "answer": sorted(set().union(*(llms[r].models_seen for r in readers)))}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    for name in (readers if a.arm == "memory" else []):   # the readers' manifests get the finished counts too
        m = json.loads((out / name / "manifest.json").read_text())
        (out / name / "manifest.json").write_text(json.dumps(manifest | {"arm": name, "run_id": m["run_id"],
                                                                         "answer_llm": llms[name].usage}, indent=2))
    print(out)


if __name__ == "__main__":
    main()
