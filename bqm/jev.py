"""Jev (TypeSafe System One) client with image support. Standard library only."""
import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://api.typesafe.ai/v1/systemone"
PRICE_PER_M_INPUT = 0.042


def _key():
    if os.environ.get("TYPESAFE_API_KEY"):
        return os.environ["TYPESAFE_API_KEY"]
    for env in (Path(__file__).parent.parent / ".env", Path.home() / "jev/.env"):
        if env.exists():
            for line in env.read_text().splitlines():
                v = line.split("=", 1)[1].split("#")[0].strip() if line.startswith("TYPESAFE_API_KEY=") else ""
                if v:  # a blank value (or only a comment, as in .env.example) falls through to ~/jev/.env
                    return v
    raise RuntimeError("TYPESAFE_API_KEY not set")


MODELS_SEEN = set()   # the model/version each Jev response reports, if any


def ask(questions, images=None, state=None, model="jev-latest", retries=5):
    """questions: {name: question}. images: {ref: jpeg_bytes}; refs are placed in state.

    Returns (answers, usage, ms).
    """
    body = {"model": model, "questions": questions,
            "state": state if state is not None else list(images or {})}
    headers = {"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"}
    if images:
        body["assets"] = {ref: {"type": "image", "format": "jpg",
                                "data_base64": base64.b64encode(b).decode()}
                          for ref, b in images.items()}
        headers["TypeSafe-Danger-Zone-Images"] = "true"
    data = json.dumps(body).encode()
    for attempt in range(retries):
        t0 = time.time()
        try:
            req = urllib.request.Request(URL, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.load(r)
            MODELS_SEEN.add(str(out.get("model") or out.get("version") or "unreported"))
            return out["answers"], out.get("usage", {}), int((time.time() - t0) * 1000)
        except urllib.error.HTTPError as e:
            if e.code in (429, 529, 500, 502, 503) and attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from None


def noul(text):
    return {"type": "noul", "instructions": text}


def check(statement, jpeg, model="jev-latest"):
    """One image, one statement: Jev's probability that the picture shows it (the question-time check)."""
    ans, _, _ = ask({"q": noul(statement)}, images={"photo": jpeg}, model=model)
    return ans["q"]["noul"]
