"""OpenAI-compatible chat client (author and answer LLM). Standard library only."""
import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


def _env(name):
    if os.environ.get(name):
        return os.environ[name]
    env = Path(__file__).parent.parent / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith(name + "=") and line.split("=", 1)[1].split("#")[0].strip():
                return line.split("=", 1)[1].split("#")[0].strip()
    return None


class LLM:
    def __init__(self, model, base_url=None):
        self.model = model
        self.base_url = base_url or _env("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        self.models_seen = set()   # the model each response reports (the snapshot behind an alias)

    def json(self, system, text, images=(), retries=4):
        """One call that must return a JSON object. images: list of JPEG bytes."""
        key = _env("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY not set")
        content = [{"type": "text", "text": text}] + [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
            for b in images]
        body = {"model": self.model, "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
        for attempt in range(retries):
            try:
                req = urllib.request.Request(self.base_url + "/chat/completions", method="POST",
                                             data=json.dumps(body).encode(),
                                             headers={"Authorization": f"Bearer {key}",
                                                      "Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    out = json.load(r)
                u = out.get("usage", {})
                self.models_seen.add(str(out.get("model", "unreported")))
                self.usage["calls"] += 1
                self.usage["input_tokens"] += u.get("prompt_tokens", 0)
                self.usage["output_tokens"] += u.get("completion_tokens", 0)
                return json.loads(out["choices"][0]["message"]["content"])
            except urllib.error.HTTPError as e:
                err = e.read().decode(errors="replace")
                if e.code in (429, 500, 502, 503) and "insufficient_quota" not in err and attempt < retries - 1:
                    time.sleep(2 ** attempt)  # rate limits clear by waiting; an empty balance does not
                    continue
                raise RuntimeError(f"HTTP {e.code}: {err[:500]}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt)
