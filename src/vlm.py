"""Vision-language stage of Mensa Zero: plate crop -> dish + leftover estimate.


Runs locally through Ollama (default model: qwen3-vl:2b-instruct). The answer is forced into a JSON schema
whose `dish_id` enum contains only the candidate dishes (the student's order) plus "unknown",
so it always parses and can never name a dish the student did not take.

Public API
    classify_plate(crop, candidates, config=None, client=None) -> VLMResult
    classify_tray_full(image, candidates, ...)                 -> FullTrayResult   (baseline for bench.py)
    needs_review(result, min_confidence=0.5)                    -> bool
    warmup(config=None)                                         -> float (ms)

CLI (quick test on the M2):
    python -m src.vlm --image crop.jpg --menu data/menu_today.json --order pasta_pomodoro,pollo_arrosto
"""

from __future__ import annotations

import io
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

LEFTOVER_BINS = [0, 25, 50, 75, 100]
UNKNOWN = "unknown"


@dataclass
class VLMConfig:
    model: str = "qwen3-vl:2b-instruct"   # plain "qwen3-vl:2b" ignores think=False and answers empty; comparison: "qwen3-vl:4b-instruct"
    host: str | None = None               # None -> OLLAMA_HOST or http://localhost:11434
    max_side_px: int = 768                # crops are downscaled to this size before sending
    jpeg_quality: int = 90
    temperature: float = 0.0
    num_predict: int = 100                # the JSON answer is ~30 tokens
    num_ctx: int = 2048                   # short context = less memory on 8 GB
    timeout_s: float = 30.0
    think: bool | None = False            # disable reasoning traces (faster, fewer tokens)
    keep_alive: str = "30m"               # keep the model loaded during the service


@dataclass
class VLMResult:
    ok: bool
    dish_id: str = UNKNOWN
    leftover_pct: int | None = None
    confidence: float = 0.0
    vlm_ms: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    error: str = ""
    raw_text: str = ""
    min_confidence: float = 0.5

    @property
    def status(self) -> str:
        """"ok" or "to_review" (error, timeout, unknown dish or confidence < min_confidence)."""
        return "to_review" if needs_review(self, self.min_confidence) else "ok"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status
        return d


@dataclass
class FullTrayResult:
    ok: bool
    plates: list[dict] = field(default_factory=list)
    vlm_ms: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    error: str = ""
    raw_text: str = ""


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def _cand_field(c: Any, name: str, default: str = "") -> str:
    if isinstance(c, dict):
        return str(c.get(name, default) or default)
    return str(getattr(c, name, default) or default)


def prepare_image(image: Any, max_side_px: int = 768, jpeg_quality: int = 90) -> bytes:
    """Accept a PIL image, numpy array (RGB), file path or raw bytes; return downscaled JPEG bytes."""
    if isinstance(image, (str, Path)):
        img = Image.open(image)
    elif isinstance(image, (bytes, bytearray)):
        img = Image.open(io.BytesIO(image))
    elif isinstance(image, Image.Image):
        img = image
    else:  # numpy array
        img = Image.fromarray(image)
    img = img.convert("RGB")
    w, h = img.size
    scale = max_side_px / max(w, h)
    if scale < 1.0:
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality)
    return buf.getvalue()


def _candidate_lines(candidates: Sequence[Any]) -> str:
    lines = []
    for c in candidates:
        desc = _cand_field(c, "description")
        course = _cand_field(c, "course")
        extra = ", ".join(x for x in (course, desc) if x)
        lines.append(f'- "{_cand_field(c, "id")}": {_cand_field(c, "name")}' + (f" ({extra})" if extra else ""))
    return "\n".join(lines)


def build_plate_prompt(candidates: Sequence[Any]) -> str:
    return (
        "You see ONE plate or bowl photographed at a university canteen tray return.\n"
        "The student ordered these dishes:\n"
        f"{_candidate_lines(candidates)}\n\n"
        "This plate almost certainly holds one of these ordered dishes, possibly half eaten, "
        "so only leftovers may be visible.\n"
        "Tasks:\n"
        "1. dish_id: the ordered dish that best matches what is left on the plate (look at colours, sauce, "
        "side vegetables). Pick the closest ordered dish even if you are not sure. "
        "Use \"unknown\" ONLY if the plate clearly holds a different food that was not ordered.\n"
        "2. leftover_pct: how much of the ORIGINAL portion is still on the plate: "
        "0 (finished), 25, 50, 75 or 100 (untouched). Ignore sauce smears, bones, peels and napkins.\n"
        "3. confidence: from 0 to 1. Use a low value if food is hidden (e.g. under a napkin) or the image is unclear.\n"
        "Answer with JSON only."
    )


def build_plate_schema(candidate_ids: Sequence[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "dish_id": {"type": "string", "enum": [*candidate_ids, UNKNOWN]},
            "leftover_pct": {"type": "integer", "enum": LEFTOVER_BINS},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["dish_id", "leftover_pct", "confidence"],
    }


def build_tray_prompt(candidates: Sequence[Any]) -> str:
    return (
        "You see a whole tray photographed at a university canteen tray return.\n"
        "Today's menu:\n"
        f"{_candidate_lines(candidates)}\n\n"
        "For EVERY plate or bowl on the tray return: dish_id (a menu id or \"unknown\"), "
        "leftover_pct (0, 25, 50, 75 or 100 of the original portion still left) and confidence (0 to 1).\n"
        "Answer with JSON only."
    )


def build_tray_schema(candidate_ids: Sequence[str]) -> dict:
    return {
        "type": "object",
        "properties": {"plates": {"type": "array", "items": build_plate_schema(candidate_ids)}},
        "required": ["plates"],
    }


# ---------------------------------------------------------------------------
# Output parsing (defensive: the schema should already guarantee valid JSON)
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> dict:
    text = (text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def _snap(pct: Any) -> int | None:
    try:
        value = float(pct)
    except (TypeError, ValueError):
        return None
    value = max(0.0, min(100.0, value))
    return min(LEFTOVER_BINS, key=lambda b: abs(b - value))


def _clean_plate(data: dict, candidate_ids: Sequence[str]) -> dict:
    dish = str(data.get("dish_id", UNKNOWN))
    if dish not in candidate_ids:
        dish = UNKNOWN
    try:
        conf = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
    except (TypeError, ValueError):
        conf = 0.0
    return {"dish_id": dish, "leftover_pct": _snap(data.get("leftover_pct")), "confidence": conf}


# ---------------------------------------------------------------------------
# Ollama calls
# ---------------------------------------------------------------------------

def make_client(config: VLMConfig):
    import ollama  # imported lazily so the rest of the code works without Ollama installed

    return ollama.Client(host=config.host, timeout=config.timeout_s)


def _chat(client, config: VLMConfig, prompt: str, image_bytes: bytes | None, schema: dict,
          num_predict: int | None = None):
    message = {"role": "user", "content": prompt}
    if image_bytes is not None:
        message["images"] = [image_bytes]
    kwargs = dict(
        model=config.model,
        messages=[message],
        format=schema,
        options={
            "temperature": config.temperature,
            "num_predict": num_predict or config.num_predict,
            "num_ctx": config.num_ctx,
        },
        keep_alive=config.keep_alive,
    )
    try:
        return client.chat(think=config.think, **kwargs)
    except Exception as exc:  # some models reject the `think` flag: retry once without it
        if "think" in str(exc).lower() and config.think is not None:
            return client.chat(**kwargs)
        raise


def _usage(resp) -> tuple[int, int, str]:
    def get(name):
        return resp.get(name) if isinstance(resp, dict) else getattr(resp, name, None)

    return int(get("prompt_eval_count") or 0), int(get("eval_count") or 0), str(get("model") or "")


def _content(resp) -> str:
    msg = resp.get("message") if isinstance(resp, dict) else getattr(resp, "message", None)
    if msg is None:
        return ""
    return str(msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "") or "")


def classify_plate(crop: Any, candidates: Sequence[Any], config: VLMConfig | None = None,
                   client: Any = None) -> VLMResult:
    """Classify one plate crop among the candidate dishes. Never raises: errors give ok=False."""
    config = config or VLMConfig()
    candidate_ids = [_cand_field(c, "id") for c in candidates]
    if not candidate_ids:
        return VLMResult(ok=False, error="no candidate dishes", model=config.model)

    start = time.perf_counter()
    try:
        image_bytes = prepare_image(crop, config.max_side_px, config.jpeg_quality)
        client = client or make_client(config)
        resp = _chat(client, config, build_plate_prompt(candidates), image_bytes,
                     build_plate_schema(candidate_ids))
        text = _content(resp)
        prompt_tokens, output_tokens, model = _usage(resp)
        data = _clean_plate(_extract_json(text), candidate_ids)
        elapsed = (time.perf_counter() - start) * 1000
        if data["leftover_pct"] is None:
            return VLMResult(ok=False, error="missing leftover_pct", vlm_ms=elapsed,
                             prompt_tokens=prompt_tokens, output_tokens=output_tokens,
                             model=model or config.model, raw_text=text, dish_id=data["dish_id"])
        return VLMResult(ok=True, vlm_ms=elapsed, prompt_tokens=prompt_tokens, output_tokens=output_tokens,
                         model=model or config.model, raw_text=text, **data)
    except Exception as exc:  # timeout, connection refused, bad JSON...
        return VLMResult(ok=False, error=f"{type(exc).__name__}: {exc}",
                         vlm_ms=(time.perf_counter() - start) * 1000, model=config.model)


def classify_tray_full(image: Any, candidates: Sequence[Any], config: VLMConfig | None = None,
                       client: Any = None, num_predict: int = 400) -> FullTrayResult:
    """BASELINE for bench.py: whole tray image + full menu in a single VLM call."""
    config = config or VLMConfig()
    candidate_ids = [_cand_field(c, "id") for c in candidates]
    start = time.perf_counter()
    try:
        image_bytes = prepare_image(image, max(config.max_side_px, 1024), config.jpeg_quality)
        client = client or make_client(config)
        resp = _chat(client, config, build_tray_prompt(candidates), image_bytes,
                     build_tray_schema(candidate_ids), num_predict=num_predict)
        text = _content(resp)
        prompt_tokens, output_tokens, model = _usage(resp)
        plates = [_clean_plate(p, candidate_ids) for p in _extract_json(text).get("plates", [])]
        return FullTrayResult(ok=True, plates=plates, vlm_ms=(time.perf_counter() - start) * 1000,
                              prompt_tokens=prompt_tokens, output_tokens=output_tokens,
                              model=model or config.model, raw_text=text)
    except Exception as exc:
        return FullTrayResult(ok=False, error=f"{type(exc).__name__}: {exc}",
                              vlm_ms=(time.perf_counter() - start) * 1000, model=config.model)


def needs_review(result: VLMResult, min_confidence: float = 0.5) -> bool:
    if not result.ok:
        return True
    if result.leftover_pct == 0 and result.dish_id == UNKNOWN:
        # empty plate: nothing left to recognise, the matcher assigns the dish by elimination
        return False
    return result.dish_id == UNKNOWN or result.confidence < min_confidence


def warmup(config: VLMConfig | None = None, client: Any = None) -> float:
    """Load the model into memory before the first tray. Returns the time it took (ms)."""
    config = config or VLMConfig()
    client = client or make_client(config)
    start = time.perf_counter()
    tiny = prepare_image(Image.new("RGB", (64, 64), "white"))
    _chat(client, config, "Reply with JSON.", tiny,
          {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, num_predict=8)
    return (time.perf_counter() - start) * 1000


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _main() -> None:
    import argparse

    try:
        from .menu import load_menu
    except ImportError:  # pragma: no cover
        from menu import load_menu

    parser = argparse.ArgumentParser(description="Test the VLM stage on one image.")
    parser.add_argument("--image", required=True, help="plate crop (or whole tray with --full-tray)")
    parser.add_argument("--menu", default="data/menu_today.json")
    parser.add_argument("--order", default="", help="comma-separated dish ids (default: full menu)")
    parser.add_argument("--model", default=VLMConfig.model)
    parser.add_argument("--full-tray", action="store_true", help="baseline: whole tray + full menu")
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args()

    menu = load_menu(args.menu)
    order = [d.strip() for d in args.order.split(",") if d.strip()] or None
    candidates = menu.candidates(None if args.full_tray else order)
    config = VLMConfig(model=args.model)
    client = make_client(config)

    if not args.no_warmup:
        print(f"warmup: {warmup(config, client):.0f} ms")
    if args.full_tray:
        res = classify_tray_full(args.image, candidates, config, client)
        print(json.dumps(asdict(res), indent=2))
    else:
        res = classify_plate(args.image, candidates, config, client)
        print(json.dumps(res.to_dict(), indent=2))
        print("needs_review:", needs_review(res))


if __name__ == "__main__":
    _main()
