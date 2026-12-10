"""Task 2 - HuggingFace `text-generation` pipeline that writes attendance notices.

Scaling idea for 60,000 records: students with the same status and the same rounded
attendance % get the SAME prompt, so we run the model once per unique prompt (a few dozen)
and fan the result out to every matching record. Only the student id is personalised.
"""
from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import Settings
from .errors import DataError, ModelError, ValidationError
from .timing import Timings

_ID = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
MAX_NOTICE_CHARS = 300


@dataclass(frozen=True)
class AttendanceRecord:
    student_id: str
    present: int
    total: int

    @property
    def percent(self) -> float:
        return 100.0 * self.present / self.total


# ----------------------------------------------------------------------------- input checks
def validate_records(records: list[AttendanceRecord]) -> list[AttendanceRecord]:
    if not isinstance(records, list) or not records:
        raise ValidationError("records must be a non-empty list")
    seen: set[str] = set()
    for r in records:
        if not isinstance(r, AttendanceRecord):
            raise ValidationError(f"bad record type: {type(r).__name__}")
        if not _ID.fullmatch(r.student_id):
            raise ValidationError(f"invalid student_id {r.student_id!r} (use letters, digits, - or _; max 32)")
        if r.student_id in seen:
            raise ValidationError(f"duplicate student_id {r.student_id!r}")
        seen.add(r.student_id)
        if not (isinstance(r.present, int) and isinstance(r.total, int)):
            raise ValidationError(f"{r.student_id}: present/total must be integers")
        if not 0 < r.total <= 366:
            raise ValidationError(f"{r.student_id}: total days must be 1..366, got {r.total}")
        if not 0 <= r.present <= r.total:
            raise ValidationError(f"{r.student_id}: present ({r.present}) must be between 0 and total ({r.total})")
    return records


def make_records(n: int, seed: int) -> list[AttendanceRecord]:
    """Deterministic fake attendance records (no real student data is ever used)."""
    if n < 1:
        raise ValidationError("n must be >= 1")
    rng = random.Random(seed)  # nosec B311 - reproducible fake data, not security-related
    out = []
    for i in range(n):
        total = rng.randint(60, 120)
        present = min(total, max(0, round(total * rng.betavariate(6, 1.5))))
        out.append(AttendanceRecord(f"STU{i:07d}", present, total))
    return out


# ----------------------------------------------------------------------------- prompts & safety
def status_for(percent: float) -> str:
    if percent >= 90:
        return "excellent"
    if percent >= 75:
        return "good"
    if percent >= 60:
        return "at risk"
    return "critical"


def prompt_key(rec: AttendanceRecord, bucket: int) -> tuple[int, str]:
    pct = min(100, int(round(rec.percent / bucket) * bucket))
    return pct, status_for(rec.percent)


def build_prompt(key: tuple[int, str]) -> str:
    pct, status = key
    return f"Write a short, polite notice to a student whose attendance is {pct}% ({status}).\nNotice:"


def sanitize(text: str) -> str:
    """Generated text is untrusted: drop control chars, collapse whitespace, cap length."""
    text = _CTRL.sub("", text)
    text = " ".join(text.split())
    return text[:MAX_NOTICE_CHARS] or "Please check your attendance status."


def csv_safe(cell: str) -> str:
    """Stop spreadsheet formula injection (=, +, -, @ at the start of a cell)."""
    return "'" + cell if cell[:1] in ("=", "+", "-", "@", "\t", "\r") else cell


# ----------------------------------------------------------------------------- pipelines
def _stub_pipeline(prompts: list[str], **_: object) -> list[list[dict]]:
    """Offline deterministic 'model' used for tests/CI (PORTAL_GEN_BACKEND=stub)."""
    return [[{"generated_text": "Your attendance needs attention. Please meet your class coordinator."}] for _ in prompts]


def build_hf_pipeline(s: Settings) -> Callable:
    """Load a local/HF-hub text-generation pipeline (CPU by default). Never runs remote code."""
    try:
        import torch
        from transformers import pipeline
    except ImportError as exc:
        raise ModelError("transformers is not installed (pip install -r requirements.txt)") from exc
    use_cuda = s.device == "cuda" or (s.device == "auto" and torch.cuda.is_available())
    try:
        pipe = pipeline(
            "text-generation",
            model=s.hf_model,
            revision=s.hf_revision,
            device=0 if use_cuda else -1,
            trust_remote_code=False,  # security: never execute code shipped with a model repo
        )
    except Exception as exc:  # noqa: BLE001 - offline, bad id, corrupt files...
        raise ModelError(
            f"could not load model {s.hf_model!r}: {exc}. "
            "Offline? Use PORTAL_GEN_BACKEND=stub or point PORTAL_HF_MODEL at a local folder."
        ) from exc
    tok = pipe.tokenizer
    if tok.pad_token is None:  # GPT-2 style models have no pad token
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # required for batched generation with decoder-only models
    return pipe


def _extract_text(item) -> str:
    """Different transformers versions return a dict or a [dict]; handle both."""
    if isinstance(item, list):
        item = item[0] if item else {}
    if not isinstance(item, dict) or "generated_text" not in item:
        raise ModelError(f"unexpected pipeline output: {item!r}")
    text = item["generated_text"]
    if isinstance(text, list):  # chat-style output
        text = text[-1].get("content", "") if text else ""
    return str(text)


def generate_notices(
    records: list[AttendanceRecord],
    s: Settings,
    pipe: Callable | None = None,
) -> tuple[list[dict], dict]:
    """Return (notices, stats). `pipe` can be injected for tests."""
    validate_records(records)
    keys = [prompt_key(r, s.bucket_size) for r in records]
    unique = sorted(set(keys))
    prompts = [build_prompt(k) for k in unique]

    if pipe is None:
        pipe = _stub_pipeline if s.gen_backend == "stub" else build_hf_pipeline(s)

    try:
        outputs = pipe(
            prompts,
            max_new_tokens=s.max_new_tokens,
            do_sample=False,  # greedy = reproducible
            return_full_text=False,
            batch_size=s.gen_batch_size,
        )
    except ModelError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"text generation failed: {exc}") from exc
    if len(outputs) != len(prompts):
        raise ModelError(f"pipeline returned {len(outputs)} outputs for {len(prompts)} prompts")

    by_key = {k: sanitize(_extract_text(o)) for k, o in zip(unique, outputs)}
    notices = [
        {"student_id": r.student_id, "status": k[1], "attendance_percent": round(r.percent, 1), "notice": by_key[k]}
        for r, k in zip(records, keys)
    ]
    return notices, {"unique_prompts": len(unique), "records_processed": len(records)}


def write_notices_csv(notices: list[dict], path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["student_id", "status", "attendance_percent", "notice"])
            for n in notices:
                w.writerow([n["student_id"], n["status"], n["attendance_percent"], csv_safe(n["notice"])])
    except OSError as exc:
        raise DataError(f"could not write {path}: {exc}") from exc


def run_generation(s: Settings, timings: Timings) -> dict:
    with timings.measure("gen_make_records"):
        records = make_records(s.records, s.seed)
    with timings.measure("gen_load_model"):
        pipe = _stub_pipeline if s.gen_backend == "stub" else build_hf_pipeline(s)
    with timings.measure("gen_generate_notices"):
        notices, stats = generate_notices(records, s, pipe)
    with timings.measure("gen_write_csv"):
        write_notices_csv(notices, s.out_path / "notices.csv")
    return {**stats, "backend": s.gen_backend, "model": s.hf_model if s.gen_backend == "hf" else "stub"}
