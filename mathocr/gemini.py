"""Thin Gemini 4 client and budget guard over the ``google-genai`` SDK.

Only the three Gemini 4 models from ``docs/roadmap.md`` are permitted:
``gemini-4-hydrogen``, ``gemini-4-neon``, and ``gemini-4-carbon``.
Flash and older generations are rejected.

The API key is read exclusively from the ``GEMINI_API_KEY`` environment
variable and is never logged, printed, or written to disk.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_MODELS: tuple[str, ...] = (
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
)

# Paid-tier standard rates (USD per 1,000,000 tokens).
# Images are billed at the input rate; thinking tokens are billed at the output rate.
MODEL_PRICES_PER_M: dict[str, dict[str, float]] = {
    "gemini-4-hydrogen": {"input": 1.50, "output": 7.50},
    "gemini-4-neon": {"input": 3.00, "output": 15.00},
    "gemini-4-carbon": {"input": 4.00, "output": 20.00},
}

MEDIA_RESOLUTION_TOKENS: dict[str, int] = {
    "low": 280,
    "medium": 560,
    "high": 1120,
}

MEDIA_RESOLUTION_SDK: dict[str, str] = {
    "low": "MEDIA_RESOLUTION_LOW",
    "medium": "MEDIA_RESOLUTION_MEDIUM",
    "high": "MEDIA_RESOLUTION_HIGH",
}

DEFAULT_THINKING_LEVEL = "low"
DEFAULT_MEDIA_RESOLUTION = "high"
# Conservative planning assumption from docs/roadmap.md for thinking_level=low.
DEFAULT_EST_THINKING_TOKENS = 2000


class BudgetExceededError(RuntimeError):
    """Raised before an API call when the estimated cost would exceed max_usd."""


def validate_model(model: str) -> str:
    """Validate that *model* is in the Gemini 4 allow-list."""
    if not isinstance(model, str) or model not in ALLOWED_MODELS:
        raise ValueError(
            f"Unsupported Gemini model {model!r}. Allowed models: "
            f"{', '.join(ALLOWED_MODELS)} (Flash and other models are rejected)."
        )
    return model


def assert_not_under_data(path: str | os.PathLike[str], *, repo_root: Path | None = None) -> Path:
    """Refuse any output path under ``data/``.

    Gemini outputs must never be written into training data or manifests under ``data/``.
    """
    raw = Path(path)
    if not raw.is_absolute():
        norm_parts = Path(os.path.normpath(str(raw))).parts
        if norm_parts and norm_parts[0] == "data":
            raise ValueError(f"Refusing to write Gemini output under data/: {path}")
    resolved = raw.resolve()
    roots = [Path.cwd().resolve(), (repo_root or REPO_ROOT).resolve()]
    for root in roots:
        data_dir = (root / "data").resolve()
        if resolved == data_dir or data_dir in resolved.parents:
            raise ValueError(f"Refusing to write Gemini output under data/: {path}")
    return raw


def calculate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Compute USD cost for *input_tokens* and billed *output_tokens* (incl. thinking)."""
    validate_model(model)
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative.")
    rates = MODEL_PRICES_PER_M[model]
    return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000.0


def estimate_input_tokens(
    prompt_text: str,
    *,
    has_image: bool = False,
    media_resolution: str = DEFAULT_MEDIA_RESOLUTION,
) -> int:
    """Conservatively estimate input tokens (text prompt + optional image tokens)."""
    if media_resolution not in MEDIA_RESOLUTION_TOKENS:
        raise ValueError(
            f"Unsupported media_resolution {media_resolution!r}. "
            f"Choose from: {', '.join(MEDIA_RESOLUTION_TOKENS)}."
        )
    text_tokens = max(1, (len(prompt_text) + 3) // 4)
    image_tokens = MEDIA_RESOLUTION_TOKENS[media_resolution] if has_image else 0
    return text_tokens + image_tokens


def estimate_call_tokens(
    prompt_text: str,
    *,
    has_image: bool = False,
    media_resolution: str = DEFAULT_MEDIA_RESOLUTION,
    est_visible_output_tokens: int = 120,
    est_thinking_tokens: int = DEFAULT_EST_THINKING_TOKENS,
) -> tuple[int, int]:
    """Return conservative ``(input_tokens, billed_output_tokens)`` for one call."""
    inp = estimate_input_tokens(
        prompt_text,
        has_image=has_image,
        media_resolution=media_resolution,
    )
    out = int(est_visible_output_tokens) + int(est_thinking_tokens)
    return inp, out


def estimate_call_cost_usd(
    model: str,
    prompt_text: str,
    *,
    has_image: bool = False,
    media_resolution: str = DEFAULT_MEDIA_RESOLUTION,
    est_visible_output_tokens: int = 120,
    est_thinking_tokens: int = DEFAULT_EST_THINKING_TOKENS,
) -> float:
    """Conservatively estimate USD cost for one call."""
    inp, out = estimate_call_tokens(
        prompt_text,
        has_image=has_image,
        media_resolution=media_resolution,
        est_visible_output_tokens=est_visible_output_tokens,
        est_thinking_tokens=est_thinking_tokens,
    )
    return calculate_cost_usd(model, inp, out)


def extract_usage(response: Any) -> dict[str, int]:
    """Extract input, visible output, thinking, and billed output token counts."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None and isinstance(response, dict):
        meta = response.get("usage_metadata")
    if meta is None:
        return {
            "input_tokens": 0,
            "output_tokens": 0,
            "thinking_tokens": 0,
            "billed_output_tokens": 0,
        }

    def _get(*names: str) -> int:
        for name in names:
            val = meta.get(name) if isinstance(meta, dict) else getattr(meta, name, None)
            if val is not None:
                return int(val)
        return 0

    input_tokens = _get("prompt_token_count", "input_tokens")
    output_tokens = _get("candidates_token_count", "output_tokens")
    thinking_tokens = _get("thoughts_token_count", "total_thought_tokens", "thinking_tokens")
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thinking_tokens": thinking_tokens,
        "billed_output_tokens": output_tokens + thinking_tokens,
    }


class CostMeter:
    """Tracks Gemini API spend, enforces a hard cap, warns at 50%/80%, and writes a JSONL ledger."""

    WARN_THRESHOLDS: tuple[float, ...] = (0.50, 0.80)

    def __init__(
        self,
        max_usd: float,
        ledger_path: str | os.PathLike[str] | None = None,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        if max_usd <= 0:
            raise ValueError("max_usd must be positive.")
        self.max_usd = float(max_usd)
        self.ledger_path: Path | None = None
        if ledger_path is not None:
            self.ledger_path = assert_not_under_data(ledger_path)
        self.logger = logger or LOGGER
        self.spent_usd: float = 0.0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_thinking_tokens: int = 0
        self.calls: int = 0
        self._warned: set[float] = set()

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.max_usd - self.spent_usd)

    def check_budget(self, estimated_call_usd: float) -> None:
        """Raise ``BudgetExceededError`` if *estimated_call_usd* would exceed ``max_usd``."""
        if estimated_call_usd < 0:
            raise ValueError("estimated_call_usd must be non-negative.")
        projected = self.spent_usd + estimated_call_usd
        if projected > self.max_usd + 1e-12:
            raise BudgetExceededError(
                f"Estimated call cost (${estimated_call_usd:.6f}) would bring cumulative "
                f"spend from ${self.spent_usd:.6f} to ${projected:.6f}, exceeding "
                f"--max-usd cap of ${self.max_usd:.6f}."
            )

    def record(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        thinking_tokens: int = 0,
        *,
        call_id: str | None = None,
        mode: str | None = None,
    ) -> dict[str, Any]:
        """Record actual usage for one completed call, log threshold warnings, and append ledger."""
        validate_model(model)
        inp = int(input_tokens)
        out = int(output_tokens)
        think = int(thinking_tokens)
        billed_out = out + think
        call_usd = calculate_cost_usd(model, inp, billed_out)

        self.spent_usd += call_usd
        self.total_input_tokens += inp
        self.total_output_tokens += out
        self.total_thinking_tokens += think
        self.calls += 1

        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "call_id": call_id,
            "mode": mode,
            "input_tokens": inp,
            "output_tokens": out,
            "thinking_tokens": think,
            "billed_output_tokens": billed_out,
            "call_usd": round(call_usd, 8),
            "cumulative_usd": round(self.spent_usd, 8),
            "max_usd": self.max_usd,
        }
        if self.ledger_path is not None:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.ledger_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
                f.flush()

        ratio = self.spent_usd / self.max_usd
        for threshold in self.WARN_THRESHOLDS:
            if threshold not in self._warned and ratio >= threshold - 1e-12:
                self._warned.add(threshold)
                pct = int(round(threshold * 100))
                self.logger.warning(
                    "Gemini spend reached %d%% of budget cap ($%.4f / $%.4f)",
                    pct,
                    self.spent_usd,
                    self.max_usd,
                )
        return entry

    def record_response(
        self,
        model: str,
        response: Any,
        *,
        call_id: str | None = None,
        mode: str | None = None,
    ) -> dict[str, Any]:
        """Extract usage metadata from *response* and record it."""
        usage = extract_usage(response)
        return self.record(
            model=model,
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            thinking_tokens=usage["thinking_tokens"],
            call_id=call_id,
            mode=mode,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "thinking_tokens": self.total_thinking_tokens,
            "billed_output_tokens": self.total_output_tokens + self.total_thinking_tokens,
            "spent_usd": round(self.spent_usd, 6),
            "max_usd": self.max_usd,
            "remaining_usd": round(self.remaining_usd, 6),
        }


@dataclass
class GenerateResult:
    text: str
    usage: dict[str, int]
    cost_entry: dict[str, Any]
    seconds: float


def _build_sdk_client() -> Any:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Export GEMINI_API_KEY before running with --execute."
        )
    try:
        from google import genai
    except ImportError as exc:
        raise ImportError(
            "google-genai SDK is required for --execute mode. "
            "Install it with: pip install google-genai"
        ) from exc
    return genai.Client(api_key=api_key)


def _build_generate_config(
    *,
    thinking_level: str,
    media_resolution: str,
    max_output_tokens: int | None = None,
    temperature: float | None = None,
) -> Any:
    kwargs: dict[str, Any] = {
        "thinking_config": {"thinking_level": thinking_level},
        "media_resolution": MEDIA_RESOLUTION_SDK[media_resolution],
    }
    if max_output_tokens is not None:
        kwargs["max_output_tokens"] = max_output_tokens
    if temperature is not None:
        kwargs["temperature"] = temperature

    try:
        from google.genai import types

        thinking_cfg = types.ThinkingConfig(thinking_level=thinking_level)
        cfg_kwargs: dict[str, Any] = {
            "thinking_config": thinking_cfg,
            "media_resolution": MEDIA_RESOLUTION_SDK[media_resolution],
        }
        if max_output_tokens is not None:
            cfg_kwargs["max_output_tokens"] = max_output_tokens
        if temperature is not None:
            cfg_kwargs["temperature"] = temperature
        return types.GenerateContentConfig(**cfg_kwargs)
    except ImportError:
        return kwargs


class GeminiClient:
    """Thin wrapper over ``google-genai`` enforcing allow-list, thinking_level=low, and CostMeter."""

    def __init__(
        self,
        model: str,
        cost_meter: CostMeter,
        *,
        thinking_level: str = DEFAULT_THINKING_LEVEL,
        media_resolution: str = DEFAULT_MEDIA_RESOLUTION,
        est_thinking_tokens: int = DEFAULT_EST_THINKING_TOKENS,
        sdk_client: Any | None = None,
    ) -> None:
        self.model = validate_model(model)
        if thinking_level != "low":
            raise ValueError("thinking_level must be 'low' for budgeted Gemini 4 runs.")
        if media_resolution not in MEDIA_RESOLUTION_TOKENS:
            raise ValueError(
                f"Unsupported media_resolution {media_resolution!r}. "
                f"Choose from: {', '.join(MEDIA_RESOLUTION_TOKENS)}."
            )
        self.cost_meter = cost_meter
        self.thinking_level = thinking_level
        self.media_resolution = media_resolution
        self.est_thinking_tokens = int(est_thinking_tokens)
        self._client = sdk_client if sdk_client is not None else _build_sdk_client()

    def __repr__(self) -> str:
        return (
            f"GeminiClient(model={self.model!r}, thinking_level={self.thinking_level!r}, "
            f"media_resolution={self.media_resolution!r})"
        )

    def generate(
        self,
        prompt: str,
        *,
        image: Any | None = None,
        call_id: str | None = None,
        mode: str | None = None,
        est_visible_output_tokens: int = 120,
        max_output_tokens: int | None = None,
        temperature: float | None = 0.0,
    ) -> GenerateResult:
        """Check budget, call Gemini 4 with ``thinking_level=low``, and record actual cost."""
        validate_model(self.model)
        est_usd = estimate_call_cost_usd(
            self.model,
            prompt,
            has_image=image is not None,
            media_resolution=self.media_resolution,
            est_visible_output_tokens=est_visible_output_tokens,
            est_thinking_tokens=self.est_thinking_tokens,
        )
        self.cost_meter.check_budget(est_usd)

        contents: list[Any] = [image, prompt] if image is not None else [prompt]
        config = _build_generate_config(
            thinking_level=self.thinking_level,
            media_resolution=self.media_resolution,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
        )

        t0 = time.monotonic()
        response = self._client.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        dt = time.monotonic() - t0

        usage = extract_usage(response)
        entry = self.cost_meter.record(
            model=self.model,
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            thinking_tokens=usage["thinking_tokens"],
            call_id=call_id,
            mode=mode,
        )
        text = getattr(response, "text", None)
        if text is None and isinstance(response, dict):
            text = response.get("text", "")
        return GenerateResult(
            text=(text or "").strip(),
            usage=usage,
            cost_entry=entry,
            seconds=dt,
        )
