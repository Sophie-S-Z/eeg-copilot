"""Optional second opinion from Claude.

Only the text fingerprint and the proposals leave the machine. No signal
samples are sent. The review works the same without this module.
"""

from __future__ import annotations

import json
from typing import Literal

import anthropic
import pydantic

MODEL = "claude-opus-5-6"
TIMEOUT_S = 120.0
LOGIN = "Run `ant auth login` or set ANTHROPIC_API_KEY."
INCOMPLETE = "Claude's answer was incomplete. Try again."

SYSTEM = (
    "You review EEG preprocessing proposals for a researcher. You see a text summary of one "
    "recording and the automatic proposals, never the signal. Point out proposals that look "
    "wrong for this recording, settings to reconsider, and what the researcher should check by "
    "eye. Be concrete, name channels and components, and keep each note to one or two short "
    "sentences. Do not repeat a proposal back when you agree with it."
)


class Note(pydantic.BaseModel):
    step: Literal["channels", "segments", "components", "filters"]
    target: str
    advice: str


class Review(pydantic.BaseModel):
    summary: str
    notes: list[Note]


def _client() -> anthropic.Anthropic:
    return anthropic.Anthropic(timeout=TIMEOUT_S, max_retries=1)


def review(context: dict) -> dict:
    """Return {"summary": str, "notes": [...]} or raise RuntimeError with a plain message."""
    try:
        raw = _client().beta.messages.with_raw_response.parse(
            model=MODEL,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=SYSTEM,
            messages=[{"role": "user", "content": json.dumps(context, indent=1)}],
            output_format=Review,
        )
        body = raw.http_response.json()
        if body.get("stop_reason") == "refusal":  # check before parsing, since a refusal may hold partial JSON
            why = (body.get("stop_details") or {}).get("explanation")
            raise RuntimeError("Claude declined to review this recording." + (f" {why}" if why else ""))
        response = raw.parse()
    except anthropic.AuthenticationError as e:
        raise RuntimeError(f"Claude rejected the credentials. {LOGIN}") from e
    except anthropic.APITimeoutError as e:
        raise RuntimeError(f"Claude did not answer within {TIMEOUT_S:.0f} s. Try again.") from e
    except anthropic.APIConnectionError as e:
        raise RuntimeError("Could not reach the Claude API. Check the network connection.") from e
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"The Claude API returned an error ({e.status_code}).") from e
    except TypeError as e:
        if "authentication" in str(e):  # the client raises this when it finds no credentials
            raise RuntimeError(f"No Claude credentials found. {LOGIN}") from e
        raise RuntimeError("The installed anthropic package is too old. Run: pip install -U anthropic") from e
    except (pydantic.ValidationError, json.JSONDecodeError) as e:  # the answer did not match the schema
        raise RuntimeError(INCOMPLETE) from e
    if response.stop_reason != "end_turn" or response.parsed_output is None:
        raise RuntimeError(INCOMPLETE)
    return response.parsed_output.model_dump()
