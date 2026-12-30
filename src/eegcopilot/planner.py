"""Optional second opinion from Claude.

Only the text fingerprint and the proposals leave the machine. No signal
samples are sent. The review works the same without this module.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel

MODEL = "claude-opus-5-6"

SYSTEM = (
    "You review EEG preprocessing proposals for a researcher. You see a text summary of one "
    "recording and the automatic proposals, never the signal. Point out proposals that look "
    "wrong for this recording, settings to reconsider, and what the researcher should check by "
    "eye. Be concrete, name channels and components, and keep each note to one or two short "
    "sentences. Do not repeat a proposal back when you agree with it."
)


class Note(BaseModel):
    step: Literal["channels", "segments", "components", "filters"]
    target: str
    advice: str


class Review(BaseModel):
    summary: str
    notes: list[Note]


def review(context: dict) -> dict:
    """Return {"summary": str, "notes": [...]} or raise RuntimeError with a plain message."""
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError("Install the optional extra: pip install 'eeg-copilot[planner]'.") from e

    try:
        response = anthropic.Anthropic().beta.messages.parse(
            model=MODEL,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=SYSTEM,
            messages=[{"role": "user", "content": json.dumps(context, indent=1)}],
            output_format=Review,
        )
    except anthropic.AuthenticationError as e:
        raise RuntimeError("Claude rejected the credentials. Run `ant auth login` or set ANTHROPIC_API_KEY.") from e
    except anthropic.APIConnectionError as e:
        raise RuntimeError("Could not reach the Claude API. Check the network connection.") from e
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"The Claude API returned an error ({e.status_code}).") from e
    except TypeError as e:  # raised by the client when it finds no credentials
        raise RuntimeError("No Claude credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY.") from e
    if response.stop_reason != "end_turn" or response.parsed_output is None:
        raise RuntimeError(f"Claude gave no usable review (stop reason: {response.stop_reason}).")
    return response.parsed_output.model_dump()
