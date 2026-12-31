"""The second opinion against a fake Claude API. No key or network is needed."""

import json
import types

import pytest

anthropic = pytest.importorskip("anthropic")
planner = pytest.importorskip("eegcopilot.planner")
try:
    import httpx2 as httpx  # newer SDKs ship their own fork of httpx
except ImportError:
    import httpx

REVIEW = {"summary": "Looks fine.", "notes": [{"step": "channels", "target": "T7", "advice": "Check it."}]}


def _message(text: str, stop_reason: str = "end_turn", **extra) -> dict:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": planner.MODEL,
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    } | extra


def _fake(monkeypatch, handler, **kw):
    """Send the planner's requests to `handler` instead of the network."""
    client = anthropic.Anthropic(
        max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler)), **({"api_key": "k"} | kw)
    )
    monkeypatch.setattr(planner, "_client", lambda: client)


def _answer(status: int, body: dict):
    return lambda request: httpx.Response(status, json=body)


def test_review_returns_the_parsed_notes_and_sends_the_documented_request(monkeypatch):
    seen = {}

    def handler(request):
        seen["body"], seen["beta"] = json.loads(request.content), request.headers.get("anthropic-beta")
        return httpx.Response(200, json=_message(json.dumps(REVIEW)))

    _fake(monkeypatch, handler)
    assert planner.review({"fingerprint": {"file": "x.edf"}}) == REVIEW
    assert seen["body"]["model"] == "claude-opus-5-6" and seen["body"]["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in seen["beta"]
    assert "x.edf" in seen["body"]["messages"][0]["content"]


def test_client_has_a_timeout_and_one_retry(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    client = planner._client()
    assert client.timeout == planner.TIMEOUT_S and client.max_retries == 1


def _raise(exc):
    def handler(request):
        raise exc(request)

    return handler


@pytest.mark.parametrize(
    ("handler", "message"),
    [
        (_answer(401, {"type": "error", "error": {"type": "authentication_error", "message": "x"}}), "rejected"),
        (_answer(529, {"type": "error", "error": {"type": "overloaded_error", "message": "x"}}), "error (529)"),
        (_raise(lambda r: httpx.ConnectError("down", request=r)), "Could not reach"),
        (_raise(lambda r: httpx.ReadTimeout("slow", request=r)), "did not answer within 120 s"),
        (_answer(200, _message('{"summary": "cut off')), "incomplete"),
        (_answer(200, _message('{"summary": 1, "notes": "x"}')), "incomplete"),
        (_answer(200, _message(json.dumps(REVIEW), "schema_enforcement_failed")), "incomplete"),
        (_answer(200, _message(json.dumps(REVIEW), "max_tokens")), "incomplete"),
        (
            _answer(200, _message("", "refusal", stop_details={"type": "refusal", "explanation": "Off topic."})),
            "declined to review this recording. Off topic.",
        ),
    ],
)
def test_errors_become_plain_messages(monkeypatch, handler, message):
    _fake(monkeypatch, handler)
    with pytest.raises(RuntimeError, match=message.replace("(", r"\(").replace(")", r"\)")):
        planner.review({})


def test_missing_credentials_say_how_to_log_in(monkeypatch, tmp_path):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))  # no saved `ant auth login` profile
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    _fake(monkeypatch, _answer(200, _message(json.dumps(REVIEW))), api_key=None)
    with pytest.raises(RuntimeError, match="No Claude credentials found"):
        planner.review({})


def test_an_old_sdk_is_not_reported_as_missing_credentials(monkeypatch):
    def parse(**kw):
        raise TypeError("parse() got an unexpected keyword argument 'fallbacks'")

    raw = types.SimpleNamespace(parse=parse)
    old = types.SimpleNamespace(beta=types.SimpleNamespace(messages=types.SimpleNamespace(with_raw_response=raw)))
    monkeypatch.setattr(planner, "_client", lambda: old)
    with pytest.raises(RuntimeError, match="too old"):
        planner.review({})
