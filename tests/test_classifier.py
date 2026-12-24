import base64
import io
import json
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from pickup_detector import ChatModel, Verdict

AUDIO = np.linspace(-1, 1, 1600, dtype=np.float32)


class Endpoint(BaseHTTPRequestHandler):
    """A chat endpoint on this machine. Each test sets what it answers."""

    status = 200
    body = b""
    delay_s = 0.0
    location = None

    def do_POST(self):
        payload = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append((self.path, dict(self.headers), json.loads(payload)))
        time.sleep(self.delay_s)
        self._answer()

    def do_GET(self):
        self.server.requests.append((self.path, dict(self.headers), None))
        self.location, self.status = None, 200
        self._answer()

    def _answer(self):
        self.send_response(self.status)
        if self.location:
            self.send_header("Location", self.location)
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *args):
        pass


@pytest.fixture
def serve(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    servers = []

    def start(answer=None, **settings):
        if answer is not None:
            settings["body"] = json.dumps({"choices": [{"message": {"content": answer}}]}).encode()
        server = HTTPServer(("127.0.0.1", 0), type("Handler", (Endpoint,), settings))
        server.requests = []
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        servers.append(server)
        return server, f"http://127.0.0.1:{server.server_port}/v1"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    ("answer", "verdict"),
    [
        ("live", Verdict.LIVE),
        (" Live.\n", Verdict.LIVE),
        ("AUTOMATED", Verdict.AUTOMATED),
        ("not live", Verdict.UNKNOWN),
        ("live or automated", Verdict.UNKNOWN),
        ("I cannot tell", Verdict.UNKNOWN),
        ("", Verdict.UNKNOWN),
    ],
)
def test_only_a_clean_answer_is_a_verdict(serve, answer, verdict):
    _, url = serve(answer)
    assert ChatModel(url, "some-model").classify(AUDIO) is verdict


@pytest.mark.parametrize(
    "settings",
    [
        {"status": 500, "body": b"live"},
        {"status": 402, "body": b"{}"},
        {"body": b"live"},
        {"body": b""},
        {"body": b"\xff\xfe"},
        {"body": b"[]"},
        {"body": b'{"choices": []}'},
        {"body": b'{"choices": [{"message": {"content": null}}]}'},
        {"body": b'{"choices": [{"message": {"content": ["live"]}}]}'},
        {"body": b'{"error": "live"}'},
    ],
)
def test_a_bad_response_is_unknown(serve, settings):
    _, url = serve(**settings)
    chat = ChatModel(url, "some-model")
    assert chat.classify(AUDIO) is Verdict.UNKNOWN
    assert chat.read_prompt("Press 1.") is None


def test_a_slow_endpoint_is_unknown(serve):
    _, url = serve("live", delay_s=0.5)
    assert ChatModel(url, "some-model", timeout_s=0.1).classify(AUDIO) is Verdict.UNKNOWN


def test_an_unreachable_endpoint_is_unknown(serve):
    server, url = serve("live")
    server.shutdown()
    server.server_close()
    assert ChatModel(url, "some-model").classify(AUDIO) is Verdict.UNKNOWN


def test_failures_are_logged_without_the_key(serve, caplog):
    _, url = serve(status=401)
    ChatModel(url, "some-model", "secret-key").classify(AUDIO)
    assert "401" in caplog.text
    assert "secret-key" not in caplog.text


def test_the_request_carries_the_model_the_key_and_the_audio(serve):
    server, url = serve("live")
    ChatModel(url + "/", "some-model", "secret-key").classify(AUDIO)
    ((path, headers, body),) = server.requests
    assert path == "/v1/chat/completions"
    assert headers["Authorization"] == "Bearer secret-key"
    assert body["model"] == "some-model"
    part = body["messages"][1]["content"][0]
    assert part["type"] == "input_audio"
    assert part["input_audio"]["format"] == "wav"
    with wave.open(io.BytesIO(base64.b64decode(part["input_audio"]["data"]))) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        samples = np.frombuffer(wav.readframes(wav.getnframes()), "<i2") / 32767
    np.testing.assert_allclose(samples, AUDIO, atol=1e-4)


def test_settings_come_from_the_environment(serve, monkeypatch):
    server, url = serve("live")
    monkeypatch.setenv("PICKUP_BASE_URL", url)
    monkeypatch.setenv("PICKUP_MODEL", "from-env")
    monkeypatch.setenv("PICKUP_API_KEY", "")
    assert ChatModel().classify(AUDIO) is Verdict.LIVE
    ((_, headers, body),) = server.requests
    assert body["model"] == "from-env"
    assert "Authorization" not in headers


def test_the_key_does_not_follow_a_redirect(serve):
    server, url = serve(status=302, location="/elsewhere")
    ChatModel(url, "some-model", "secret-key").classify(AUDIO)
    (_, first, _), (path, second, _) = server.requests
    assert path == "/elsewhere"
    assert "Authorization" in first
    assert "Authorization" not in second


@pytest.mark.parametrize(("url", "model"), [("", "m"), ("http://localhost", ""), ("file:///etc/hosts", "m")])
def test_missing_or_odd_settings_are_an_error(monkeypatch, url, model):
    monkeypatch.delenv("PICKUP_BASE_URL", raising=False)
    monkeypatch.delenv("PICKUP_MODEL", raising=False)
    with pytest.raises(ValueError, match="base URL"):
        ChatModel(url, model)


def test_reading_a_prompt_returns_the_raw_answer(serve):
    server, url = serve('{"action": "press", "value": "4"}')
    assert (
        ChatModel(url, "m").read_prompt("press 4 to keep your place") == '{"action": "press", "value": "4"}'
    )
    assert server.requests[0][2]["messages"][1]["content"] == "press 4 to keep your place"
