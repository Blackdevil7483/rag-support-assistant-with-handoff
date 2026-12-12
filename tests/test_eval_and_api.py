import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from support.evaluate import run_eval
from support.server import make_handler

CASES = Path(__file__).resolve().parent.parent / "eval" / "cases.jsonl"


def test_offline_eval_meets_the_bar(settings):
    results, metrics = run_eval(settings, CASES)
    wrong, _ = metrics["answered_when_it_should_not"]
    ok, total = metrics["overall"]
    assert wrong == 0, [r.q for r in results if r.expect != "answer" and r.got == "answer"]
    assert ok / total >= 0.85


def test_http_api(assistant):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(assistant))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # ignore any HTTP_PROXY
    try:
        req = urllib.request.Request(
            base + "/chat",
            data=json.dumps({"message": "Where is my data stored?"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        body = json.load(opener.open(req))
        assert "Frankfurt" in body["text"]
        assert body["session_id"] and body["sources"]

        with opener.open(base + "/health") as resp:
            assert json.load(resp)["ok"] is True
    finally:
        server.shutdown()
