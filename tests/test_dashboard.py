"""The dashboard server is stdlib-only, so these tests need neither torch nor a GPU."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from kernel_lab.dashboard import make_server


@pytest.fixture
def server(tmp_path):
    results, vis = tmp_path / "results", tmp_path / "vis"
    results.mkdir()
    vis.mkdir()
    lines = [
        {"type": "start", "tag": "t", "device": "cpu", "steps": 2},
        {"type": "step", "step": 1, "loss": 3.0, "ms": 5.0, "tok_s": 100.0, "mem_mib": None},
        {"type": "end", "val_loss": 2.5},
    ]
    (results / "live_t.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n{partial")
    (vis / "ok.png").write_bytes(b"\x89PNG fake")
    (tmp_path / "secret.png").write_bytes(b"secret")
    srv = make_server("127.0.0.1", 0, results, vis)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def get(url):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""


def test_page_is_served(server):
    status, body = get(server + "/")
    assert status == 200 and b"kernel-lab" in body


def test_runs_api_parses_live_log_and_ignores_partial_line(server):
    status, body = get(server + "/api/runs")
    runs = json.loads(body)
    assert status == 200 and len(runs) == 1
    assert runs[0]["tag"] == "t" and runs[0]["status"] == "finished" and len(runs[0]["steps"]) == 1


def test_images_are_served_but_paths_cannot_escape(server):
    assert get(server + "/img/ok.png")[0] == 200
    assert get(server + "/img/missing.png")[0] == 404
    assert get(server + "/img/../secret.png")[0] == 404
    assert get(server + "/img/..%2Fsecret.png")[0] == 404
