import json

from kernel_lab.e2e import parse_mix, pick_best


def _row(backend, latency, status="ok", shape="model"):
    return {"op": "attention", "shape": shape, "backend": backend, "status": status, "latency_ms": latency}


def _write(tmp_path, rows):
    (tmp_path / "bench_attention.json").write_text(
        json.dumps({"op": "attention", "meta": {"dtype": "fp16"}, "rows": rows}))


def test_pick_best_chooses_fastest_registered_trainable_backend(tmp_path):
    _write(tmp_path, [_row("naive_pytorch", 0.2, "reference"), _row("sdpa_pytorch", 0.1),
                      _row("ghost_not_registered", 0.01),  # faster but not available here
                      _row("naive_pytorch", 9.0, "reference", shape="long")])
    assert pick_best("attention", tmp_path)[0] == "sdpa_pytorch"


def test_pick_best_ignores_failed_backends(tmp_path):
    _write(tmp_path, [_row("naive_pytorch", 0.2, "reference"), _row("sdpa_pytorch", 0.01, "failed_correctness")])
    assert pick_best("attention", tmp_path)[0] == "naive_pytorch"


def test_pick_best_without_results_falls_back_to_reference(tmp_path):
    assert pick_best("attention", tmp_path)[0] == "naive_pytorch"


def test_parse_mix():
    assert parse_mix("attn=triton_flash, layernorm=triton") == {"attn": "triton_flash", "layernorm": "triton"}
