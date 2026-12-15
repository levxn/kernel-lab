from kernel_lab.bench.harness import _add_ladder_speedups
from kernel_lab.registry import get_ladder, list_backends

OPS = ("attention", "layernorm", "matmul")


def test_every_op_has_exactly_one_level_0_backend_and_it_is_the_reference():
    for op in OPS:
        assert [name for level, name, _ in get_ladder(op) if level == 0] == ["naive_pytorch"]


def test_levels_are_unique_non_negative_integers_within_an_op():
    for op in OPS:
        levels = [level for level, _, _ in get_ladder(op)]
        assert all(isinstance(level, int) and level >= 0 for level in levels)
        assert len(levels) == len(set(levels)), f"two backends share a level in {op}: {levels}"


def test_get_ladder_is_sorted_and_lists_only_registered_backends():
    for op in OPS:
        ladder = get_ladder(op)
        assert [level for level, _, _ in ladder] == sorted(level for level, _, _ in ladder)
        assert all(name in list_backends(op) for _, name, _ in ladder)


def test_comparison_backends_have_no_level():
    assert list_backends("attention")["sdpa_pytorch"]["level"] is None


def test_speedup_is_measured_against_the_nearest_lower_level_and_skips_unlevelled_backends():
    rows = [{"level": 0, "latency_ms": 4.0}, {"level": 1, "latency_ms": 2.0},
            {"level": None, "latency_ms": 1.0}, {"level": 2, "latency_ms": 1.0}, {"level": 3}]  # last: not timed
    _add_ladder_speedups(rows)
    assert "speedup_vs_prev_level" not in rows[0]
    assert rows[1]["speedup_vs_prev_level"] == 2.0
    assert "speedup_vs_prev_level" not in rows[2]
    assert rows[3]["speedup_vs_prev_level"] == 2.0
    assert "speedup_vs_prev_level" not in rows[4]


def _fake_results():
    def row(shape, backend, level, ms, prev=None):
        return {"op": "layernorm", "shape": shape, "backend": backend, "level": level, "status": "ok", "tier": 1,
                "latency_ms": ms, "speedup_vs_naive": 4.0 / ms, "speedup_vs_prev_level": prev,
                "tflops": 1.0, "gbps": 100.0, "peak_mem_mib": 4.0, "max_abs_err": 1e-3}
    rows = []
    for shape, scale in (("model", 1.0), ("wide", 3.0)):
        rows += [row(shape, "naive_pytorch", 0, 4.0 * scale), row(shape, "triton_3pass", 1, 2.0 * scale, 2.0),
                 row(shape, "triton_2pass", 2, 1.5 * scale, 1.33), row(shape, "triton", 3, 1.0 * scale, 1.5),
                 row(shape, "sdpa_like_reference", None, 1.2 * scale)]
    meta = {"device_name": "GPU", "device": "cuda", "dtype": "fp16", "torch": "2.0", "triton": "3.0", "timestamp": "now"}
    return {"op": "layernorm", "meta": meta, "rows": rows}


def test_markdown_table_shows_levels_and_gains():
    from kernel_lab.bench.report import markdown_table
    table = markdown_table(_fake_results())
    assert "| level |" in table and "vs prev level" in table
    assert "L2" in table and "2.00x" in table


def test_ladder_chart_is_drawn_when_there_are_at_least_three_levels(tmp_path):
    import pytest
    pytest.importorskip("matplotlib")
    from kernel_lab.bench.report import plot_ladder
    out = plot_ladder(_fake_results(), tmp_path / "ladder.png")
    assert out is not None and (tmp_path / "ladder.png").stat().st_size > 1000


def test_no_ladder_chart_for_fewer_than_three_levels(tmp_path):
    from kernel_lab.bench.report import plot_ladder
    data = _fake_results()
    data["rows"] = [r for r in data["rows"] if r["level"] in (0, 1, None)]
    assert plot_ladder(data, tmp_path / "ladder.png") is None
