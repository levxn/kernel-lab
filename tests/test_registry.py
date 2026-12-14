import pytest

from kernel_lab.registry import get_backend, list_backends


def test_reference_backends_exist_for_every_op():
    for op in ("attention", "layernorm", "matmul"):
        assert "naive_pytorch" in list_backends(op)


def test_unknown_backend_lists_available_ones():
    with pytest.raises(KeyError) as e:
        get_backend("attention", "does_not_exist")
    assert "naive_pytorch" in str(e.value)
