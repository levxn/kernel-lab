import pytest
from helpers import cases, check_backend


@pytest.mark.parametrize("name,dims,dtype", cases("attention"))
def test_attention_backend_matches_reference(name, dims, dtype):
    check_backend("attention", name, dims, dtype)
