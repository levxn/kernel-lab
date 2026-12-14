import pytest
from helpers import cases, check_backend


@pytest.mark.parametrize("name,dims,dtype", cases("layernorm"))
def test_layernorm_backend_matches_reference(name, dims, dtype):
    check_backend("layernorm", name, dims, dtype)
