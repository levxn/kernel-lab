import pytest
from helpers import cases, check_backend


@pytest.mark.parametrize("name,dims,dtype", cases("matmul"))
def test_matmul_backend_matches_reference(name, dims, dtype):
    check_backend("matmul", name, dims, dtype)
