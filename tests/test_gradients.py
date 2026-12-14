import pytest
from helpers import check_gradients, grad_cases


@pytest.mark.parametrize("op,name,dims", grad_cases())
def test_trainable_backend_gradients_match_reference(op, name, dims):
    check_gradients(op, name, dims)
