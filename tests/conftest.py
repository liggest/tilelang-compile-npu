"""Skip tests marked npu when no Ascend device is available."""

from functools import cache

import pytest


@cache
def _npu_available() -> bool:
    from tilelang.ascend.target import check_ascend_availability

    return check_ascend_availability()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("npu") is not None and not _npu_available():
        pytest.skip("requires an available Ascend NPU")
