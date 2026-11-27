import os

import pytest

from common.runtime import configure


@pytest.fixture(scope="session", autouse=True)
def config():
    # Keep training smoke tests usable on any machine with the CPU runtime installed.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    return configure()
