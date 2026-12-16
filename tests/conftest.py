"""Shared test setup. Tests marked `network` download real datasets and only run with --run-network."""

import pytest

from demo_qc.testing import packed_mp4


@pytest.fixture
def packed_video(tmp_path):
    """A real MP4 laid out like LeRobot v3.0: two 2 s episodes at 10 fps in one file.

    File frame i is solid grey i * GREY_STEP; read it back with `demo_qc.testing.grey_index`.
    The camera is `demo_qc.testing.FRONT`.
    """
    return packed_mp4(tmp_path)


def pytest_addoption(parser):
    parser.addoption("--run-network", action="store_true", help="run tests that download real datasets")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-network"):
        return
    skip = pytest.mark.skip(reason="needs the network; run with --run-network")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)
