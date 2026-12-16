"""Load real episodes at pinned commits. Run with: pytest --run-network tests/test_load_network.py"""

import numpy as np
import pytest

pytest.importorskip("lerobot", reason="needs the [lerobot] extra")

from demo_qc.load import DemoDataset, default_camera  # noqa: E402

pytestmark = pytest.mark.network

CASES = [
    # dataset, pinned commit, episode, expected label
    ("lerobot/svla_so101_pickplace", "f641879e22172be7e8161d5e6c1503c2d2feb657", 0, ""),
    ("armnet/armnetbench_v01_lerobot_so101", "1db69c82b589c7172ee31a6b8f7ef58d1fc2c663", 1500, None),
]


@pytest.mark.parametrize("repo_id, revision, ep_index, label", CASES)
def test_loads_one_episode_and_one_frame(repo_id, revision, ep_index, label):
    ds = DemoDataset(repo_id, episodes=[ep_index], revision=revision)
    ep = ds.episode(ep_index)
    assert ep.length > 10 and ep.timestamps[0] == 0.0
    assert np.all(np.diff(ep.timestamps) > 0)
    assert ep.state.shape == ep.action.shape == (ep.length, len(ep.joint_names))
    if label is not None:
        assert ep.label == label
    else:
        assert ep.label in ("successful", "failure", "suboptimal")
    (frame,) = ep.frames([ep.duration / 2], max_side=160)
    assert frame.ndim == 3 and frame.shape[2] == 3 and max(frame.shape[:2]) <= 160
    assert default_camera(ep.camera_keys) in ep.camera_keys
