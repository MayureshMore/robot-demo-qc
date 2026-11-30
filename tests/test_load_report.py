import pandas as pd
import pytest

from demo_qc.checks import DatasetContext, scan_episodes
from demo_qc.load import default_camera, parse_episode_spec, resolve_camera
from demo_qc.report import bar_chart_svg, histogram_svg, reasons, write_csv, write_html

from .conftest import make_episode, make_cfg


def test_parse_episode_spec():
    assert parse_episode_spec("0-3,7, 9-10") == [0, 1, 2, 3, 7, 9, 10]
    assert parse_episode_spec("") is None


def test_camera_selection():
    keys = ["observation.images.wrist", "observation.images.top", "observation.images.front"]
    assert default_camera(keys) == "observation.images.front"
    assert default_camera(["observation.images.wrist", "observation.images.cam_high"]) == "observation.images.cam_high"
    assert resolve_camera("top", keys) == "observation.images.top"
    with pytest.raises(ValueError):
        resolve_camera("side", keys)


def test_frames_use_episode_offset_in_packed_file(packed_video):
    """Episode 1 starts 2.0 s into the shared file: t=0 must be global frame 20, not frame 0."""
    cam = "observation.images.front"
    times = [1.5, 0.0, 0.5, 1.9]  # out of order on purpose
    grey = [float(f.mean()) for f in packed_video.frames(1, cam, times)]
    assert grey == pytest.approx([(20 + round(t * 10)) * 6 for t in times], abs=4)
    assert max(packed_video.frames(0, cam, [0.0], max_side=32)[0].shape[:2]) == 32


def test_iter_range_relative_times(packed_video):
    got = list(packed_video.iter_range(1, "observation.images.front", 0.5, 1.0))
    times = [round(t, 2) for t, _ in got]
    assert times[0] == pytest.approx(0.5) and times[-1] == pytest.approx(1.0)
    assert float(got[0][1].mean()) == pytest.approx(25 * 6, abs=4)  # global frame 25


def test_svg_charts_render():
    svg = bar_chart_svg(["Idle time", "Jerkiness"], [3, 0], total=10)
    assert svg.startswith("<svg") and "3 of 10 episodes" in svg
    assert "2 episode(s)" in histogram_svg([50.0, 90.0, 91.0, float("nan")])


def test_report_end_to_end(tmp_path, clean_set):
    bad = make_episode(index=99, pause=(3.0, 7.0), seconds=10.0, grasps=3,
                       info={"policy_type": "act", "success_class": "failure", "success": 0})
    eps = [make_episode(index=e.index, seed=e.index, seconds=e.duration,
                        info={"policy_type": "teleoperated", "success_class": "successful", "success": 1}) for e in clean_set] + [bad]
    cfg = make_cfg()
    ctx = DatasetContext.from_episodes(eps, cfg, "so101_follower")
    df = scan_episodes(eps, ctx, cfg, skip=["camera"], dataset="local/test")
    write_csv(df, tmp_path / "scan.csv")
    html = write_html(df, tmp_path / "report.html", repo_id="local/test", fps=30, cameras=[], cfg=cfg, ctx=ctx,
                      skipped=["camera"]).read_text()
    for needle in ("Demo quality report", "Worst", "Episode 99", "How each check works", "Flags vs. dataset success labels",
                   "prefers-color-scheme: dark", "Worst at"):
        assert needle in html
    row = df.set_index("episode_index").loc[99]
    rs = reasons(row)
    assert any("pause" in r for r in rs) and any("Worst moment" in r for r in rs)
    assert len(pd.read_csv(tmp_path / "scan.csv")) == len(eps)
