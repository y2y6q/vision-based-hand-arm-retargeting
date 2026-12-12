"""localize_model_xml: another computer's asset paths -> this one's (torch-free)."""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_paths import localize_model_xml  # noqa: E402


def test_paths_are_moved_to_this_computer(tmp_path):
    robo = tmp_path / "env" / "robosuite"
    libero = tmp_path / "code" / "third_party" / "LIBERO"
    for path in (robo / "models/assets/robots/panda/meshes/link3.stl",
                 libero / "libero/libero/assets/stable_hope_objects/butter/texture_map.png"):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"x")
    kept = tmp_path / "here.stl"
    kept.write_bytes(b"x")
    anchors = (("site-packages/robosuite/", robo), ("third_party/libero/", libero))
    # paths of other computers (none exists here): a Windows one with a backslash, a lower-case LIBERO one
    xml = ('<mesh file="Q:\\elsewhere/.venv-libero/Lib/site-packages/robosuite/models/assets/robots/'
           'panda/meshes/link3.stl"/><texture file="q:/elsewhere/third_party/libero/libero/libero/assets/'
           'stable_hope_objects/butter/texture_map.png"/><mesh file="{}"/><mesh file="/nowhere/site-packages/'
           'robosuite/missing.stl"/><mesh meshfile="a/b.stl"/>').format(kept.as_posix())
    out = localize_model_xml(xml, anchors)
    assert 'file="{}"'.format((robo / "models/assets/robots/panda/meshes/link3.stl").as_posix()) in out
    assert 'file="{}"'.format(
        (libero / "libero/libero/assets/stable_hope_objects/butter/texture_map.png").as_posix()) in out
    assert 'file="{}"'.format(kept.as_posix()) in out  # exists here: kept
    assert 'file="/nowhere/site-packages/robosuite/missing.stl"' in out  # not found here: left for MuJoCo to name
    assert 'meshfile="a/b.stl"' in out
