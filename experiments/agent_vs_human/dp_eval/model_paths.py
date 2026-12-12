"""Saved MuJoCo models name their meshes and textures with absolute paths of the computer that made them
(``E:\\hand_arm_retargeting\\...`` on the laptop, ``/scratch/.../avh_eval/code/...`` and the conda env on
Rivanna). ``localize_model_xml`` points every such path that does not exist here at the same file here:
robosuite's own assets, LIBERO's assets and the project's Shadow hand. The files are the same versions on both
computers (robosuite 1.4.0, LIBERO 8f1084e, assets/shadow_hand from the code zip); only where they live
differs. Paths that already exist are kept; a path that cannot be found here is left as it is (MuJoCo then
names it in its error).
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[3]
_FILE_ATTR = re.compile(r'\bfile="([^"]+)"')


def default_anchors() -> Tuple[Tuple[str, Path], ...]:
    """(lower-case path piece, the folder it stands for here)."""
    import robosuite

    return (("site-packages/robosuite/", Path(robosuite.__file__).resolve().parent),
            ("third_party/libero/", ROOT / "third_party" / "LIBERO"),
            ("assets/shadow_hand/", ROOT / "assets" / "shadow_hand"))


def localize_model_xml(xml: str, anchors: Optional[Sequence[Tuple[str, Path]]] = None) -> str:
    anchors = default_anchors() if anchors is None else anchors

    def here(match: "re.Match[str]") -> str:
        value = match.group(1)
        if Path(value).exists():
            return match.group(0)
        slashed = value.replace("\\", "/")
        lower = slashed.lower()  # the laptop's editable LIBERO install wrote "third_party/libero/"
        for piece, base in anchors:
            at = lower.find(piece)
            if at >= 0:
                candidate = Path(base) / slashed[at + len(piece):]
                if candidate.exists():
                    return 'file="{}"'.format(candidate.as_posix())
        return match.group(0)

    return _FILE_ATTR.sub(here, xml)
