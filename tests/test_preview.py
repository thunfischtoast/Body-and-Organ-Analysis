"""TotalSegmentator's preview must not leave rendering threads in the worker.

Rendering in the worker process left one Mesa OpenGL context, with its threads
and buffers, behind per task, until the kernel OOM-killed the worker.
"""

import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

import body_organ_analysis  # noqa: F401  (puts _external on sys.path)

# isort: split
from totalsegmentator.map_to_binary import class_map
from totalsegmentator.preview import generate_preview

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("Xvfb") is None,
    reason="needs Linux with Xvfb",
)


def _thread_count() -> int:
    return len(list(Path("/proc/self/task").iterdir()))


def test_preview_leaves_no_threads(tmp_path: Path) -> None:
    ct = nib.Nifti1Image(np.zeros((40, 40, 40), dtype=np.float32), np.eye(4))
    roi = np.zeros(ct.shape, dtype=np.uint8)
    roi[10:20, 10:20, 10:20] = {v: k for k, v in class_map["total"].items()}["spleen"]
    out = tmp_path / "preview_total.png"

    # The first call may start threads that libraries keep for the whole process.
    generate_preview(ct, out, roi, 20, "total")
    before = _thread_count()
    out.unlink()
    generate_preview(ct, out, roi, 20, "total")

    assert out.stat().st_size > 0
    assert _thread_count() == before
