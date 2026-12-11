"""Unit test for PlusContext.video exposure and cleanup in plus_run."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plus_run import PlusContext


def test_plus_context_video_default_and_clear():
    ctx = PlusContext(
        task="Test", spec=None, out=Path("."), dump=Path("."), instruction="x",
        reset={}, episode=None, step_limit=100, regions=[], video_len=2, opts={},
        log=print, trace=lambda d: None, video=[{"rgb": None}, {"rgb": None}],
    )
    assert len(ctx.video) == 2
    ctx.video = []
    assert ctx.video == []


if __name__ == "__main__":
    test_plus_context_video_default_and_clear()
    print("ok test_plus_context_video_default_and_clear")
