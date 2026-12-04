import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "make_samples", Path(__file__).parents[1] / "scripts" / "make_samples.py"
)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_build_cmd_reencodes_and_cuts_after_input() -> None:
    cmd = mod.build_cmd(Path("a.mp4"), Path("b.mp4"), 5.0, 10.0)
    assert cmd.index("-i") < cmd.index("-ss")  # accurate cut
    assert "libx264" in cmd and "copy" not in cmd
