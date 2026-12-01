"""Tests for scripts/retire_superseded_weeks.py (check-then-delete)."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" \
    / "retire_superseded_weeks.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("retire_weeks", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _mk(path: Path, nbytes: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * nbytes)


@pytest.fixture
def store(tmp_path):
    """A mirror with qr2 and qr3 dirs for two weeks plus state files."""
    mirror = tmp_path / "mirror"
    state = tmp_path / "state"
    state.mkdir()
    keys = []
    for w, ver in [("2026W20_2A", "l2b-v27-2026-267"),
                   ("2026W21_1A", "l2b-v27-2026-268")]:
        for i in range(2):
            name = f"level2_{w}_{i:04d}_1D1_spx_{ver}.fits"
            size = 100 + i
            _mk(mirror / w / ver / "1" / name, size)
            keys.append(f"{size}\tqr3/level2/{w}/{ver}/1/{name}")
        _mk(mirror / w / "l2b-v25-2026-140" / "1" / "old.fits", 50)
    # a week outside the request must be ignored
    keys.append("7\tqr3/level2/2026W30_1A/l2b-v27-2026-280/1/x.fits")
    (tmp_path / "sizes_keys.txt").write_text("\n".join(keys) + "\n")
    (tmp_path / "weeks.txt").write_text("2026W20_2A\n2026W21_1A\n")
    (state / "dirs_qr2.txt").write_text(
        "2025W19_1A/l2b-v20-2025-247\n2026W20_2A/l2b-v25-2026-140\n"
        "2026W21_1A/l2b-v25-2026-140\n")
    return tmp_path, mirror, state


def test_verify_passes_and_deletes(mod, store):
    tmp, mirror, state = store
    rc = mod.main(["--weeks-file", str(tmp / "weeks.txt"),
                   "--sizes-keys", str(tmp / "sizes_keys.txt"),
                   "--old-tag", "qr2", "--mirror", str(mirror),
                   "--state-dir", str(state)])
    assert rc == 0
    assert not (mirror / "2026W20_2A" / "l2b-v25-2026-140").exists()
    assert not (mirror / "2026W21_1A" / "l2b-v25-2026-140").exists()
    assert (mirror / "2026W20_2A" / "l2b-v27-2026-267").is_dir()
    assert (state / "dirs_qr2.txt").read_text() == \
        "2025W19_1A/l2b-v20-2025-247\n"
    retired = (state / "retired_qr2.txt").read_text().splitlines()
    assert len(retired) == 2
    assert retired[0].split("\t")[1:] == \
        ["2026W20_2A/l2b-v25-2026-140", "1", "50"]


def test_dry_run_keeps_everything(mod, store):
    tmp, mirror, state = store
    rc = mod.main(["--weeks-file", str(tmp / "weeks.txt"),
                   "--sizes-keys", str(tmp / "sizes_keys.txt"),
                   "--old-tag", "qr2", "--mirror", str(mirror),
                   "--state-dir", str(state), "--dry-run"])
    assert rc == 0
    assert (mirror / "2026W20_2A" / "l2b-v25-2026-140").is_dir()
    assert not (state / "retired_qr2.txt").exists()
    assert len((state / "dirs_qr2.txt").read_text().splitlines()) == 3


@pytest.mark.parametrize("damage", ["missing", "truncated"])
def test_any_failure_blocks_all_deletion(mod, store, damage):
    tmp, mirror, state = store
    victim = next((mirror / "2026W21_1A" / "l2b-v27-2026-268" / "1")
                  .glob("*.fits"))
    if damage == "missing":
        victim.unlink()
    else:
        victim.write_bytes(b"x")
    rc = mod.main(["--weeks-file", str(tmp / "weeks.txt"),
                   "--sizes-keys", str(tmp / "sizes_keys.txt"),
                   "--old-tag", "qr2", "--mirror", str(mirror),
                   "--state-dir", str(state)])
    assert rc == 2
    assert (mirror / "2026W20_2A" / "l2b-v25-2026-140").is_dir()
    assert (mirror / "2026W21_1A" / "l2b-v25-2026-140").is_dir()


def test_week_with_no_keys_fails(mod, store):
    tmp, mirror, state = store
    (tmp / "weeks.txt").write_text("2026W20_2A\n2026W99_1A\n")
    rc = mod.main(["--weeks-file", str(tmp / "weeks.txt"),
                   "--sizes-keys", str(tmp / "sizes_keys.txt"),
                   "--old-tag", "qr2", "--mirror", str(mirror),
                   "--state-dir", str(state)])
    assert rc == 2
    assert (mirror / "2026W20_2A" / "l2b-v25-2026-140").is_dir()


def test_wait_aborts_when_unit_dead(mod, tmp_path, monkeypatch):
    logf = tmp_path / "pull.log"
    logf.write_text("still going\n")
    monkeypatch.setattr(mod, "unit_active", lambda unit: False)
    assert not mod.wait_for_marker(logf, "finished", "sx-x", 0.01, 5)
    logf.write_text("7) s5cmd finished for qr3.\n")
    assert mod.wait_for_marker(logf, "finished", "sx-x", 0.01, 5)
