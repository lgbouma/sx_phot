"""Tests for sx_phot.image_index."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sx_phot.image_index import (
    decode_image_key,
    encode_image_key,
    images_containing,
    parse_filename,
    parse_obscore_snapshot,
    release_code,
    release_tag,
    scan_local_store,
    shard_name,
)


def test_image_key_roundtrip():
    """Keys decode back to their components and stay unique."""
    cases = [
        ("2025W19_2B_0422_1", 1, 2),
        ("2026W30_1A_9999_9", 6, 3),
        ("2025W17_4D_0001_0", 4, 2),
        ("2025W19_2B_0422_1", 1, 10),  # DR1 copy of the first image
    ]
    keys = []
    for obs_id, det, qr in cases:
        key = encode_image_key(obs_id, det, qr)
        dec = decode_image_key(key)
        assert dec["obs_id"] == obs_id
        assert dec["det"] == det
        assert dec["qr"] == qr
        assert dec["week_cam"] == obs_id[:10]
        keys.append(key)
    assert len(set(keys)) == len(keys)
    assert max(keys) < 2**62


def test_release_codes():
    """qrN -> N, drN -> 9 + N, from tags and collection names."""
    assert release_code("qr2") == 2
    assert release_code("spherex_qr3_deep") == 3
    assert release_code("dr1") == 10
    assert release_code("spherex_dr1") == 10
    assert release_code("spherex_dr1_deep") == 10
    assert release_code("local_dr1") == 10
    assert release_code("spherex_cube") is None
    assert release_tag(2) == "qr2"
    assert release_tag(10) == "dr1"


def test_load_week_tags_lowest_release(tmp_path: Path):
    """A week listed under qr2 and dr1 maps to qr2 (lowest code)."""
    from sx_phot.image_index import load_week_tags

    (tmp_path / "weeks_qr2.txt").write_text("2025W18_1B\n2026W21_1A\n")
    (tmp_path / "weeks_dr1.txt").write_text("2025W18_1B\n")
    (tmp_path / "weeks_qr3.txt").write_text("2026W21_1A\n2026W30_1B\n")
    assert load_week_tags(tmp_path) == {
        "2025W18_1B": 2, "2026W21_1A": 2, "2026W30_1B": 3}


def test_image_key_rejects_bad_obs_id():
    """Malformed observation ids raise."""
    with pytest.raises(ValueError):
        encode_image_key("2025W19_2B_422_1", 1, 2)


def test_parse_filename():
    """Level-2 filenames parse into (obs_id, det, version)."""
    name = "level2_2025W19_2B_0422_1D1_spx_l2b-v20-2025-247.fits"
    assert parse_filename(name) == ("2025W19_2B_0422_1", 1, "l2b-v20-2025-247")
    retry = "level2_2026W30_1B_0001_1D3_spx_l2b_retry-v27-2026-223.fits"
    assert parse_filename(retry) == (
        "2026W30_1B_0001_1", 3, "l2b_retry-v27-2026-223"
    )
    assert parse_filename("something_else.fits") is None
    assert shard_name("2025W19_2B", "l2b-v20-2025-247", 1) == (
        "2025W19_2B__l2b-v20-2025-247__D1"
    )


def test_scan_local_store(tmp_path: Path):
    """The store scanner finds files at the expected depth."""
    d = tmp_path / "2025W19_2B" / "l2b-v20-2025-247" / "1"
    d.mkdir(parents=True)
    (d / "level2_2025W19_2B_0422_1D1_spx_l2b-v20-2025-247.fits").touch()
    (d / "level2_2025W19_2B_0422_2D1_spx_l2b-v20-2025-247.fits").touch()
    (d / "junk.fits").touch()
    df = scan_local_store(tmp_path)
    assert len(df) == 2
    assert set(df["obs_id"]) == {"2025W19_2B_0422_1", "2025W19_2B_0422_2"}
    assert (df["det"] == 1).all()
    assert (df["ver"] == "l2b-v20-2025-247").all()
    assert (df["week_cam"] == "2025W19_2B").all()


def _square_polygon(ra0: float, dec0: float, half: float) -> str:
    corners = [
        (ra0 - half, dec0 - half), (ra0 + half, dec0 - half),
        (ra0 + half, dec0 + half), (ra0 - half, dec0 + half),
        (ra0 - half, dec0 - half),
    ]
    return "POLYGON ICRS " + " ".join(f"{a} {d}" for a, d in corners)


def test_parse_obscore_and_images_containing(tmp_path: Path):
    """ObsCore rows parse, calibration rows drop, and footprints match."""
    rows = [
        ("2025W18_1B_0001_1", "spherex_qr2_deep", "SPHEREx-D1", 10.0, 0.0,
         60793.5, 60793.6, _square_polygon(10.0, 0.0, 1.5)),
        ("2025W18_1B_0001_1", "spherex_qr2_deep", "SPHEREx-D2", 20.0, 0.0,
         60793.5, 60793.6, _square_polygon(20.0, 0.0, 1.5)),
        ("2025W18_1B_0001_1", "spherex_qr2_cal", "SPHEREx-All", np.nan,
         np.nan, np.nan, np.nan, ""),
        ("2025W18_1B_0001_1", "spherex_dr1_deep", "SPHEREx-D1", 10.0, 0.0,
         60793.5, 60793.6, _square_polygon(10.0, 0.0, 1.5)),
    ]
    df = pd.DataFrame(rows, columns=[
        "obs_id", "obs_collection", "energy_bandpassname", "s_ra", "s_dec",
        "t_min", "t_max", "s_region",
    ])
    csv = tmp_path / "obscore.csv"
    df.to_csv(csv, index=False)
    parsed = parse_obscore_snapshot(csv)
    assert len(parsed) == 3
    assert list(parsed["det"]) == [1, 2, 1]
    assert list(parsed["qr"]) == [2, 2, 10]
    assert parsed["image_key"].nunique() == 3
    parsed = parsed.iloc[:2]
    assert parsed["ra1"].iloc[0] == pytest.approx(8.5)
    assert parsed["dec3"].iloc[0] == pytest.approx(1.5)

    hit = images_containing(parsed, 10.5, 0.5)
    assert list(hit) == [0]
    hit = images_containing(parsed, 21.4, -1.4)
    assert list(hit) == [1]
    assert images_containing(parsed, 15.0, 0.0).size == 0
    assert images_containing(parsed, 10.0, 1.6).size == 0


def test_latest_obscore_snapshot(tmp_path: Path):
    """The newest date-stamped snapshot is chosen; None when absent."""
    from sx_phot.image_index import latest_obscore_snapshot
    assert latest_obscore_snapshot(tmp_path) is None
    (tmp_path / "obscore_20261102.csv").write_text("obs_id\n")
    (tmp_path / "obscore_20261103.csv").write_text("obs_id\n")
    assert latest_obscore_snapshot(tmp_path).name == "obscore_20261103.csv"


def test_build_index_falls_back_when_fetch_fails(tmp_path: Path,
                                                 monkeypatch):
    """A failed ObsCore fetch reuses the newest local snapshot."""
    import sx_phot.image_index as ii

    def boom(*args, **kwargs):
        raise RuntimeError("503 Server Error")

    monkeypatch.setattr(ii, "fetch_obscore_snapshot", boom)
    (tmp_path / "obscore_20261102.csv").write_text("obs_id\n")
    seen = {}

    def fake_parse(path):
        seen["csv"] = Path(path)
        return pd.DataFrame()

    monkeypatch.setattr(ii, "parse_obscore_snapshot", fake_parse)
    monkeypatch.setattr(ii, "scan_local_store",
                        lambda root: pd.DataFrame(
                            {"path": [], "obs_id": [], "det": [],
                             "week_cam": [], "ver": []}))
    monkeypatch.setattr(ii, "load_week_tags", lambda d: {})
    try:
        ii.build_image_index(
            store_root=tmp_path, out_parquet=tmp_path / "idx.parquet",
            state_dir=tmp_path, fetch=True,
        )
    except Exception:
        pass  # empty inputs may not build a full index; the fetch
        # fallback is what is under test
    assert seen["csv"].name == "obscore_20261102.csv"


def test_build_index_joins_by_release(tmp_path: Path, monkeypatch):
    """The same image under qr2 and dr1 gives two rows with two files.

    Releases come from the ``dirs_<tag>.txt`` state, and an older
    snapshot supplies the qr2 rows the current one no longer has.
    """
    import sx_phot.image_index as ii

    store = tmp_path / "store"
    week = "2025W18_1B"
    files = {
        ("l2b-v20-2025-247", 2):
            f"level2_{week}_0001_1D1_spx_l2b-v20-2025-247.fits",
        ("l2b-v27-2026-200", 10):
            f"level2_{week}_0001_1D1_spx_l2b-v27-2026-200.fits",
    }
    for (ver, _), name in files.items():
        d = store / week / ver / "1"
        d.mkdir(parents=True)
        (d / name).write_bytes(b"")
    state = tmp_path / "state"
    state.mkdir()
    (state / "weeks_qr2.txt").write_text(f"{week}\n")
    (state / "weeks_dr1.txt").write_text(f"{week}\n")
    (state / "dirs_qr2.txt").write_text(f"{week}/l2b-v20-2025-247\n")
    (state / "dirs_dr1.txt").write_text(f"{week}/l2b-v27-2026-200\n")

    cols = ["obs_id", "obs_collection", "energy_bandpassname", "s_ra",
            "s_dec", "t_min", "t_max", "s_region"]
    poly = _square_polygon(10.0, 0.0, 1.5)
    new = pd.DataFrame([(f"{week}_0001_1", "spherex_dr1", "SPHEREx-D1",
                         10.0, 0.0, 60793.5, 60793.6, poly)], columns=cols)
    old = pd.DataFrame([(f"{week}_0001_1", "spherex_qr2", "SPHEREx-D1",
                         10.0, 0.0, 60793.5, 60793.6, poly)], columns=cols)
    new.to_csv(tmp_path / "obscore_new.csv", index=False)
    old.to_csv(tmp_path / "obscore_old.csv", index=False)
    monkeypatch.setattr(ii, "index_from_headers",
                        lambda paths, nproc=1: pd.DataFrame())

    idx = ii.build_image_index(
        store_root=store, obscore_csv=tmp_path / "obscore_new.csv",
        out_parquet=tmp_path / "idx.parquet", state_dir=state, fetch=False,
        extra_obscore_csv=[tmp_path / "obscore_old.csv"],
    )
    assert sorted(idx["qr"]) == [2, 10]
    by_qr = idx.set_index("qr")
    assert by_qr.loc[2, "ver"] == "l2b-v20-2025-247"
    assert by_qr.loc[10, "ver"] == "l2b-v27-2026-200"
    assert by_qr.loc[10, "path"].endswith(files[("l2b-v27-2026-200", 10)])
    assert idx["image_key"].nunique() == 2
    assert set(idx["collection"]) == {"spherex_qr2", "spherex_dr1"}
