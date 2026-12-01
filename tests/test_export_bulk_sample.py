"""Tests for drivers/export_bulk_sample.py on a synthetic run dir."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sx_phot.image_index import encode_image_key

SCRIPT = Path(__file__).resolve().parents[1] / "drivers" \
    / "export_bulk_sample.py"
N_STARS = 6
N_BINS = 4


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("export_sample", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m  # so Pool workers can unpickle its functions
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def run(tmp_path):
    """Run dir with 6 stars in two buckets of 4, viz arrays, empfit."""
    run = tmp_path / "run"
    (run / "viz").mkdir(parents=True)
    (run / "ml").mkdir()
    tic = np.array([500, 400, 300, 200, 100, 600])
    cat = pd.DataFrame({"star_idx": np.arange(N_STARS), "ticid": tic,
                        "ra": 1.0 * np.arange(N_STARS), "dec": 0.0,
                        "pmra": 0.0, "pmdec": 0.0})
    cat.to_parquet(run / "catalog.parquet", index=False)
    (run / "bystar.json").write_text(json.dumps({"stars_per_bucket": 4}))
    keys = [encode_image_key("2025W19_2B_0422_1", 1, 2),
            encode_image_key("2026W30_1A_0007_2", 3, 3)]
    rows = []
    for s in range(N_STARS):
        for i, k in enumerate(keys):
            rows.append({"star_idx": s, "ticid": int(tic[s]),
                         "image_key": k, "x": 10.0, "y": 20.0,
                         "flux_jy": 1.0 + s, "flux_err_jy": 0.1,
                         "mjd_avg": 61000.0 - i})
    rows = pd.DataFrame(rows)
    for b in (0, 1):
        d = run / "bystar" / f"bucket={b}"
        d.mkdir(parents=True)
        rows[rows.star_idx // 4 == b].to_parquet(d / "part-0.parquet",
                                                  index=False)
    # viz products in a different (sorted) ticid order than the catalog
    order = np.sort(tic)
    summ = pd.DataFrame({"ticid": order, "n_rows": 2, "n_good": 2,
                         "n_used": 2, "n_masked": 0, "med_snr": 10.0,
                         "spline_ok": True, "resid_mad": 0.1,
                         "mjd_min": 60999.0, "mjd_max": 61000.0,
                         "n_epochs": 2})
    summ.loc[summ.ticid == 600, "n_good"] = 0
    summ.to_parquet(run / "viz" / "summary.parquet", index=False)
    np.save(run / "viz" / "binned_ticid.npy", order)
    flux = np.repeat(order[:, None], N_BINS, axis=1).astype(np.float32)
    np.save(run / "viz" / "binned_flux.npy", flux)
    np.save(run / "viz" / "binned_err.npy", flux * 0.1)
    np.save(run / "viz" / "binned_n.npy", np.ones_like(flux, dtype=np.int16))
    np.save(run / "viz" / "binned_model.npy", flux * 1.1)
    np.save(run / "viz" / "bin_edges.npy", np.linspace(1.0, 2.0, N_BINS + 1))
    pd.DataFrame({"ticid": order, "teff_emp": 5000.0, "radius_emp": 1.0,
                  "red_excess": 0.0, "red_excess_sig": 0.0,
                  "dchi2_binary": 0.0, "dbic_binary": 0.0,
                  "dbic_disk": 0.0}).to_parquet(run / "ml" / "empfit.parquet",
                                                index=False)
    tars = pd.DataFrame({"TICID": tic, "teff": 4000.0 + tic,
                         "parallax": 5.0, "junk": 1})
    tars.to_parquet(tmp_path / "tars.parquet", index=False)
    return run, tmp_path / "tars.parquet"


def test_select_sample_excludes_empty_stars(mod, run):
    run_dir, _ = run
    summ = pd.read_parquet(run_dir / "viz" / "summary.parquet")
    picked = mod.select_sample(summ, 5, seed=1)
    assert sorted(picked.tolist()) == [100, 200, 300, 400, 500]
    with pytest.raises(ValueError):
        mod.select_sample(summ, 6, seed=1)


def test_end_to_end(mod, run, tmp_path):
    run_dir, tars = run
    out = tmp_path / "out"
    rc = mod.main(["--run-dir", str(run_dir), "--tars", str(tars),
                   "--n", "3", "--seed", "7", "--out-dir", str(out),
                   "--workers", "2"])
    assert rc == 0
    stars = pd.read_parquet(out / "stars.parquet")
    assert len(stars) == 3
    assert "junk" not in stars.columns
    # spectra and metadata are joined by ticid, not by row position
    for _, r in stars.iterrows():
        assert r["spec_flux_00"] == r["ticid"]
        assert r["teff"] == 4000.0 + r["ticid"]
        assert r["star_idx"] == int(np.where(
            pd.read_parquet(run_dir / "catalog.parquet").ticid
            == r["ticid"])[0][0])
    assert [c for c in stars.columns if c.startswith("spec_n_")] == \
        [f"spec_n_{i:02d}" for i in range(N_BINS)]
    bins = pd.read_parquet(out / "bins.parquet")
    assert len(bins) == N_BINS
    rows = pd.read_parquet(out / "rows.parquet")
    assert len(rows) == 6
    assert set(rows.ticid) == set(stars.ticid)
    assert sorted(rows.qr.unique()) == [2, 3]
    assert set(rows.week_cam) == {"2025W19_2B", "2026W30_1A"}
    assert rows.obs_id.iloc[0] in {"2025W19_2B_0422_1", "2026W30_1A_0007_2"}
    readme = (out / "README.txt").read_text()
    assert "3 stars" in readme and "6 rows" in readme
