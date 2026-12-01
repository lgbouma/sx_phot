#!/usr/bin/env python
"""Package a random star sample of a bulk run as self-contained parquets.

Writes, under ``--out-dir``:

    stars.parquet   one row per star: ids and positions, TARS/Gaia
                    metadata, viz summary (row counts, S/N, MJD range),
                    empirical SED fit columns, and the 76-bin spectrum
                    as wide columns spec_flux_NN, spec_err_NN,
                    spec_n_NN, spec_model_NN (NN = 00..75)
    bins.parquet    the wavelength bins (lam_lo, lam_hi, lam_center um)
    rows.parquet    every per-image measurement of the sampled stars
                    (the bystar columns plus qr, week_cam, obs_id)
    README.txt      column descriptions and caveats

Stars are drawn uniformly, without replacement, from the run's stars
that have at least one good measurement (``n_good > 0`` in the viz
summary), with a fixed seed.

Example:
    python drivers/export_bulk_sample.py \\
        --run-dir /ar0/SPHEREX/bulkphot/tars4_v0 \\
        --tars /ar0/local/TARS/zenodo_19917941/tars_table_4_stars.parquet \\
        --n 10000 --seed 20261115 \\
        --out-dir /ar0/SPHEREX/bulkphot/tars4_v0/samples/lecture_1e4
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sx_phot.image_index import decode_image_key  # noqa: E402

LOG = logging.getLogger("export_bulk_sample")

TARS_COLUMNS = [
    "TICID", "dr3_source_id", "parallax", "distance", "l", "b",
    "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "BpmRp0",
    "extinction_a0", "teff", "ruwe", "non_single_star", "Tmag",
    "adopted_period", "median_amplitude", "flag_possible_binary",
]
SUMMARY_COLUMNS = [
    "ticid", "n_rows", "n_good", "n_used", "n_masked", "med_snr",
    "spline_ok", "resid_mad", "mjd_min", "mjd_max", "n_epochs",
]
EMPFIT_COLUMNS = [
    "ticid", "teff_emp", "radius_emp", "red_excess", "red_excess_sig",
    "dchi2_binary", "dbic_binary", "dbic_disk",
]
SPEC_ARRAYS = {"flux": "binned_flux", "err": "binned_err",
               "n": "binned_n", "model": "binned_model"}
ROW_SORT = ["star_idx", "mjd_avg"]
QR_DIVISOR = 10 ** 12  # digits after the release code in an image_key


def select_sample(summary: pd.DataFrame, n: int, seed: int) -> np.ndarray:
    """Return ``n`` ticids drawn uniformly from stars with ``n_good > 0``."""
    pool = summary.loc[summary["n_good"] > 0, "ticid"].to_numpy()
    if n > len(pool):
        raise ValueError(f"asked for {n} stars, only {len(pool)} eligible")
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(pool, size=n, replace=False))


def spectrum_columns(viz_dir: Path, ticids: np.ndarray) -> pd.DataFrame:
    """Wide-format binned spectra for ``ticids`` (rows in that order)."""
    binned_tic = np.load(viz_dir / "binned_ticid.npy")
    pos = pd.Series(np.arange(len(binned_tic)), index=binned_tic)
    rows = pos.reindex(ticids).to_numpy()
    if np.isnan(rows).any():
        raise KeyError("ticids missing from binned_ticid.npy")
    rows = rows.astype(int)
    out = {}
    for short, name in SPEC_ARRAYS.items():
        arr = np.load(viz_dir / f"{name}.npy", mmap_mode="r")
        block = np.asarray(arr[rows])
        for i in range(block.shape[1]):
            out[f"spec_{short}_{i:02d}"] = block[:, i]
    return pd.DataFrame(out)


def bins_table(viz_dir: Path) -> pd.DataFrame:
    """Bin edges and geometric centres (um), one row per bin."""
    edges = np.load(viz_dir / "bin_edges.npy")
    return pd.DataFrame({
        "bin": np.arange(len(edges) - 1),
        "lam_lo_um": edges[:-1], "lam_hi_um": edges[1:],
        "lam_center_um": np.sqrt(edges[:-1] * edges[1:]),
    })


def star_table(run_dir: Path, tars_path: Optional[Path],
               ticids: np.ndarray) -> pd.DataFrame:
    """Catalog, TARS metadata, summary and SED-fit columns per star."""
    cat = pd.read_parquet(run_dir / "catalog.parquet")
    cat = cat.set_index("ticid").reindex(ticids).reset_index()
    if cat["star_idx"].isna().any():
        raise KeyError("ticids missing from catalog.parquet")
    cat["star_idx"] = cat["star_idx"].astype(int)
    if tars_path is not None:
        tars = pd.read_parquet(tars_path)
        keep = [c for c in TARS_COLUMNS if c in tars.columns]
        tars = tars[keep].drop_duplicates("TICID").rename(
            columns={"TICID": "ticid"}).set_index("ticid")
        cat = cat.join(tars, on="ticid")
    viz = run_dir / "viz"
    summ = pd.read_parquet(viz / "summary.parquet", columns=SUMMARY_COLUMNS)
    cat = cat.join(summ.set_index("ticid"), on="ticid")
    emp = run_dir / "ml" / "empfit.parquet"
    if emp.exists():
        e = pd.read_parquet(emp, columns=EMPFIT_COLUMNS)
        cat = cat.join(e.set_index("ticid"), on="ticid")
    spec = spectrum_columns(viz, ticids)
    return pd.concat([cat.reset_index(drop=True), spec], axis=1)


def _read_bucket(args) -> pd.DataFrame:
    path, star_idx = args
    t = pq.read_table(path, filters=[("star_idx", "in", list(star_idx))])
    return t.to_pandas()


def row_table(run_dir: Path, star_idx: np.ndarray,
              workers: int = 16) -> pd.DataFrame:
    """Every bystar row of ``star_idx``, with the release and image ids."""
    with open(run_dir / "bystar.json") as fh:
        per_bucket = json.load(fh)["stars_per_bucket"]
    buckets = pd.Series(star_idx).groupby(star_idx // per_bucket)
    jobs = []
    for b, idx in buckets:
        path = run_dir / "bystar" / f"bucket={b}" / "part-0.parquet"
        if path.exists():
            jobs.append((path, idx.to_numpy()))
    LOG.info("reading %d buckets with %d workers", len(jobs), workers)
    t0 = time.time()
    parts = []
    if workers <= 1:
        it = map(_read_bucket, jobs)
    else:
        pool = Pool(workers)
        it = pool.imap_unordered(_read_bucket, jobs, 4)
    for i, df in enumerate(it):
        parts.append(df)
        if (i + 1) % 500 == 0:
            LOG.info("  %d/%d buckets, %.0f s", i + 1, len(jobs),
                     time.time() - t0)
    if workers > 1:
        pool.close()
        pool.join()
    rows = pd.concat(parts, ignore_index=True)
    rows = rows.sort_values(ROW_SORT, kind="stable").reset_index(drop=True)
    keys = rows["image_key"].to_numpy()
    rows["qr"] = (keys // QR_DIVISOR).astype(np.int8)
    uniq, inv = np.unique(keys, return_inverse=True)
    dec = [decode_image_key(k) for k in uniq]
    rows["week_cam"] = np.array([d["week_cam"] for d in dec])[inv]
    rows["obs_id"] = np.array([d["obs_id"] for d in dec])[inv]
    return rows


README = """SPHEREx aperture-photometry sample: {n} stars from {run}

Built {date} by drivers/export_bulk_sample.py (seed {seed}).  Stars were
drawn uniformly from the {n_pool} stars of the run with at least one good
measurement.  The parent catalog is TARS table 4 (TESS rotators and
variables, mostly nearby dwarfs), so this is a random sample of that
catalog, not of the sky.

Files
  stars.parquet   {n} rows, one per star
  bins.parquet    {nbins} wavelength bins used by the spec_* columns
  rows.parquet    {nrows} rows, one per (star, SPHEREx image)

stars.parquet columns
  star_idx, ticid            run index and TIC id (join key for rows)
  ra, dec, pmra, pmdec       catalog position (deg, epoch 2016.0) and
                             proper motion (mas/yr)
  dr3_source_id, parallax, distance, l, b, phot_*_mean_mag, BpmRp0,
  extinction_a0, teff, ruwe, non_single_star, Tmag
                             Gaia DR3 / TIC values from TARS table 4
                             (Bouma et al.); *_0 and BpmRp0 dereddened
  adopted_period, median_amplitude, flag_possible_binary
                             TESS rotation period (d) and amplitude
  n_rows, n_good, n_used, n_masked
                             measurements in rows.parquet, those passing
                             the quality mask, those used by the spline
                             fit, and those masked
  med_snr, spline_ok, resid_mad
                             median flux/err; whether the spline SED fit
                             converged; MAD of its residuals
  mjd_min, mjd_max, n_epochs time span and number of distinct MJD days
  teff_emp, radius_emp       Teff (K) and radius (Rsun) from fitting the
                             binned SED with an empirical main-sequence
                             template (radius needs the Gaia distance)
  red_excess, red_excess_sig mean fractional residual of that fit over
                             the red bins, and its significance
  dchi2_binary, dbic_binary, dbic_disk
                             chi2 and BIC improvement of a two-star or
                             star+disk model over the single template
                             (positive favours the extra component)
  spec_flux_NN, spec_err_NN  weighted mean flux (Jy) and its error in
                             bin NN of bins.parquet; NaN if empty
  spec_n_NN                  measurements in the bin
  spec_model_NN              spline SED model evaluated at the bin

rows.parquet columns (one SPHEREx image per row)
  star_idx, ticid            join keys
  image_key, qr, week_cam, obs_id
                             image id; qr is the release (2 = qr2,
                             3 = qr3); obs_id names the Level-2 file
  x, y                       star position on the 2040x2040 detector
  wavelength_um, bandwidth_um
                             band centre and FWHM at that position (the
                             SPHEREx filters are linear-variable)
  mjd_avg                    mid-exposure time
  flux_jy, flux_err_jy       aperture flux (2 px radius) minus the
                             6-8 px annulus background, and its error
  flux_raw_jy, bkg_jy, zodi_jy
                             the raw aperture sum, the per-pixel
                             background, and the pipeline zodi estimate
  flag_or, n_bad_pix, n_ap_pix, n_ann_pix, bkg_mode
                             OR of the pipeline flags in the aperture,
                             flagged pixels, pixels in aperture and
                             annulus, background method (0 annulus,
                             1 fallback)

Caveats
  - qr2 and qr3 images have different calibrations (gain, zodi, PSF).
    Do not mix the two releases in one time series; use the qr column.
  - Rows with x or y within a few pixels of 0 or 2039 are unreliable.
  - These are 2 px aperture fluxes with no aperture correction, so the
    absolute level is below the total flux, and few-percent steps
    remain at the 2.4 and 3.8 um detector boundaries.  A reprocessing
    on the DR1 images (same calibration as qr3) will supersede this
    product.
"""


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--tars", type=Path, default=None,
                   help="TARS one-row-per-star parquet for the metadata")
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261115)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--no-rows", action="store_true",
                   help="skip rows.parquet (the slow bucket scan)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    summ = pd.read_parquet(a.run_dir / "viz" / "summary.parquet",
                           columns=["ticid", "n_good"])
    n_pool = int((summ["n_good"] > 0).sum())
    ticids = select_sample(summ, a.n, a.seed)
    LOG.info("sampled %d of %d eligible stars", len(ticids), n_pool)

    stars = star_table(a.run_dir, a.tars, ticids)
    stars.to_parquet(a.out_dir / "stars.parquet", index=False,
                     compression="zstd")
    bins = bins_table(a.run_dir / "viz")
    bins.to_parquet(a.out_dir / "bins.parquet", index=False)
    LOG.info("wrote stars.parquet (%d x %d) and bins.parquet (%d)",
             *stars.shape, len(bins))

    nrows = 0
    if not a.no_rows:
        rows = row_table(a.run_dir, stars["star_idx"].to_numpy(), a.workers)
        rows.to_parquet(a.out_dir / "rows.parquet", index=False,
                        compression="zstd")
        nrows = len(rows)
        LOG.info("wrote rows.parquet (%d rows)", nrows)

    (a.out_dir / "README.txt").write_text(README.format(
        n=len(ticids), run=a.run_dir, date=time.strftime("%Y-%m-%d"),
        seed=a.seed, n_pool=n_pool, nbins=len(bins), nrows=nrows))
    LOG.info("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
