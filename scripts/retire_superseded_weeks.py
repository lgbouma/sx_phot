#!/usr/bin/env python
"""Delete an old release's version dirs once the new release has landed.

Used to retire the qr2 copies of the weeks that qr3 (and later DR1)
reprocessed.  The procedure is check-then-delete, all or nothing:

1. Optionally wait until a marker line appears in the mirror log (the
   line get_spherex.sh writes when s5cmd finishes a tag).  If the
   systemd unit running the pull stops before the marker appears,
   abort without deleting anything.
2. Verify that every S3 key of the new release in the chosen weeks
   exists in the local mirror with the listed size (the same criterion
   get_spherex.sh uses to decide a file is present).
3. Only if step 2 passes for every week, remove the old release's
   version dirs for those weeks (from LOGS/state/dirs_<old>.txt),
   logging the file count and bytes of each dir before it goes, and
   append the removed dirs to LOGS/state/retired_<old>.txt.

Example (armed on 2026-11-13 under systemd unit sx-retire-qr2):

    python scripts/retire_superseded_weeks.py \\
        --weeks-file scripts/LOGS/backfill_qr3_20261113.txt \\
        --sizes-keys scripts/LOGS/sizes_keys_qr3_20261113.txt \\
        --old-tag qr2 \\
        --wait-log scripts/LOGS/cron_spherex_imagegetter_20261113.log \\
        --wait-marker "7) s5cmd finished for qr3." --unit sx-getdr1

Pass --dry-run to verify and report without removing anything.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

MIRROR = Path("/ar0/SPHEREX/spherex_l2")
SCRIPT_DIR = Path(__file__).resolve().parent
LOGDIR = SCRIPT_DIR / "LOGS"
STATEDIR = LOGDIR / "state"


def log(msg: str, fh=None) -> None:
    """Print a timestamped line and mirror it to ``fh`` if given."""
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    if fh is not None:
        fh.write(line + "\n")
        fh.flush()


def read_lines(path: Path) -> List[str]:
    """Return the non-empty stripped lines of ``path``."""
    return [ln.strip() for ln in path.read_text().splitlines()
            if ln.strip()]


def expected_files(sizes_keys: Path, weeks: Iterable[str],
                   mirror: Path) -> Dict[str, List[Tuple[Path, int]]]:
    """Map week -> [(local path, size)] from a sizes+keys listing.

    Each line of ``sizes_keys`` is ``<size>\\t<tag>/level2/<week>/<ver>/
    <det>/<file>``; the local path is ``mirror/<week>/<ver>/<det>/<file>``.
    """
    want = set(weeks)
    out: Dict[str, List[Tuple[Path, int]]] = {w: [] for w in want}
    with sizes_keys.open() as fh:
        for ln in fh:
            size_s, _, key = ln.rstrip("\n").partition("\t")
            parts = key.split("/")
            if len(parts) < 6 or parts[2] not in want:
                continue
            local = mirror.joinpath(*parts[2:])
            out[parts[2]].append((local, int(size_s)))
    return out


def verify_week(files: List[Tuple[Path, int]]) -> Tuple[int, int, int]:
    """Return (ok, missing, size_mismatch) counts for one week."""
    ok = missing = bad = 0
    for path, size in files:
        try:
            st = path.stat()
        except FileNotFoundError:
            missing += 1
            continue
        if st.st_size == size:
            ok += 1
        else:
            bad += 1
    return ok, missing, bad


def dir_usage(path: Path) -> Tuple[int, int]:
    """Return (file count, bytes) under ``path``."""
    n = total = 0
    for root, _dirs, names in os.walk(path):
        for name in names:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except FileNotFoundError:
                continue
            n += 1
    return n, total


def old_dirs_for_weeks(dirs_file: Path, weeks: Iterable[str]) -> List[str]:
    """Return ``week/ver`` entries of ``dirs_file`` whose week is wanted."""
    want = set(weeks)
    return [d for d in read_lines(dirs_file) if d.split("/")[0] in want]


def retire_dirs(rel_dirs: List[str], mirror: Path, dirs_file: Path,
                retired_file: Path, dry_run: bool, fh=None) -> int:
    """Remove ``mirror/<week>/<ver>`` for each entry and update state.

    Returns the number of bytes removed (or that would be removed).
    """
    freed = 0
    removed: List[str] = []
    for rel in rel_dirs:
        target = mirror / rel
        if not target.is_dir():
            log(f"   {rel}: not present, skipping", fh)
            removed.append(rel)
            continue
        n, nbytes = dir_usage(target)
        freed += nbytes
        if dry_run:
            log(f"   DRY RUN would remove {rel}: {n} files, "
                f"{nbytes / 1e12:.3f} TB", fh)
            continue
        log(f"   removing {rel}: {n} files, {nbytes / 1e12:.3f} TB", fh)
        shutil.rmtree(target)
        removed.append(rel)
        with retired_file.open("a") as rf:
            rf.write(f"{datetime.now():%Y-%m-%dT%H:%M:%S}\t{rel}\t{n}\t"
                     f"{nbytes}\n")
    if not dry_run and removed:
        keep = [d for d in read_lines(dirs_file) if d not in set(removed)]
        tmp = dirs_file.with_suffix(".tmp")
        tmp.write_text("".join(f"{d}\n" for d in keep))
        os.replace(tmp, dirs_file)
    return freed


def unit_active(unit: Optional[str]) -> bool:
    """Return True if the user systemd unit is active (or unit is None)."""
    if unit is None:
        return True
    r = subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit])
    return r.returncode == 0


def wait_for_marker(logfile: Path, marker: str, unit: Optional[str],
                    poll_s: float, max_wait_s: float, fh=None) -> bool:
    """Poll ``logfile`` for ``marker``; False if the unit died first."""
    t0 = time.time()
    while True:
        if logfile.exists() and marker in logfile.read_text(errors="replace"):
            return True
        if not unit_active(unit):
            log(f"unit {unit} is no longer active and marker not found; "
                "aborting", fh)
            return False
        if time.time() - t0 > max_wait_s:
            log("gave up waiting for marker", fh)
            return False
        time.sleep(poll_s)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--weeks-file", type=Path, required=True,
                   help="one week tag per line (e.g. backfill_qr3_*.txt)")
    p.add_argument("--sizes-keys", type=Path, required=True,
                   help="sizes_keys_<new>_<date>.txt of the new release")
    p.add_argument("--old-tag", required=True,
                   help="release tag whose dirs are removed (e.g. qr2)")
    p.add_argument("--mirror", type=Path, default=MIRROR)
    p.add_argument("--state-dir", type=Path, default=STATEDIR)
    p.add_argument("--wait-log", type=Path, default=None,
                   help="mirror log to poll for --wait-marker")
    p.add_argument("--wait-marker", default=None)
    p.add_argument("--unit", default=None,
                   help="systemd --user unit running the pull")
    p.add_argument("--poll-seconds", type=float, default=600)
    p.add_argument("--max-wait-hours", type=float, default=96)
    p.add_argument("--log", type=Path, default=None,
                   help="append progress to this file as well as stdout")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)

    fh = a.log.open("a") if a.log else None
    weeks = read_lines(a.weeks_file)
    log(f"retire {a.old_tag} dirs for {len(weeks)} weeks "
        f"{weeks[0]}..{weeks[-1]}; dry_run={a.dry_run}", fh)

    if a.wait_marker:
        log(f"waiting for '{a.wait_marker}' in {a.wait_log} "
            f"(poll {a.poll_seconds:.0f} s, max {a.max_wait_hours} h)", fh)
        if not wait_for_marker(a.wait_log, a.wait_marker, a.unit,
                               a.poll_seconds, a.max_wait_hours * 3600, fh):
            return 3
        log("marker found", fh)

    exp = expected_files(a.sizes_keys, weeks, a.mirror)
    n_total = sum(len(v) for v in exp.values())
    log(f"verifying {n_total} new-release files in {a.mirror} ...", fh)
    failed = False
    for w in weeks:
        ok, missing, bad = verify_week(exp[w])
        status = "OK" if not (missing or bad) else "FAIL"
        if not exp[w]:
            status = "FAIL"
        log(f"   {w}: {ok} ok, {missing} missing, {bad} size mismatch "
            f"-> {status}", fh)
        failed |= status == "FAIL"
    if failed:
        log("verification failed; nothing removed", fh)
        return 2
    log("verification passed for every week", fh)

    dirs_file = a.state_dir / f"dirs_{a.old_tag}.txt"
    retired_file = a.state_dir / f"retired_{a.old_tag}.txt"
    rel_dirs = old_dirs_for_weeks(dirs_file, weeks)
    log(f"{len(rel_dirs)} {a.old_tag} dirs to remove from {dirs_file}", fh)
    freed = retire_dirs(rel_dirs, a.mirror, dirs_file, retired_file,
                        a.dry_run, fh)
    verb = "would free" if a.dry_run else "freed"
    log(f"done; {verb} {freed / 1e12:.2f} TB", fh)
    if fh is not None:
        fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
