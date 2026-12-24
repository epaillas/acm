"""
Generate a manifest file containing the list of files matching the analysis patterns.

This is used to avoid slow glob operations on the LUSTRE file system on NERSC.
It uses an explicit file pattern with all known elements replaced to reduce the load of the glob operations.
"""  # noqa: INP001
import argparse
import logging
from pathlib import Path

from acm.utils.abacus import get_phases
from acm.utils.default import cosmo_list
from acm.utils.logging import setup_logging

logger = logging.getLogger(__name__)

ABACUS_DIR = "/global/cfs/cdirs/desi/cosmosim/Abacus/small/"

if __name__ == "__main__":
    # fmt: off
    parser = argparse.ArgumentParser(description="Generate a manifest file for NERSC")
    parser.add_argument("--root", type=str, required=True, help="Root directory containing the files to compress")
    parser.add_argument("--z", type=float, default=0.2, help="Redshift of the phases")
    args = parser.parse_args()
    # fmt: on

    setup_logging()

    _, phase_list = get_phases(phase_dir=ABACUS_DIR, z=args.z, cosmo=0)

    flist = []

    # base directory
    base_dir = Path(args.root) / "base"
    logger.info(f"Scanning directory: {base_dir} for {len(cosmo_list)} cosmologies")
    for c in cosmo_list:
        pattern = f"c{c:03d}_ph000/seed0/hod*/*.h5" # List all files
        files = sorted(base_dir.glob(pattern))
        logger.info(f"Found {len(files)} files for pattern {pattern}")
        flist.extend(files)

    # small directory
    small_dir = Path(args.root) / "small"
    logger.info(f"Scanning directory: {small_dir} for {len(phase_list)} phases")
    for p in phase_list:
        pattern = f"c000_ph{p:03d}/seed0/hod*/*.h5" # List all files
        files = sorted(small_dir.glob(pattern))
        logger.info(f"Found {len(files)} files for pattern {pattern}")
        flist.extend(files)

    # Write the manifest file
    manifest_path = Path(args.root) / "manifest-py.txt"
    with manifest_path.open("w") as f:
        f.writelines(f"{file}\n" for file in flist)
    logger.info(f"Manifest file written to {manifest_path}")
