#!/bin/bash -l

#SBATCH --account desi
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --qos regular
#SBATCH --constraint cpu
#SBATCH --licenses scratch

#SBATCH --time 24:00:00

#SBATCH --job-name manifest
#SBATCH --output /pscratch/sd/s/sbouchar/Output_jobs8/%A.%x_%a.out
#SBATCH --error /pscratch/sd/s/sbouchar/Output_jobs8/%A.%x_%a.err

ROOT=/pscratch/sd/s/sbouchar/acm/bgs/mr-20/measurements/v2.0/abacus
OUT=$ROOT/manifest.txt

ls -U "$ROOT" \
| xargs -P 32 -I{} lfs find "$ROOT/{}" --maxdepth 4 -name '*.h5' \
| sort -o "$OUT"

echo "Manifest generated at $OUT"