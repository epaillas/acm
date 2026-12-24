# NERSC-related scripts

Due to some NERSC specificities, wome of the scripts require special handling or configurations to run correctly on the system.

## Compression
Due to an issue of the LUSTRE cache on NERSC, the glob requests on the file system hang during a long time, unless the requested files have already been indexed on the active node. This leads to very long times (<5h) for listing files, usually resulting in timeouts or failed operations.

To solve this issue, the `manifest.py` script is used to generate a manifest file containing the list of files matching the analysis patterns, which is then read by the `compress_files.py` script, using the `--use_manifest` flag.

> `manifest.sh` is an alternative script that generates the manifest file using `lfs find` and `xargs` to avoid slow glob operations on the LUSTRE file system.
> It is particularely useful if we don't want to encode the file patterns explicitly in the script.

> [!NOTE]
> This is a workaround to avoid the slow glob operations on the LUSTRE file system, but this is not the desired solution.
> Ideally, the LUSTRE cache would be properly indexed to allow fast glob operations without the need for this workaround.
