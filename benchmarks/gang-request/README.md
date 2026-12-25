# `dlinalg-flow` gang-request campaign

Delay of a gang member's request to the coordinator: until the coordinator
starts the operation, and until the member has the reply. This campaign shares
its protocol and runner with [`../empty-task`](../empty-task/README.md).

Set `DLINALG_SSH_HOST` to your Slurm submission host (an SSH alias or
`user@host`). If unset or empty, it defaults to `localhost`, which requires
working SSH to localhost and access to the `perf` Slurm partition. Optionally
set `DLINALG_HOSTNAME_SHORT` to the expected `hostname -s` on the submission
and compute hosts. If unset or empty, only the hostname comparison is skipped;
the other host checks still run.

```bash
# BIN: the executable of `cargo build --release -p dlinalg-flow --bench gang_request`.
python3 benchmarks/empty-task/submit.py --campaign benchmarks/gang-request/campaign.yaml \
  --out-dir ~/work/dlinalg-gang-request --cell gang-2t --prebuilt "$BIN"
```
