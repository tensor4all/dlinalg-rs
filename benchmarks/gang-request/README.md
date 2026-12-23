# `dlinalg-flow` gang-request campaign

Delay of a gang member's request to the coordinator: until the coordinator
starts the operation, and until the member has the reply. The host, protocol and
runner are those of [`../empty-task`](../empty-task/README.md).

```bash
# BIN: the executable of `cargo build --release -p dlinalg-flow --bench gang_request`.
python3 benchmarks/empty-task/submit.py --campaign benchmarks/gang-request/campaign.yaml \
  --out-dir ~/work/dlinalg-gang-request --cell gang-2t --prebuilt "$BIN"
```
