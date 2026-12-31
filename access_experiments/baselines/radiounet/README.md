# Canonical RadioWNet Baseline Entrypoints

Convenience `.cmd` launchers for the Phase 3 canonical 2-channel `RadioWNet` baseline (`firstU` 50 epochs followed by `secondU` 50 epochs across seeds `{42, 123, 3407}` under Protocol 1):

- `00_smoke_only.cmd`: Disposable single-batch forward/backward/Adam smoke verification for `firstU` and `secondU`.
- `01_start_or_resume.cmd`: Smoke check followed by sequential stage training/resumption from `last.pt` and automatic aggregation.
- `02_pause_after_epoch.cmd`: Request safe pause after the current epoch completes.
- `03_status.cmd`: Inspect stage progress without using the GPU.

See `../README.md` for full protocol contracts and CLI usage.
