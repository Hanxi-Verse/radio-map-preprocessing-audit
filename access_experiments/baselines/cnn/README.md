# Local CNN Baseline Entrypoints

Convenience `.cmd` launchers for the Phase 2 Local CNN (`CNNOnly`) baseline (`unit_zero` and `unit_correct` across seeds `{42, 123, 3407}`, 50 epochs each under Protocol 1):

- `00_smoke_only.cmd`: Disposable single-batch forward/backward/Adam smoke verification.
- `01_start_or_resume.cmd`: Smoke check followed by sequential training/resumption from `last.pt` and automatic aggregation.
- `02_pause_after_epoch.cmd`: Request safe pause after the current epoch completes.
- `03_status.cmd`: Inspect stage progress without using the GPU.

See `../README.md` for full protocol contracts and CLI usage.
