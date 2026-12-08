# MULTI SIGNAL LAB DATA V1 — engineering prototype
ITS | Teknik Instrumentasi | SPS | Ahmad Radhy, S.Si., M.Si.

## Windows setup
Install Python 3.11 or 3.12, Rust stable (MSVC target) and Visual Studio C++ Build Tools. Extract this project ZIP. Extract the separately supplied Datasets(1).zip into this project so that `Datasets/` is directly beside Cargo.toml. In PowerShell in the project folder:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_tests.ps1
powershell -ExecutionPolicy Bypass -File .\run_gui.ps1
```

The first script installs Python dependencies, runs pytest and attempts cargo test, clippy and release build. The second launches the executable if available. Do not interpret this source delivery as a prebuilt Windows application. Cargo was not available in the authoring environment. `config.toml` documents defaults; environment variable MSLAB_DATA controls the current worker. Python worker can be run independently with `python -m backend.worker` and JSON lines over stdin, e.g. `{"action":"list","dataset":"beef","request_id":1,"dataset_generation":0}`.

## Verified scope
- 27 pytest cases passed including one actual recording from each of eight dataset groups, convolution, manual DFT, Parseval, filter residual identities and grouped split separation.
- Inventory counts are from real files. The fruit count is streams/files, not subjects. Restricted explosives mode never reads labels and blocks features/modeling.
- Export tested on a beef recording; example files included in `exports/`.
- Native Rust source uses a persistent Python process in a background thread, stale request/generation rejection, light panels and interactive plots. It has not been compiled or visually tested. The fourteen navigation labels do not imply fourteen completed pages.

## Known limitations / acceptance gates not met
- The two requested course PDFs were not present in the supplied archive or found by library search. Dataset documentation and user specification were used instead. Full course alignment remains unverified.
- GUI is a prototype: signal operations, PCA, drift, ML and full validation UI are not integrated; STFT visualization, synced X-axis, detailed table/phase overlays, gradients/icons, WCAG verification, and complete responsive testing are pending.
- Modeling helpers are standalone, not wired to worker or dataset-derived feature tables. Group provenance, duplicate clustering, cross-batch matched calibration/held-out evaluation, silhouette ranking and fruit sample_id+label feature joins are not implemented. Do not report model scores from this prototype as dataset results.
- Calibration column mapping is provisional from the supplied brief and raw field counts; phase segmentation, full per-channel audit, malformed-row handling and saturation policy need verification. Pork Ts=2s is from the brief, not independently verified from timestamps. Polymer uses sample index until experiment boundaries are established. Fruit global temporal processing is blocked.
- Cleaning excludes unresolved gaps; spike detection is heuristic and should be reviewed near real transitions. Recommendation score is a heuristic, not a validated scientific optimum. Baseline window is user-selected initial samples, not a verified physical phase. Residual is relative to preprocessed input. Convolution boundary and frequency response refer to interior behavior; no group delay claim at spectral zeros.
- Not all methods or all 1,453 inventory entries were fully audited. Export currently focuses on filter results; dedicated feature export and all diagnostics export pending. Rust cargo checks and real Windows release smoke tests pending.
