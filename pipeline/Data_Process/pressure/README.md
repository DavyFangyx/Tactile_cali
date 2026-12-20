# Pressure

`processing.process_session(identity, output_dir, *, quality_root, anchors_path,
raw_manifest_path=None, project_root=None)` discovers both CSVs and optional
`meta.json` inside the identity's `1_Data` recording. It returns `sides` and
`native_paths`. `discover_session_inputs` exposes the same inputs for run freezing.
Quality roots contain `<date>/<group>/<recording>.npz` directly. They are explicit
inputs; no package, external repository, reviewed CSV, BVH or calibration is read
implicitly. An unknown session can be numerically processed without the old raw
manifest.

`process_side(csv_path, *, session_id, side, output_path, metadata_path=None,
quality_path=None, anchors_path=None, raw_manifest_path=None,
expected_raw_sha256=None, expected_metadata_sha256=None,
legacy_advisory_channels0=(), date=None, project_root=None)` exposes the same
single-foot operation. Raw manifests are identity/hash/row-count checks, not input
CSV sources. Applicable anchors and quality require a matching raw-manifest
record or explicit expected raw hash. A same-name quality candidate with no raw
binding is not used by `process_session`; its native result is limited.

The numerical order remains fault repair → native audit → isolated impulse.
Baseline fits the fault-repaired values and is subtracted from impulse-only values.
The four numerical modules and detector are byte-identical copies of the original
implementation. The config JSON files preserve the original thresholds and 72
anchors; they describe frozen behavior, and are not tunable runtime controls.
`denoised48` remains an alias of `impulse_only48`. Native NPZ fields, shapes,
dtypes and quality arrays match the old schema; source row order is unchanged.
Units are the original sensor units. Manifests contain source/config/code hashes,
capability limits, models and separate raw→fault→impulse→baseline change records.

Missing metadata, wall clock or frozen quality permits limited native replay.
Quality generation and new airborne-anchor inference are not implemented. The
retired PressureWasher origin is preserved in `configs/quality_provenance.json`.
All-NaN pressure rows retain NaNs and audit flags; the unchanged audit emits
NumPy warnings for all-NaN channel statistics. Negative or non-finite source values
are marked limited and cannot become usable aligned observations.

`align.align_session(native_paths, observations, output_path, *, project_root=None)`
consumes the common plan's camera-major observations, never playback FPS.
`native_paths` maps `left` and `right` to native NPZ paths. The output keeps every
observation, including repeated source images, and stores both feet's values,
value-row and independent quality-row indices, selected times, signed residuals,
old flags, audit flags, out-of-span and usable fields. Value rows use finite native
wall times; quality rows use finite raw timestamps plus the same epoch. Dropout
fake spans retain the original mapping, and equal-distance nearest rows select
left. The total valid/fake fields retain the old minimum/maximum combination.
`usable` additionally requires in-span, numerically valid and eligible source rows.
Edge values remain clamped and auditable without being called usable coverage.

Explicit quality replay is available as
`resample_quality_targets(left, right, targets_s, *, pressure_epoch_day_s)`.
It returns `(valid, fake, targets, metadata)`; metadata includes each foot's
`row0`, selected time, valid/fake and out-of-span arrays. The original
`resample_quality` API, including its normalized historical fallback, remains for
compatibility tests. Production alignment requires both quality packs and wall
clocks, and does not call that fallback.

Empty clocks and backward finite timestamps are rejected by alignment without
sorting. NaN value timestamps are unselectable. Duplicate native receive times
retain original audit conflict flags; conflicting rows are unusable. Midnight
crossing is supported only with a common monotonically unwrapped day origin
(e.g. `86400.015` after `86399.99`). Wrapped per-camera targets, backward clocks
and targets differing by a day from the native span are rejected. The native
schema is unchanged, so the epoch is recovered from `wall_time_day_s` minus
`native_receive_time_s`; the constant bridge is checked before quality mapping.

All output APIs consume `common.storage.ensure_new_output`, reject existing
outputs and preserve symlink checks. The pipeline owns shared manifests,
resume decisions and publication. This module has no separate publisher.

Tests run in the existing Tactile environment:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python -m pytest Data_Process/tests/pressure -q -p no:cacheprovider
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD` avoids unrelated system ROS plugin discovery.
The independent integration regression owns the complete 890-foot replay and
S5091 clock-policy controls; these unit tests include one actual raw native sample.
