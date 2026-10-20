# lama-worker-rs

LaMa inpainting sidecar for the GIMP Native plug-in (Rust CPU).
Faster than the Python worker due to lower startup overhead; no GPU
dependencies. GPU providers (CUDA, DirectML) are opt-in Cargo features.

CLI mirrors the Python `lama_worker.py` one-for-one so the GIMP
plug-in can swap the implementation behind a flag.

## Status

Opt-in Rust worker for the GIMP plug-in at
`gimp-lama-inpainting/`. The Python worker (`lama_worker.py`) remains
the default; the Rust worker activates when `LAMA_USE_RUST_WORKER=1`
or `"worker_kind": "rust"` is set in `lama_config.json`.

## Layout

```text
lama-worker-rs/
|-- Cargo.toml              # ort = "=2.0.0-rc.12" from crates.io + CPU-only default; cuda/directml opt-in
                               # (upgrade target: ort = "2.0.0-rc.15" — see "Upgrading ort")
|-- src/main.rs             # the binary
|-- tests/integration.rs    # spawns the binary, asserts alpha + mask behavior
|-- scripts/run-tests.ps1   # `cargo test --release` wrapper
`-- README.md
```

## CLI

Same arguments as the Python worker:

```text
lama-worker --image INPUT.png --mask MASK.png --output RESULT.png --model MODEL.onnx
```

Emits four boundary markers on stderr with `flush` between them:

```text
[LAMA_MARKER] phase validate
[LAMA_MARKER] phase provider
[LAMA_MARKER] phase inference_start
[LAMA_MARKER] phase inference_done
[LAMA_MARKER] phase result_written
```

Other stderr output is `tracing`-driven (`RUST_LOG` env var, default
`info`). The plug-in does not require these markers and works whether
or not they are present.

### Environment variables

| Variable | Effect |
| --- | --- |
| `LAMA_FORCE_CPU=1` | Skip the DirectML/CUDA probe, stay on CPU. |
| `LAMA_FORCE_PROVIDER=cuda` | Only try `CUDAExecutionProvider` (then CPU). |
| `LAMA_FORCE_PROVIDER=directml` | Only try `DmlExecutionProvider` (then CPU). |
| `LAMA_FORCE_PROVIDER=cpu` | Same as `LAMA_FORCE_CPU=1`. |

Default cascade: **DirectML → CPU** (when DirectML crashes or is
unsupported, falls back silently). CUDA is opt-in (see features below).

## Upgrading `ort` (do this when the project is picked up again)

The worker currently depends on `ort` from **crates.io**, pinned to
exactly `=2.0.0-rc.12`. (It used to be a path dependency on a local
checkout of the same version; that checkout has been deleted and the
registry release is the identical source.) **Migrate to the crates.io
release `ort = "2.0.0-rc.15"`** when this project is next worked on:

- crates.io: <https://crates.io/crates/ort/2.0.0-rc.15>
- API docs: <https://docs.rs/ort/2.0.0-rc.15>
- upstream source: <https://github.com/pykeio/ort>

rc.15 (published 2026-10-19) is the current release. Its headline is
that it **fixes 30+ instances of undefined behaviour**, including
memory leaks and memory-safety issues; the upstream release notes
recommend upgrading "as soon as possible".

### The one breaking change that affects this worker

rc.14 made the ONNX Runtime `Environment` explicit, so
`Session::builder()` now takes one:

```rust
// before (rc.12 and earlier)
let session = Session::builder()?
    .with_dimension_override("batch", 1)?
    .commit_from_file(model_path)?;

// rc.14+ (and therefore rc.15)
let env = ort::init().build()?;          // must build an Environment first
let session = Session::builder(&env)?
    .with_dimension_override("batch", 1)?
    .commit_from_file(model_path)?;
```

Upstream's rationale: the environment used to be a process-global, and
almost every release since had some issue stemming from that. The
environment does not need to outlive the sessions built from it, and
upstream asks that environments and sessions not be stored as globals.

Everything else this worker touches is **unchanged** in rc.15: the
`inputs!` macro, `value::TensorRef` / `TensorRef::from_array_view`,
`Session::inputs()` and `Session::outputs()` (both still return
`&[Outlet]`), `Session::run()`, `SessionBuilder::with_dimension_override`,
`SessionBuilder::with_optimization_level`, and
`SessionBuilder::commit_from_file`.

### Other rc.13 → rc.15 changes worth knowing

- **MSRV 1.88 → 1.92** (bumped in rc.14). This crate's MSRV is 1.94,
  so it is still satisfied.
- **`download-binaries` now fails at link time** if the prebuilt
  binaries do not contain every requested execution provider (rc.13).
  Previously an impossible combination like `cuda` + `coreml` silently
  fell back to a CPU-only build. If a GPU feature combination trips
  this, fix the combination or enable the new `lax-feature-matching`
  feature to fall back to the closest fit.
- **ORT version in the prebuilts: 1.24.2 (rc.12) → 1.28 (rc.13) →
  1.31.0 (rc.14+).** See the risk note below.
- **EP structs are now compile-time gated** behind their Cargo
  features (rc.13) — e.g. `ort::ep::CUDA` only exists when the `cuda`
  feature is enabled.
- **Rust 1.100 support** (rc.14): older `ort` versions fail to build
  once `copy-dylibs` is enabled under Rust 1.100's v2 build-dir
  layout. Another reason to move off rc.12.
- The WebGPU EP's provider option names were corrected in rc.14.
- rc.15 breaking changes that do **not** affect this worker:
  `run_async` accepts owned inputs only; `ExecutionProviderLibrary::unregister`
  was removed; `ValueRefMut` no longer implements `DerefMut` to `Value`;
  `InMemorySession` no longer implements `DerefMut` to `Session`;
  `Kernel` requires `Send`; `ThreadManager` requires `Send + Sync`.

### ⚠ The one thing that may block the upgrade

rc.12 was pinned deliberately: **newer prebuilt ORT binaries reference
newer vectorized MSVC STL symbols** (`__std_max_element_8i` and
friends) that the current toolchain does not have, which causes **link
failures**. rc.13+ ship ORT 1.28 / 1.31 prebuilts, so the same class
of failure is expected.

Do the upgrade as its own step and expect to verify the link:

1. Bump to `ort = "2.0.0-rc.15"` from crates.io.
2. Apply the `Session::builder(&env)` change in `src/main.rs`.
3. `cargo build --release` and confirm it links.
4. If it fails on missing `__std_*` symbols, that is the known
   MSVC-STL mismatch — either use a newer MSVC toolchain or stay on
   `ort = "=2.0.0-rc.12"`, which is already the crates.io release.

## Building

Default CPU-only build:

```powershell
cd lama-worker-rs
cargo build --release
```

The binary lives at `target\release\lama-worker.exe`.

No GPU runtime dependencies. The `onnxruntime` shared library is pulled
automatically by `download-binaries` and copied next to the binary by
`copy-dylibs`.

### GPU features (opt-in)

| Feature | Command | GPU |
|---|---|---|
| `cuda` | `cargo build --release --features cuda` | NVIDIA (needs CUDA 12 + cuDNN 9 on PATH) |
| `directml` | `cargo build --release --features directml` | Any DX12 GPU |

When a GPU feature is enabled, the corresponding execution provider is
registered. If GPU session init fails, it falls back to CPU.

### Session options

The session is built with `with_dimension_override("batch", 1)` to fix
the model's dynamic batch dimension (always correct: one image per
inference call).

## Testing

```powershell
cd C:\Dev\GIMP_Native_Plugin\Gimp-lama-inpainting\lama-worker-rs
cargo test --release
```

Or: `.\scripts\run-tests.ps1`

The integration test:
1. Generates a 512x512 RGBA PNG with a nontrivial alpha pattern.
2. Writes a rectangular mask PNG.
3. Spawns the compiled binary.
4. Asserts byte-for-byte alpha preservation, inside-mask pixel changes,
   and outside-mask byte match.

Model search order: `LAMA_TEST_MODEL` env var → `../../models/lama_fp32.onnx`
→ `../../../models/lama_fp32.onnx` → the workspace-root
`models/lama_fp32.onnx`.

## Hidden-console support

The worker is a normal Rust binary that does not call `AllocConsole` or
attach to its parent's console. The GIMP side hides the worker console
in its `subprocess.Popen` call (`CREATE_NO_WINDOW` +
`STARTF_USESHOWWINDOW` / `SW_HIDE`). No extra code needed on the Rust
side.

## See also

- `OPTIMIZATION.md` in this directory — what we tried, what worked,
  what didn't, and why.
- `Docs/06_IMPLEMENTATION_PLAN.md` in the parent project — the
  end-to-end design rationale.
