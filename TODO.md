# TODO — LaMa Inpainting

Pending work for the LaMa inpainting GIMP plug-in. Format: `- [ ] <item>`.

## ORT dependency pinning

- [x] Pinned to `ort` **2.0.0-rc.12** (NOT a newer release) —
      newer prebuilts (ORT 1.28 in rc.13, 1.31 in rc.14+) need a
      newer MSVC STL than is available (`__std_max_element_8i` etc.).
      2.0.0-rc.12 / ORT 1.24.2 builds clean. Reason recorded in
      `lama-worker-rs/Cargo.toml`.
- [x] **Dependency now comes from crates.io**, pinned to exactly
      `=2.0.0-rc.12`. It used to be a path dependency on a local
      `ort-2.0.0-rc.12` checkout at the workspace root; that checkout
      has been deleted. The registry release is the same source
      published from the same tree, with the same ORT 1.24.2
      prebuilts, so the build is unchanged.

- [ ] **Upgrade to `ort = "2.0.0-rc.15"` from crates.io**
      (<https://crates.io/crates/ort/2.0.0-rc.15>). rc.15 is the current
      release (2026-10-19) and fixes 30+ instances of undefined
      behaviour (memory leaks / memory safety), so upstream recommends
      moving to it. As of 2026-10-21 this is still **not done** — the
      worker is still on `ort = "=2.0.0-rc.12"`.

      Steps and the one breaking change (`Session::builder(&env)`,
      introduced in rc.14) are written up in
      `lama-worker-rs/README.md` → *"Upgrading `ort`"*. The known
      risk is the same MSVC-STL link failure that motivated the rc.12
      pin: rc.13+ ship ORT 1.28 / 1.31 prebuilts. Fallback is to stay
      on `ort = "=2.0.0-rc.12"`, which is already the crates.io
      release.

## Test infrastructure

- [ ] **CI / smoke test.** None of the tests run automatically.
      Could add a `scripts/smoke-test.sh` that runs the Rust worker's
      `--help`, plus `python tests/test_pipeline.py` if a model is
      present. Low priority.

## Stretch goals (deferred)

- [ ] **MAT (Mask-Aware Transformer) inpainter** — single-ONNX
      inpainting model with structural reasoning built in. Would be a
      "fast high-quality" option. Worth investigating if LaMa quality
      isn't enough.

- [ ] **Plug-in icon / better menu organization.** Currently
      `Filters > Enhance > LaMa Inpaint...`. Once we add another
      inpainter, consider a submenu or labels.

## Cleanup (2026-08)

- [x] Moebius implementation fully removed from the GIMP plug-in:
      GIMP-side filter code, `moebius-worker-rs/` Rust source, all
      four Moebius ONNX models, the worker binary, the GIMP
      install-dir copies, and the references in `install.bat` and
      `lama-inpaint.py`. Project is now LaMa-only.
- [x] OxiONNX benchmark files cleaned; only `ort_only.rs` kept for LaMa CPU perf experiments
- [x] OxiONNX Pad op bug patched locally in `oxionnx-0.1.4/oxionnx-ops/src/{shape/sequence.rs,registry/conv_ops/pad.rs}`
- [x] GitHub issue drafts ready at `oxionnx-0.1.4/GITHUB_ISSUE_pad_assertion.md` and `oxionnx-0.1.4/PAD_FIX_FINDINGS.md`
- [x] `lama-worker-rs/OPTIMIZATION.md` updated with 2026-08 addendum (Moebius removed, OxiONNX benchmark done, ORT config locked at CPU baseline)
- [x] LaMa worker confirmed on ORT CPU baseline — no `with_intra_threads`, no `with_parallel_execution`, no `OptLevel::All`
- [x] Detail Enhance / DAT / Real-ESRGAN references removed from TODO.md —
      not LaMa inpainting; those were deferred indefinitely and belong
      to a separate project. The spec lives outside this repo at
      `C:\Dev\GIMP_Native_Plugin\Docs\GOAL-Detail-Enhance-Plugin.md`,
      and the DAT checkpoint it needs was kept at
      `C:\Dev\GIMP_Native_Plugin\DAT-models\DAT_x4.pth`.

## Done (v1.0.0)

- [x] Manga LaMa model support via Rust candle sidecar
- [x] Resolution-preserving inference (pad to /8, no squash to 512²)
- [x] Model selection dropdown in GIMP dialog
- [x] v1.0.0 release with zip + GH release