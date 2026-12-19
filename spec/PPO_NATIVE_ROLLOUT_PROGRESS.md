# Native rollout integration progress

2026-12-19 · [Implementation specification](PPO_NATIVE_ROLLOUT_SPEC.md)

Starting at `5c62e43e` with a clean tree. The packaged application was
active. Development uses source files, private fixtures and isolated test
roots. No packaging or performance tests are authorized by the earlier
window. Ask for a new training pause and wait for confirmation before any
benchmark or warmup. Notify the user immediately at the end of a window.

The first milestone is an optional general backend, mixed scheduling
and an initial set of hulls. Defer a larger port until mixed results
have been reviewed. Gameplay and saved pilots remain Python-owned.


## 1. Standalone accelerator and compatibility

Promoted the general combat implementation to `native/ppo`. The experimental
benchmark remains independent. Removed the specialized variant, replay
entry points and private paths from the production API. One ctypes call
runs a complete fight with per-fight RNGs and caller-owned arrays. No
Python callbacks or intermediate serialization. The optional standalone
MSVC build succeeds locally. Source identity, installed library hashes,
schema, assets, native sources and binary are checked. Both AI specs can
carry this prebuilt pair. See [PACKAGING.md](../PACKAGING.md).

An isolated first check matched complete Python Fight hashes in three
180-frame Yehat–Earthling jobs covering neural, Coded and Original.
Packaging and timing have not run. Next connect the scheduler and expand
the matrix with intermediate comparisons.
