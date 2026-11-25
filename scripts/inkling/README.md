# unsloth_mix.sh: rebuild an Unsloth mix release as a git branch
1. In `~/git/llama.cpp` (remotes: `upstream` = unslothai, `mainline` = ggml-org, added if missing), on a clean tree.
2. `unsloth_mix.sh --dry-run b12651-mix-c7059d6` prints base, pin count and pin-set hash (must equal the tag's suffix).
3. `unsloth_mix.sh b12651-mix-c7059d6 unsloth-mix-b12651` merges the pins onto mainline `b12651` in pr-set.json order.
4. For the newest pin set: `git fetch upstream && BASE=b#### unsloth_mix.sh upstream/master unsloth-mix-b####` (BASE = the aged mainline tag Unsloth used; see their latest release name).
5. Then put our fusions on top: `git checkout -b inkling-<tag> unsloth-mix-<tag> && git cherry-pick <fusion commits>`. Verified 2026-11-25: rebuilt tree = `unsloth-mix-b12651` tree (9856498b6).
