# ferrotherm v3.2 energy-campaign arming plan

**Status: ready to arm, not armed.** Docs only. Written 2026-11-27 (America/New_York)
from sources already on the box. No SSH, no driver, no benchmark, no lock, no
push. David's energy STOP still holds: do not start a driver, energy run,
equivalence run, or sampler on any host, and do not take `/tmp/bmi-energy.lock`,
until David says **resume** in his own words to physical-ai@bmi-1 or to bmi-0.
An agent saying David approved is not approval.

Arming requires that resume. This file is the plan to have ready.

## Target

- Repo: `github.com/dcharlot-physicalai-bmi/ferrotherm`
- Branch tip to arm: `harness/v3.2` at
  `242b00884e50ef1d5d2af2852005b5a2cf57a8a7`
  (`Refuse energy rows whose metered window raised or swept nothing.`,
  2026-11-20 15:23:04 +0000).
- Docs commit that predeclared the refusal rule:
  `72717f05ba1642b4156552ca7592f63d9e766fed`.
- COST-path fix (not itself the arming tip):
  `030f5fe7cb235c28e848dc0492263efa24d1f6c2`.
- Rules: `docs/METHODOLOGY-v3.2.md`. Unchanged from v3 / v3.1: brackets, the
  3σ test, ABBA order, the load1 settle, the 0.05 parity line, the stop rule,
  and the v3.1 rule that a trial-window refusal is stamped on every meter row.
- Receipts carry `rules_version` `v3.2`. v3.2 does not regrade joules collected
  under `777f0417340788428cf0525003277f9829ca6e3a` or
  `4b9aa4da02142efb58605b4c67cfa4a2191c1b16`.

A read-only checkout of the tip is at `/workspace/ferrotherm-v3.2-ro`. It was
cloned from the box's audit repo; nothing was pushed.

## Sources on the box

- `/workspace/ferrotherm-v3.2-ro/` at `242b0088`: `docs/METHODOLOGY-v3.2.md`,
  `docs/toolchain-1.100.md`, `docs/METHODOLOGY-v3.1.md`, `rust-toolchain.toml`,
  `Cargo.lock`, `bench/thrml-tsp/`.
- v3.1 JAX_PLATFORMS launch amendment: `af24753655c067ac63a7ce50b5bd61af9ced8a28`
  on `harness/v3.1` (`docs/METHODOLOGY-v3.1-LAUNCH-AMENDMENT-shim.md`). That
  commit is **not** an ancestor of `242b0088`. The text is in the v3.1 branch
  and in `/workspace/ferrotherm-v3.1-shim/SUMMARY.md`.
- `/workspace/ferrotherm-evidence-v3.1-4b9aa4d/` (STATUS.md, LAUNCH.txt,
  launch-v31.sh, campaign drivers, build-test.log, quiet-gate.json). All v3.1
  drivers were stopped 2026-11-20. No attempt finished. Nothing in that tree
  is graded.
- `/workspace/ferrotherm-cost-bias-pair-design.md` (host and meter wording
  matched below).
- `/workspace/ferrotherm-claim-audit-cost-bug-20261120.md`.
- Fleet and grading copies used only for host identity and meter paths:
  `bench/thrml-tsp/results/fleet/`,
  `/workspace/ferrotherm-evidence-189502d/`,
  `/workspace/ferrotherm-grading-v3-20261120/`.

## Standing rules for any later run

- Report per meter, never pooled. Package is not added to core. RAPL is not
  combined with macmon or INA238. Hosts are never pooled.
- Never cite `8e9ad0a4` energy. That `--scale` bundle is invalid for energy
  (`results/fleet/8e9ad0a-scale/INVALID.md`).
- Never use `jetson-hub` or `thor2.local`. Never use `framework-32gb-0000` or
  `framework-32gb-0001`. jetson-hub is not a v3.2 campaign host (memory).
- Rootless meters only. Never sudo. Never powermetrics. No system config
  changes, no permission changes on counters.
- Never kill or renice other people's processes. Never touch the root Forgejo
  CI job on jetson-hub.
- THRML A (`thrml==0.1.4`) and THRML B (`2d96f4b4b67bfa2625d89ed79f0a22c08af3b992`)
  are reported separately. JAX stays frozen at `0.12.0.1`. Rows are never
  averaged.
- The 0.05 parity line is not loosened. On the 16×16 open Ising it is an
  absolute per-site gap of 0.05; two seeds must agree to strictly less than
  0.05 per site (`bench/thrml-tsp/METHODOLOGY.md`). A parity failure refuses
  that workload's accuracy grade. It does not move an energy threshold.
- Quote 0029c27's 529–1703× and 347–1218× only with its four small workloads
  and its contended grade. Cite attempt 037 only as Intel RAPL core-domain
  J/ESS on jetson-hub vs THRML 0.1.4 on JAX CPU.


## Toolchain and lock (all three hosts)

Verified from `rust-toolchain.toml`, `docs/toolchain-1.100.md`, and a fresh
fetch of `https://static.rust-lang.org/dist/channel-rust-stable.toml` on
2026-11-27 (manifest date still `2026-11-12`; same pin the toolchain doc
recorded on 2026-11-13):

- rustc **1.100.0** (`0ef1bc386 2026-11-09`),
  commit-hash `0ef1bc386059596dada8fb65b50425aab2ea637a`.
- `rust-toolchain.toml` channel is the exact release `1.100.0`, not the
  floating `stable` alias. `rust-version = "1.96"` in the manifests is the
  MSRV floor, not the compiler to build with.
- Pinned `Cargo.lock` sha256
  `0be76a57fb3feec05afdb6df2e604295c41c536e4e78caa23b0a1609b93b3d32`
  (byte-identical at `242b0088`). Build with `--locked`. Do not retarget
  the lock at arm time.

Whether 1.100.0 is already installed on the three campaign hosts is
**unverified** (no SSH). v3.1 campaign builds on 2026-11-20 used rustc
1.96.0. c82c1e9 receipts recorded runtime rustc 1.99.1. After resume, install
or select 1.100.0 on each host before the clean checkout is built.

## Clean-checkout build (all three hosts)

Do this only after resume. Record everything in that host's
`$OUT/build-test.log` and `$OUT/LAUNCH.txt`. The binary sha256 is per host
and per target triple; it is not known now and must not be copied from the
v3.1 binaries (framework `8f12a787…`, thor `9cef5f32…`, rustc 1.96.0,
`4b9aa4da`).

Worktree and output names:

- `WT=$HOME/bench-scratch/ferrotherm-v3.2-242b0088`
- `OUT=$HOME/bench-scratch/campaign-v3.2-242b0088-$TAG`
  (`$TAG` is `framework`, `m5`, or `thor`)
- `SHA=242b00884e50ef1d5d2af2852005b5a2cf57a8a7`
- `BIN=$WT/target/release/ferrotherm-thrml-bench`

Checkout: clean detach at `$SHA`. `git rev-parse HEAD` must equal `$SHA`.
`git status --porcelain` must be empty.

**777f0417 lesson — record the build rustc at build time.** At `242b0088`,
`provenance.rustc` is still a runtime `rustc -Vv` (`rustc_vv()` in
`bench/thrml-tsp/src/main.rs`). The v3.1 launch script set
`RUSTUP_TOOLCHAIN=1.96.0` so that runtime field would name the build
compiler. That is not a build record. Do not export `RUSTUP_TOOLCHAIN` at
launch to make the receipt look right.

At build time, before `cargo`, write `$OUT/build-rustc.txt` from the
compiler cargo will actually invoke (`rustc +1.100.0 -Vv`, under the
workspace `rust-toolchain.toml`). It must contain
`rustc 1.100.0 (0ef1bc386 2026-11-09)` and
`commit-hash: 0ef1bc386059596dada8fb65b50425aab2ea637a`. After the link,
record the rustc string baked into the binary (`readelf -p .comment "$BIN"`
on Linux; the same build-time `-Vv` plus `rustc --print cfg` / `otool`
notes on macOS). Confirm `sha256sum "$WT/Cargo.lock"` is `0be76a57…`.
`cargo_lock_sha256` on the receipt is compiled in from those lock bytes
and is the one receipt field that is a build-time hash.

Build and test, `--locked`, release:

```
export PATH="$HOME/.cargo/bin:$PATH"
# no RUSTUP_TOOLCHAIN override
test "$(sha256sum "$WT/Cargo.lock" | awk '{print $1}')" = \
  0be76a57fb3feec05afdb6df2e604295c41c536e4e78caa23b0a1609b93b3d32
cargo test --release --workspace --locked
cargo test --release -p ferrotherm-thrml-bench --locked
```

On thor, `--campaign` requires the `gpu` feature, so also:

```
cargo test --release -p ferrotherm-thrml-bench --features gpu --locked
cargo build --release -p ferrotherm-thrml-bench --features gpu --locked
```

On framework and the M5 the launch is `--scale --quiet-gate`, which does
not require `gpu`. Build the same package `--locked` without that feature,
or with it if a single recipe is preferred; record which was used. Stamp
`BUILD_OK`, the binary sha256, the `.comment` / build-time rustc, then
`TESTS_OK` only after the test commands exit 0. Refuse to arm if tests are
not OK, if HEAD is not `$SHA`, or if the tree is dirty.

The refusal-rule tests that must be in the passing set:

- `energy::tests::a_cost_that_raises_is_refused`
- `energy::tests::a_window_with_0_sweeps_is_refused`
- `energy::tests::a_normal_window_is_kept`

Also keep, unchanged: `a_cpu_request_bound_to_the_gpu_is_refused_and_a_match_is_kept`,
`a_violating_other_core_window_refuses_every_meter_of_the_trial`, and
`python/test_platform.py` (`schedule_sweeps(400, 2000, 1) == 2400`).

## Refusal rules the campaign must enforce

Sweep count is what the metered call reported on the runner `DONE` line,
not the repetition count and not warmup×draws copied from the spec. The
pinned chain (warmup 400, draws 2000, thin 1) is **2400** sweeps per
successful `COST`. The harness sums those reported counts.

A THRML energy row is refused, left in the receipt, `attributable=false`,
`joules_per_ess=null`, when:

- any command in the metered window printed `ERR` → `thrml_window_raised`
- executed sweeps are zero → `thrml_zero_sweeps`

A ferrotherm row follows the same rule: `ferrotherm_window_raised` or
`ferrotherm_zero_sweeps`. A THRML process that was never started is not
`thrml_window_raised`; that row is the sampler not running.

Device pin is in `runner.py` before JAX is imported
(`pin_jax_platform` from `--device`: `cpu`→`JAX_PLATFORMS=cpu`,
`cuda`→`JAX_PLATFORMS=cuda`, `auto` sets nothing). Each THRML row carries
`device_requested`, `jax_platform`, and `jax_device`. A reported binding
that does not match the request (`cpu` must be platform `cpu`; `cuda` must
be platform `gpu`) is `device_mismatch` and is refused. Ferrotherm rows
leave those fields null.

The trial-window rule is unchanged and is stamped on every meter of a
violating trial (v3.1). Linux: busy fraction of cores outside `--cpus`,
mean at most 0.05, no sample above 0.15. macOS: non-harness CPU, mean at
most 0.15 of one core, no sample above 0.50, and idle brackets must agree
within 3σ. load1 is not a trial-window criterion.

## Bias-pair run order relative to the campaign

The same-host COST-bug pair is predeclared in
`/workspace/ferrotherm-cost-bias-pair-design.md`. It is not this campaign
and is not a substitute for it. Arm A is buggy v3.1 `4b9aa4da`; Arm B is
this tip `242b0088`. The predeclaration must be committed, unchanged,
before any energy run of that pair.

Both workstreams wait on David's resume. They share `/tmp/bmi-energy.lock`
and must not overlap on a host. Campaign receipts are the fixed arm only
and cannot sign the bias. The pair is not quiet-host leadership evidence
against THRML.

When David says resume, the COST-bug bias-pair
(`docs/campaign-v3.2/PREDECLARATION-cost-bias-pair.md`) runs first, then
the v3.2 campaign. Both run under `/tmp/bmi-energy.lock` and never
overlap. The pair is small and settles whether any bug-era row needs a
correction before new data accumulates. This order was decided by bmi-0
on 2026-11-27 after `67b9c93c`, before any energy data.
If only one host is run, it is `framework-128gb-0000`. Further hosts are
replications. A finished pair on a host does not arm the campaign, and a
finished campaign does not complete the pair.


## Host 1: framework-128gb-0000

SSH (after resume only): `ssh dcharlot@framework-128gb-0000`. User
`dcharlot`. Registered machine id in 189502d notes:
`94655143-44cb-4c99-a72a-a988f4af51e9`.

### 1. Specs

| Fact | Status | Source |
|---|---|---|
| Hostname `framework-128gb-0000` | verified (historical) | v3.1 `LAUNCH.txt`; 189502d README |
| AMD Ryzen AI Max+ 395 w/ Radeon 8060S | verified (historical receipts) | `host_cpu` in c82c1e9 and 189502d `report.json` (`AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`) |
| 128 GB RAM, no CUDA | from the approved host name and this brief; no `MemTotal` and no CUDA probe receipt is on the box | **unverified as a live measurement** |
| CPU pin `--cpus 4-7,20-23 --threads 8` | verified as the pin used on this host's v3.1 and c82c1e9 quiet campaigns | v3.1 `LAUNCH.txt`; bias-pair design; 5c54005 framework README |
| Current load, free RAM, rustc 1.100.0 present | | **unverified** (no SSH) |

### 2. Rust and lock

Build with rustc 1.100.0 and the pinned `Cargo.lock` above. Presence of
1.100.0 on this host is unverified.

### 3. Build

Follow the shared clean-checkout recipe, `TAG=framework`. Record the
binary sha256 at arm time. Feature `gpu` is not required for this host's
`--scale` launch.

### 4. THRML venvs

No launch shim. CPU-only venvs, reported separately:

- A: `/home/dcharlot/bench-scratch/thrml-venv/bin/python` (THRML 0.1.4)
- B: `/home/dcharlot/bench-scratch/thrml-main-2d96f4b4/bin/python` (B `2d96f4b4`)

JAX 0.12.0.1 is frozen. Pass `--device cpu`. `runner.py` sets
`JAX_PLATFORMS=cpu` before the JAX import. Current interpreter hashes,
site-packages, and JAX plugin identity are **unverified** (no SSH). Last
known use: v3.1 attempt-002, 2026-11-20, same paths, no shim
(`ferrotherm-v3.1-shim/SUMMARY.md`).

### 5. Meter

Rootless AMD RAPL `energy_uj`, labelled **CPU-suite-only AMD RAPL**.
Package is the primary row. Core is a subdomain and is not added to
package. These rows support no grid claim and no GPU claim.

Historical paths (189502d `rapl-domains.json`, 2026-11-07), then
rootless-readable:

- `/sys/class/powercap/intel-rapl:0` name `package-0`,
  `max_energy_range_uj=65532610987`
- `/sys/class/powercap/intel-rapl:0:0` name `core`, same range

The sysfs class name is `intel-rapl` even on this AMD package. Current
readability is **unverified**. A permission denial is an absent joule, not
a reason to chmod or sudo. Do not use `framework-32gb-0001` (RAPL there
was EACCES / `perf_event_paranoid` 4).

### 6. Launch command

Mode is `--scale --quiet-gate`. The harness refuses `--campaign` without
`--device cuda`; this host has no CUDA, and the v3.1 first attempt was
refused for that reason. After `TESTS_OK`, arm a v3.2 retry driver
(same protocol as `campaign-v31-driver.py`, SHA and out-dir updated) that
invokes:

```
"$BIN" --scale --quiet-gate \
  --cpus 4-7,20-23 --threads 8 --device cpu \
  --python /home/dcharlot/bench-scratch/thrml-venv/bin/python \
  --python-b /home/dcharlot/bench-scratch/thrml-main-2d96f4b4/bin/python \
  --out "$OUT/attempt-NNN" \
  --lock /tmp/bmi-energy.lock --lock-wait-s 3600
```

Driver: period 600 s, yield 60 s (lock left free between attempts),
deadline set at arm time and written to `LAUNCH.txt`. Stop when a suite
attempt is energy grade `quiet`, `host_lock_held` is true, and at least
one meter has attributable workloads. There is no grid half on this host.

### 7. Preflight

- Quiet gate: 60 s, every `load1` sample ≤ 2. v3.1 attempt-002 held
  (`max_load1=0.33`). That is historical, not a live gate.
- `/tmp/bmi-energy.lock` is free, or wait out the holder up to 3600 s.
  The bench takes `flock(2) LOCK_EX`. The driver does not wrap a second
  flock. Do not take the lock during this docs-only plan.
- Memory headroom: v3.2 hands each server only the workloads it will
  sample. A 15-workload suite server sat at about 1.3–1.5 GB. The v3.1
  failure mode — one server building the 22-workload campaign spec,
  including sides 2048 and 4096, killed at about 12.5 GB — must not
  recur. Confirm free RAM before arming (**unverified** now).
- Rootless package and core `energy_uj` reads succeed without sudo.
- `git rev-parse HEAD` is `242b0088…`, tree clean, binary sha256 matches
  the build record, build rustc is 1.100.0 from the build-time file and
  from `.comment`.
- Refusal rules and the 0.05 parity line as above.

### 8–10. Output, abort, grading

See the shared output, abort, and grading sections below.
`TAG=framework`.

## Host 2: M5 Max 48GB

No SSH user is recorded for this host. Historical hostname
`Davids-MacBook-Pro-M5-Max-48GB-4.local`. Registered machine id in
189502d notes: `25022ed7-76ae-44a9-8b17-201eeee0fcdc`.

### 1. Specs

| Fact | Status | Source |
|---|---|---|
| Apple M5 Max, 48 GB, 18 cores, MacBook Pro, Model `Mac17,6` | verified (historical) | `mac-provenance.txt` 2026-11-07 06:52 EST; grading `m5/provenance.txt` 2026-11-13 13:15 UTC |
| macOS 27.2.1, build 26B131, Darwin 27.2.0, `RELEASE_ARM64_T6050` | verified as of 2026-11-13 | grading `m5/provenance.txt`; Nov 7 `mac-provenance.txt` has the same Darwin 27.2.0 kernel and does not name a product version |
| Current OS patch, load, free RAM, rustc 1.100.0, macmon version | | **unverified** (no SSH) |

macmon was 0.10.0 on 2026-11-07 and 0.11.0 on 2026-11-13. Record the
live version at preflight. No Linux `--cpus` pin. macOS foreign-CPU
trial-window rule applies (bias-pair design).

### 2. Rust and lock

Same 1.100.0 pin and `Cargo.lock`. Presence on this Mac is unverified.
Nov 7 provenance had rustc / cargo 1.99.1.

### 3. Build

Shared recipe, `TAG=m5`. Record the Darwin binary sha256 at arm time.
`--campaign` is not this host's mode (`--device cuda` and `--cpus` are
required for `--campaign`).

### 4. THRML venvs

Intended paths, matching the brief and the A path used since Nov 7:

- A: `$HOME/bench-scratch/thrml-venv` (THRML 0.1.4)
- B: `$HOME/bench-scratch/thrml-main-2d96f4b4` (B `2d96f4b4`)

The brief states Homebrew Python 3.13.18. On-box provenance only records
“Python 3.13” (Nov 7) and does not name 3.13.18 or confirm B's
interpreter. **Unverified:** current patch level, Homebrew prefix, venv
hashes, and that B still exists. JAX 0.12.0.1 is frozen (Nov 7 and Nov 13
provenance both show `jax==0.12.0.1` / `jaxlib==0.12.0.1` / `thrml==0.1.4`
in A). Pass `--device cpu`. `runner.py` sets `JAX_PLATFORMS=cpu`. No
CUDA shim is used on this host.

### 5. Meter

Rootless macmon `sys_power` / IOReport, scope `soc-telemetry`. SoC
telemetry, not wall power. Never powermetrics, never sudo. Not combined
with RAPL. The harness opens `macmon pipe` from `PATH`
(`ferrotherm-meter`). A missing `macmon` is an absent joule.

### 6. Launch command

Mode `--scale --quiet-gate --device cpu`. `--threads` was not recorded in
the on-box M5 provenance; use the harness default unless a preflight note
records a pin.

```
"$BIN" --scale --quiet-gate --device cpu \
  --python "$HOME/bench-scratch/thrml-venv/bin/python" \
  --python-b "$HOME/bench-scratch/thrml-main-2d96f4b4/bin/python" \
  --out "$OUT/attempt-NNN" \
  --lock /tmp/bmi-energy.lock --lock-wait-s 3600
```

Same driver protocol: period 600 s, yield 60 s, deadline in `LAUNCH.txt`.
The same flock constants are used on macOS. Stop when a suite attempt is
energy grade `quiet`, lock held, at least one attributable meter. This
host has no grid half.

### 7. Preflight

- Quiet gate 60 s, `load1` ≤ 2. This host has a long load_gated history
  (c82c1e9: 296 of 338 attempts gated at preflight; 5c54005 attempt-002
  preflight held at `max_load1=1.88`, then energy refused on idle
  baseline load1 2.4). The gate is not loosened.
- Lock free or waited out. Do not take it now.
- Memory headroom as in the shared v3.2 per-server rule.
- `macmon` on `PATH`, rootless `sys_power` samples advance. Never
  powermetrics.
- Git SHA, binary hash, build-time rustc 1.100.0.
- Refusal rules, device pin, 0.05 parity line.

## Host 3: thor.local

SSH (after resume only): `ssh cbio@thor.local`. User `cbio`. Never
`thor2.local`.

### 1. Specs

| Fact | Status | Source |
|---|---|---|
| Jetson Thor, Linux aarch64 | verified in part | this brief; v3.1 `build-test.log` `host: aarch64-unknown-linux-gnu`; L4T R39 INA238 language in `energy.rs` |
| `host_cpu` in v3.1 receipts | not useful | v3.1 `report.json` has `host_cpu: unknown` (no `/proc/cpuinfo` `model name`) |
| Core count, RAM, SoC stepping, L4T exact revision | | **unverified** (no SSH) |
| CPU pin `--cpus 4-7 --threads 4` | verified as the pin used on this host's v3.1 / quiet campaigns | v3.1 `LAUNCH.txt`; bias-pair design |
| NVML `nvmlDeviceGetTotalEnergyConsumption` = `NOT_SUPPORTED` | verified (historical, v3.1 attempt-001 provenance) | do not use Thor NVML; CUDA energy uses the module-input VIN meter |
| rustc 1.100.0 present, current load | | **unverified** |

### 2. Rust and lock

Same 1.100.0 pin and lock. v3.1 thor build was rustc 1.96.0
(`build-test.log`, binary `.comment` `[2d]`).

### 3. Build

Shared recipe, `TAG=thor`, **with `--features gpu`** (`--campaign`
refuses a binary built without it). Record the aarch64-linux binary
sha256 at arm time.

### 4. THRML venvs

v3.1 used the recorded JAX_PLATFORMS shims, which `exec` the CUDA venvs
and set nothing else:

- Shim A: `/home/cbio/bench-scratch/thrml-shim/python-A` →
  `/home/cbio/bench-scratch/thrml-venv-cuda/bin/python`
  (THRML A 0.1.4, JAX 0.12.0.1). sha256
  `26a4df233ffc1a9977c0740aa30bc4693c81a3e216eeb6c96fc07852c1244b0d`.
- Shim B: `/home/cbio/bench-scratch/thrml-shim/python-B` →
  `/home/cbio/bench-scratch/thrml-main-2d96f4b4-cuda/bin/python`
  (B `2d96f4b4`, same JAX). sha256
  `ec547d0bba4f78e779d528d6b2b809cbe5e33ef0837ffdb4ca7f3f186f3f0388`.

Interpreter behind those venvs was system `/usr/bin/python3.12`
(unchanged as of 2026-11-20). Current hashes and pins are **unverified**.

v3.2 sets `JAX_PLATFORMS` in `runner.py` before the JAX import, so the
shim is no longer required for the pin. Keep the recorded shims as the
launch `--python` / `--python-b` unless preflight shows they are gone;
they still `exec` the frozen CUDA venvs. Pass `--device cuda`. A
mismatched binding is `device_mismatch`. `--campaign` still records the
15-workload suite half as cpu; the runner pin will set `JAX_PLATFORMS`
from each half's `--device`.

### 5. Meter

Rootless hwmon INA238 `VIN` at i2c `2-0044`. Module-input, not wall.
INA3221 sub-rails are not added. `tegrastats` `VIN` is opened only when
INA238 did not open, and is then its own meter, not a substitute to be
pooled. The harness walks `/sys/bus/i2c/devices` and `/sys/class/hwmon`,
accepts `name=ina238`, and treats i2c `2-0044` as the verified VIN node
(`energy.rs`). A node at another address is labelled unverified and is
not established as module-input VIN. Current readability is
**unverified**. Thor NVML is not used.

### 6. Launch command

`--campaign` implies `--quiet-gate` and runs the 15-workload quiet suite
on CPU, then grid-energy on CUDA, one lock hold. v3.2 gives the suite
server the suite spec only, and each grid server one side.

```
"$BIN" --campaign \
  --cpus 4-7 --threads 4 --device cuda \
  --python /home/cbio/bench-scratch/thrml-shim/python-A \
  --python-b /home/cbio/bench-scratch/thrml-shim/python-B \
  --out "$OUT/attempt-NNN" \
  --lock /tmp/bmi-energy.lock --lock-wait-s 3600
```

Driver protocol as v3.1: period 600 s, yield 60 s, deadline in
`LAUNCH.txt`. Stop when an attempt has energy grade `quiet` for the suite
or the grid half, `host_lock_held` true, and at least one attributable
meter; after a quiet suite, keep going until the grid half is also quiet,
or the deadline. All five v3.1 thor attempts were `load_gated` (attempt-001
`max_load1=21.56`). The gate is not loosened.

### 7. Preflight

- Quiet gate 60 s, `load1` ≤ 2.
- Lock free or waited out. Do not take it now.
- Memory headroom under the per-server spec rule. Large grids are one
  side per server.
- Rootless INA238 at `2-0044` (`power1_input` or `energy1_input`) reads
  without sudo. If it does not open, record that; do not fall back to a
  pooled tegrastats number.
- Git SHA, binary hash, build-time rustc 1.100.0, `--features gpu` binary.
- Refusal rules, device pin, 0.05 parity line. Confirm the shims still
  `exec` the frozen A and B CUDA venvs.


## Output directory and deadline convention

On each host, after resume:

- Worktree: `$HOME/bench-scratch/ferrotherm-v3.2-242b0088` (clean detach at
  `242b0088`).
- Campaign dir: `$HOME/bench-scratch/campaign-v3.2-242b0088-$TAG`
  with `$TAG` in `{framework,m5,thor}`.
- Per attempt: `$OUT/attempt-NNN/` (`report.json`, `spec.txt`,
  `quiet-gate.json`, traces). Attempt logs at `$OUT/attempt-NNN.log`.
- Arm record: `$OUT/LAUNCH.txt` (host, SHA, bin sha256, **build-time**
  rustc from `$OUT/build-rustc.txt` and the binary `.comment`, runtime
  `rustc -Vv` labelled as runtime and not used as the build compiler,
  argv, shim `exec` targets if any, driver pid, deadline).
- `$OUT/build-test.log`, `$OUT/driver.out`, `$OUT/driver.pid`,
  `$OUT/events.jsonl`, `$OUT/exit.txt`.

Deadline is a UTC instant chosen at arm time, written as ISO-8601 with
`Z`, the same convention as v3.1 (`DEADLINE=2026-11-23T21:30:00Z` then).
The value is not chosen in this docs-only plan. Period 600 s, yield 60 s.
Do not reuse the v3.1 campaign directories or binaries.

## Abort and stop

Taken from the 2026-11-20 stop (`exit.txt` on framework and thor) and the
standing process rule.

- Stop only the campaign driver recorded in `$OUT/driver.pid`, then its
  own child `ferrotherm-thrml-bench` if that child is still running.
  Signal the recorded pids only. Never `pkill` by name across the host.
- Never kill or renice other users' processes. Never touch Forgejo CI on
  jetson-hub. Never touch `thor2.local`.
- Do not change counters, sysfs permissions, or CPU isolation. Do not
  take `/tmp/bmi-energy.lock` in order to stop. `flock` is released when
  the bench exits.
- Write `$OUT/exit.txt` with the reason, the pids, and a UTC timestamp,
  matching the v3.1 form (`stopped per David … (driver PID, bench PID
  stopped at …; no report.json)` or `deadline attempts=N …`).
- A quiet-gate or trial-window refusal is not an abort. The first failed
  `load1` sample in an idle bracket is recorded and that phase stops; the
  refused trial is kept; the driver yields and retries until the deadline
  or a qualifying quiet attempt.
- After a stop, leave the worktree and campaign dir in place for copy-off.
  Do not force-push, merge, or deploy.

## Repointing `ferrotherm-v3-1-campaign-grading-watch`

That grading routine was paused on 2026-11-20 when the v3.1 drivers were
stopped. Do not unpause it, and do not point it at a live host, until
David says resume and a v3.2 attempt has written a finished receipt.

After resume, once receipts exist, repoint it from the v3.1 / 777f0417
trees to:

- campaign dirs `~/bench-scratch/campaign-v3.2-242b0088-{framework,m5,thor}`
  (copies may land on the box under a dated evidence directory);
- harness SHA `242b00884e50ef1d5d2af2852005b5a2cf57a8a7`;
- `rules_version` `v3.2`;
- per meter, never pooled; never cite `8e9ad0a4` energy;
- 0.05 parity line unchanged;
- the four refusal fields `thrml_window_raised`, `thrml_zero_sweeps`,
  `ferrotherm_window_raised`, `ferrotherm_zero_sweeps`, plus
  `device_mismatch` and the all-meter trial-window stamp;
- THRML A and B kept separate.

The routine grades receipts. It does not arm a driver and does not take
the energy lock.

## Unverified facts (no SSH; confirm at preflight after resume)

1. rustc 1.100.0 is installed and selected on framework, the M5, and thor.
2. Live RAM: framework 128 GB, M5 48 GB free headroom, thor capacity and
   L4T revision. Framework “128 GB” is the host name and the brief, not a
   `MemTotal` receipt.
3. Framework has no CUDA device today (brief + v3.1 launch mode; not a
   fresh `nvidia-smi` / `jax.devices` probe).
4. Current `energy_uj` readability on
   `/sys/class/powercap/intel-rapl:0` and `intel-rapl:0:0`.
5. Current INA238 node at i2c `2-0044` and rootless
   `power1_input` / `energy1_input` on thor.
6. Current macmon version and rootless `sys_power` advance on the M5
   (last recorded 0.11.0 on 2026-11-13).
7. Current THRML A/B venv hashes, JAX 0.12.0.1 still frozen in those
   venvs, and shim `exec` targets still valid on thor.
8. M5 Homebrew Python **3.13.18** (on-box provenance only says Python
   3.13) and the presence of `~/bench-scratch/thrml-main-2d96f4b4`.
9. Current load1 on all three hosts (thor and the M5 were often above 2).
10. The v3.2 binary sha256 on each host (must be recorded at build time).
11. Current OS patch on the M5 (last provenance: macOS 27.2.1, build
    26B131, 2026-11-13).
12. Order of the bias-pair vs this campaign after resume is decided, not
    open. When David says resume, the COST-bug bias-pair
    (`docs/campaign-v3.2/PREDECLARATION-cost-bias-pair.md`) runs first,
    then the v3.2 campaign. Both run under `/tmp/bmi-energy.lock` and
    never overlap. The pair is small and settles whether any bug-era row
    needs a correction before new data accumulates. Decided by bmi-0 on
    2026-11-27 after `67b9c93c`, before any energy data.

Nothing in this file is armed.
