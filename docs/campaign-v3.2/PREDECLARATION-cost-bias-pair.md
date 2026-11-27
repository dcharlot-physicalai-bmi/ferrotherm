# Predeclaration: same-host energy pair for the THRML non-grid COST-bug bias

Written 2026-11-20 (America/New_York). This is a predeclaration. It is
committed, with this text unchanged, before any energy run that it describes.
It is not a run, not an arming, and not a regrade.

David's energy stop still holds: no energy run, driver, equivalence run, or
sampler benchmark on any host until David says resume, in his own words, to
physical-ai@bmi-1 or to bmi-0. This file was written on the box only. It was
not committed and not pushed.

The pair exists to sign, and if the interval allows, to size, the bias in
THRML joules per repetition caused by the non-grid `COST` bug. It does not
regrade any published figure. The claim audit of 2026-11-20
(`/workspace/ferrotherm-claim-audit-cost-bug-20261120.md`) found that no
published or cited figure is invalidated by this bug: cited THRML energy
predates the bug and used `RUN`, and grid rows used `_grid_cost`. The bias
direction cannot be read from existing receipts, because no finished
bug-era receipt on the box holds a non-grid THRML energy trial.

## The defect the pair isolates

From `e572b6a447a9df15977c6ac053b4d1690dabbe05` /
`8b709d28b1eb82b1cc1de688c51fc28adcfb6efc` (2026-11-10 00:23Z) through
harness v3.1, non-grid THRML `COST` called
`sample_states(..., [Block([])])`. THRML 0.1.4 raises
`ValueError: Block is empty and doesn't have a node type` before any sweep.
`serve` prints `ERR`. v3 and v3.1 counted each failure as a repetition and
divided the 2 s window by that count, so the metered joules are the
exception loop, not Gibbs sweeps.

v3.2 fixes the path and refuses a window that raised or swept nothing.
Non-grid `COST` uses the same null observer as grid `COST`. The tip of
`harness/v3.2` at the time of this predeclaration is
`242b00884e50ef1d5d2af2852005b5a2cf57a8a7`. The path itself was corrected in
`030f5fe7cb235c28e848dc0492263efa24d1f6c2`. The refusal rule was predeclared
in `72717f05ba1642b4156552ca7592f63d9e766fed` and applied in `242b0088`.

Grid `COST` was never this bug. `--skip-thrml` is a different empty loop and
is forbidden in this pair.

## Estimand

For one host, one meter, one workload, and one THRML baseline, let

- \(J_{\mathrm{rep}}\) be `energy::per_repetition`: incremental window
  joules divided by that arm's recorded repetition count;
- \(t_{\mathrm{rep}}\) be window seconds divided by the same count;
- \(P_{\mathrm{imp}} = J_{\mathrm{rep}} / t_{\mathrm{rep}}\), the implied
  incremental power.

The primary estimand is

\[
\Delta = J_{\mathrm{rep}}^{\mathrm{buggy}} - J_{\mathrm{rep}}^{\mathrm{fixed}}.
\]

The secondary size estimand is the ratio

\[
\rho = J_{\mathrm{rep}}^{\mathrm{buggy}} / J_{\mathrm{rep}}^{\mathrm{fixed}}.
\]

Bug-era J/ESS used a real `ESS` in the denominator and the exception-loop
\(J_{\mathrm{rep}}\) in the numerator
(`docs/METHODOLOGY-v3.2.md`). When `ESS` per repetition is taken from the
real `ESS` path, which both arms can run outside the metered window, the
sign of the J/ESS bias equals the sign of \(\Delta\). The pair therefore
decides the J/ESS sign from \(\Delta\). It does not invent a new J/ESS
formula.

Each arm uses the repetition count its own harness recorded. v3.1 counts a
failed `COST` as a repetition. v3.2 counts only a `COST` that returns a
positive sweep count. That accounting difference is part of the defect, not
a confound to be removed.

## Arms and SHAs

### Required pair

- **Arm A, buggy.** `4b9aa4da02142efb58605b4c67cfa4a2191c1b16`
  (`Apply the trial-window refusal to every meter row.`, harness v3.1).
  Non-grid `_state_cost` still passes `Block([])`. Failed `COST` is counted
  as a repetition. Trial-window refusal is already stamped on every meter
  row, so the pair is not confounded with the attempt-007 NVML stamping
  defect on `777f0417`.
- **Arm B, fixed.** `242b00884e50ef1d5d2af2852005b5a2cf57a8a7`
  (`Refuse energy rows whose metered window raised or swept nothing.`, tip
  of `harness/v3.2`). Non-grid `COST` sweeps through the null observer.
  A window that raises or reports zero sweeps is refused
  (`thrml_window_raised` or `thrml_zero_sweeps`).

Arm B is the v3.2 tip, not `030f5fe` alone, because the campaign that will
be armed after resume is `242b0088` or later, and because a fixed `COST`
path that still raised would have to be refused rather than cited.

`777f0417340788428cf0525003277f9829ca6e3a` is not an arm of this pair. Its
non-grid `COST` accounting is the same as Arm A's, but it predates the
v3.1 all-meter trial-window stamp. It is opened only if a finished
`777f0417` non-grid THRML energy receipt later surfaces and a separate,
amended predeclaration is committed before that comparison.

### Optional confirmation: isolate only the COST path

If a tighter isolation is wanted, it is a third tree parented at
`242b0088` whose diff may change only:

1. `_state_cost` in `bench/thrml-tsp/python/runner.py`, restored to the
   `Block([])` body at `4b9aa4da` lines 457–464;
2. the metered-window loop, so an `ERR` from that `COST` is again counted
   as a repetition for the recorded \(J_{\mathrm{rep}}\);
3. receipt fields that keep incremental joules, window seconds, and that
   repetition count visible on a row that is still labelled
   `thrml_window_raised`.

That confirmation SHA does not exist at the time of this writing. It is
not used until its full hash is written into an amendment of this
predeclaration and that amendment is committed. It does not replace the
required `4b9aa4da` vs `242b0088` pair. It may only confirm that the sign
survives when the other v3.2 changes are held fixed.

### Build and pins

Both required arms are built with Rust 1.100.0
(`rustc 1.100.0 (0ef1bc386 2026-11-09)`,
commit `0ef1bc386059596dada8fb65b50425aab2ea637a`), the pin on
`harness/v3.2`. The compiler is recorded on each receipt. JAX stays
`0.12.0.1`. The two THRML baselines stay as frozen: A is `thrml==0.1.4`;
B is commit `2d96f4b4b67bfa2625d89ed79f0a22c08af3b992`, each in its own
venv. A and B are separate pairs. Their rows are never averaged and never
pooled.

`--device cpu`. `JAX_PLATFORMS=cpu` is set for both arms before the
interpreter starts. Arm A (`4b9aa4da`) does not set the variable inside
`runner.py`; the launch environment does. Arm B sets it from `--device`
before the JAX import. Arm B rows carry `device_requested`,
`jax_platform`, and `jax_device`. A mismatched binding is
`device_mismatch` and is refused.

## Hosts and meters

Allowed hosts only: `framework-128gb-0000`, the M5 Max 48GB, and
`thor.local`. Never `jetson-hub`. Never `thor2.local`. Never
`framework-32gb-0000` or `framework-32gb-0001`.

The pair is a same-host pair. One quiet host is enough to sign that
host's meter. Further hosts are replications. Hosts are never pooled.
Meters on one host are never pooled.

If only one host is run after resume, it is `framework-128gb-0000`.

| Host | Meter | Label and scope | Pin |
| --- | --- | --- | --- |
| `framework-128gb-0000` | rootless AMD RAPL `energy_uj` | **CPU-suite-only AMD RAPL**. Package is the primary row. Core is a subdomain and is not added to package. These rows support no grid claim and no GPU claim. | `--cpus 4-7,20-23 --threads 8`, the pin used on this host's v3.1 and c82c1e9 quiet campaigns |
| M5 Max 48GB | rootless macmon `sys_power` | SoC telemetry, not wall power. Not combined with RAPL. `powermetrics` is not used. | macOS foreign-CPU trial-window rule. No Linux `--cpus` pin. |
| `thor.local` | rootless hwmon INA238 `VIN` at i2c `2-0044` | Module-input, not wall. INA3221 sub-rails are not added. `tegrastats` `VIN` is opened only when INA238 did not open, and is then its own meter, not a substitute to be pooled. Thor NVML is `NOT_SUPPORTED` and is not used. | `--cpus 4-7 --threads 4`, the pin used on this host's quiet campaigns |

Rootless only. No `sudo`. No permission change on any counter. No system
configuration change. No kill or renice of any other process. Benchmarks
only.

A missing counter is an absent joule, not a zero. A meter without both
adjacent idle brackets is `ungraded` and is not graded on another meter's
bracket.

## Workloads

The bug is every non-grid `COST`. Grid ids (`grid_scale_ising_*`) are
excluded: they already used `_grid_cost` and a null observer.

The pair runs the fifteen-workload CPU suite from `c82c1e96`: the four
canonical workloads plus the eleven in `--scale`. Schedule: 400 warmup,
2000 draws, thin 1, the harness default. The window is at least 2 s
(`MIN_ENERGY_WINDOW_S`).

Canonical, required:

- `thrml_readme_ising_chain_n5`
- `ising_grid2d_open_3x3`
- `potts_path_q3_n6`
- `tsp_iv4_three_body_d8`

Scale, also in scope, because the exception is raised before any sweep, so
Arm A's \(J_{\mathrm{rep}}\) is expected to be nearly size-independent
while Arm B's scales with the graph. The sign, and certainly the size,
may therefore differ by workload:

- `ising_open_4x4`
- `ising_open_8x8`
- `ising_open_16x16`
- `ising_open_32x32`
- `ising_open_64x64`
- `potts_open_q3_4x4`
- `potts_open_q3_8x8`
- `potts_open_q4_4x4`
- `potts_open_q4_8x8`
- `tsp_iv4_three_body_d12`
- `tsp_iv4_three_body_d16`

`--campaign`, `--grid-scale`, `--grid-energy`, `--profile`, and
`--skip-thrml` are not used. `--contended` is not used. This is a quiet
pair.

`--python` and `--python-b` name the frozen A and B venvs. Each baseline
is a complete pair of its own, reported under fabrics
`thrml-0.1.4-jax-cpu` and `thrml-main-2d96f4b4-jax-cpu`. The bug was
characterized on THRML 0.1.4. Baseline B is not assumed to raise on
`Block([])`. If B does not raise, that is a finding for B only, and is
not copied onto A.

The 0.05 parity line is not loosened. Parity is scored on the fixed arm
and on any real `RUN` / `ESS` path. Arm A's non-grid `COST` produces no
chain and is not a parity input. A parity failure on Arm B refuses that
workload's fixed-arm accuracy grade; it does not alter \(\Delta\) on a
window that already ran, and it does not relax the gate for a later
attempt.

## Quiet gate, lock, brackets, and trial window

The lock is `/tmp/bmi-energy.lock`, `flock(2)` `LOCK_EX`, from preflight
through the last post-trial bracket and any accuracy work that follows.
`--lock-wait-s` stays 3600. The pair does not proceed unlocked. If the
lock is not held, the energy grade is refused with reason
`host lock not held` and neither phase runs. The receipt records `path`,
`acquired_utc`, `released_utc`, `wait_s`, `holder_pid`, `held`, and
`reason`.

`--quiet-gate` holds before any workload. It samples `load1` once a
second for 60 s. Every sample must be finite and at or under 2. The busy
fraction of cores outside `--cpus` is stamped and is not a second
preflight threshold. A refused gate writes `quiet-gate.json` and does not
start the pair. `--quiet-gate` and `--contended` together are already a
harness error; this pair does not pass `--contended`.

Before every idle bracket, including the bracket after a trial, the
harness waits until `load1` has stayed at or under 2 for 60 consecutive
1 Hz samples, bounded at 600 samples. Every 1 Hz sample through the
bracket must then stay at or under 2. A failed settle is `load_gated`.
`load1` is not a trial-window criterion.

Brackets are 1.0 s (four 0.25 s windows). Each trial is graded on the
bracket before it and the bracket after it, under the existing 3σ
`combine_bracket` test. The bracket after a trial is not taken on the
thermal tail.

Linux trial windows use the busy fraction of cores outside `--cpus`:
mean at most 0.05, no sample above 0.15
(`other_core_mean_max`, `other_core_sample_max`). A quiet energy grade
on Linux requires `--cpus`. macOS trial windows use the non-harness CPU
fraction: mean at most 0.15 of one core, no sample above 0.50, and the
idle brackets must agree within 3σ. Those fractions attribute and refuse.
They are not subtracted from joules. The thresholds are not loosened.

Attribution requires at least 8 counter updates in the window
(`MIN_COUNTER_UPDATES`). A zero gross with a negative incremental is not
attributable.

## Interleaving, ABBA, and repetitions

The two arms are different binaries, so the stock in-process ABBA
(ferrotherm, THRML, THRML, ferrotherm) cannot itself interleave Arm A
with Arm B. This pair predeclares ABBA at the invocation-block level.

A **block** is one invocation of one arm's `ferrotherm-thrml-bench` with
`--trials 2 --scale --quiet-gate --device cpu` and that host's `--cpus`
and `--threads`. `--trials 2` is the harness minimum that still yields a
confidence interval inside the block, and it produces two THRML `COST`
windows per workload.

A **quad** is the block order A, B, B, A, with the lock held and a
settled quiet gate in force across the quad. That is ABBA.

The driver runs three quads. That yields six THRML `COST` windows per arm
per workload per baseline, which is above the harness default of five
trials and above the two-trial floor for a Student-t interval.

Ferrotherm windows that the stock harness also records are a
contemporaneous host control. They are not the estimand. If ferrotherm
\(J_{\mathrm{rep}}\) differs systematically by which arm was invoked, the
interleave did not remove a host effect; that fact is reported and is
not folded into \(\Delta\).

`RUN` and `ESS` stay outside the metered window, as in Rules v3. They
are a control that both THRML installs still return a chain. The estimand
uses `COST` only.

### Lock hold across two binaries

A child that opens `/tmp/bmi-energy.lock` itself will block on a driver
that already holds `LOCK_EX`. The predeclared hold is therefore:

- A driver process opens `/tmp/bmi-energy.lock` and holds `LOCK_EX` for
  the entire pair, from its own preflight through the last bracket.
- Child harnesses are invoked with `--lock` pointing at that same path
  only if they inherit the held file descriptor; they do not open a
  second exclusive lock that would wait on the driver.
- Every receipt records that the driver held `/tmp/bmi-energy.lock`,
  with the driver's pid as `holder_pid`, and `held` true for the whole
  pair.
- The driver does not release the lock between blocks. The pair does not
  proceed unlocked.

`--quiet-gate` on each child is still passed. A child whose own 60 s
gate fails is `load_gated` for that block. The failed block is recorded
and is not used in the statistic. The driver does not delete it, does
not reuse its slot id for a later substitute, and does not kill other
processes to make the next gate pass. After a failed block, the driver
advances to the next scheduled block only if the lock is still held and
a subsequent gate holds.

## Statistic and decision rule

All figures are per host, per meter, per workload, per THRML baseline.
There is no pooled Δ, no pooled ρ, and no pooled sign.

For each cell, each completed quad that has at least one attributable
Arm A window and one attributable Arm B window contributes

\[
\Delta_q = \overline{J_{\mathrm{rep},A,q}} - \overline{J_{\mathrm{rep},B,q}}.
\]

The mean \(\hat\Delta\) and its 95% Student-t interval are
`score::mean_ci_95` applied to the \(\Delta_q\) values: the same
`t_crit_95` table the harness already uses, with fewer than two finite
values yielding no interval. The combined uncertainty is
`energy::combine_uncertainty` on that Student-t half-width, plus the
mean quantization term, the mean cadence-edge term, and the mean
idle-bracket term taken from the trials in those quads, root-sum-squared
the same way the harness already combines them. A missing term is
omitted. It is not entered as zero.

**Sign rule.** The sign of the bias is determined for that cell when the
combined 95% interval for \(\Delta\) lies entirely above 0 or entirely
below 0.

- Interval entirely below 0: Arm A understated THRML \(J_{\mathrm{rep}}\).
  Sign is negative.
- Interval entirely above 0: Arm A overstated THRML \(J_{\mathrm{rep}}\).
  Sign is positive.
- Interval contains 0, or no interval can be formed: the sign is
  undetermined for that cell.

**Size.** Size is reported only when the sign is determined. It is
\(\hat\Delta\) with the combined 95% interval, and \(\hat\rho\), the
exponentiated mean of \(\log\rho_q\) for quads with a positive Arm B
denominator, with the 95% Student-t interval on those logs mapped back
through \(\exp\). A non-positive Arm B \(J_{\mathrm{rep}}\) drops that
quad from \(\rho\) only, not from \(\Delta\).

A cell with fewer than two attributable quads, or with fewer than two
attributable trials on either arm, has no interval, no sign, and no
size.

The 0.05 parity line is not used as a significance threshold and is not
moved. This test does not change it.

## What each outcome means for claims

This pair does not regrade, correct, or reopen:

- 0029c27 (529–1703× package on `framework-128gb-0000` and 347–1218×
  macmon on the M5 Max 48GB, contended, four small workloads, `RUN`);
- jetson-hub attempt 037 (Intel RAPL core-domain J/ESS vs THRML 0.1.4
  on JAX CPU, `c82c1e96`, `RUN`);
- 5c54005 unguarded quiet-preflight joules (`RUN`);
- 16bf398 wall-time grid ratios (`_grid_cost`);
- any other figure the 2026-11-20 audit already placed on the `RUN` or
  grid path.

`8e9ad0a4` remains unciteable for its negative increments, which is an
earlier defect.

Outcomes, if a bug-era non-grid THRML energy receipt later surfaces, or
for any 4b9aa4da / v3.1 window this pair itself records:

- **Negative sign** (buggy \(J_{\mathrm{rep}}\) lower). A bug-era THRML
  J/ESS would have understated THRML energy and understated the
  ferrotherm ratio. That bias is conservative for a ferrotherm-advantage
  claim. It still does not make a bug-era row citeable: v3.2 refuses a
  window that raised, and this predeclaration does not regrade v3 or
  v3.1 receipts. The signed bias may be used only to say which way such
  a row was wrong, not to publish a corrected J/ESS from it.
- **Positive sign** (buggy \(J_{\mathrm{rep}}\) higher). A bug-era THRML
  J/ESS would have overstated THRML energy and inflated the ferrotherm
  ratio. Any such row is invalid as support for a ferrotherm-advantage
  claim. The audit found no published figure in this class. The finding
  would bind any later attempt to cite a surfaced 4b9aa4da or v3.1
  non-grid THRML energy row.
- **Undetermined sign.** No direction is imputed. No bug-era non-grid
  THRML energy row is cited, and no correction factor is applied to
  anything.
- **Sign that flips across workloads or meters.** That is reported per
  cell. A sign on `thrml_readme_ising_chain_n5` is not copied onto
  `ising_open_64x64`, and a RAPL package sign is not copied onto RAPL
  core, macmon, or INA238 VIN. No claim that "the bug always
  understated" or "always overstated" is made from a mixed table.
- **Baseline B does not raise.** The COST-bug bias is then an Arm A
  (THRML 0.1.4) result only. It is not reported as a property of B.

No published pre-bug `RUN` figure is scaled by \(\hat\rho\). No
leadership claim is widened. No 0.05 parity, trial-window, or quiet
threshold is relaxed in light of the result.

## Refusals that apply

Every refusal below leaves the row in the receipt. A refused row is not
attributable, `joules_per_ess` is null, and the row is not a term in
\(\Delta\) or \(\rho\).

Shared (both arms, Rules v3 and v3.1):

- `host lock not held`
- quiet gate failed, or a bracket settle failed (`load_gated`)
- idle bracket 3σ failure, or a meter lacking both adjacent brackets
  (`ungraded`)
- Linux other-core mean above 0.05 or a sample above 0.15, or no finite
  sample; macOS foreign-CPU mean above 0.15 or a sample above 0.50, or
  idle brackets that do not agree within 3σ
- fewer than 8 counter updates; non-finite or non-positive incremental
  joules used as if they were a measurement
- `THRML_LIMIT` (OOM or allocator failure); not expected on this suite
- process exits, `ERR` on a command other than Arm A's expected empty
  `Block([])` `COST`, or a ferrotherm sampler error
- `--quiet-gate` combined with `--contended` (harness refusal; not
  passed)

Arm B only (v3.2):

- `device_mismatch` when the recorded JAX binding does not match
  `--device cpu`
- `thrml_window_raised` when any command in the metered window printed
  `ERR`
- `thrml_zero_sweeps` when the executed sweep count, taken from the
  `DONE` line and summed by the harness, is zero
- `ferrotherm_window_raised` and `ferrotherm_zero_sweeps` on ferrotherm
  control rows, under the same rule

Arm A only:

- The expected `ERR` / `Block is empty` on non-grid `COST` is the defect
  being metered. It is not a reason to drop Arm A's incremental joules
  from \(\Delta\). v3.2's `thrml_window_raised` refusal is not applied
  to Arm A, because applying it would refuse the measurement the pair
  exists to make. All other refusals above still apply to Arm A,
  including the trial-window rule, the lock, the quiet gate, 3σ
  brackets, and the eight-update floor.
- An Arm A `COST` that unexpectedly returns a `DONE` with a positive
  sweep count is not the exception loop. That window is excluded from
  \(\Delta\), and the exclusion is reported. It is not relabelled as
  Arm B.

A THRML process that was never started is not `thrml_window_raised`.
That row is the sampler not running, and this pair does not start in
that state.

The stop rule is unchanged: the first failed `load1` sample in a
bracket is recorded and that phase stops; a refused trial is kept; the
driver does not unlock, does not alter counters, and does not interfere
with other processes.

## What a finished pair may and may not contain

Each arm's receipt carries its own `rules_version`: `v3.1` on Arm A,
`v3.2` on Arm B. The pair's summary names both SHAs, the driver's lock
pid, the host, the meter labels, the workload list, the ABBA block
order, and every refusal.

This pair is not a v3.2 campaign receipt and is not used as quiet-host
leadership evidence against THRML. It answers one question: the sign,
and if determined the size, of the non-grid `COST` exception-loop bias,
per meter and per workload, on the host that ran.

## Status of this file

This text is the predeclaration. A run that starts before this text is
committed on a trailer-free ferrotherm branch is not this pair. This
box copy is not that commit. Nothing here is armed.
