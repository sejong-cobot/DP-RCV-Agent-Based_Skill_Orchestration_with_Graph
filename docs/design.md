# H2017 palletizing release design

## Requested outcome

Complete an actual 24-box run in the enlarged H1 layout, confirm the physical
outcome after execution, and prepare a modular, reproducible repository with a
short command line. The distribution repository contains source and reproduction
inputs; generated artifacts and the original experiment history remain local.

## Experiment contract

- H2017 on stationary Lift100, robot mount world position (1.75, 1.80, 0.85) m.
- Common source/target pallet XY displacement (+0.04, +0.04) m; original source
  pallet-only +0.12 m X displacement remains additive.
- Preserve all 24 web-layout boxes and their relative arrangement.
- Explicit commissioned SKU A mass of 3 kg, matching the archived workpiece
  specification. Scene mass and robot effort limits are unchanged.
- Two active overhead Zivid cameras at 3.20 m; transfer TCP at 1.50 m.
- SAM3, FoundationPose, trained six-cup GraspGen and cuRobo native v2 API.
- Retain separate resident inference processes and measured robot state.
- Forward-only graph, runtime verification disabled. Offline evaluation must
  distinguish issued commands from actual released, supported placements.
- A release can claim full24 success only from a closed native run with all 24
  physical placements and an empty source pallet. Partial runs remain evidence
  of their actual scope.

## Packaging approach

Keep source under modules grouped by responsibility: scene, sensors, perception,
grasping, motion, control, policy and shared support. Preserve upstream GaP
runtime licensing separately. A source manifest assembles the compatible
runtime layout needed by the existing imports and subprocesses. This separates
source organization from a risky rewrite of the tested algorithms.

All machine-specific paths are configuration bindings. Materialization resolves
named path tokens into a fresh immutable runtime for each run. Runtime source
must resolve to that assembled tree, including GaP and gap-core; existing
editable-install paths must not silently supply the engine.

The public entry point is `python3 palletizing.py`. It provides configuration,
dependency inspection, run creation and offline evaluation. Run names are
immutable. Default task size is 24; a one-box smoke test is explicit.

Weights, vendor checkouts, environments, generated USDs, recordings and run
outputs stay under a configured data root, using links instead of duplication
where practical. Git contains the source, small task fixtures, manifests,
environment locks, setup instructions and tests. Outcome reports, renderings,
setup audit outputs and execution ledgers are excluded from Git.

## Validation and limits

Run the full native experiment independently of packaging edits. If execution
fails, preserve it and diagnose the exact request; make minimal supported fixes
without adding runtime verification or recovery. Freeze the final successful
source and all resource identities.

Exercise the release from a relocated checkout with its own assembled source
tree, test the command line and asset bindings, and run a native smoke test after
the GPU experiment releases the device. Record separately which installation
paths have actually been tested and which external prerequisites still require
installation on another machine.

Native model nondeterminism and shared GPU contention prevent promising bitwise
identical images or identical wall-clock times across different machines.
