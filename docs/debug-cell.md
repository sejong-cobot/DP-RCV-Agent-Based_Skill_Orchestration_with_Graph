# H1 debug scene and native path-time objective

Run the existing organized H1 source with a minimal scene and an experimental native objective:

```bash
python3 palletizing.py run --boxes 1 --profile configs/organized24-resident.json \
  --scene-profile h1-debug --planner-objective cycle_time --no-record-video
```

Add `--dry-run` for command preview. Add an action-recording configuration to retain the existing MLOps observations. Public defaults remain `warehouse` and `legacy`; explicit overrides are saved in the effective run profile and native command.

`h1-debug` requires station 1 and the active camera pair. It builds only H1, the original H1 source inventory and pallets, its robot/tool/support, cameras, floor and unchanged lighting. Other H2017/A0912 robots, the other stations' inventory and all 672 workspace markers are omitted. The Lift100 uses its existing dimensioned visual proxy with the same collision envelope. Room walls, ceiling and cabinets retain collision geometry but are hidden. The GUI starts with a view of H1.

`--boxes 1` still means one transfer from the original source stack, not one source carton. The scene records `scene_profile` and instantiated stations; the frozen offline evaluator validates this declared scope and actual inventory. Placement, stability, source fidelity and untransferred-carton checks are unchanged. A reduced background can affect rendering and perception even with unchanged light settings, so this is a distinct scene condition.

`cycle_time` adds a differentiable path-time proxy to native TrajOpt optimizer costs: segment joint travel divided by requested joint speeds and TCP travel divided by requested Cartesian speed. A smooth L4 combination sums the segment terms. The objective penalizes detours and reversals inside the existing solve; increasing trajectory duration cannot reduce this geometric cost. The proxy is not predicted execution time and does not certify a time-optimal path.

The extra cost is enabled only for free-space requests. Linear contact, lift and descent requests use a zero extra weight and retain the original objective. The initial weight of 100 is an experimental coefficient, not a convergence or performance guarantee. The configured weight and per-request activation are recorded with the request limits in planner readiness and plan evidence. Native IK, metrics, constraints, collision/pose costs, payload handling, one-solve budget and downstream timing remain in place. Cruise/contact speed caps, the slow final descent zones and motion derivative limits are unchanged. This experiment currently supports only the unchecked cuRobo execution path; it adds no independent physical acceptance gate.

To compare the objective, hold the scene fixed and use `--planner-objective legacy`. To compare scene overhead, hold that objective fixed and use `--scene-profile warehouse`. Use matched inventory, display/recording settings and GPU load, and distinguish planning wall time, commanded simulation duration, execution wall time and total cycle duration. CPU tests cover objective gradients, request-buffer reuse, native cost preservation, scene contracts and launch propagation. GPU CUDA capture, resulting paths and actual speed improvements require a new simulator run; no speedup is claimed from these tests.

## Contact-to-lift state and geometry

The unchecked simulator retains the existing 100 physics ticks for a vacuum command. Closing samples encoder positions and raw PhysX velocities after each of the final nine ticks, at the same acquisition phase. A fixed-window linear fit estimates joint velocity without extending the wait or selecting a favorable sample. Raw response velocities remain available. The worker consumes a valid estimate only for the immediately following loaded lift departure; other motions use raw telemetry. An unavailable or invalid estimate falls back to the raw value with a recorded reason. These are boundary-state measurements, not a vacuum, placement or motion acceptance check.

The vacuum audit preserves the sampled positions, raw velocities, timestamps and estimator receipt. Worker planning-boundary records preserve raw and selected initial velocity before native planning, including a failed plan. This distinguishes the state estimate from the native request's `start_qd` and from any actual movement. Contact-event logs and simulator object truth are not estimator inputs.

The existing source-contact model permits at most 3 mm of compression along the suction axis. Both the full payload box and its interior search spheres now use the same translation against every world obstacle. Native robot/tool scene geometry, sphere radii, collision weights, activation distances and acceptance criteria remain unchanged. Self-collision and inertia retain their nominal rigid model; the change does not simulate spring forces or certify robot-controller parity. The displacement is zero after source separation or when source contact is not requested.

Validate a change with the saved failed request and a successful request, then a complete recorded simulation and its offline placement evaluation. A native planning success alone does not establish physical placement or a faster cycle.
