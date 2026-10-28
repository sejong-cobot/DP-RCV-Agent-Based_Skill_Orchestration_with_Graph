# Zoned motion timing

The native cuRobo path can spend unnecessary time in free space when a slow contact zone stretches the generated clock. The default `fastest_certified` parameterizer now also considers `speed_matched_smoothed_clock`: an initial duration factor of 1.0 with an adjacent duration ratio of 1.12. The previous three candidates remain available and retain their original parameters.

Each candidate must satisfy the same continuous reference-curve bounds and spatial parity checks. The selector chooses the shortest eligible duration; a rejected or slower new candidate cannot replace a faster eligible old candidate. Candidate CPU time and rejection reasons are recorded in `spatial_clock_generation_bounds.clock_candidate_comparison`. This is a bounded candidate search, not a time-optimal solution.

The native spatial path, measured starting velocity, first native span, endpoint, TCP speed zones, joint velocity limits, acceleration limit and jerk limit remain unchanged. In the current unchecked descent profile, these are 0.24 m/s cruise, 0.05 m/s over the next-to-last 4 cm, 0.01 m/s over the final 1 cm, 35% of joint velocity limits, 2 rad/s² acceleration and 10 rad/s³ jerk. These are simulation command parameters, not certified physical robot settings. Runtime verification remains a separate profile setting.

## Validation scope

Independent CPU replay of three saved descent curves found reference durations of 30.625 → 24.9667 seconds, 30.3583 → 24.8792 seconds and 30.2208 → 24.3917 seconds. The replay checks the generated arrays against independent SciPy polynomial derivatives, C0–C2 continuity, the original B-spline path, initial velocity, endpoint and motion bounds. The dispatcher includes one additional 1/240-second sample tick.

These figures describe regenerated reference trajectories, not new simulator runs or full-cycle speedups. Evaluating a fourth candidate adds planning CPU work. Net wall-time savings, payload tracking and final placement need a fresh simulation on the new source snapshot. Historical evaluation outcomes are not changed.

`python3 palletizing.py check-policy` covers candidate selection, rejection fallback and independent trajectory replay. `motion_timings.jsonl` separates `planning_wall_seconds`, `execution_and_recording_wall_seconds` and `commanded_motion_sim_seconds`; do not add simulation seconds to wall seconds.

No route cache or blending across skill boundaries is introduced. Reusing a fixed endpoint's trajectory additionally requires matching the start state, payload and obstacle geometry.
