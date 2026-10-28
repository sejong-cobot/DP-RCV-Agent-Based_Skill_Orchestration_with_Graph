# Optional pre-action recording

The unchecked runtime can preserve the source RGB-D inputs, all generated suction TCP candidates, the actual argmax choice, and the corresponding contact dispatch. Recording is disabled unless an explicit configuration is supplied. It uses local files and the runtime's existing NumPy/SciPy dependencies; no MLOps server or external network service is required.

## Configure and preview

Copy `configs/action-recording.example.json` and set the run ID and commissioned frame/tool identifiers. The run ID must be `<run-name>/h<station>` and must match the later ingestion ID. Unknown version identifiers remain null; an object catalogue ID is not a neural network version.

```bash
python3 palletizing.py run --name record_trial --boxes 1 --headless \
  --profile configs/organized24-resident.json --no-record-video \
  --action-recording-config configs/action-recording.example.json --dry-run
```

This previews the command without starting Isaac Sim or checking GPUs. Removing `--dry-run` starts a real simulation using the configured environment. The launcher copies recording configuration into the immutable runtime snapshot and records its hash with the source manifest. The profile must select one station, the unchecked graph and `runtime-verification=none`. Recording currently excludes human intervention and retries because the downstream contract has one decision per transfer.

## Recorded files

Each worker writes `action_decisions.jsonl` and `action_observations/transfer_0000/` (then one directory per transfer). The latter contains raw `rgb.npy`, raw `depth.npy`, and camera metadata. Values and dtypes are preserved, including invalid depth values; the depth file is not a colorized preview. Metadata records camera intrinsics and camera-to-base transformation. It does not include evaluator object state.

The producer hashes the completed observation files and writes/fsyncs the decision before the approach skill starts. Capture time is the simulator host's wall clock after `rig.capture()` returns; it does not establish exposure time or native frame freshness. Availability is the policy worker's receipt time. The existing simulation timestamp remains separate. Cross-host clock disagreement is rejected rather than corrected or backdated.

Candidates preserve the generated order and the same object-to-base and approach-frame transform used for the selected TCP. `allowed=true` means the unchecked selector did not exclude that candidate; it is not a collision, reachability, seal or safety assessment. Selection is the existing first-tie `argmax(scores)`. One-hot probabilities describe this deterministic choice conditional on the generated set; scores are not success probabilities and the generator's sampling distribution is not inferred.

`trajectory_commands/commands.jsonl` gains `action_binding` only on `approach.contact`. The producer checks that its actual requested position and rotation equal the selected TCP. Pregrasp, lift, transfer and HOME targets are different and remain unbound. A binding identifies a dispatch attempt, not controller acceptance or physical success. Motion trajectories, candidate ranking and control parameters are unchanged.

Recording errors stop the opted-in run before the first approach when they occur at the input/decision boundary. A contact-boundary inconsistency stops that contact request. Existing evidence is never overwritten on recorder restart. File hashes are integrity checks, not authenticated sensor provenance. Recording adds file I/O and serialization time; no simulator speed benchmark with recording enabled has been performed.

## Offline ingestion

Using the separate `palletops` project, import the worker logs and action file together:

```bash
python3 -m palletops ingest \
  --run-dir /absolute/path/to/runs/record_trial/h1 \
  --actions /absolute/path/to/runs/record_trial/h1/action_decisions.jsonl \
  --run-id record_trial/h1 --cell-id H1 --db .local/record-trial.sqlite3

python3 -m palletops verify-observations --db .local/record-trial.sqlite3 \
  --run-id record_trial/h1 --artifact-root /absolute/path/to/runs/record_trial/h1/action_observations
```

Observation URIs are absolute `file:///` paths. When recording on another host, audit on that host or preserve the exact path in offline storage; do not rewrite historical decision bytes. Physical outcome evaluation and label review remain separate. Recording alone does not make a dataset ready for training.

## Offline evaluation metadata

The evaluator accepts the original observation field set and that same set with the optional `capture_wall_time_s` capture-completion timestamp. Required sensor fields and the four camera fields remain mandatory; unrelated extra fields, including simulator object truth, are still rejected. The actual field list remains visible in the policy report.

Unchecked scene construction records the SHA-256 of the exact source bytes it parses. This supplies the existing offline source-fidelity check with provenance; it does not add an online acceptance gate or send source inventory to the policy. Earlier runs that stored a null source hash or used an evaluator predating the timestamp contract retain their original evaluation results.

A valid placement, the integrated offline evaluation and an approved learning label are separate results. Collection can propose placement success from saved geometry while a metadata check fails or a label awaits review. Neither metadata compatibility nor collection approves a label or verifies the complete suction/transport task.

## Validation

`python3 palletizing.py check-policy` includes recorder and bridge CPU tests. They exercise actual candidate transforms, default-disabled equivalence, before-motion chronology, exact contact matching, stale transfers, disk corruption and immutable restarts. The companion MLOps `tools/check_upstream_recording.py` checks producer output against the real ingestion, artifact verification and binding contracts using explicitly synthetic inputs. These checks do not launch the simulator or models.
