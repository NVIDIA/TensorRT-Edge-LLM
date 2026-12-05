<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Telemetry

Producers record events through `recording.Recorder`. The recorder attaches
execution context, validates the common envelope, and sends it to an `EventSink`.
The filesystem sink stages complete JSON files. Delivery to shared storage is a
separate operation in `filesystem.py`; recording does not guarantee delivery.

## Configuration

Setup loads an optional JSON file with `recording.load_settings(path)`.
`EnvironmentConfig` does this for tests using `EDGE_LLM_TELEMETRY_CONFIG`.
Standalone callers can load the same file without pytest or GitLab:

```json
{
  "enabled": true,
  "directory": "/tmp/edge-llm-events",
  "context": {"run": "local-build"}
}
```

```python
from infra.telemetry import recording

recorder = recording.load_settings("telemetry.json").recorder()
recorder.record("cache.lookup", {"decision": "miss", "artifact": "engine"})
```

An absent configuration disables recording. An unreadable or invalid file warns
and disables recording. Invalid events are dropped with a warning. Recording or
delivery failures warn without changing build or test results. Cancellation is
not suppressed.

`context` associates events with the execution that produced them, such as a
local run or CI job. Setup supplies those identifiers; producers do not inspect
them. GitLab setup supplies `gitlab_project`, `gitlab_pipeline_id`, and
`gitlab_job_id`. Remote server setup relocates workspace-relative staging paths
into the device workspace. An external staging path disables remote server
recording with a warning; host recording continues.

## Event contract

Every event has this envelope:

```json
{
  "schema_version": 1,
  "event_type": "cache.lookup",
  "timestamp": "2026-11-10T12:00:00+00:00",
  "context": {"run": "local-build"},
  "data": {"decision": "miss", "artifact": "engine"}
}
```

`timestamp` is recording time. `data` is a JSON object owned by the producer;
operation start/end times and durations belong there. The shared recorder does
not interpret payload fields. `command.py` defines `command.completed` payloads;
`cache_events.py` defines `cache.outcome` payloads, including compiler-counter
summaries. GitLab constructs `gitlab.job.completed` in its own adapter.

Run a command with recording from the repository root:

```sh
EDGE_LLM_TELEMETRY_CONFIG="$PWD/telemetry.json" \
  sh infra/execution/run_command.sh 60 "Example command" -- sh -c 'echo done'
```

The wrapper retains the command's exit status even when the Python recorder is
unavailable. It uses Python's standard library; it does not parse JSON in shell.
Readers consume this envelope only; legacy record formats are not migrated.

## Report consumers

The fixed CI report lives in [`infra/reporting/ci/`](../reporting/ci/report.py).
It combines job timing, test results, cache outcomes, and engine diagnostic
presentation. Its cache helpers associate recorded events with jobs and
summarize measurements; recording does not depend on these reports.

GitLab API access and input preparation remain in `.gitlab/ci/scripts/`.
The `ci_telemetry_report.py` entry point invokes the shared report generator.
