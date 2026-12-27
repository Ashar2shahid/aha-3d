# Harness regression checks

Run these commands from the repository root in Linux or WSL with `pip install -r requirements-core.txt`. The tests create disposable inputs and output directories. The two baseline comparisons require Blender 5.x and a Git checkout containing the upstream baseline commit (`e7bb0d4` by default). Use `--baseline REF` to select a different revision.

## Offline

```bash
python -m unittest discover -s tests
python tests/ab_blender.py --blender /path/to/blender
python tests/ab_geometry.py --blender /path/to/blender
```

The unit tests use actual ACP stdio sessions against local scripted agents, mock stage jobs and filesystem fixtures. They exercise role selection, permission denials, model capabilities, session recovery, cancellation, token limits, GPU lock contention, replay and parallel worker failures. No credentials or live model are needed.

Each A/B script uses `git archive` to export upstream and runs three comparisons in parallel. Upstream, native Codex on this branch and ACP on this branch receive the same three calibrated synthetic views. They use scripted agent responses and real Blender processes.

- `ab_blender.py` compares both Minimum rounds, appearance fitting, cache hits and rejection of camera or geometry changes. It also verifies that the input scene bytes stay unchanged.
- `ab_geometry.py` exercises inventory, an invalid operation and its correction, a Blender build, an intentional partial stop, recovery without session restoration, refinement, Workbench review, appearance handoff and reuse. It requires software OpenGL and `Xvfb` with `-displayfd`. Shell fitting is disabled. The unsupported box intentionally retains a quality finding.

The assertions compare operation sequences, evidence sizes, object bounds, camera checks and selection outcomes. They do not measure reconstruction quality on a real room.

## Optional live comparison

This command uses your authenticated accounts and model allowance. It enables local command execution in separate temporary workspaces. Only a generated diagram, the prompt and the test command are needed. Each agent runs a supplied Blender script. The host opens the saved scene in a new Blender process and verifies its objects.

```bash
python tests/ab_live.py --live --blender /path/to/blender \
  --model gpt-6.3-astra \
  --agent codex=gpt-6.3-astra \
  --agent omp=openai-codex/gpt-6.3-astra
```

The baseline runs the upstream native Codex client. Each `--agent HARNESS=MODEL` adds an ACP arm in parallel. Use advertised model IDs for your accounts. Usage fields vary across agents. A missing value means the agent did not report that metric.
