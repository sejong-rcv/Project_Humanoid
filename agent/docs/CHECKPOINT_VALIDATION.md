# Source checkpoint validation — 2026-09-11

This checkpoint contains source, tests, configuration examples and documentation for `Project_Humanoid/agent`. Frozen observations, video, model weights, virtual environments, generated results and external repositories remain local.

Validation of the exported `agent/` directory:

- Core monitor/adapters:149/149 tests passed, Python3.13.12, with loopback HTTP tests enabled.
- Operational cycle inference/labels:34/34 tests passed using the existing Python3.11 replay environment.
- All exported Python source compiled successfully; public cycle replay CLI `--help` succeeded without historical baseline files.
- Clean replay using only `--data-root` and `--out`:970/970 records, exclusions0. Ten compared raw/task/operational/zone fields exactly matched the preceding verified replay.
- Five cycles completed the ordered task labels; the sixth ended at RETURN_HOME when the97-second recording ended. First release/return/approach:16.5/17.1/19.7 seconds.

Representative commands from `agent/`:

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
PYTHONPATH=experiments/rolltainer_view python -m unittest test_task_transport_inference test_task_state_labels
python experiments/rolltainer_view/render_cycle_sequence_video.py --data-root /path/to/recording --out artifacts/cycle-run
```

An initial sandboxed core run passed137 tests but could not open sockets for local HTTP tests. The complete exported-directory run passed all149 with loopback enabled. Earlier inference failures and corrections are retained in local artifacts; this checkpoint does not turn those earlier partial results into passes.

These checks establish source/interface consistency and same-recording task behavior. They do not establish independently measured perception accuracy, physical grasp/release success, or hardware execution. Callable skill definitions and reuse analysis are the next work item.
