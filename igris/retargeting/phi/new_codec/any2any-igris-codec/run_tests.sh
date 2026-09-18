#!/usr/bin/env bash
cd "$(dirname "$0")" && env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q "$@"
