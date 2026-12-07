#!/usr/bin/env bash
set -e

uv run ruff format
uv run ruff check --fix
uv run ty check src
uv run pytest --doctest-modules src/crowstacks tests
uv run sphinx-build -b html docs docs/_build/html