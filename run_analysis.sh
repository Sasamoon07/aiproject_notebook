#!/bin/bash
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
export PYTHONPATH="${PWD}:${PYTHONPATH}"
python analysis/a_star_analysis.py
