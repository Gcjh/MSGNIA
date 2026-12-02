#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python main.py --mode train "$@"
python main.py --mode test "$@"
