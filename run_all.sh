#!/usr/bin/env bash
set -e

echo "=== Running 01_basic_tvm_intro.py ==="
python scripts/01_basic_tvm_intro.py

echo ""
echo "=== Running 02_operator_scheduling.py ==="
python scripts/02_operator_scheduling.py

echo ""
echo "=== Running 03_autotuning.py ==="
python scripts/03_autotuning.py

echo ""
echo "=== Running 04_benchmark.py ==="
python scripts/04_benchmark.py

echo ""
echo "=== Running 05_end_to_end.py ==="
python scripts/05_end_to_end.py
