#!/usr/bin/env bash
# Full pipeline. Needs the 3W repository next to this one: git clone https://github.com/petrobras/3W.git ../3W
set -e
python src/prepare.py --src ../3W/dataset --dst data/minute --sources real
python src/features.py --minute-dir data/minute --out data/features.parquet
cd src
python evaluate.py --features ../data/features.parquet --out ../results --max-fa-per-day 1.0
python make_figures.py --results ../results --minute-dir ../data/minute
