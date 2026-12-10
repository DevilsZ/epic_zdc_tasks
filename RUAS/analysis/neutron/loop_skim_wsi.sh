#!/bin/bash
# Kept for compatibility: the skim (pipeline/00_skim.py) is always the WSi version now,
# so this is the same as loop_skim.sh. See loop_skim.sh for the options.
#
#   ./loop_skim_wsi.sh --search-dir wsi/ --output-dir skimmed/ [--jobs 4] [--force]

exec "$(cd "$(dirname "$0")" && pwd)/loop_skim.sh" "$@"
