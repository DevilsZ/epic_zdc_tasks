#!/bin/bash
# Graphs + truth for the Lambda GNN (pipeline/03_make_graph.py) for several samples.
#
#   ./loop_make_graph.sh                                       # all samples in pipeline/config.yaml
#   ./loop_make_graph.sh --samples "lambda:100 lambda:200 neutron:200" --tag main
#   ./loop_make_graph.sh --parquet-dir parquet_test --nmax 500 --tag test
#   ./loop_make_graph.sh --time-smear 0.030 --tag smear30      # 30 ps per hit
#
#   --samples     "particle:energy ..." (default: the 'samples' list in pipeline/config.yaml)
#   --parquet-dir input directory (default: paths.parquet_dir in config.yaml)
#   --nmax        events per sample, -1 = all (default: graph.nmax of each particle in config.yaml)
#   --tag         output sub-directory (default main): graph_data/<tag>/<particle>_<energy>.pt
#   --chunk       events read and clustered at a time (default 1000, lower = less memory)
#   --time-smear  Gaussian time resolution per hit [ns]
#   --late-cut    drop hits later than this dt [ns]
#   - then: python lambda_gnn/train.py --data graph_data/<tag> --tag <model name>
#   - python: $PYTHON if set, else 'python'
#   - the teacher labels of the old single gamma / n study (pipeline/02_make_teacher_labels.py)
#     are no longer made here; run that script directly if needed.

usage() {
    echo "Usage: $0 [--samples \"particle:energy ...\"] [--parquet-dir DIR] [--nmax N] [--tag TAG] [--chunk N] [--time-smear NS] [--late-cut NS]"
    exit 1
}

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-python}
samples=""
opts=""

while [ $# -gt 0 ]; do
    case "$1" in
        --samples)     samples="$2"; shift 2 ;;
        --parquet-dir) opts="$opts --dir $2"; shift 2 ;;
        --nmax)        opts="$opts --nmax $2"; shift 2 ;;
        --tag)         opts="$opts --tag $2"; shift 2 ;;
        --chunk)       opts="$opts --chunk $2"; shift 2 ;;
        --time-smear)  opts="$opts --time-smear $2"; shift 2 ;;
        --late-cut)    opts="$opts --late-cut $2"; shift 2 ;;
        *)             usage ;;
    esac
done

run() {
    echo "+ $*"
    "$@" || { echo "FAILED: $*"; exit 1; }
}

if [ -z "$samples" ]; then
    run "$PYTHON" "$SCRIPT_DIR/pipeline/03_make_graph.py" $opts
else
    for s in $samples; do
        run "$PYTHON" "$SCRIPT_DIR/pipeline/03_make_graph.py" --particle "${s%%:*}" --energy "${s#*:}" $opts
    done
fi
