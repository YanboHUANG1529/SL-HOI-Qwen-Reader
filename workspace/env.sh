# Source from the parent SL-HOI project root.
if [[ ! -f research/hoi_sets/env.sh ]]; then
    echo 'Run from the SL-HOI root with the research workspace available.' >&2
    return 1
fi
source research/hoi_sets/env.sh
export READER_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export READER_RUN="${READER_RUN:-$READER_ROOT/outputs}"
export PYTHONPATH="$READER_ROOT:$PYTHONPATH"
mkdir -p "$READER_RUN"
