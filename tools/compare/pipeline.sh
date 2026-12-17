set -e
# Fits both sample sets and renders every note, stock and fitted.
# PIANO_SAMPLES: folder with iowa_t/ and sal_t/ (trimmed notes, see trim.py)
# PIANO_BIN: cargo's release folder (piano-analyze and examples/note built)
T=${PIANO_BIN:-$(cd "$(dirname "$0")/../.." && pwd)/target/release}
cd "${PIANO_SAMPLES:-samples}" && mkdir -p render2
for lib in iowa sal; do name=$([ $lib = iowa ] && echo "Iowa Steinway B" || echo "Salamander Yamaha C5"); args=""; for d in "pp 0.3" "mf 0.6" "ff 0.95"; do set -- $d; for n in C2 C4 C6; do args="$args ${lib}_t/$n-$1.wav@$2"; done; done; $T/piano-analyze -b concert -n "$name" -o v2-$lib.ichospiano $args 2>&1 | grep -E "^  C|skipped|strike point"; done
for lib in iowa sal; do for d in "pp 0.3" "mf 0.6" "ff 0.95"; do set -- $d; for n in "C2 36" "C4 60" "C6 84"; do set -- $1 $2 $n; $T/examples/note $4 $2 render2/$lib-fit-$3-$1.wav 8.2 --piano v2-$lib.ichospiano >/dev/null; [ $lib = iowa ] && $T/examples/note $4 $2 render2/stock-$3-$1.wav 8.2 --piano ConcertGrand >/dev/null; done; done; done
echo rendered
