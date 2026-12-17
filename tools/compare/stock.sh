# stock.sh OUTDIR PIANO: renders C2/C4/C6 at pp/mf/ff for score.py
# stock.sh OUTDIR PIANO(name or file)
set -e; mkdir -p $1
for d in "pp 0.3" "mf 0.6" "ff 0.95"; do set -- $1 $2 $d; for n in "C2 36" "C4 60" "C6 84"; do set -- $1 $2 $3 $4 $n; ${PIANO_BIN:-target/release}/examples/note $6 $4 $1/$5-$3.wav 6 --piano $2 >/dev/null & done; wait; done
true
