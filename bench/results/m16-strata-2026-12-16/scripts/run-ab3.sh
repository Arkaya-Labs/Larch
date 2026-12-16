#!/bin/bash
# m16, pp512/tg128 at 1, 4, 8, 16 sequences, drafting off. Each engine with a small context so the most
# sequences fit: larch max_context=1024 (f16 K/V), Strata --max-context 704 with f16 and with fp8 K/V.
S=<scratch>
M=<models>/m16.gguf
cd $S/bench-out/r3
ST=$S/strata-build/strata-inkling; LA=$S/t-bench/release/larch
strata() { # round parallel kv
  f=strata-r$1-p$2-$3; echo "== $f $(date +%T)"
  /usr/bin/time -l $ST --bench --native $M --parallel $2 --kv $3 --draft off --prompt-len 512 --gen 128 --max-context 704 > $f.out 2> $f.err
  echo "exit=$?"; grep '^\[bench\]' $f.out; grep -o -E 'Insufficient Memory|\[ERROR\].*' $f.err | head -1; grep -E '^\[kv\]' $f.err | head -1
  sleep 20
}
larch() { # round
  f=larch-r$1-ctx1024; echo "== $f $(date +%T)"
  /usr/bin/time -l $LA bench -m $M --mode batched --pp 512 --tg 128 --npl 1,4,8,16 --set max_context=1024 --machine m5pro --json $f.json > $f.out 2> $f.err
  echo "exit=$?"; grep -E '^fixed' $f.out; grep -E '^Error|Caused' -A1 $f.err | head -3
  sleep 20
}
for r in 1 2; do
  if [ $r = 1 ]; then
    larch $r; for p in 4 8 16; do strata $r $p fp8; done; strata $r 1 fp8
  else
    strata $r 1 fp8; for p in 4 8 16; do strata $r $p fp8; done; larch $r
  fi
done
echo DONE $(date +%T)
