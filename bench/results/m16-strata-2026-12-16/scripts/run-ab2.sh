#!/bin/bash
# A/B on m16, drafting off, one engine at a time. c=8 is refused by both and c=4 by Strata (GPU OOM), so:
# decode at c=1 (both) and c=4 (larch), and prefill at 256 / 512 / 2048 tokens for a warm-rate difference.
S=<scratch>
M=<models>/m16.gguf
cd $S/bench-out/r2
ST=$S/strata-build/strata-inkling; LA=$S/t-bench/release/larch
strata() { # round parallel prompt gen
  f=strata-r$1-p$2-pp$3-tg$4; echo "== $f $(date +%T)"
  /usr/bin/time -l $ST --bench --native $M --parallel $2 --draft off --prompt-len $3 --gen $4 --max-context $(( $3 + $4 + 64 )) > $f.out 2> $f.err
  echo "exit=$?"; grep '^\[bench\]' $f.out; grep -E 'ERROR|Insufficient|clamp' $f.err | head -2; grep 'peak memory' $f.err
  sleep 20
}
larch() { # round npl pp tg
  f=larch-r$1-n${2//,/_}-pp$3-tg$4; echo "== $f $(date +%T)"
  /usr/bin/time -l $LA bench -m $M --mode batched --pp $3 --tg $4 --npl $2 --machine m5pro --json $f.json > $f.out 2> $f.err
  echo "exit=$?"; grep -E '^fixed' $f.out; grep -i -E '^Error|Caused' -A1 $f.err | head -3; grep 'peak memory' $f.err
  sleep 20
}
for r in 1 2; do
  if [ $r = 1 ]; then
    strata $r 1 512 128; larch $r 1,4 512 128; strata $r 1 256 32; larch $r 1 256 32; strata $r 1 2048 32; larch $r 1 2048 32
  else
    larch $r 1,4 512 128; strata $r 1 512 128; larch $r 1 256 32; strata $r 1 256 32; larch $r 1 2048 32; strata $r 1 2048 32
  fi
done
echo DONE $(date +%T)
