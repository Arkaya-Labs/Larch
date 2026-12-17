#!/bin/bash
# A/B on m16, drafting off, one engine at a time. c=8 is refused by both and c=4 by Strata (GPU OOM), so:
# decode at c=1 (both) and c=4 (larch), and prefill at 256 / 512 / 2048 tokens for a warm-rate difference.
# As run on 16 Dec, except: the two paths come from the environment (they were written in), paths are
# quoted, and the script now exits 1 when a run failed for any reason but the GPU memory refusals
# this comparison is about. usage: S=/path/to/scratch M=/path/to/m16.gguf run-ab2.sh
S=${S:?set S to the scratch folder holding strata-build, t-bench and bench-out}
M=${M:?set M to the m16 GGUF}
bad=0
# A run's exit status and its stderr: 0 passes, a refusal for memory is an expected result, the rest fail.
ran() { # status errfile
  echo "exit=$1"
  [ "$1" = 0 ] && return
  if grep -q -E 'Insufficient Memory|out of memory|does not fit|does not hold' "$2"; then echo "expected: does not fit"
  else echo "FAILED: $2"; bad=1; fi
}
cd "$S/bench-out/r2" || exit 1
ST="$S/strata-build/strata-inkling"; LA="$S/t-bench/release/larch"
strata() { # round parallel prompt gen
  f=strata-r$1-p$2-pp$3-tg$4; echo "== $f $(date +%T)"
  /usr/bin/time -l "$ST" --bench --native "$M" --parallel $2 --draft off --prompt-len $3 --gen $4 --max-context $(( $3 + $4 + 64 )) > "$f.out" 2> "$f.err"
  ran $? "$f.err"; grep '^\[bench\]' $f.out; grep -E 'ERROR|Insufficient|clamp' $f.err | head -2; grep 'peak memory' $f.err
  sleep 20
}
larch() { # round npl pp tg
  f=larch-r$1-n${2//,/_}-pp$3-tg$4; echo "== $f $(date +%T)"
  /usr/bin/time -l "$LA" bench -m "$M" --mode batched --pp $3 --tg $4 --npl $2 --machine m5pro --json "$f.json" > "$f.out" 2> "$f.err"
  ran $? "$f.err"; grep -E '^fixed' $f.out; grep -i -E '^Error|Caused' -A1 $f.err | head -3; grep 'peak memory' $f.err
  sleep 20
}
for r in 1 2; do
  if [ $r = 1 ]; then
    strata $r 1 512 128; larch $r 1,4 512 128; strata $r 1 256 32; larch $r 1 256 32; strata $r 1 2048 32; larch $r 1 2048 32
  else
    larch $r 1,4 512 128; strata $r 1 512 128; larch $r 1 256 32; strata $r 1 256 32; larch $r 1 2048 32; strata $r 1 2048 32
  fi
done
echo "DONE $(date +%T), failed=$bad"
exit $bad
