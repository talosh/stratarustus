cd $PWD; export WM_MAX_CTX=36864; . ./q8env.sh; mkdir -p aq; cat q8L.ids > /dev/null
run() { n=$1; f=$2; shift 2; echo "== $n $(date +%T)"; env "$@" timeout 110 $NEW window-test $f $PLE 2>&1 | grep -E '^T=|rows equal|nvlink' | sed -E 's/window ([0-9.]+) ms.*/\1/' | tr '\n' ' '; echo
 env "$@" timeout 130 $NEW generate --tokens-file q8L.ids --max-new 384 --gpus 0,1 --tp $f $PLE 2>&1 >aq/$n.out | grep -E '^prompt|^spec' | cut -c1-190; }
for i in 1 2; do run q8 $A8 WM_NVLINK=1; run q6 $A6 WM_NVLINK=1; run q6_nolink $A6 WM_NVLINK=0; run q8_nolink $A8 WM_NVLINK=0; run q8_x2f $A8 WM_ACT=x2f; done; echo END
