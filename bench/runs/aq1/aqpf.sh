cd $PWD; export WM_MAX_CTX=36864; . ./q8env.sh; B1=/nvme/strata-nemochonk/bin/strata-wm.aq1
run() { n=$1; b=$2; f=$3; ids=$4; timeout 130 $b generate --tokens-file $ids --max-new 384 --gpus 0,1 --tp $f $PLE 2>&1 >aq/$n.$ids.out | grep -E '^prompt|wall' | sed -E 's/, token by token.*//; s/ \(includes.*//' | tr '\n' ' ' | sed "s/^/$n $ids: /"; echo; }
for i in 1 2; do for ids in q8L.ids q8a.ids; do run new $NEW $A8 $ids; run old $B1 $A8 $ids; done; done; for ids in q8L.ids q8a.ids; do run q6 $NEW $A6 $ids; done; md5sum aq/new.* aq/old.* | cut -c1-60; echo END
