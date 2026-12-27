#!/bin/bash
# the server that logs token ids, on whole cards 1 and 2: serve.sh start|stop   http://127.0.0.1:8099
N=/nvme/strata-nemochonk; H=/nvme/stratarustus-nemo; P=$N/scratch/train-api.pid; PORT=8099
case $1 in
start)
  mkdir -p $N/scratch/apihome $N/scratch/seamless; cp $N/runs/uses-frozen.f32 $N/scratch/uses-train.f32
  sed -e "s|$N/target/release/strata-wm|$N/bin/strata-wm.idlog|" $N/config/nemo.json | python3 -I -c '
import json,sys
c=json.load(sys.stdin); N="/nvme/strata-nemochonk"; e=c["env"]; e.pop("WM_NEMO_CARD_MIB",None); e.update(WM_LOG_IDS=N+"/train/ids.log",WM_NEMO_USES=N+"/scratch/uses-train.f32",WM_NEMO_KEEP="/dev/shm/nemo-q8kxl.experts")
a=c["args"]; a[a.index("--max-context")+1]="65536"; c["log"]=N+"/logs/train-api.log"; assert c["exe"].endswith("idlog"); json.dump(c,open(N+"/config/train.json","w"),indent=1)'
  export HOME=$N/scratch/apihome STRATA_SEAMLESS_DIR=$N/scratch/seamless
  setsid $N/target-api/release/strata-api --config $N/config/train.json > $N/logs/train-api.out 2>&1 & echo $! > $P
  for i in $(seq 150); do kill -0 $(cat $P) 2>/dev/null || { tail -5 $N/logs/train-api.out; exit 1; }
    curl -s -m 2 127.0.0.1:$PORT/health | grep -qE '"status": ?"ok"' && { echo "ready after $i s"; exit 0; }; sleep 1; done
  echo "not ready"; exit 1;;
stop) kill $(cat $P); for i in $(seq 40); do kill -0 $(cat $P) 2>/dev/null || exit 0; sleep 0.5; done; echo "still running: $(cat $P)"; exit 1;;
esac
