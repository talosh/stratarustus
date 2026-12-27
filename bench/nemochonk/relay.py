#!/usr/bin/env python3
# stands in for the engine (ENGINE_BIN of api.sh): passes both directions on and notes in RELAY_LOG when a request came and its first token left; RELAY_ENGINE: the engine
import os,subprocess,sys,threading,time
p=subprocess.Popen([os.environ["RELAY_ENGINE"]]+sys.argv[1:],stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0)
f=open(os.environ["RELAY_LOG"],"a",buffering=1); st={"g":0}
def down():
    for l in sys.stdin.buffer:
        if l[:3]==b"GEN": st["g"]=time.time(); f.write("GEN %.6f %d bytes\n"%(st["g"],len(l)))
        p.stdin.write(l)
    p.stdin.close()
threading.Thread(target=down,daemon=True).start()
o=sys.stdout.buffer
for l in p.stdout:
    if l[:2]==b"T " and st["g"]: f.write("T %.6f\n"%time.time()); st["g"]=0
    o.write(l); o.flush()
sys.exit(p.wait())
