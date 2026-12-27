# tensors of a GGUF: name, shape, type, offset (header only)
import struct,sys
T={0:"F32",1:"F16",8:"Q8_0",30:"BF16",39:"MXFP4"}
def head(p):
    f=open(p,"rb"); u=lambda n,fmt:struct.unpack("<"+fmt,f.read(n))[0]
    assert f.read(4)==b"GGUF"; u(4,"I"); nt=u(8,"Q"); nk=u(8,"Q"); kv={}
    s=lambda:f.read(u(8,"Q")).decode("utf8","replace")
    def val(t):
        if t==8: return s()
        if t==9:
            e=u(4,"I"); n=u(8,"Q"); return [val(e) for _ in range(n)]
        n,fm={0:(1,"B"),1:(1,"b"),2:(2,"H"),3:(2,"h"),4:(4,"I"),5:(4,"i"),6:(4,"f"),7:(1,"?"),10:(8,"Q"),11:(8,"q"),12:(8,"d")}[t]; return u(n,fm)
    for _ in range(nk):
        k=s(); kv[k]=val(u(4,"I"))
    ts=[]
    for _ in range(nt):
        n=s(); d=u(4,"I"); sh=[u(8,"Q") for _ in range(d)]; ty=u(4,"I"); off=u(8,"Q"); ts.append((n,sh,ty,off))
    a=kv.get("general.alignment",32); base=(f.tell()+a-1)//a*a
    return kv,ts,base
if __name__=="__main__":
    kv,ts,base=head(sys.argv[1])
    for k,v in kv.items():
        if not isinstance(v,list): print(k,"=",str(v)[:80])
    for n,sh,ty,off in ts: print(f"{n:42} {str(sh):22} {T.get(ty,ty)}")
