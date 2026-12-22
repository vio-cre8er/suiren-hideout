# 焼き込んだデータを差分で詰め、assets/scene.png（データテクスチャ）と index.html の META に書き出す
import zlib,struct,re
import numpy as np,json
m=json.load(open('meta.json'));J=json.load(open('props.json'));b=open('rock.bin','rb').read();nv,ni=m['nv'],m['ni'];o=0
def g(t,n):
    global o;a=np.frombuffer(b,t,n,o);o+=a.nbytes;return a
idx=g('u4',ni);pos=g('u2',nv*3).reshape(-1,3);o+=(nv&1)*2;nr=g('u1',nv*4).reshape(-1,4)[:,:3];aB=g('u1',nv*4).reshape(-1,4);aM=g('u1',nv*4).reshape(-1,4);sh=g('u1',65536)
Z=np.load('props.npz');P,N,F,uv,C=[Z[k] for k in('P','N','F','uv','C')];pn=len(P)
q=np.stack([(P[:,0]+11)/22,(P[:,1]+11)/24,(P[:,2]+11)/22],1);q=np.round(q.clip(0,1)*65535).astype('u2')
print('uv',uv.min(0),uv.max(0));
out=[]
def I(a): d=np.diff(np.r_[0,a.astype('i8')]);z=np.where(d>=0,d*2,-d*2-1).astype('u4');out.extend([(z>>s&255).astype('u1') for s in(0,8,16)]);assert z.max()<1<<24
def S(a): 
    for c in a.T: d=np.diff(np.r_[0,c.astype('i8')]).astype('u2');out.extend([(d&255).astype('u1'),(d>>8).astype('u1')])
def B(a):
    for c in a.T: out.append(np.diff(np.r_[0,c.astype('i8')]).astype('u1'))
idx=np.fromfile('r0.raw','u4');I(idx);S(pos);B(nr);B(aB);B(aM);out.append(sh)
I(F.ravel());S(q);B(np.round(N*127).astype('i1').view('u1'));B(np.frombuffer(open('props.lit','rb').read(),'u1').reshape(-1,4));UVM=float(np.ceil(uv.max()));S(np.round(uv/UVM*65535).astype('u2'));B(np.round(C*255).astype('u1'))
EX=[np.fromfile(f,'u4') for f in('r1.raw','r2.raw','q_1.raw','q_2.raw')]
for e in EX:I(e)
wk=np.fromfile('walk.raw','i2');S(wk.view('u2').reshape(-1,1))
raw=np.concatenate(out).tobytes()
# 8bitグレースケールPNG。行フィルタなしなので、伸長すればそのままバイト列になる
W=4096;H=-(-len(raw)//W);d=raw+bytes(W*H-len(raw));z=zlib.compress(b''.join(b'\0'+d[i*W:(i+1)*W] for i in range(H)),9)
ch=lambda t,b:struct.pack('>I',len(b))+t+b+struct.pack('>I',zlib.crc32(t+b))
png=b'\x89PNG\r\n\x1a\n'+ch(b'IHDR',struct.pack('>IIBBBBB',W,H,8,0,0,0,0))+ch(b'IDAT',z)+ch(b'IEND',b'')
open('../../assets/scene.png','wb').write(png)
m.update(lod=[len(e) for e in EX],chunks=json.load(open('chunks.json'))[:2],groups1=json.load(open('q_g1.json')),groups2=json.load(open('q_g2.json')),size=len(png),raw=len(raw),pnv=pn,pni=F.size,uvm=UVM,groups=J['groups'],mats=J['mats'],bell=[round(v,4) for v in J['bell']],fin=[round(v,4) for v in J['fin']])
h=open('../../index.html',encoding='utf-8').read()
h,k=re.subn(r'const META=\{.*?\};\n',lambda _:'const META='+json.dumps(m,separators=(',',':'))+';\n',h,count=1);assert k
open('../../index.html','w',encoding='utf-8').write(h);print('scene.png',len(png))
