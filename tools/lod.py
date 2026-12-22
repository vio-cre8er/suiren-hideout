import numpy as np,json,subprocess
m=json.load(open('meta.json'));b=open('rock.bin','rb').read();nv,ni=m['nv'],m['ni']
idx=np.frombuffer(b,'u4',ni);o=ni*4;P=(np.frombuffer(b,'u2',nv*3,o).reshape(-1,3)/65535*[22,24,22]-11).astype('f4');o+=nv*6+(nv&1)*2;N=(np.frombuffer(b,'i1',nv*4,o).reshape(-1,4)[:,:3]/127).astype('f4');o+=nv*4;B=np.frombuffer(b,'u1',nv*4,o).reshape(-1,4)/255;M=np.frombuffer(b,'u1',nv*4,o+nv*4).reshape(-1,4)/255
def chunk(F): c=P[F].mean(1);q=np.clip(((c+[10,7,10])/[20,18.2,20]*[4,2,4]).astype(int),0,[3,1,3]);return q[:,0]+4*q[:,2]+16*q[:,1]
F=idx.reshape(-1,3);ch=chunk(F);lo=np.full(nv,99);hi=np.full(nv,-1)
for c in range(3):np.minimum.at(lo,F[:,c],ch);np.maximum.at(hi,F[:,c],ch)
P.tofile('l_p.raw');np.concatenate([N,B[:,:3],M[:,:3]],1).astype('f4').tofile('l_a.raw');(lo!=hi).astype('u1').tofile('l_k.raw');F.astype('u4').tofile('l_i.raw')
Z=np.load('props.npz');J=json.load(open('props.json'));Z['P'].astype('f4').tofile('q_p.raw');np.concatenate([Z['N'],Z['C'][:,:3]],1).astype('f4').tofile('q_a.raw');Z['F'].astype('u4').tofile('q_i.raw');json.dump(J['groups'],open('q_g.json','w'))
subprocess.run(['node','lod.mjs'],check=True)
out=[];tab=[]
for L,f in enumerate(('l_i.raw','l_1.raw','l_2.raw')):
    F=np.fromfile(f,'u4').reshape(-1,3);c=chunk(F);s=np.argsort(c,kind='stable');F=F[s];c=c[s];tab.append([[int((c<k).sum())*3,int((c==k).sum())*3] for k in range(32)]);F.tofile(f'r{L}.raw');print('rock',L,len(F))
json.dump(tab,open('chunks.json','w'));print('props',[sum(g[3] for g in json.load(open(f))) //3 for f in('q_g.json','q_g1.json','q_g2.json')])
