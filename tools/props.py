import numpy as np, struct, json
from scipy.spatial import cKDTree
from scipy.ndimage import zoom
rng=np.random.default_rng(11); pi=np.pi
def U(a=0,b=1,n=None): return rng.uniform(a,b,n)
H3=rng.random(1<<16)
def vn(x,y,z):
    x,y,z=np.broadcast_arrays(np.asarray(x,float),y,z);i=np.floor(x).astype(int);j=np.floor(y).astype(int);k=np.floor(z).astype(int);a=x-i;b=y-j;c=z-k
    a=a*a*(3-2*a);b=b*b*(3-2*b);c=c*c*(3-2*c);h=lambda p,q,r:H3[((i+p)*7349+(j+q)*19949+(k+r)*31337)&65535]
    m=lambda u,v,t:u+(v-u)*t
    return m(m(m(h(0,0,0),h(1,0,0),a),m(h(0,1,0),h(1,1,0),a),b),m(m(h(0,0,1),h(1,0,1),a),m(h(0,1,1),h(1,1,1),a),b),c)
def fb(x,y,z): return vn(x,y,z)*.55+vn(x*2.1+7,y*2.1,z*2.1)*.3+vn(x*4.4,y*4.4+3,z*4.4)*.15
def ss(a,b,v): v=np.clip((v-a)/(b-a),0,1);return v*v*(3-2*v)
def hexc(h): c=np.array([int(h[i:i+2],16) for i in(1,3,5)])/255;return c**2.2
MATS=['wood','bark','straw','cloth','iron','glaze','lacquer','stone','char','bronze','paper','leaf','steel','bamboo']
parts=[]
def nrm(P,F):
    n=np.zeros_like(P);t=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])
    for c in range(3): np.add.at(n,F[:,c],t)
    return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
def emit(mat,P,F,uv,col,rough=1.,occ=1,grp=0,N=None):
    P=np.asarray(P,float).reshape(-1,3);n=len(P);col=np.broadcast_to(np.asarray(col,float),(n,3)) if np.ndim(col)<2 else np.asarray(col,float).reshape(-1,3)
    parts.append(dict(m=MATS.index(mat),P=P,F=np.asarray(F).reshape(-1,3),uv=(lambda q:q-np.floor(q.min(0)))(np.asarray(uv,float).reshape(-1,2)),c=np.clip(col,0,1),r=np.clip(np.broadcast_to(np.asarray(rough,float).reshape(-1) if np.ndim(rough) else rough,(n,)),0,1),o=occ,g=grp,N=N if N is not None else nrm(P,np.asarray(F).reshape(-1,3))))
def gf(nu,nv,cu=0,cv=0,flip=0):
    i,j=np.meshgrid(np.arange(nu if cu else nu-1),np.arange(nv if cv else nv-1),indexing='ij');i=i.ravel();j=j.ravel();a=i*nv+j;b=(i+1)%nu*nv+j;c=(i+1)%nu*nv+(j+1)%nv;d=i*nv+(j+1)%nv
    F=np.concatenate([np.stack([a,b,c],1),np.stack([a,c,d],1)]);return F[:,::-1] if flip else F
def frames(p,up=None):
    t=np.gradient(p,axis=0);t/=np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-9)
    if up is not None:
        b=np.cross(t,np.asarray(up,float));b/=np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-9);return t,np.cross(b,t),b
    n=np.zeros_like(p);a=np.array([0,1,0]) if abs(t[0,1])<.9 else np.array([1,0,0]);v=a-t[0]*(a@t[0]);n[0]=v/np.linalg.norm(v)
    for i in range(1,len(p)): v=n[i-1]-t[i]*(n[i-1]@t[i]);n[i]=v/np.linalg.norm(v)
    return t,n,np.cross(t,n)
def path(pts,n):
    from scipy.interpolate import CubicSpline
    pts=np.asarray(pts,float);d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    return CubicSpline(d,pts)(np.linspace(0,d[-1],n)) if len(pts)>2 else pts[0]+(pts[1]-pts[0])*np.linspace(0,1,n)[:,None]
def sweep(mat,p,A,B,col,rough=1.,up=None,cap=1,capcol=None,occ=1,grp=0,disp=None,uvs=1):
    """A,B: [N,M] 断面の (法線,従法線) 方向オフセット。両端は木口として閉じる"""
    N=len(p);M=A.shape[1];t,n,b=frames(p,up);P=p[:,None]+A[...,None]*n[:,None]+B[...,None]*b[:,None]
    L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];per=np.r_[0,np.cumsum(np.hypot(np.diff(A.mean(0)),np.diff(B.mean(0))))]
    uv=np.stack(np.broadcast_arrays(L[:,None],per[None]),-1)*uvs;c=np.broadcast_to(np.asarray(col,float),(N,M,3)).copy();r=np.broadcast_to(np.asarray(rough,float),(N,M)).copy()
    if disp is not None: P=disp(P)
    F=gf(N,M,0,1)
    base=nrm(P.reshape(-1,3),F);
    if (base.reshape(N,M,3)*(P-P.mean(1,keepdims=True))).sum()<0: F=F[:,::-1];fl=1
    else: fl=0
    emit(mat,P,F,uv,c,r,occ,grp)
    if cap:
        cc=c if capcol is None else np.broadcast_to(np.asarray(capcol,float),(N,M,3))
        for e,s in((0,-1),(N-1,1)):
            o=P[e].mean(0);ks=np.array([1,.97,.7,.4,.0]);R=np.stack([o+(P[e]-o)*k+t[e]*s*(.006*(k<1)) for k in ks])
            q=np.stack([ks[:,None]*A[e][None],ks[:,None]*B[e][None]],-1);w=cc[e][None]*np.array([.6,.8,1.,.94,.85])[:,None,None]
            G=gf(5,M,0,1);
            if (nrm(R.reshape(-1,3),G).reshape(5,M,3)[1:3].sum((0,1))@t[e])*s<0:G=G[:,::-1]
            emit(mat,R,G,q+3.3,w,np.broadcast_to(r[e],(5,M)),occ,grp)
def ring(N,M,r): th=np.linspace(0,2*pi,M,endpoint=False);r=np.broadcast_to(np.asarray(r,float).reshape(-1,1) if np.ndim(r)==1 else r,(N,M));return r*np.cos(th),r*np.sin(th),th
def tube(mat,pts,r,col,n=24,M=10,rough=1.,**k):
    p=path(pts,n);A,B,_=ring(n,M,np.linspace(*r,n) if isinstance(r,tuple) else r);sweep(mat,p,A,B,col,rough,**k);return p
def rope(pts,r,col,tw=None,n=None,mat='straw',**k):
    q=path(pts,60);L=np.linalg.norm(np.diff(q,axis=0),axis=1).sum();n=n or max(8,int(L/(r*.95)));p=path(pts,n);th=np.linspace(0,2*pi,9,endpoint=False);s=np.linspace(0,L,n)[:,None]
    ph=s*(tw or .32/r);R=r*(.86+.26*np.abs(np.cos(1.5*(th-ph))));c=np.asarray(col)*(.45+.75*np.abs(np.cos(1.5*(th-ph))))[...,None]*(1+.3*(vn(s*30,th,1)-.5))[...,None];sweep(mat,p,R*np.cos(th),R*np.sin(th),c,cap=1,**k)
def coil(c,ax,R,r,turns,col,pitch=None,**k):
    ax=np.asarray(ax,float);ax/=np.linalg.norm(ax);a=np.cross(ax,[.3,.2,.9]);a/=np.linalg.norm(a);b=np.cross(ax,a);n=int(turns*16);t=np.linspace(0,turns*2*pi,n);h=(t/2/pi-turns/2)*(pitch or r*1.9)
    rope(np.asarray(c)+R*(np.cos(t)[:,None]*a+np.sin(t)[:,None]*b)*(1+.05*np.sin(t*.7)[:,None])+h[:,None]*ax,r,col,n=int(turns*30),**k)
def straws(Pth,r,col,mat='straw',occ=1,grp=0,flat=1.):
    n,K,_=Pth.shape;t=np.gradient(Pth,axis=1);t/=np.maximum(np.linalg.norm(t,axis=2,keepdims=True),1e-9);a=np.cross(t,np.array([.31,.77,.55]));a/=np.maximum(np.linalg.norm(a,axis=2,keepdims=True),1e-9);b=np.cross(t,a);M=3;th=np.arange(M)*2*pi/3
    r=np.broadcast_to(np.asarray(r).reshape(-1,1,1,1),(n,1,1,1));o=np.cos(th)[None,None,:,None]*a[:,:,None]+flat*np.sin(th)[None,None,:,None]*b[:,:,None];P=Pth[:,:,None]+o*r
    F=gf(K,M,0,1);F=(F[None]+np.arange(n)[:,None,None]*K*M).reshape(-1,3);u=np.broadcast_to(np.linspace(0,.5,K)[None,:,None],(n,K,M))+U(0,5,n)[:,None,None];v=np.broadcast_to(th*.01,(n,K,M))
    c=np.broadcast_to(np.asarray(col).reshape(-1,1,1,3),(n,K,M,3));N=(o/np.maximum(np.linalg.norm(o,axis=-1,keepdims=True),1e-9)).reshape(-1,3)
    f=F[0];q=P.reshape(-1,3);
    if np.cross(q[f[1]]-q[f[0]],q[f[2]]-q[f[0]])@N[f[0]]<0:F=F[:,::-1]
    emit(mat,q,F,np.stack([u,v],-1),c.reshape(-1,3),1.,occ,grp,N)
def lathe(mat,prof,col,rough=1.,M=56,o=(0,0,0),n=None,disp=None,rot=None,grp=0,occ=1,uvs=1,cfun=None):
    pr=np.asarray(prof,float)
    if n: d=np.r_[0,np.cumsum(np.hypot(*np.diff(pr,axis=0).T))];s=np.linspace(0,d[-1],n);pr=np.stack([np.interp(s,d,pr[:,0]),np.interp(s,d,pr[:,1])],1)
    if n: # 角を少し丸める
        k=pr.copy();k[1:-1]=.25*pr[:-2]+.5*pr[1:-1]+.25*pr[2:];pr=k
    N=len(pr);th=np.linspace(0,2*pi,M,endpoint=False);R=np.broadcast_to(pr[:,:1],(N,M)).copy();Y=np.broadcast_to(pr[:,1:],(N,M)).copy();TH=np.broadcast_to(th,(N,M))
    if disp: R,Y=disp(R,Y,TH)
    P=np.stack([R*np.cos(TH),Y,R*np.sin(TH)],-1);d=np.r_[0,np.cumsum(np.hypot(*np.diff(pr,axis=0).T))];uv=np.stack([np.broadcast_to(d[:,None],(N,M)),TH*max(.05,np.abs(pr[:,0]).max())],-1)*uvs
    c=np.broadcast_to(np.asarray(col,float),(N,M,3)).copy();r=np.broadcast_to(np.asarray(rough,float),(N,M)).copy()
    if cfun: c,r=cfun(R,Y,TH,c,r,np.broadcast_to(np.arange(N)[:,None]/(N-1),(N,M)))
    F=gf(N,M,0,1);q=P.reshape(-1,3);nn=nrm(q,F).reshape(N,M,3);i=int(np.argmax(pr[:,0]))
    if (nn[i,:,0]*np.cos(th)+nn[i,:,2]*np.sin(th)).sum()<0 and pr[i,0]>0:F=F[:,::-1]
    if rot is not None:q=q@rot.T
    emit(mat,q+np.asarray(o),F,uv,c,r,occ,grp)
def rotm(ax,a): ax=np.asarray(ax,float);ax/=np.linalg.norm(ax);K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]);return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
class at:   # 作った部品をまとめて置く
    def __init__(s,pos,R=np.eye(3),k=1):s.p=np.asarray(pos,float);s.R=R;s.k=k
    def __enter__(s):s.i=len(parts)
    def __exit__(s,*a):
        for q in parts[s.i:]:q['P']=q['P']*s.k@s.R.T+s.p;q['N']=q['N']@s.R.T
Ry=lambda a:rotm([0,1,0],a)
# 岩の床
m=json.load(open('meta0.json'));b=open('rock.bin','rb').read();o=m['ni']*4;RP=np.frombuffer(b,'u2',m['nv']*3,o).reshape(-1,3)/65535*[22,24,22]-11;o+=m['nv']*6+(m['nv']&1)*2;RN=np.frombuffer(b,'i1',m['nv']*4,o).reshape(-1,4)[:,1]/127
k=(RP[:,1]<3)&(RN>.25);FT=cKDTree(RP[k][:,[0,2]]);FY=RP[k][:,1]
def fl(x,z,r=.16):
    i=FT.query_ball_point([x,z],r);return FY[i].mean() if i else 0.
F0,F1=m['lamps']
WOOD=hexc('#8d7257');WOOD2=hexc('#6f543d');STR=hexc('#cfa468');HEMP=hexc('#a08a62');RED=hexc('#8c2c1e');BLK=hexc('#1c1513');IRON=hexc('#3a3735')
# ---------- 板敷き ----------
D=np.array([2.2,.55,-3.5])
def rrect(w,h,r,nt,ns):
    q=[];hw,hh=w/2,h/2
    def seg(a,b,n):[q.append((a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t)) for t in np.linspace(0,1,n,endpoint=False)]
    def arc(cx,cy,a0):[q.append((cx+r*np.cos(a0+t),cy+r*np.sin(a0+t))) for t in np.linspace(0,pi/2,3,endpoint=False)]
    seg((hw-r,hh),(-hw+r,hh),nt);arc(-hw+r,hh-r,pi/2);seg((-hw,hh-r),(-hw,-hh+r),ns);arc(-hw+r,-hh+r,pi);seg((-hw+r,-hh),(hw-r,-hh),4);arc(hw-r,-hh+r,1.5*pi);seg((hw,-hh+r),(hw,hh-r),ns);arc(hw-r,hh-r,0);return np.array(q)
with at(D):
    z=-3.22
    while z<3.1:
        w=min(U(.5,.78),3.3-z);l=U(6.25,6.85);q=rrect(w-.045,.15,.028,16,2);n=72;k0=U(0,90);x=np.linspace(-l/2,l/2,n)+U(-.08,.08);zc=z+w/2
        cells=np.stack([U(-l/2-.2,l/2+.2,int(l*w*22)),U(-w/2,w/2,int(l*w*22))],1);tr=cKDTree(cells*[1,1.7])
        zz=np.broadcast_to(q[:,0],(n,len(q)));yy=np.broadcast_to(q[:,1],(n,len(q)));X=np.broadcast_to(x[:,None],zz.shape);top=(yy>.05)
        d,i=tr.query(np.stack([X,zz*1.7],-1).reshape(-1,2));d=d.reshape(X.shape);i=i.reshape(X.shape)
        tilt=(H3[i+77]-.5);ad=-.018*np.clip(1-(d/.24)**2,0,1)+tilt*.012                       # 手斧の削り跡
        edge=np.abs(zz)/(w/2);Y=yy+top*ad+(vn(X*.8+k0,2,1)-.5)*.05+(zz**2)*.05*np.sign(vn(k0,1,1)-.5)-top*.02*ss(.8,1,edge)*(vn(X*3+k0,1,zz*4)>.4)
        kn=[(U(-l/2,l/2),U(-w*.3,w*.3)) for _ in range(3)];kd=np.min([np.hypot((X-a),(zz-c)*1.4) for a,c in kn],0);Y=Y+top*(.012*np.exp(-(kd/.06)**2)-.008*np.exp(-((kd-.1)/.03)**2))
        Z=zz*(1+.07*(vn(X*.9+k0,3,1)-.5))+np.sign(zz)*(vn(X*5+k0,yy*8,2)-.5)*.022*ss(.85,1,edge)
        ex=np.where(np.abs(x)[:,None]>l/2-.1,(vn(k0+3,yy*3,zz*9+k0)-.5)*.22+(vn(k0,1,zz*26)-.5)*.1,0)*np.sign(x)[:,None]
        split=np.exp(-((zz-(vn(k0,5,X*.7)-.5)*.2)/.012)**2)*ss(l/2-1.3,l/2-.1,X*np.sign(U(-1,1)));Y=Y-top*split*.03
        tone=np.array([U(.8,1.15)]*3)*[1,U(.94,1.02),U(.88,1.02)];c=(WOOD*tone)[None,None]*(.72+.55*fb(X*.7+k0,yy,zz*3))[...,None]
        c=c*(1-.45*ss(.86,1,edge))[...,None]*(1-.7*split*top)[...,None]*(1-.55*np.exp(-(kd/.055)**2)*top)[...,None]*(1+.5*(tilt*top))[...,None]
        gry=ss(.5,.8,vn(X*.6+k0,8,zz*2))[...,None]*.5;c=c*(1-gry)+gry*c.mean(-1,keepdims=True)*1.15
        P=np.stack([X+ex,Y,Z+zc],-1);F=gf(n,len(q),0,1);N=nrm(P.reshape(-1,3),F)
        if (N.reshape(P.shape)[:,3,1]).mean()<0:F=F[:,::-1]
        emit('wood',P,F,np.stack([X+k0,np.broadcast_to(np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))],X.shape)+k0*.37],-1),c,.95-.12*ss(.6,.2,edge)*top)
        for e,s in((0,-1),(n-1,1)):
            o=P[e].mean(0);ks=np.array([1,.985,.8,.5,0]);R=np.stack([o+(P[e]-o)*[1,a,a]+[s*.004*(a<1),0,0] for a in ks]);G=gf(5,len(q),0,1)
            if nrm(R.reshape(-1,3),G)[:,0].mean()*s<0:G=G[:,::-1]
            emit('wood',R,G,np.stack([R[...,1]*.5+k0,R[...,2]+k0],-1),c.mean((0,1))*np.array([.5,.7,.8,.75,.7])[:,None,None]*np.ones((5,len(q),3)))
        for s in(-2.6,2.6): # 木の栓
            for u in(-.28,.28): lathe('wood',[(.034,-.02),(.034,.012),(.03,.02),(0,.022)],WOOD2*.55,M=8,o=(s+U(-.03,.03),.078+(vn(s*.8+k0,2,1)-.5)*.05,zc+u*w))
        z+=w
    for s in(-2.6,2.6):
        n=60;p=path([(s,-.21,-3.45),(s+.03,-.2,0),(s-.02,-.22,3.45)],n);A,B,th=ring(n,18,.135);g=1+.18*(fb(np.cos(th)*2+s,np.sin(th)*2,np.linspace(0,14,n)[:,None])-.5);sweep('bark',p,A*g,B*g,WOOD2*.8,capcol=WOOD*1.1)
        for u in(-2.9,0,2.9):
            n=16;y0=fl(D[0]+s,D[2]+u)-D[1]-.15;p=path([(s+U(-.05,.05),y0,u),(s,-.12,u)],n);A,B,th=ring(n,14,(.15));sweep('bark',p,A,B,WOOD2*.75,capcol=WOOD);coil((s,-.2,u),(0,0,1),.165,.02,3,HEMP,pitch=.05);coil((s,-.33,u),(.05,1,0),.165,.02,2.5,HEMP,pitch=.045)
# ---------- 筵（一段ずつ編んだ凹凸） ----------
with at(D+[.1,.112,.15],Ry(.05)):
    nx,rows=118,46;sub=5;nz=rows*sub+1;W,Hh=4.6,3.3;x=np.linspace(-W/2,W/2,nx);v=np.linspace(0,rows,nz);X,Vv=np.meshgrid(x,v,indexing='ij');row=np.minimum(np.floor(Vv),rows-1).astype(int);fr=Vv-row
    wob=(vn(X*1.1,row*.13,3)-.5)*.05;Z=(Vv/rows-.5)*Hh+wob;ph=X/.21*pi+row*pi;bulge=np.sin(pi*np.clip(fr,0,1))**.55
    Y=bulge*(.021+.013*np.cos(ph))+(vn(X*1.2+4,2,Z*1.2)-.5)*.03+(vn(X*9,row*3.1,1)-.5)*.007;crl=ss(W/2-.35,W/2,np.abs(X));Y=Y+crl**2*.05*vn(3,1,Z)
    seg=np.floor(X/.9+H3[row*13+5]*7).astype(int);t=H3[(row*131+seg*917)&65535];c=STR*(.62+.62*t)[...,None]*(np.stack([1+0*t,1-.07*H3[(row*7+3)&65535],1-.3*H3[(row*53+seg)&65535]],-1))
    c=c*(.38+.62*bulge)[...,None]*(1-.33*ss(.5,.95,-np.cos(ph)))[...,None]*(1-.35*ss(.55,.8,vn(X*.8,3,Z*.8)))[...,None]
    P=np.stack([X,Y,Z],-1);F=gf(nx,nz)
    if nrm(P.reshape(-1,3),F)[:,1].mean()<0:F=F[:,::-1]
    emit('straw',P,F,np.stack([X+row*.37,Vv*.05],-1),c)
    n=420;s=np.where(np.arange(n)%2,1,-1);z=U(-Hh/2,Hh/2,n);l=U(.08,.24,n);a=np.stack([s*(W/2-.03),U(.01,.03,n),z],1);d=np.stack([s*l,U(-.02,.02,n),U(-.05,.05,n)],1);straws(np.stack([a,a+d*.5+[0,.012,0],a+d*[1,1,1.6]+[0,-.012,0]],1),U(.005,.009,n),STR*U(.6,1.2,(n,1)))
    for s in(-1,1): rope([(-W/2,.015,s*Hh/2),(0,.02,s*(Hh/2+.01)),(W/2,.015,s*Hh/2)],.022,HEMP*.95,tw=9)
    n=90;p=np.stack([U(-2.2,2.2,n),U(.035,.05,n),U(-1.6,1.6,n)],1);a=U(0,2*pi,n);d=np.stack([np.cos(a),0*a,np.sin(a)],1)*U(.05,.16,n)[:,None];straws(np.stack([p-d,p+[0,.01,0],p+d],1),U(.004,.007,n),STR*U(.7,1.3,(n,1)))
# ---------- 円座（藁縄の渦巻き＋綴じ糸） ----------
def enza(x,z,R=.93):
    r=.047;turns=R/(r*1.86);n=int(turns*62);t=np.sqrt(np.linspace(.003,1,n))*turns*2*pi;rad=t/2/pi*r*1.86
    y=.05+.02*(rad/R)**3+(vn(np.cos(t)*rad*3+x,2,np.sin(t)*rad*3)-.5)*.018;p=np.stack([np.cos(t)*rad,y,np.sin(t)*rad],1);M=10;th=np.linspace(0,2*pi,M,endpoint=False);L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))][:,None]
    g=1+.10*np.cos(4*th-L*22)+.12*(vn(L*16,th*2,x)-.5);w=vn(L*2.2,1,x+4);c=STR*np.array([1.05,.97,.8])*(.62+.55*w)[...,None]*(.7+.3*np.cos(4*th-L*22))[...,None]*(.9+.45*(vn(L*40,th*3,2)-.5))[...,None]
    sweep('straw',p,r*g*np.cos(th),r*.92*g*np.sin(th),c,up=(0,1,0))
    q=[];cs=[]
    for ri in np.arange(.1,R,r*1.86):  # 渦を綴じる細縄
        for a in np.arange(0,2*pi,.115/ri)+ri*9: 
            u=np.linspace(-1,1,5);rr=ri+u*r*.95;h=np.sqrt(np.clip(1-u*u*.9,0,1))*r*1.0+.055;b=a+u*.03/max(ri,.2);q.append(np.stack([np.cos(b)*rr,h+.02*(rr/R)**3,np.sin(b)*rr],1));cs.append(HEMP*U(.55,1.0))
    straws(np.array(q),.0085,np.array(cs));n=60;a=U(0,2*pi,n);o=np.stack([np.cos(a)*R,U(.03,.07,n),np.sin(a)*R],1);d=np.stack([np.cos(a+U(-.8,.8,n)),U(-.25,.3,n),np.sin(a)],1)*U(.04,.13,n)[:,None];straws(np.stack([o,o+d*.6,o+d+[0,-.012,0]],1),.005,STR*U(.7,1.2,(n,1)))
with at(D+[-1.75,.145,.35]): enza(0,0)
with at(D+[1.35,.145,2.05],rotm([1,0,.3],.015)): enza(1.3,2)
# ---------- 根来塗の膳 ----------
def rbox(mat,sx,sy,sz,cf,r=.02,ns=(40,6,28),o=(0,0,0)):
    for ax in range(3):
        a,b=[i for i in range(3) if i!=ax];s=np.array([sx,sy,sz])/2
        for sg in(-1,1):
            u=np.linspace(-1,1,ns[a]);v=np.linspace(-1,1,ns[b]);u=np.sign(u)*(1-(1-np.abs(u))**1.25);v=np.sign(v)*(1-(1-np.abs(v))**1.25);G=np.zeros((ns[a],ns[b],3));G[...,a]=u[:,None]*s[a];G[...,b]=v[None]*s[b];G[...,ax]=sg*s[ax]
            C=np.clip(G,-(s-r),s-r);d=G-C;P=C+r*d/np.maximum(np.linalg.norm(d,axis=-1,keepdims=True),1e-9);nn=d/np.maximum(np.linalg.norm(d,axis=-1,keepdims=True),1e-9);F=gf(ns[a],ns[b]);
            if (nrm(P.reshape(-1,3),F)[:,ax].mean())*sg<0:F=F[:,::-1]
            wear=(np.abs(nn)>.25).sum(-1)>1;c,rr=cf(P+np.asarray(o),wear);emit(mat,P+o,F,np.stack([P[...,a],P[...,b]],-1)+U(0,3),c,rr,N=nn.reshape(-1,3))
RL=hexc('#8f2214')
def negoro(P,e):   # 朱が擦れて下の黒が出る
    x,y,z=P[...,0],P[...,1],P[...,2];w=ss(.52,.66,fb(x*3.2,y*3,z*7)+e*.22+.10*ss(.6,.9,np.abs(x)));st=ss(.62,.7,vn(x*5,1,z*46))*.6;w=np.maximum(w,st*ss(.45,.6,vn(x*2,4,z*2)))[...,None];return RL*(.8+.5*vn(x*2,2,z*2))[...,None]*(1-w)+BLK*1.1*w,.62+.3*w[...,0]
def blackl(P,e): x,y,z=P[...,0],P[...,1],P[...,2];w=(ss(.6,.75,fb(x*6,y*6,z*6)+e*.12))[...,None];return BLK*(1-w)+hexc('#5a3323')*w,.6+.35*w[...,0]
TB=D+[.15,.14,.2]
with at(TB,Ry(.12)):
    rbox('lacquer',1.86,.07,1.22,negoro,.012,(64,4,44),(0,.5,0))
    for s in(-1,1): rbox('lacquer',1.96,.12,.045,blackl,.014,(48,6,5),(0,.545,s*.625));rbox('lacquer',.045,.12,1.25,blackl,.014,(5,6,36),(s*.957,.545,0))
    for s in(-1,1):
        for u in(-1,1):
            p=path([(s*.74,.455,u*.46),(s*.86,.38,u*.52),(s*.88,.24,u*.53),(s*.80,.1,u*.49),(s*.84,.035,u*.51),(s*.93,.03,u*.56)],30);t=np.linspace(0,1,30);rr=.066*(1-.45*ss(0,.7,t)+.35*ss(.8,1,t));A,B,th=ring(30,14,rr);q=np.abs(np.cos(2*th))*.12+.94;c=np.where((fb(p[:,0:1]*9,p[:,1:2]*9,np.cos(th)*2)>.62)[...,None],hexc('#5a3323'),BLK);sweep('lacquer',p,A*q,B*q,c,.6)
        p=path([(s*.86,.33,-.5),(s*.9,.4,0),(s*.86,.33,.5)],24);A,B,_=ring(24,8,.03);sweep('lacquer',p,A*1.6,B*.7,BLK,.6,up=(0,1,0))
    top=.537
    def bowl(x,z,k,glz,streak,clay,sd,tea=1):
        prof=[(0,.012),(.062,.012),(.068,0),(.085,0),(.09,.03),(.1,.042),(.155,.085),(.205,.155),(.236,.225),(.238,.25),(.245,.275),(.240,.281),(.232,.274),(.226,.25),(.224,.225),(.19,.15),(.13,.085),(.06,.055),(0,.05)]
        def dp(R,Y,T): return R*(1+.012*np.cos(2*T+sd)+.006*np.sin(Y*150)*(R>.09)),Y+.004*np.sin(3*T+sd)*(Y>.2)
        def cf(R,Y,T,c,r,s):
            line=.062+.022*vn(np.cos(T)*2+sd,np.sin(T)*2,1)+.012*vn(np.cos(T)*7,np.sin(T)*7,sd);out=s<.55;g=np.where(out,ss(line-.002,line+.002,Y),1.);hf=ss(.45,.75,vn(T*26+sd,Y*5,1)+.12*vn(T*70,Y*9,2))*ss(.07,.2,Y);rim=ss(.262,.279,Y)
            q=glz*(1-hf[...,None])+streak*hf[...,None];q=q*(1-rim[...,None])+hexc('#8a6238')*rim[...,None];q=q*(1+1.0*np.exp(-((Y-line)/.008)**2)*out)[...,None];return clay*(.8+.4*vn(T*9,Y*60,1))[...,None]*(1-g[...,None])+q*g[...,None],1-.82*g
        with at((x,top,z),Ry(sd),k):
            lathe('glaze',prof,glz,M=72,n=64,disp=dp,cfun=cf)
            if tea:
                n=26;r=np.linspace(0,.2,n);th=np.linspace(0,2*pi,56,endpoint=False);X=r[:,None]*np.cos(th);Z=r[:,None]*np.sin(th);f=ss(.5,.62,vn(X*75+3,1,Z*75))*.5+.5*ss(.45,.7,fb(X*16,2,Z*16));P=np.stack([X,.186+.004*f*(r[:,None]<.19)+.004*ss(.185,.2,r)[:,None],Z],-1);F=gf(n,56,0,1);F=F if nrm(P.reshape(-1,3),F)[:,1].mean()>0 else F[:,::-1]
                emit('glaze',P,F,np.stack([X,Z],-1),hexc('#3f5210')*(1-f[...,None])+hexc('#93a83e')*f[...,None],.35+.6*f)
    bowl(.05,.36,1,hexc('#17100d'),hexc('#6b4a2a'),hexc('#4b352a'),1.);bowl(.56,-.3,.95,hexc('#5d4630'),hexc('#a08a5c'),hexc('#7b4f35'),4.)
    # 徳利：焼き締めに灰かぶり
    def dt(R,Y,T): return R*(1+.02*np.cos(2*T)+.02*np.sin(Y*95)*(Y>.03)+.03*(vn(np.cos(T)*2,Y*6,np.sin(T)*2)-.5)),Y
    def ct(R,Y,T,c,r,s):
        a=ss(.30,.36,Y+.16*vn(T*7,1,2)-.10*(1+np.cos(T-1))*.5)*(s<.8);d=ss(.55,.62,vn(T*9,Y*1.5,5))*ss(.05,.3,Y);g=np.clip(a*.8+d*a+.35*d*ss(.1,.2,Y),0,1);b=c*(.6+.8*fb(np.cos(T)*3,Y*7,np.sin(T)*3))[...,None];b=b*(1-.5*ss(.55,.7,vn(np.cos(T)*2+4,Y*4,np.sin(T)*2)))[...,None];return b*(1-g[...,None])+hexc('#a2955c')*(.7+.5*vn(T*20,Y*30,1))[...,None]*g[...,None],.95-.6*g
    with at((-.62,top,.28),Ry(.6)):
        lathe('glaze',[(0,.004),(.14,.004),(.15,.015),(.185,.08),(.205,.16),(.20,.25),(.16,.34),(.09,.42),(.058,.48),(.052,.55),(.062,.6),(.088,.635),(.09,.645),(.08,.645),(.052,.6),(.04,.55),(.04,.4)],hexc('#8a4a30'),M=72,n=80,disp=dt,cfun=ct);coil((0,.485,0),(0,1,0),.066,.009,3,RED*1.1,pitch=.017);rope([(.066,.485,0),(.11,.45,.03),(.15,.36,.05),(.19,.26,.05)],.008,RED*1.1)
    # 巻物
    with at((-.1,top+.004,-.22),Ry(.25)):
        n,k=90,16;s=np.linspace(-.5,.5,n);y=.004+.05*np.abs(s/.5)**7+.007*np.sin(s*14)+.004*np.sin(s*31);X,Z=np.meshgrid(s*.97,np.linspace(-.18,.18,k),indexing='ij');Y=np.broadcast_to(y[:,None],X.shape)+.01*(np.abs(Z)/.18)**4*vn(X*5,1,Z*9)+.004*(fb(X*9,3,Z*9)-.5);P=np.stack([X,Y,Z],-1);F=gf(n,k);F=F if nrm(P.reshape(-1,3),F)[:,1].mean()>0 else F[:,::-1]
        emit('paper',P,F,np.stack([(s[:,None]+.5)*np.ones(k),np.linspace(0,1,k)*np.ones((n,1))],-1),(.95+.1*fb(X*5,1,Z*5))[...,None]*np.ones(3)*(1-.35*ss(.85,1,np.abs(Z)/.18))[...,None])
        for q in(-.505,.505):
            t=np.linspace(0,7*pi,130);rr=.022+.026*t/t[-1];zz=np.linspace(-.18,.18,5);X=q+rr[:,None]*np.cos(t)[:,None]*np.ones(5);Y=.05+rr[:,None]*np.sin(t)[:,None]*np.ones(5);P=np.stack([X,Y,zz+0*X+.002*np.sin(t*3)[:,None]],-1);F=gf(130,5);nn=nrm(P.reshape(-1,3),F).reshape(P.shape);F=F if (nn[-20:,:,0]*np.cos(t[-20:])[:,None]+nn[-20:,:,1]*np.sin(t[-20:])[:,None]).mean()>0 else F[:,::-1]
            emit('paper',P,F,np.full((130,5,2),.004),hexc('#efe3c4')*.9)
            for e in(-1,1): lathe('lacquer',[(.0,0),(.02,0),(.02,.03),(.027,.035),(.027,.06),(.02,.066),(0,.066)],BLK,M=16,n=16,o=(q,.05,e*.178),rot=rotm([1,0,0],e*pi/2))
    # 竹の花入れと椿
    BB=hexc('#a08b4c')
    def dbm(R,Y,T): return R*(1+.05*np.exp(-((Y-.21)/.012)**2)-.03*np.exp(-((Y-.232)/.008)**2)),np.where(Y>.44,Y+.05*np.cos(T-.6),Y)
    def cbm(R,Y,T,c,r,s): k=1-.45*np.exp(-((Y-.226)/.008)**2);k=k*(.75+.4*vn(T*30,Y*1.5,1));sp=ss(.68,.74,vn(np.cos(T)*7,Y*14,np.sin(T)*7));o=c*k[...,None];o=o*(1-sp[...,None]*.6);cut=(s>.53)&(s<.6);return np.where(cut[...,None],hexc('#cdb67c'),o),.75
    with at((-.55,top,-.32)):
        lathe('bamboo',[(0,.004),(.098,.004),(.103,.02),(.1,.2),(.1,.24),(.101,.49),(.099,.5),(.084,.5),(.082,.42),(.08,.12)],BB,M=60,n=70,disp=dbm,cfun=cbm)
        st=tube('leaf',[(0,.3,0),(.03,.62,.02),(.02,.82,.0),(.10,1.0,.05)],(.012,.008),hexc('#4b3a22'),n=26,M=8);tube('leaf',[(.025,.7,.01),(-.06,.86,-.05)],(.007,.005),hexc('#4b3a22'),n=8,M=6)
        def leaf(o,d,up,L,W):
            d=np.asarray(d,float);d/=np.linalg.norm(d);sd=np.cross(up,d);sd/=np.linalg.norm(sd);u3=np.cross(d,sd);s=np.linspace(0,1,14);v=np.linspace(-1,1,9);w=W*np.sin(pi*s**.8)**.85*(1-.25*s)+.002;S,Vv=np.meshgrid(s,v,indexing='ij');P=np.asarray(o)+(S*L)[...,None]*d+(w[:,None]*Vv)[...,None]*sd+((.22*np.abs(Vv)*w[:,None])-.28*L*S**2+.004*np.sin(S*42)*np.abs(Vv))[...,None]*u3
            F=gf(14,9);F=F if (nrm(P.reshape(-1,3),F).mean(0)@u3)>0 else F[:,::-1];mid=np.exp(-(Vv/.09)**2);ve=ss(.75,.95,np.cos((S-np.abs(Vv)*.16)*60))*.25;emit('leaf',P,F,np.stack([S*L,Vv*W],-1),hexc('#2f4d1e')*(.9+.8*mid+ve)[...,None],.3)
        for o,d,L in(((.03,.62,.02),(1,.35,.6),.24),((.02,.72,.01),(-.9,.3,.7),.22),((.04,.88,.02),(.5,.35,-1),.24),((-.06,.86,-.05),(-1,.2,-.4),.23),((-.06,.86,-.05),(-.2,.7,-1),.19),((.08,.96,.04),(-.3,.3,1),.2),((.09,.98,.05),(1,.1,-.3),.19)):leaf(o,d,(0,1,0),L,.055)
        c0=np.array([.115,1.03,.055]);ax=np.array([.55,.75,.35]);ax/=np.linalg.norm(ax);e1=np.cross(ax,[0,0,1]);e1/=np.linalg.norm(e1);e2=np.cross(ax,e1)
        for ri,(np_,sp,L) in enumerate(((5,.95,.125),(5,.6,.11),(3,.3,.09))):
            for i in range(np_):
                a=i*2*pi/np_+ri*.6;s=np.linspace(0,1,12);v=np.linspace(-1,1,11);S,Vv=np.meshgrid(s,v,indexing='ij');an=a+Vv*(.72 if ri<2 else .95)*np.sin(pi*np.clip(S*.62+.16,0,1));rd=L*np.sin(S*1.45)*sp;hh=L*(.12+.8*S*(1-.35*sp)-.25*sp*S**3)-.012*(np.abs(Vv)**2)*S+.02*ss(.85,1,S)*(np.abs(Vv)<.25)*-1+.004*np.sin(Vv*6+i)
                P=c0+(rd*np.cos(an))[...,None]*e1+(rd*np.sin(an))[...,None]*e2+hh[...,None]*ax;F=gf(12,11);n_=nrm(P.reshape(-1,3),F).mean(0);F=F if n_@ax>0 else F[:,::-1];emit('leaf',P,F,np.stack([S,Vv],-1)*.1,hexc('#a3201f')*(.65+.5*S+.12*np.cos(Vv*22))[...,None],.75)
        n=46;a=U(0,2*pi,n);r=.02*np.sqrt(U(0,1,n));b0=c0+np.cos(a)[:,None]*r[:,None]*e1+np.sin(a)[:,None]*r[:,None]*e2;t_=b0+ax*U(.055,.075,n)[:,None]+(b0-c0)*.7;straws(np.stack([b0,(b0+t_)/2,t_],1),.0022,hexc('#e9dfb4'),mat='leaf');straws(np.stack([t_-ax*.004,t_,t_+ax*.006],1),.0055,hexc('#e0a92c'),mat='leaf')
# ---------- 瓢箪 ----------
def dg(R,Y,T): return R*(1+.05*np.cos(T+1)+.05*(vn(np.cos(T)*1.6,Y*5,np.sin(T)*1.6)-.5)),Y
def cg(R,Y,T,c,r,s): m=ss(.45,.7,fb(np.cos(T)*3,Y*9,np.sin(T)*3))[...,None];q=c*(1-m*.55)*(.85+.3*vn(T*3,Y*3,8))[...,None];return q,.55
with at(D+[-2.45,.285,1.85],Ry(.7)@rotm([0,0,1],1.33)):
    lathe('glaze',[(0,-.30),(.05,-.297),(.14,-.27),(.205,-.19),(.23,-.08),(.215,.03),(.15,.13),(.095,.19),(.085,.22),(.1,.27),(.135,.34),(.13,.42),(.085,.49),(.045,.54),(.036,.6),(.036,.63),(0,.632)],hexc('#a8672c'),M=64,n=84,disp=dg,cfun=cg)
    lathe('wood',[(.026,.62),(.03,.66),(.026,.7),(0,.703)],WOOD*1.1,M=14,n=12);coil((0,.215,0),(0,1,0),.097,.013,4,RED*1.2,pitch=.024);rope([(.1,.22,.0),(.18,.3,.08),(.26,.22,.2),(.235,.05,.27),(.24,-.08,.2)],.013,RED*1.2)
    n=60;a=np.array([.24,-.08,.2]);d=np.stack([U(-.05,.03,n),U(-.15,-.09,n),U(-.04,.05,n)],1);straws(np.stack([a+d*.05,a+d*.5,a+d],1),.004,RED*U(.8,1.5,(n,1)))
# ---------- 打刀 ----------
with at(D+[1.72,.215,-.2],Ry(pi/2-.10)):
    c=lambda u:np.stack([u*2.5-1.25,.0*u,.13*np.sin(u*pi)],-1)
    def oval(u0,u1,n,a,b,mat,col,rough=1.,M=24,**k):
        p=c(np.linspace(u0,u1,n));th=np.linspace(0,2*pi,M,endpoint=False);f=lambda q:np.sign(np.cos(q))*np.abs(np.cos(q))**.8;sweep(mat,p,b*np.sign(np.sin(th))*np.abs(np.sin(th))**.85*np.ones((n,1)),a*f(th)*np.ones((n,1)),col,rough,up=(0,1,0),**k)
    nn=80;uu=np.linspace(.3,1,nn);p=c(uu);cc=np.where((fb(p[:,0:1]*5,np.linspace(0,3,24),2)>.7)[...,None],hexc('#3a2219'),BLK*.8);oval(.3,1,nn,.056,.036,'lacquer',cc,.42);oval(.985,1.004,5,.06,.04,'iron',IRON);oval(.296,.31,5,.061,.041,'lacquer',hexc('#40322a'),.5)
    oval(.02,.272,26,.05,.034,'glaze',hexc('#d9d0ba')*.8,.8);oval(.0,.022,5,.055,.04,'iron',IRON*1.3);oval(.262,.275,5,.055,.039,'iron',hexc('#a07a34'))
    for ph in(0,pi):   # 柄巻き：左右から交差させた平紐
        for hand in(1,-1):
            n=230;u=np.linspace(.024,.26,n);a=hand*np.linspace(0,9.5*2*pi,n)+ph;ce=c(u);t,nv,bv=frames(ce,(0,1,0));lift=1.12+.10*np.sin(a*1+ph)*hand;P=ce+(bv*(np.cos(a)*.052*lift)[:,None]+nv*(np.sin(a)*.036*lift)[:,None]);out=bv*np.cos(a)[:,None]+nv*np.sin(a)[:,None];T_=np.gradient(P,axis=0);T_/=np.linalg.norm(T_,axis=1,keepdims=True);sd=np.cross(T_,out);q=np.array([(-1,0),(-.6,.6),(0,.75),(.6,.6),(1,0)]);P=P[:,None]+sd[:,None]*(q[:,0]*.0105)[None,:,None]+out[:,None]*(q[:,1]*.006)[None,:,None];F=gf(n,5);NN=nrm(P.reshape(-1,3),F).reshape(P.shape);F=F if (NN*out[:,None]).sum()>0 else F[:,::-1];emit('cloth',P,F,np.stack(np.meshgrid(np.linspace(0,3,n),np.linspace(0,.03,5),indexing='ij'),-1),np.ones(3)*(.55+.4*q[:,1])[None,:,None]*np.ones((n,5,3)))
    th=np.linspace(0,2*pi,72,endpoint=False);R0=.135*(1+.06*np.cos(4*th));t,nv,bv=frames(c(np.array([.283,.286,.289])),(0,1,0));prof=[(.02,-.007),(.5,-.009),(.86,-.008),(.9,-.012),(1,-.011),(1.01,0),(1,.011),(.9,.012),(.86,.008),(.5,.009),(.02,.007)];o=c(np.array([.286]))[0];P=np.array([[o+R0[i]*a*(bv[1]*np.cos(th[i])+nv[1]*np.sin(th[i]))+t[1]*b for i in range(72)] for a,b in prof]);F=gf(len(prof),72,0,1);F=F if (nrm(P.reshape(-1,3),F).reshape(P.shape)[5]*(P[5]-o)).sum()>0 else F[:,::-1];emit('iron',P,F,np.stack([np.cos(th)*R0*np.array(prof)[:,:1],np.sin(th)*R0*np.array(prof)[:,:1]],-1),IRON*.9)
    q=c(np.array([.42]))[0];rope([q+[0,.045,.0],q+[.03,.03,.1],q+[.09,-.055,.2],q+[.24,-.075,.27],q+[.42,-.075,.22],q+[.5,-.075,.1],q+[.62,-.075,.16]],.013,RED*1.3);rope([q+[0,.045,.0],q+[-.01,.03,.09],q+[.04,-.06,.18],q+[.16,-.078,.32],q+[.36,-.078,.33],q+[.55,-.078,.26]],.013,RED*1.3);coil(q,(1,0,-.1),.062,.012,3,RED*1.3,pitch=.024)
# ---------- 陣笠 ----------
def dj(R,Y,T): return R*(1+.018*np.cos(2*T+.5)),Y+.012*np.cos(3*T)*R/.6+(np.abs(np.cos(4*T))**18)*.008*(R>.05)
def cj(R,Y,T,c,r,s):
    w=ss(.6,.72,fb(np.cos(T)*R*9,Y*9,np.sin(T)*R*9)+.12*ss(.55,.63,R));q=c*(1-w[...,None])+hexc('#5a3a26')*w[...,None];d=np.hypot(R*np.cos(T)-.33*np.cos(.75),R*np.sin(T)-.33*np.sin(.75));g=(ss(.105,.098,d)*ss(.052,.059,d)+ss(.026,.02,d))*(s<.5)*ss(.72,.6,fb(np.cos(T)*R*16,1,np.sin(T)*R*16));return q*(1-g[...,None])+hexc('#c79a3a')*g[...,None],.45+.4*w
with at(D+[2.35,.10,-2.2],Ry(.3)): lathe('lacquer',[(0,.345),(.03,.343),(.1,.31),(.35,.175),(.6,.035),(.625,.015),(.625,.005),(.6,.012),(.35,.15),(.1,.285),(0,.31)],BLK*1.1,M=96,n=84,disp=dj,cfun=cj);
with at(D+[2.35,.10,-2.2]): rope([(.55,.02,.3),(.72,.0,.5),(.6,-.005,.75),(.3,.0,.82)],.014,HEMP)
# ---------- 藁の寝床と夜着 ----------
bx,bz=-6.45,-1.35;by=fl(bx,bz,.5);RB=Ry(.12)
def heap(x,z): r2=(x/1.05)**2+(z/1.62)**2;return .37*np.sqrt(np.clip(1-r2,0,1))*(.8+.45*vn(x*2.2+4,1,z*2.2))
gl=np.zeros((60,60));gx=np.linspace(-1.6,1.6,60);gz=np.linspace(-2.1,2.1,60)
for i,x in enumerate(gx):
    for j,z in enumerate(gz):w=RB@[x,0,z]+[bx,0,bz];gl[i,j]=fl(w[0],w[2],.2)-by
from scipy.interpolate import RegularGridInterpolator as RGI
gli=RGI((gx,gz),gl,bounds_error=False,fill_value=0)
with at((bx,by,bz),RB):
    n,k=30,64;r=np.linspace(0,1.03,n);th=np.linspace(0,2*pi,k,endpoint=False);X=r[:,None]*np.cos(th)*1.05;Z=r[:,None]*np.sin(th)*1.62;Y=heap(X,Z)-.05+gli((X,Z));P=np.stack([X,Y,Z],-1);F=gf(n,k,0,1);F=F if nrm(P.reshape(-1,3),F)[:,1].mean()>0 else F[:,::-1];emit('straw',P,F,np.stack([X,Z],-1)*.6,STR*.3)
    N=4000;a=U(0,2*pi,N);q=np.sqrt(U(0,1.12,N));x=np.cos(a)*q*1.05;z=np.sin(a)*q*1.62;l=U(.1,.34,N);d=U(0,2*pi,N);dx=np.cos(d)*l;dz=np.sin(d)*l;hh=lambda x,z:np.maximum(heap(x,z),0)+gli((x,z));j=np.where((np.abs(x)<1.1)&(z>-.62),U(-.05,.0,N),U(-.02,.05,N));l=np.where((np.abs(x)<1.1)&(z>-.62),l*.6,l);dx=np.cos(d)*l;dz=np.sin(d)*l;w=np.stack([np.stack([x-dx,hh(x-dx,z-dz)+j+U(-.01,.02,N),z-dz],1),np.stack([x,hh(x,z)+j+.012,z],1),np.stack([x+dx,hh(x+dx,z+dz)+j+U(-.01,.03,N),z+dz],1)],1)
    straws(w,U(.0055,.0105,N),STR*U(.5,1.25,(N,1))*np.stack([np.ones(N),U(.92,1,N),U(.65,1,N)],1))
    # 布の落下シミュレーション
    n=72;Lx,Lz=2.0,1.95;gx_,gz_=np.meshgrid(np.linspace(-.5,.5,n)*Lx*.94+.05,np.linspace(-.5,.5,n)*Lz*.95+.5,indexing='ij');Pc=np.stack([gx_,.62+.05*fb(gx_*3,1,gz_*3)+.03*np.sin(gx_*9+gz_*4),gz_],-1);Pv=Pc.copy();sx,sz=Lx/(n-1),Lz/(n-1)
    con=[((0,1),sz,1),((1,0),sx,1),((1,1),np.hypot(sx,sz),.6),((1,-1),np.hypot(sx,sz),.6),((0,3),3*sz,.12),((3,0),3*sx,.12)]
    for it in range(420):
        v=(Pc-Pv)*.965;Pv=Pc.copy();Pc=Pc+v;Pc[...,1]-=.00045
        for _ in range(10):
            D_=np.zeros_like(Pc);Wt=np.zeros((n,n,1))
            for (a,b),L,kf in con:
                if b>=0:i=(slice(0,n-a),slice(0,n-b));j=(slice(a,n),slice(b,n))
                else:i=(slice(0,n-a),slice(-b,n));j=(slice(a,n),slice(0,n+b))
                d=Pc[j]-Pc[i];ln=np.linalg.norm(d,axis=-1,keepdims=True);g=.5*kf*(ln-L)/np.maximum(ln,1e-6)*d;D_[i]+=g;D_[j]-=g;Wt[i]+=kf;Wt[j]+=kf
            Pc+=D_/np.maximum(Wt,1)*2.2
            h=np.maximum(heap(Pc[...,0],Pc[...,2]),0)+gli((Pc[...,0],Pc[...,2]))+.075;c_=Pc[...,1]<h;Pc[...,1]=np.where(c_,h,Pc[...,1])
        Pv=np.where(c_[...,None],Pc-(Pc-Pv)*.35,Pv)
    m2=100;Pf=np.stack([zoom(Pc[...,i],m2/n,order=3,mode='nearest') for i in range(3)],-1);F=gf(m2,m2);F=F if nrm(Pf.reshape(-1,3),F)[:,1].mean()>0 else F[:,::-1];uu,vv=np.meshgrid(np.linspace(0,Lx,m2),np.linspace(0,Lz,m2),indexing='ij');fd=.75+.5*fb(uu*2,1,vv*2)
    emit('cloth',Pf,F,np.stack([uu,vv],-1),np.ones(3)*(fd*.9)[...,None]);E_=np.concatenate([Pf[0],Pf[:,-1],Pf[-1][::-1],Pf[:,0][::-1]]);
    n_=len(E_);A,B,_=ring(n_,8,.024);sweep('cloth',E_-[0,.012,0],A,B,np.ones(3)*.8,cap=0)
    # 藁束の枕
    pn=520;a=U(0,2*pi,pn);r=.17*np.sqrt(U(0,1,pn));x0=U(-.5,-.4,pn);x1=U(.4,.52,pn);yy=np.cos(a)*r;zz=np.sin(a)*r*1.1;hy=float(hh(np.array([0.]),np.array([-1.12]))[0])+.17;pin=lambda f:1-.34*f
    pts=np.stack([np.stack([x0,yy*1.25,zz*1.25],1),np.stack([np.full(pn,-.24),yy*.72,zz*.72],1),np.stack([np.zeros(pn),yy*1.02,zz*1.02],1),np.stack([np.full(pn,.24),yy*.72,zz*.72],1),np.stack([x1,yy*1.25,zz*1.25],1)],1);straws(pts+[0,hy,-1.12],U(.008,.013,pn),STR*U(.65,1.2,(pn,1)))
    for s in(-.24,.24): coil((s,hy,-1.12),(1,0,0),.135,.014,3,HEMP*.8,pitch=.028)
# ---------- 焚き火 ----------
FX,FY_,FZ=F0
def log(a,b,r0,r1,mat='bark',col=WOOD2,cap=WOOD*1.25,n=26,M=20,sd=0,occ=1,bend=.0,heat=None):
    a=np.asarray(a,float);b=np.asarray(b,float);md=(a+b)/2+U(-bend,bend,3);p=path([a,md,b],n);t=np.linspace(0,1,n)[:,None];A,B,th=ring(n,M,(r0+(r1-r0)*t[:,0]));L=np.linalg.norm(b-a)
    g=1+.26*(fb(np.cos(th)*2+sd,np.sin(th)*2,t*L*2)-.5)+.12*(vn(np.cos(th)*6+sd,np.sin(th)*6,t*L*5)-.5);c=np.asarray(col)*(.65+.7*fb(np.cos(th)*2,np.sin(th)*2+sd,t*L*3))[...,None];rr=1.
    if heat is not None:h=np.clip(heat(t,th),0,1);rr=h
    sweep(mat,p,A*g,B*g,c,rr,capcol=cap,occ=occ)
CH=hexc('#3b332e')
for i in range(9):
    a=i*.698+U(-.2,.2);r=U(.6,.82);log((FX+np.cos(a)*r,FY_+.13,FZ+np.sin(a)*r),(FX-np.cos(a)*U(.0,.16),FY_+U(.55,.82),FZ-np.sin(a)*U(.0,.16)),U(.085,.12),U(.05,.075),'char',CH,CH,n=34,M=18,sd=i*3,occ=0,bend=.04,heat=lambda t,th:ss(.12,.75,t+.18*np.cos(th)))
for i in range(3): a=i*2.1+.6;log((FX+np.cos(a)*1.2,FY_+.2,FZ+np.sin(a)*1.2),(FX+np.cos(a)*.15,FY_+.2,FZ+np.sin(a)*.15),.11,.09,'bark' if i else 'char',WOOD2 if i else CH,n=30,sd=i+40,occ=0,heat=(lambda t,th:ss(.4,.95,t)) if i==0 else None)
def ico():
    g=(1+5**.5)/2;v=[(-1,g,0),(1,g,0),(-1,-g,0),(1,-g,0),(0,-1,g),(0,1,g),(0,-1,-g),(0,1,-g),(g,0,-1),(g,0,1),(-g,0,-1),(-g,0,1)];f=[(0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),(1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),(3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),(4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1)];v=[np.array(q)/np.linalg.norm(q) for q in v]
    mid={};nf=[]
    def md(a,b):
        k=(min(a,b),max(a,b))
        if k not in mid:q=v[a]+v[b];v.append(q/np.linalg.norm(q));mid[k]=len(v)-1
        return mid[k]
    for a,b,c in f:x,y,z=md(a,b),md(b,c),md(c,a);nf+=[(a,x,z),(b,y,x),(c,z,y),(x,y,z)]
    return np.array(v),np.array(nf)
IV,IF=ico()
def chunk(o,s,mat,col,rough,sd,occ=0): P=IV*np.asarray(s)*(1+.7*(vn(IV[:,0]*1.6+sd,IV[:,1]*1.6,IV[:,2]*1.6)-.5))[:,None];emit(mat,P@rotm(U(-1,1,3),U(0,6))+o,IF,IV[:,:2]*.12+sd,col,rough,occ)
for i in range(95): a=U(0,6.28);r=.72*np.sqrt(U());chunk((FX+np.cos(a)*r,FY_+.10+.08*(1-r)+U(0,.03),FZ+np.sin(a)*r),U(.03,.075,3),'char',CH*U(.7,1.6),np.clip(1.15-r*1.1+U(-.25,.2),0,1),i)
n,k=26,60;r=np.linspace(0,.95,n);th=np.linspace(0,2*pi,k,endpoint=False);X=r[:,None]*np.cos(th);Z=r[:,None]*np.sin(th);Y=.10*(1-(r[:,None]/.95)**2)+.05*(fb(X*5,1,Z*5)-.5)+.02;P=np.stack([X+FX,Y+FY_,Z+FZ],-1);F=gf(n,k,0,1);F=F if nrm(P.reshape(-1,3),F)[:,1].mean()>0 else F[:,::-1];emit('char',P,F,np.stack([X,Z],-1),hexc('#8a8078')*(.4+.8*fb(X*7,2,Z*7))[...,None],np.clip(ss(.75,.1,r[:,None])*(.35+.8*fb(X*9,3,Z*9)),0,1),0)
# 三脚と吊り鍋
top=np.array([FX,FY_+3.05,FZ])
for i in range(3):
    a=i*2.094+.35;q=np.array([FX+np.cos(a)*1.45,0,FZ+np.sin(a)*1.45]);q[1]=fl(q[0],q[2])-.06;e=top+[-np.cos(a)*.2,.42,-np.sin(a)*.2];n=70;s=np.linspace(0,1,n);p=q+(e-q)*s[:,None]+np.stack([(vn(s*4+i*9,1,1)-.5)*.16,0*s,(vn(s*4+i*9,5,1)-.5)*.16],1)*np.sin(pi*s)[:,None];M=14;th=np.linspace(0,2*pi,M,endpoint=False);rr=.062*(1-.35*s)[:,None]*(1+.3*(fb(np.cos(th)*2+i,np.sin(th)*2,s[:,None]*9)-.5));kn=sum(np.exp(-((s-x)/.013)**2) for x in U(.1,.9,4));rr=rr*(1+.35*kn[:,None]*(np.cos(th+i)>.2))
    soot=ss(.35,.62,s)*ss(1.05,.75,s);sweep('bark',p,rr*np.cos(th),rr*np.sin(th),(WOOD2*1.0)[None,None]*(.7+.6*fb(np.cos(th)*3,np.sin(th)*3,s[:,None]*14))[...,None]*(1-.6*soot)[:,None,None],capcol=WOOD*1.3)
    for _ in range(2): j=int(U(15,55));d=U(-1,1,3);d[1]=abs(d[1])+.4;d/=np.linalg.norm(d);log(p[j],p[j]+d*U(.09,.16),.022,.016,n=5,M=8,sd=i)
coil(top+[0,.03,0],(0,1,0),.135,.021,5,HEMP*.85,pitch=.04);coil(top+[0,.04,0],(.8,.5,.2),.145,.019,2,HEMP*.85,pitch=.045)
rope([top+[.02,-.05,0],top+[.0,-.3,.01],top+[0,-.42,0]],.017,HEMP*.7);tube('iron',[top+[0,-.36,0],top+[.045,-.44,0],top+[0,-.52,0],top+[-.05,-.6,0],top+[.0,-.68,0],top+[.05,-.63,0]],.014,IRON,n=30,M=8)
PY=FY_+1.6
def dp(R,Y,T): return R*(1+.018*(vn(np.cos(T)*3,Y*8,np.sin(T)*3)-.5)+.006*np.sin(Y*70)),Y+.004*np.cos(3*T)
def cp(R,Y,T,c,r,s): rs=ss(.5,.68,fb(np.cos(T)*3,Y*7,np.sin(T)*3))*ss(.12,.3,Y);so=ss(.22,.05,Y);q=c*(1-rs[...,None])+hexc('#6e3b22')*rs[...,None];return q*(1-.6*so)[...,None],.88+.12*rs
with at((FX,PY,FZ)):
    lathe('iron',[(0,0),(.12,.004),(.24,.03),(.36,.12),(.425,.24),(.435,.33),(.42,.385),(.425,.41),(.475,.435),(.48,.45),(.465,.455),(.415,.43),(.395,.385),(.40,.32),(.35,.16),(0,.08)],IRON,M=80,n=66,disp=dp,cfun=cp)
    for a in np.arange(0,2*pi,2*pi/28): lathe('iron',[(.013,-.004),(.012,.006),(.006,.012),(0,.013)],IRON*1.2,M=7,o=(np.cos(a)*.433,.31,np.sin(a)*.433),rot=rotm([np.sin(a),0,-np.cos(a)],-pi/2))
    for s in(-1,1): tube('iron',[(s*.41,.4,-.05),(s*.44,.5,-.03),(s*.44,.52,.0),(s*.44,.5,.03),(s*.41,.4,.05)],.016,IRON,n=18,M=8)
    p=path([(-.44,.5,0),(-.40,.66,0),(-.24,.81,0),(0,.86,0),(.24,.81,0),(.40,.66,0),(.44,.5,0)],54);A,B,th=ring(54,10,.02);sweep('iron',p,A*1.25,B*.8,IRON*1.1);tube('iron',[(0,.85,0),(.03,.8,0),(0,.78,0)],.013,IRON,n=8,M=7)
    n,k=30,72;r=np.linspace(0,.395,n);th=np.linspace(0,2*pi,k,endpoint=False);X=r[:,None]*np.cos(th);Z=r[:,None]*np.sin(th);f=fb(X*14,1,Z*14);P=np.stack([X,.345+.03*(f-.45)+.012*ss(.6,.75,vn(X*45,2,Z*45)),Z],-1);F=gf(n,k,0,1);F=F if nrm(P.reshape(-1,3),F)[:,1].mean()>0 else F[:,::-1];emit('glaze',P,F,np.stack([X,Z],-1),hexc('#9c7b45')*(.5+.9*f)[...,None],.3)
    for i in range(34): a=U(0,6.28);r=.34*np.sqrt(U());chunk((np.cos(a)*r,.352,np.sin(a)*r),U(.02,.05,3)*[1,.7,1],'leaf',[hexc('#d9d1b8'),hexc('#c9762c'),hexc('#5d7a35'),hexc('#7b5a3a')][i%4],.5,i+200)
# 薪の山：割り木
def split(a,b,r,ang,sd):
    n=16;p=path([a,(np.asarray(a)+b)/2+U(-.01,.01,3),b],n);w=pi*.62;q=[(0,0)]+[(np.cos(t)*1,np.sin(t)*1) for t in np.linspace(-w/2,w/2,11)];qq=[]
    e=np.array(q);pts=[e[0]]+[e[0]+(e[1]-e[0])*f for f in(.2,.45,.7,.92)]+list(e[1:])+[e[-1]+(e[0]-e[-1])*f for f in(.08,.3,.55,.8)];Q=np.array(pts)*r;c,s=np.cos(ang),np.sin(ang);Q=Q@np.array([[c,s],[-s,c]]);M=len(Q);bark=np.zeros(M);bark[5:16]=1;t=np.linspace(0,1,n)[:,None];j=1+.16*(vn(t*6+sd,np.arange(M)*.9,sd)-.5);col=np.where(bark[None,:,None]>0,WOOD2*.75,WOOD*1.45*(.75+.5*vn(t*3+sd,np.arange(M)*1.7,2))[...,None])
    sweep('wood',p,Q[:,0]*j,Q[:,1]*j,col,capcol=WOOD*1.3)
wy=fl(-3.0,-6.5,.4)
for r_,cnt in enumerate((6,5,4,2)):
    for i in range(cnt):
        x=-3.55+.25*i+.12*r_+U(-.03,.03);y=wy+.1+r_*.2;z=-6.55+U(-.07,.07)
        if U()<.3: log((x,y,z-.5),(x+U(-.04,.04),y+U(-.02,.02),z+.5),.105,.095,n=20,M=18,sd=i+r_*7)
        else: split(np.array([x,y-.03,z-.5]),np.array([x+U(-.04,.04),y-.03+U(-.02,.02),z+.5]),.18,U(0,6.28),i+r_*9)
# ---------- 篝火 ----------
KX,KY,KZ=F1
with at((KX,KY,KZ)):
    def bar(pts,w,t,n=26,col=IRON):
        p=path(pts,n);th=np.linspace(0,2*pi,8,endpoint=False);s=np.linspace(0,1,n)[:,None];h=1+.22*(vn(s*n*.55,1,pts[0][0]*9)-.5);sweep('iron',p,t*np.sign(np.cos(th))*np.abs(np.cos(th))**.5*h,w*np.sign(np.sin(th))*np.abs(np.sin(th))**.5*h,col*(.75+.6*fb(s*9,th,1))[...,None])
    for i in range(3):
        a=i*2.094+.4;gy=fl(KX+np.cos(a)*.62,KZ+np.sin(a)*.62)-KY-.04;bar([(np.cos(a)*.62,gy,np.sin(a)*.62),(np.cos(a)*.3,1.1,np.sin(a)*.3),(-np.cos(a)*.04,2.0,-np.sin(a)*.04),(-np.cos(a)*.26,2.4,-np.sin(a)*.26)],.034,.022,40)
    coil((0,1.98,0),(0,1,0),.085,.018,3,IRON*1.1,pitch=.036,mat='iron')
    for h,r in((2.02,.26),(2.25,.38),(2.52,.475)):
        t=np.linspace(0,2*pi,61);p=np.stack([np.cos(t)*r,0*t+h,np.sin(t)*r],1);th=np.linspace(0,2*pi,8,endpoint=False);g=1+.2*(vn(t[:,None]*6,1,h)-.5);sweep('iron',p,.03*np.sign(np.cos(th))*np.abs(np.cos(th))**.5*g,.011*np.sign(np.sin(th))*np.abs(np.sin(th))**.5*g,IRON*(.75+.6*fb(t[:,None]*3,th,1))[...,None],up=(0,1,0),cap=0)
    for i in range(12): a=i*pi/6;c,s=np.cos(a),np.sin(a);bar([(c*.05,1.99,s*.05),(c*.24,2.01,s*.24),(c*.37,2.24,s*.37),(c*.465,2.52,s*.465),(c*.5,2.72,s*.5),(c*.55,2.8,s*.55),(c*.585,2.76,s*.585)],.02,.011,30)
    for i in range(9): a=i*.72;log((np.cos(a)*.27,2.09+U(0,.05),np.sin(a)*.27),(-np.cos(a)*.17+U(-.08,.08),U(2.55,2.82),-np.sin(a)*.17),U(.05,.075),.045,'char',CH,CH,n=24,M=14,sd=i*5,occ=0,heat=lambda t,th:ss(-.1,.7,t+.15*np.cos(th)))
    for i in range(40): a=U(0,6.28);r=.25*np.sqrt(U());chunk((np.cos(a)*r,2.08+U(0,.06),np.sin(a)*r),U(.03,.055,3),'char',CH,U(.5,1),i+70)
# ---------- 槍 ----------
a=np.array([-3.75,fl(-3.75,-5.5),-5.5]);b_=np.array([-4.35,5.3,-5.05]);d=(b_-a)/np.linalg.norm(b_-a);n=120;s=np.linspace(0,1,n);p=a+(b_-a)*s[:,None];M=12;A,B,th=ring(n,M,.04-.005*s);c=hexc('#4a1c14')*(.75+.5*fb(s[:,None]*20,th,1))[...,None];c=np.where((fb(s[:,None]*30,np.cos(th)*2,np.sin(th)*2)>.68)[...,None],hexc('#5b4230'),c);sweep('lacquer',p,A,B,c,.55);lathe('iron',[(.036,.12),(.046,.1),(.046,.0),(.012,-.09),(0,-.1)],IRON,M=14,n=18,o=a,rot=np.stack([np.cross(d,[0,0,1]),d,np.cross(np.cross(d,[0,0,1]),d)],1))
for u,t in((.83,9),(.9,5),(.965,11)): coil(a+(b_-a)*u,d,.043,.011,t,RED*1.2 if t!=11 else HEMP,pitch=.0205)
q=np.array([(1,0),(.45,.55),(0,1),(-.45,.55),(-1,0),(-.45,-.55),(0,-1),(.45,-.55)]);L=np.linspace(0,1,34);w=.052*np.where(L<.08,.6,1-.25*ss(.1,.8,L))*np.clip((1-L)/.16,0,1)**.6;sweep('steel',b_+d*(L*.85-.02)[:,None],w[:,None]*q[:,0],w[:,None]*q[:,1]*.32,hexc('#c9ced3')*np.where(np.abs(q[:,0])>.9,1.,.72)[None,:,None]*np.ones((34,8,3)),.8,up=(0,0,1))
# ---------- 石灯籠 ----------
LY=fl(1.2,-7.7,.3)
def hexl(pts,n,tw=0,moss=.5,M=54,edge=5):
    def d(R,Y,T): f=np.cos(pi/6)/np.cos((T+tw)%(pi/3)-pi/6);R=R*(1+(f-1)*(edge/6));return R*(1+.05*(fb(np.cos(T)*R*7,Y*7,np.sin(T)*R*7)-.5)),Y+.02*(fb(np.cos(T)*R*8,Y*3+4,np.sin(T)*R*8)-.5)
    def c(R,Y,T,c,r,s):
        X,Z=R*np.cos(T),R*np.sin(T);g=fb(X*6,Y*6,Z*6);q=c*(.6+.75*g)[...,None];li=ss(.6,.66,vn(X*13,Y*13,Z*13));q=q*(1-li[...,None]*.6)+hexc('#a9ad95')*li[...,None]*.6;dY=np.gradient(Y,axis=0);dR=np.gradient(R,axis=0);up=np.abs(dR)/np.maximum(np.hypot(dR,dY),1e-6)*(np.sign(-dR*1.)>0);mo=ss(.42,.6,fb(X*4+3,Y*4,Z*4)+.35*up-.2)*moss*1.6;mo=np.clip(mo,0,1)[...,None];return q*(1-mo)+hexc('#48592a')*(.6+.8*vn(X*30,Y*30,Z*30))[...,None]*mo,1.
    lathe('stone',pts,hexc('#8a8a80'),M=M,n=n,disp=d,cfun=c)
with at((1.2,LY-.05,-7.7),Ry(.2)):
    hexl([(0,0),(.46,0),(.47,.1),(.44,.16),(.33,.2),(.24,.26),(0,.262)],40);hexl([(0,.24),(.18,.25),(.165,.4),(.2,.47),(.2,.51),(.165,.56),(.17,.72),(.2,.76),(0,.765)],44,edge=0);hexl([(0,.74),(.2,.75),(.3,.8),(.41,.86),(.42,.93),(.4,.95),(0,.952)],40)
    for i in range(6): a=i*pi/3+pi/6;rbox('stone',.1,.36,.09,lambda P,e:(hexc('#7d7d73')*(.6+.8*fb(P[...,0]*9,P[...,1]*9,P[...,2]*9))[...,None],np.ones(P.shape[:2])),.015,(6,14,6),(np.cos(a)*.25,1.12,np.sin(a)*.25))
    for h in(.985,1.27): hexl([(.2,h-.04),(.31,h-.04),(.31,h+.04),(.2,h+.04)],16)
    hexl([(0,1.3),(.34,1.3),(.56,1.33),(.66,1.39),(.655,1.44),(.5,1.5),(.3,1.6),(.15,1.72),(0,1.75)],70,moss=.9);hexl([(0,1.7),(.11,1.72),(.15,1.76),(.1,1.8),(.135,1.86),(.13,1.94),(.06,2.02),(0,2.06)],36,edge=0)
# ---------- 風鐸 ----------
BR=hexc('#6b5534');VG=hexc('#4a7566')
def cb(R,Y,T,c,r,s): v=ss(.38,.8,fb(np.cos(T)*9,Y*20,np.sin(T)*9))*.55+ss(.5,.75,vn(np.cos(T)*22,Y*3,np.sin(T)*22))*.45*ss(.35,.6,vn(np.cos(T)*3,Y*3,np.sin(T)*3));v=np.clip(v,0,.85)[...,None];return c*(.7+.6*vn(T*6,Y*9,1))[...,None]*(1-v)+VG*(.6+.7*vn(T*20,Y*20,3))[...,None]*v,.55+.45*v[...,0]
json.dump({},open('/dev/null','w'))
bellY=7.0
def ceil(x,z):
    k=(np.hypot(RP[:,0]-x,RP[:,2]-z)<.2)&(RP[:,1]>1.5)&(RN<-.15);return RP[k][:,1].min() if k.any() else 7.
cy=min(ceil(6,-4.9),7.5);BL=np.array([6,cy,-4.9]);l=cy-4.4
g0=len(parts)
rope([(0,.25,0),(.01,-l/2,0),(0,-l+.09,0)],.019,HEMP);tube('bronze',[(-.055,-l-.13,0),(-.075,-l-.02,0),(0,-l+.09,0),(.075,-l-.02,0),(.055,-l-.13,0)],.02,BR,n=28,M=10)
def db(R,Y,T): return R*(1+.01*np.cos(2*T)+.004*(vn(np.cos(T)*4,Y*7,np.sin(T)*4)-.5)+.02*(np.abs(np.cos(2*T))**40)*(Y<-l-.25)),Y-(R>.36)*.0+.025*np.cos(4*T)*ss(-l-.8,-l-.93,Y)
lathe('bronze',[(0,-l-.12),(.12,-l-.125),(.2,-l-.15),(.255,-l-.2),(.27,-l-.26),(.285,-l-.27),(.285,-l-.3),(.27,-l-.31),(.285,-l-.48),(.3,-l-.49),(.3,-l-.52),(.285,-l-.53),(.31,-l-.68),(.325,-l-.69),(.325,-l-.73),(.315,-l-.74),(.375,-l-.9),(.385,-l-.93),(.365,-l-.935),(.3,-l-.76),(.26,-l-.4),(0,-l-.2)],BR,M=72,n=170,disp=db,cfun=cb)
for ro in range(3):
    for i in range(16):
        a=i*2*pi/16+ro*.0;c,s=np.cos(a),np.sin(a)
        if i%4==0:continue
        lathe('bronze',[(.019,-.006),(.018,.012),(.012,.022),(0,.025)],BR*1.2,M=8,o=(c*.277,-l-.345-ro*.045,s*.277),rot=rotm([s,0,-c],-pi/2),grp=0)
for q in parts[g0:]:q['P']=q['P']+BL;q['g']=1
g0=len(parts);o=BL+[0,-l-.3,0]
tube('bronze',[(0,0,0),(.0,-.5,0),(0,-1.08,0)],.011,BR*.8,n=12,M=7);lathe('bronze',[(0,-.38),(.05,-.4),(.072,-.45),(.05,-.5),(0,-.52)],BR,M=20,n=18,cfun=None)
t=np.linspace(0,1,40);half=np.concatenate([[(0,.3)],[(.2+.1*np.sin(k*pi*.9),.3-.45*k) for k in np.linspace(.05,1,18)],[(.15,-.32),(.08,-.24),(0,-.2)]]);h2=np.array(half);poly=np.concatenate([h2,(h2*[-1,1])[-2:0:-1]]);m_=len(poly);ks=np.array([0,.3,.6,.88,.94,1,1,.94,.88,.6,.3,0]);zs=np.array([.008,.008,.008,.008,.016,.012,-.012,-.016,-.008,-.008,-.008,-.008]);P=np.array([[(x*k_,(y-.03)*k_-1.33,z_) for x,y in poly] for k_,z_ in zip(ks,zs)]);F=gf(12,m_,0,1);F=F if nrm(P.reshape(-1,3),F)[:m_*3,2].mean()>0 else F[:,::-1]
X,Y=P[...,0],P[...,1];v=.7*ss(.35,.8,fb(X*22,Y*22,2))[...,None];emit('bronze',P,F,np.stack([X,Y],-1),BR*(1-v)+VG*v,.6)
for q in parts[g0:]:q['P']=q['P']+o;q['g']=2
# ---------- 書き出し ----------
parts.sort(key=lambda q:(q['g'],q['m']));gr=[];nv=ni=0;Fs=[]
for q in parts:
    key=(q['g'],q['m'])
    if not gr or gr[-1][:2]!=list(key):gr.append([*key,ni,0])
    Fs.append(q['F']+nv);gr[-1][3]+=q['F'].size;ni+=q['F'].size;nv+=len(q['P'])
P=np.concatenate([q['P'] for q in parts]).astype('f4');N=np.concatenate([q['N'] for q in parts]).astype('f4');F=np.concatenate(Fs).astype('u4');occ=np.concatenate([np.full(len(q['F']),q['o'],'u1') for q in parts]);uv=np.concatenate([q['uv'] for q in parts]).astype('f4');C=np.concatenate([np.c_[np.sqrt(q['c']),q['r']] for q in parts]).astype('f4')
assert np.isfinite(P).all() and np.isfinite(N).all() and np.isfinite(uv).all()
open('props.raw','wb').write(struct.pack('ii',len(P),len(F))+P.tobytes()+N.tobytes()+F.tobytes()+occ.tobytes());np.savez('props.npz',uv=uv,C=C,F=F,P=P,N=N)
json.dump(dict(groups=gr,mats=MATS,bell=BL.tolist(),fin=o.tolist()),open('props.json','w'));print(len(P),len(F),[(MATS[g[1]],g[3]//3) for g in gr])
