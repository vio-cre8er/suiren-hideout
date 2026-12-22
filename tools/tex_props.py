import numpy as np
from scipy.spatial import cKDTree
from PIL import Image
n=1024;r=np.random.default_rng(3)
fx=np.fft.fftfreq(n)[:,None]*n;fy=np.fft.rfftfreq(n)[None]*n;fr=np.hypot(fx,fy);fr[0,0]=1
def sp(b,lo=1,hi=400):
    a=fr**-b*(fr>=lo)*(fr<hi);h=np.fft.irfft2(a*np.exp(2j*np.pi*r.random(a.shape)),(n,n));return (h-h.mean())/h.std()
g=(np.stack(np.meshgrid(np.arange(n),np.arange(n),indexing='ij'),-1)+.5)/n
def wor(k,warp=.0,b=1.6):
    p=r.random((k,2));q=g+warp*np.stack([sp(b,2,60),sp(b,2,60)],-1);q=q%1
    d,i=cKDTree(p,boxsize=1).query(q.reshape(-1,2),k=2,workers=-1);d=d.reshape(n,n,2)*k**.5;i=i[:,0].reshape(n,n)
    v=q-p[i];v-=np.round(v);s=r.normal(size=(k,2));return d,i,(v*s[i]).sum(-1)*k**.5,r.random(k)[i]
def save(h,k,f,third=None):
    h=(h-np.percentile(h,.5))/(np.percentile(h,99.5)-np.percentile(h,.5));h=h.clip(0,1)
    gx=(np.roll(h,-1,1)-np.roll(h,1,1))*k;gy=(np.roll(h,-1,0)-np.roll(h,1,0))*k
    o=np.stack([(-gx*.5+.5),(-gy*.5+.5),h],-1).clip(0,1);Image.fromarray((o*255).astype('u1')).save(f,quality=90,method=6)

from PIL import ImageDraw,ImageFont,ImageFilter
Y,X=np.meshgrid(np.arange(n)/n,np.arange(n)/n,indexing='ij')
def an(b,sx,sy,lo=1,hi=500):
    f=np.hypot(fy*sx,fx*sy);f[0,0]=1;a=f**-b*(f>=lo)*(f<hi);h=np.fft.irfft2(a*np.exp(2j*np.pi*r.random(a.shape)),(n,n));return (h-h.mean())/h.std()
def n1(k,b=1): 
    f=np.fft.rfftfreq(n)*n;f[0]=1;a=f**-b*(f<k);h=np.fft.irfft(a*np.exp(2j*np.pi*r.random(a.shape)),n);h/=h.std();return lambda v:np.interp((v%1)*n,np.arange(n+1),np.r_[h,h[0]])
# 木目：年輪の縞＋導管＋干割れ
wy=Y+.022*an(1.8,5,1,1,40);h=.7*n1(60,.6)(wy)+.5*n1(260,.3)(wy)+.35*an(.9,22,1,8,480);cr=an(1.5,16,1,3,200);h-=1.6*np.exp(-((n1(26,.2)(wy)-1.7)/.10)**2)*(cr>0);save(h,9,'t_wood.webp')
h=0
for k,a in((70,1.),(500,.45)):
    p=r.random((k,2));q=np.stack([(Y+.02*sp(1.7,2,40))%1,(X+.03*sp(1.7,2,40))%1],-1);d,i=cKDTree(np.concatenate([p*[1,.3]+[0,o*.3] for o in(0,)]),boxsize=[1,.3]).query((q*[1,1])%[1,.3000001]*[1,1] if 0 else np.stack([q[...,0],(q[...,1]*.3)%.3],-1).reshape(-1,2),k=2,workers=-1);d=d.reshape(n,n,2)*(k/.3)**.5;e=d[...,1]-d[...,0];h=h+a*(np.tanh(e*2.4)+(r.random(k)[i[:,0]].reshape(n,n)-.5)*.6)
save(h+.25*an(1,6,1,6,480),12,'t_bark.webp')
save(an(.55,30,1,6,500)+.4*sp(1.2,2,40),6,'t_fiber.webp')
t=64;a=np.sin(np.pi*((X*t+.08*sp(1.5,2,60))%1));b_=np.sin(np.pi*((Y*t+.08*sp(1.5,2,60))%1));ch=((np.floor(X*t)+np.floor(Y*t))%2);h=np.where(ch>0,a**.6*(.6+.4*b_),b_**.6*(.6+.4*a));save(h*2+.35*an(.5,8,1,4,400)+.35*an(.5,1,8,4,400),5,'t_weave.webp')
h=.8*sp(1.35,3,400)-1.0*np.clip(sp(.7,30,200)-1.2,0,2)
for k,a in((900,.5),(6000,.3)): d,i,pl,c=wor(k,.004);h+=a*(pl*.4-np.exp(-(d[...,0]/.35)**2)*(c>.8))
save(h,8,'t_cast.webp')
h=0
for k,a in((90,1.),(620,.55)):
    d,i,pl,c=wor(k,.01);e=d[...,1]-d[...,0];h=h+a*(np.tanh(e*4)+(c-.5)*.5)
save(h+.15*sp(1,6,400),14,'t_char.webp')
# 刺し子（麻の葉）
W_,H_=1024,1774;sc=2;im=Image.new('L',(W_,H_),0);dr=ImageDraw.Draw(im);A_=W_/2;hh=H_/4
def dash(p,q):
    p=np.array(p);q=np.array(q);L=np.hypot(*(q-p));m=max(3,int(round(L/34)));
    for i in range(m):
        u=(i+.2)/m;v=(i+.8)/m;dr.line([tuple(p+(q-p)*u+r.normal(0,1.5,2)),tuple(p+(q-p)*v+r.normal(0,1.5,2))],fill=int(r.uniform(190,255)),width=9)
for j in range(-1,5):
    for i in range(-1,4):
        x=i*A_+(j%2)*A_/2;y=j*hh;a,b,c=(x,y),(x+A_,y),(x+A_/2,y+hh);d=(x+A_*1.5,y+hh)
        for tri in((a,b,c),(b,d,c)):
            g=tuple(np.mean(tri,0))
            for v in tri:dash(g,v)
        for p,q in((a,b),(a,c),(b,c)):dash(p,q)
im=np.asarray(im.resize((512,886)).filter(ImageFilter.GaussianBlur(.6)))/255.;base=np.array([.33,.41,.56]);o=base*(1-im[...,None])+np.array([.93,.89,.78])*im[...,None]
Image.fromarray((np.clip(o,0,1)*255).astype('u1')).save('t_sashi.webp',quality=88)
# 巻物
W_,H_=1024,384;yy,xx=np.mgrid[0:H_,0:W_];big=np.asarray(Image.fromarray(((sp(1.2)+3)/6).clip(0,1).astype('f4')).resize((W_,W_)))[:H_];o=np.array([226,208,166])*(.86+.24*big)[...,None]
im=Image.new('L',(W_,H_),0);dr=ImageDraw.Draw(im);F=lambda s:ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc',s,index=0)
def col(t,x,y,s):
    for ch in t:
        g=Image.new('L',(s*2,s*2),0);ImageDraw.Draw(g).text((s//2,s//4),ch,font=F(s),fill=255);g=g.rotate(r.uniform(-5,5)).resize((int(s*2*r.uniform(.86,1.02)),s*2));im.paste(255,(int(x-s/2+r.uniform(-3,3)),int(y)),g);y+=s*1.02
for i,t in enumerate(["滝の裏に火を焚き","雨の止むを待つ","谷深く道細し","水の音のみ聞こゆ","兵も馬も眠り","夜は未だ明けず"]):col(t,900-i*98,34+(i%2)*14,38)
col("滝裏",250,50,96);
a=np.asarray(im,float)/255;dx=(sp(1.4,3,90)[:H_,:W_]*3).astype(int);dy=(sp(1.4,3,90)[:H_,:W_]*2.4).astype(int);a=a[(yy+dy).clip(0,H_-1),(xx+dx).clip(0,W_-1)];a=np.asarray(Image.fromarray((a*255).astype('u1')).filter(ImageFilter.GaussianBlur(1.1)),float)/255;a=np.clip((a-.32)*2.4,0,1)*(.78+.22*(sp(.8,20,300)[:H_,:W_]>-.8));o=o*(1-a[...,None])+np.array([30,24,20])*a[...,None]
s0=np.zeros((H_,W_));s0[284:326,150:192]=1;s0[292:318,158:184]=0;s0[302:308,158:184]=1;s0[292:318,168:174]=1;s0*=big>.36;o=o*(1-.85*s0[...,None])+np.array([170,40,28])*.85*s0[...,None]
Image.fromarray(o.clip(0,255).astype('u1')).save('t_scroll.webp',quality=90)
