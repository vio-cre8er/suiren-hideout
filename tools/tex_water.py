# さざ波、水底の光の網目、落ちる水のテクスチャ
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image
n=512;r=np.random.default_rng(3)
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
from scipy.ndimage import map_coordinates,gaussian_filter
def an(b,sx,sy,lo=1,hi=500):
    f=np.hypot(fy*sx,fx*sy);f[0,0]=1;a=f**-b*(f>=lo)*(f<hi);h=np.fft.irfft2(a*np.exp(2j*np.pi*r.random(a.shape)),(n,n));return (h-h.mean())/h.std()
grad=lambda w:(np.roll(w,-1,1)-np.roll(w,1,1),np.roll(w,-1,0)-np.roll(w,1,0))
img=lambda a,f,q:Image.fromarray((a.clip(0,1)*255).astype('u1')).convert('RGB').save(f,quality=q,method=6)
w=an(1.9,1,1.25,5,60);gx,gy=grad(w);s_=np.percentile(np.hypot(gx,gy),99.7);img(np.stack([gx/s_*.5+.5,gy/s_*.5+.5,(w+3)/6],-1),'w_wave.webp',92)
# 光の粒を波で屈折させ、底に集まった数を数えて網目にする
w=an(2.6,1,1,2,14);yy,xx=np.mgrid[0:n*4,0:n*4]/4.;gx,gy=grad(w);mc=lambda a:map_coordinates(a,[yy,xx],order=1,mode='grid-wrap')
def ca(D): X=(xx-mc(gx)*D)%n;Y=(yy-mc(gy)*D)%n;return np.histogram2d(Y.ravel(),X.ravel(),bins=n,range=[[0,n],[0,n]])[0]/16
c=gaussian_filter(ca(330)*.6+ca(230)*.4,.8,mode='wrap');img(np.clip(c/5.5,0,1)**.75,'w_caus.webp',90)
nz=lambda h:((h-np.percentile(h,1))/(np.percentile(h,99)-np.percentile(h,1))).clip(0,1)
st=nz(an(.8,1,7,3,250));cl=nz(an(1.5,1,2.6,2,40));d,i,pl,c2=wor(420,.02);img(np.stack([st,cl,1-nz(d[...,1]-d[...,0])],-1),'w_fall.webp',92)
