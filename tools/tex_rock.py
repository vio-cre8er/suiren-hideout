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
h=sp(1.7)*.5
for k,a in((60,1.),(420,.5),(2600,.2)):
    d,i,pl,c=wor(k,.012);e=d[...,1]-d[...,0];h+=a*(pl*.7+(c-.5)*.7-1.1*np.exp(-(e/.07)**2)*(c>.35))
pits=sp(.6,60,300);h+=-.35*np.clip(pits-1.1,0,2)+.07*sp(.4,120,500)
save(h,11,'rock.webp')
m=0
for k,a in((260,.5),(2200,.8),(14000,.55)):
    d,i,pl,c=wor(k,.004);m=m+a*(np.sqrt(np.clip(1-d[...,0]**2*1.1,0,1))+(c-.5)*.5)
save(m+.1*sp(.7,100,500),7,'moss.webp')
