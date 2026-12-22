/* 月夜の谷：高さ場を光線で辿って全周の遠景を描く。出力 RGBA（A=0 が空） */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#define W 4096
#define Hh 1024
static inline uint32_t hs(int x,int y){uint32_t h=x*374761393u+y*668265263u;h=(h^(h>>13))*1274126177u;return h^(h>>16);}
#define F(h) (((h)&0xffffff)/16777216.f)
static float n2(float x,float y){int i=floorf(x),j=floorf(y);float a=x-i,b=y-j;a*=a*(3-2*a);b*=b*(3-2*b);float p=F(hs(i,j)),q=F(hs(i+1,j)),r=F(hs(i,j+1)),s=F(hs(i+1,j+1));return p+(q-p)*a+(r-p)*b+(p-q-r+s)*a*b;}
static inline float cl(float v,float a,float b){return v<a?a:v>b?b:v;} static inline float ss(float a,float b,float v){v=cl((v-a)/(b-a),0,1);return v*v*(3-2*v);}
#define MA 1.955f
static float base(float x,float z,int oc){float u=x*cosf(MA)+z*sinf(MA),v=-x*sinf(MA)+z*cosf(MA);   /* u:谷筋(月の方角) v:横 */
 float bend=60*sinf(u*.0042f+.6f)+28*sinf(u*.011f);float d=fabsf(v-bend);float h=0,a=1,f=.0048f,w=0;for(int o=0;o<oc;o++){float r=1-fabsf(2*n2(x*f+o*17.3f,z*f+4.1f)-1);h+=a*r*r;w+=a;a*=.47f;f*=2.07f;}h/=w;
 float wall=ss(8,330,d);return wall*(70+210*h)+ss(500,1500,u)*60*h-6*(1-ss(4,11,d));}
static float tree(float x,float z,float g,float*sh){ /* 杉：円錐を敷き詰める */float c=5.2f,best=0;int i=floorf(x/c),j=floorf(z/c);*sh=1;for(int b=-1;b<2;b++)for(int a=-1;a<2;a++){uint32_t h=hs(i+a,j+b);float px=(i+a+.15f+.7f*F(h))*c,pz=(j+b+.15f+.7f*F(h*16807u))*c;if(F(h*7919u)<.16f)continue;float H=9+11*F(h*48271u),R=2.4f+1.3f*F(h*69621u),d=hypotf(x-px,z-pz);if(d>R)continue;float an=atan2f(z-pz,x-px),q=d*(1+.16f*sinf(an*7+h%9)+.09f*sinf(an*17+h%5));if(q>R)continue;float st=q/R*6;float e=H*(1-(q/R)*.86f-.14f*(st-floorf(st)));if(e>best){best=e;*sh=(.25f+.75f*(e/H))*(.45f+.55f*(st-floorf(st)));}}return best*ss(-1,5,g);}
int main(){uint8_t*o=calloc(W*Hh,4);float cy=74;float mx=cosf(MA)*cosf(.27f),my=sinf(.27f),mz=sinf(MA)*cosf(.27f);
 #pragma omp parallel for schedule(dynamic,16)
 for(int i=0;i<W;i++){float az=(i+.5f)/W*6.2831853f,ca=cosf(az),sa=sinf(az);
  float t=12;int j=0;  /* 下から上へ、前の交点を引き継いで進む */
  for(j=0;j<Hh;j++){float el=(-42+72*(j+.5f)/Hh)*.0174533f,sl=tanf(el);int hit=0;float x,z,y,g=0,sh=1,tr=0;
   while(t<3600){x=ca*t;z=sa*t;y=cy+sl*t;g=base(x,z,t<500?6:5);if(y<g+22&&t<1100){tr=tree(x,z,g,&sh);}else tr=t>=1100?8*n2(x*.16f,z*.16f):0;float d=y-g-tr;if(d<0){hit=1;break;}t+=fmaxf(t<260?.16f:.35f+t*.0011f,d*.32f);}
   if(!hit)break;
   float e=t*.004f+.7f,nx=base(x-e,z,6)-base(x+e,z,6),nz=base(x,z-e,6)-base(x,z+e,6),ny=2*e,l=1/sqrtf(nx*nx+ny*ny+nz*nz);nx*=l;ny*=l;nz*=l;
   float dif=fmaxf(0,nx*mx+ny*my*2.2f+nz*mz),back=powf(fmaxf(0,ca*mx+sa*mz),6);float amb=.35f+.65f*ny;
   float c[3];float k=sh*(.05f*amb+.50f*dif)*(.7f+.6f*n2(x*.6f,z*.6f));c[0]=.10f*k;c[1]=.17f*k;c[2]=.20f*k;
   float rimm=ss(.75f,1,sh)*(.008f+.22f*back)*(tr>2);c[0]+=rimm*.55f;c[1]+=rimm*.72f;c[2]+=rimm;
   if(tr<=0&&g>40&&ny<.75f){float r=.05f*(n2(x*.3f,(g)*.4f)+.3f)*(dif+.25f);c[0]+=r;c[1]+=r*1.05f;c[2]+=r*1.15f;}
   if(g<-2.5f){float gl=powf(fmaxf(0,ca*cosf(MA)+sa*sinf(MA)),40);float s=n2(x*1.3f,z*1.3f)*n2(x*.4f,z*.4f);c[0]=.012f+gl*s*1.0f;c[1]=.022f+gl*s*1.15f;c[2]=.034f+gl*s*1.25f;}
   /* 谷に溜まる霧＋遠さ */
   float den=0;for(int s=1;s<=14;s++){float q=t*s/14.f,yy=cy+sl*q,xx=ca*q,zz=sa*q;den+=expf(-fmaxf(yy-4,0)*.034f)*(.35f+1.3f*n2(xx*.011f+3,zz*.011f))*.0088f+.0007f;}den*=t/14;float fg=1-expf(-den);
   float mb=.5f+2.4f*powf(fmaxf(0,ca*mx+sa*mz),5)+.5f*powf(fmaxf(0,ca*mx+sa*mz),40);float fc[3]={.030f*mb,.052f*mb,.076f*mb};
   uint8_t*p=o+((Hh-1-j)*W+i)*4;for(int q=0;q<3;q++){float v=c[q]*(1-fg)+fc[q]*fg;p[q]=cl(powf(v,1/2.2f),0,1)*255;}p[3]=255;}}
 fwrite(o,4,W*Hh,stdout);}
