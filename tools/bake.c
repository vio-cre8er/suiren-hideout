#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <omp.h>
typedef struct{float x,y,z;}v3;
#define V(a,b,c) ((v3){a,b,c})
static inline v3 ad(v3 a,v3 b){return V(a.x+b.x,a.y+b.y,a.z+b.z);} static inline v3 sb(v3 a,v3 b){return V(a.x-b.x,a.y-b.y,a.z-b.z);}
static inline v3 ml(v3 a,float k){return V(a.x*k,a.y*k,a.z*k);} static inline float dt(v3 a,v3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline v3 cr(v3 a,v3 b){return V(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);} static inline v3 nm(v3 a){float l=sqrtf(dt(a,a));return l>0?ml(a,1/l):V(0,1,0);}
static inline float cl(float v,float a,float b){return v<a?a:v>b?b:v;} static inline float mx(float a,float b,float k){return a+(b-a)*k;}
static inline float ss(float a,float b,float v){v=cl((v-a)/(b-a),0,1);return v*v*(3-2*v);}
static inline uint32_t hs(int x,int y,int z){uint32_t h=x*374761393u+y*668265263u+z*2147483647u*3u+z*1274126177u;h=(h^(h>>13))*1274126177u;h^=h>>16;h*=2246822519u;return h^(h>>13);}
#define F(h) ((h&0xffffff)/16777216.f)
static float vn(float x,float y,float z){int i=floorf(x),j=floorf(y),k=floorf(z);float a=x-i,b=y-j,c=z-k;a*=a*(3-2*a);b*=b*(3-2*b);c*=c*(3-2*c);
#define G(p,q,r) F(hs(i+p,j+q,k+r))
 return mx(mx(mx(G(0,0,0),G(1,0,0),a),mx(G(0,1,0),G(1,1,0),a),b),mx(mx(G(0,0,1),G(1,0,1),a),mx(G(0,1,1),G(1,1,1),a),b),c);}
static float fbm(float x,float y,float z){return vn(x,y,z)*.52f+vn(x*2.1f+9,y*2.1f,z*2.1f)*.28f+vn(x*4.3f,y*4.3f+5,z*4.3f)*.13f+vn(x*8.7f,y*8.7f,z*8.7f+3)*.07f;}
/* 割れた面：最寄りセルごとに傾いた平面＋境界の亀裂 */
static float facet(float x,float y,float z,float A,float B,float C,int sd){
 int i=floorf(x),j=floorf(y),k=floorf(z);float f1=9,f2=9;uint32_t bh=0;v3 bd={0};
 for(int c=-1;c<2;c++)for(int b=-1;b<2;b++)for(int a=-1;a<2;a++){uint32_t h=hs(i+a+sd*31,j+b,k+c);float dx=i+a+F(h)-x,dy=j+b+F(h*16807u)-y,dz=k+c+F(h*48271u)-z,d=dx*dx+dy*dy+dz*dz;
  if(d<f1){f2=f1;f1=d;bh=h;bd=V(-dx,-dy,-dz);}else if(d<f2)f2=d;}
 v3 r=V(F(bh*69621u)-.5f,F(bh*39373u)-.5f,F(bh*40692u)-.5f);
 float e=sqrtf(f2)-sqrtf(f1);
 return (F(bh*7919u)-.5f)*A*ss(0,.12f,e)+dt(r,bd)*B-(1-ss(0,.14f,e))*C;}
static float box2(float x,float z,float a,float b,float c,float d){return fmaxf(fmaxf(a-x,x-b),fmaxf(c-z,z-d));}
static float pool(float x,float z){float d=fminf(fminf(box2(x,z,-7.6,14,.5,14),box2(x,z,-1.4,7,-.5,3)),box2(x,z,5.5,7.5,-1.7,3));
 d=fmaxf(d,-box2(x,z,7.7,14,-14,3.4+(x-7.7)*.5));return d+(vn(x*.8+3,1.5,z*.8)-.5)*1.3;}
static float ground(float x,float z){float y=(vn(x*.9,8.5,z*.9)-.5)*.4+(vn(x*3,2.5,z*3)-.5)*.1;
 if(x>7)y+=.5*ss(7,8,x)-fmaxf(0,z+3)*.46*ss(6.6,7.8,x); if(x<-7)y+=ss(-7,-8,x)*(.6-fmaxf(0,z-3)*.35);return y;}
#define WATER -3.f
#define FX -2.45f
#define FZ -3.9f
typedef struct{float x,y,z,r,sy;int s;}Bo; Bo B[400];int nB; typedef struct{float x,y,z,r,a;}St; St P[40];int nP; typedef struct{float x,y,z,l,r;}Sl; Sl L[120];int nL;
static uint32_t rs=12345;static float R(float a,float b){rs=rs*1664525u+1013904223u;rs^=rs>>15;return a+(b-a)*F(rs);}
static float topH(float t){return 10.9-6*powf(fmaxf(0,(fabsf(t)-5.5)/8.6),1.6);}
static float caveq(float x,float z){return cbrtf(powf(fabsf(x)/9.2,3)+powf(fabsf(z)/9.2,3));}
static float rock(float x,float y,float z,int full){
 float s=(x+z)*.7071,t=(x-z)*.7071,n=fbm(x*.5,y*.5,z*.5)-.5;
 float in=ss(1.2,-.6,s)*ss(1.02,.93,caveq(x,z))*ss(9.6,8.6,y);         /* 内壁か外側か */
 float wob=(vn(x*.4,y*.4,z*.4)-.5)*1.4;
 float f1=facet(x*.46+wob*.5,y*.8+wob*.4+z*.12,z*.46-wob*.5,1.1,2.3,.42,1),f2=facet(x*1.45,y*2.3+wob,z*1.45,.3,.55,.14,2);
 float f3=facet(x*3.1,y*4.2,z*3.1,.1,.2,.05,3);
 float st=(1-fabsf(2*vn(x*.22+z*.1,y*1.35+n*2,z*.22)-1))*.55;
 float dO=n*1.3+f1*.8+f2*.5+f3*.4+st*.3, dI=n*2.6+f1*.34+f2*.3+f3*.4+(vn(x*1.3,y*.35,z*1.3)-.5)*.5;
 float up=ss(-3.5,-.6,y), low=(f2*.45+f3*.9+n*.35);
 float bk=(x<-8.6||z<-8.6)?.55:1;
 float solid=fmaxf(fmaxf(fabsf(x)-10.05,fabsf(z)-10.05),-7-y)+mx(cl(low,0,.2),bk<1?fminf(dO*bk,.55):dO,up*ss(9.5,7.5,s));
 float flat=ss(8.2,5.8,fabsf(t));
 float roof=y-topH(t)+mx(n*1.4+f1*.6+f2*.8+f3,(vn(x*.42+3,1,z*.42)-.5)*.9+(vn(x*1.2,4,z*1.2)-.5)*.28+f1*.13+f2*.22+f3*.4,flat);
 solid=fmaxf(solid,roof*.9);
 float q=caveq(x,z),cave=(sqrtf(q*q+(y/9.3)*(y/9.3))-1)*8+dI;
 cave=fmaxf(cave,fmaxf(-x,-z)-8.7+f2*.4+n*.4);cave=fmaxf(cave,-8.6-s+n*1.3+f1*.3+f2*.4);
 /* 奥の間と二つの抜け穴 */
 {float cs=(s+10.4)/2.7,ct=t/4.4,cy=(y-1)/5.6,ch=(sqrtf(cs*cs+ct*ct+cy*cy)-1)*2.5+n*1.2+f2*.4;ch=fmaxf(ch,fmaxf(fabsf(x),fabsf(z))-8.95+f2*.2);
  if(s<-7){float a=(t+2.7)/1.75,b=(y-1.4)/3.9,c=(t-2.5)/1.35,d=(y-1)/3.2;float h=fminf(sqrtf(a*a+b*b)-1,sqrtf(c*c+d*d)-1)*1.4+n*.9+f2*.35;h=fmaxf(h,fmaxf(-10.5-s,s+7.2));ch=fminf(ch,h);}
  cave=fminf(cave,ch);}
 float front=(.9-s)-n*2-f1*.75-f2*.45-f3*.4-st*.35;
 float air=fmaxf(fminf(cave,front),(ground(x,z)-y+f3*.4));
 air=fminf(air,fmaxf(fmaxf(pool(x,z)+n*.8+f2*.4,-5.7+n*1.2-y+(vn(x*2,1,z*2)-.5)*.3),y-.9));
 float d=fmaxf(solid,-air);
 /* 背面の壁に穴が開かないための芯 */
 {float w=fmaxf(-x,-z),e=fmaxf(8.95-w+f2*.35+n*.3,w-9.4);e=fmaxf(e,fmaxf(s-.3,fmaxf(y-topH(t)+1.3,-7-y)));e=fmaxf(e,fmaxf(-x,-z)-9.4);if(e<d)d=e;}
 if(y>-1){float r=hypotf(x+5,z+5),p=r-(.72+.06*(y-3.6)*(y-3.6))+n*1.2+f1*.3+f2*.45+f3*.7+(vn(x*2.6,y*.25,z*2.6)-.5)*.4;
  if(y<9.8){float k=.5,h=cl(.5+.5*(p-d)/k,0,1);d=mx(p,d,h)-k*h*(1-h);d=fminf(d,p);}
  if(y>1.2)for(int i=0;i<nL;i++){float u=L[i].y-y;if(u<L[i].l&&u>-1.2){float e=hypotf(x-L[i].x+(vn(y*2,i,1)-.5)*.12,z-L[i].z)-L[i].r*powf(cl(1-u/L[i].l,0,2),.8)*(1+.25*sinf(y*9+i));if(e<d+.2){float k=.22,h=cl(.5+.5*(e-d)/k,0,1);d=mx(e,d,h)-k*h*(1-h);}}}}
 for(int i=0;i<nB;i++){Bo*b=B+i;float dx=x-b->x,dy=(y-b->y)/b->sy,dz=z-b->z,l=sqrtf(dx*dx+dy*dy+dz*dz);if(l>b->r*1.6+.4)continue;
  float e=(l-b->r)*fminf(1,b->sy)+(fbm(x*.9+b->s,y*.9,z*.9)-.5)*b->r*.9+facet(x/b->r*1.1+b->s*3,y/b->r*1.1,z/b->r*1.1,.1,.36,.03,5)*b->r+f3*.5;if(e<d)d=e;}
 for(int i=0;i<nP;i++){St*b=P+i;float dx=x-b->x,dz=z-b->z,l=hypotf(dx,dz);if(l>b->r*2||fabsf(y-b->y)>1)continue;float a=atan2f(dz,dx);
  float rr=b->r*(.86+.34*(vn(cosf(a)*1.3+i*5,sinf(a)*1.3,3)-.3)),e1=l-rr+.12,e2=y-b->y+.12-(vn(x*1.7,i,z*1.7)-.5)*.12,e3=(i<5?-6:b->y-.6)-y;if(i<5)e1+=.25*cl(b->y-.3-y,0,1);
  float m=fmaxf(e1,e2);float e=(e1>0&&e2>0?hypotf(e1,e2):m)-.12+f3*.35+(n)*.1;e=fmaxf(e,e3);if(e<d)d=e;}
 return d;}
#define H .134f
#define NX 162
#define NY 144
#define NZ 162
static const float O[3]={-10.8,-7.5,-10.8};float*g;int*id;
#define I3(i,j,k) ((i)+NX*((j)+NY*(k)))
static float at(v3 p){float x=(p.x-O[0])/H,y=(p.y-O[1])/H,z=(p.z-O[2])/H;int i=x,j=y,k=z;if(x<0||y<0||z<0||i>=NX-1||j>=NY-1||k>=NZ-1)return 1;x-=i;y-=j;z-=k;float*q=g+I3(i,j,k);
 return mx(mx(mx(q[0],q[1],x),mx(q[NX],q[NX+1],x),y),mx(mx(q[NX*NY],q[NX*NY+1],x),mx(q[NX*NY+NX],q[NX*NY+NX+1],x),y),z);}
static int hitdeck(v3 o,v3 d,float T){float a=0,b=T;float lo[3]={-1.1,.3,-6.8},hi[3]={5.5,.62,-.2},*p=&o.x,*q=&d.x;for(int i=0;i<3;i++){float u=(lo[i]-p[i])/(q[i]+1e-9f),v=(hi[i]-p[i])/(q[i]+1e-9f);if(u>v){float w=u;u=v;v=w;}if(u>a)a=u;if(v<b)b=v;}return a<b;}
/* 0..T: 遮るものまでの距離。無ければ -1 */
static float tr(v3 o,v3 d,float T){float t=.05;while(t<T){v3 p=ad(o,ml(d,t));if(p.x<O[0]||p.x>10.7||p.z<O[2]||p.z>10.7||p.y>11.7||p.y<-7.5)return -1;float v=at(p);if(v<.0f)return t;t+=fmaxf(.045f,v*.6f);}return -1;}
v3*Q,*Nn;int nv,nr,nrt;uint8_t*Oc;
/* 小物の三角形に対する BVH */
typedef struct{float lo[3],hi[3];int l,n;}Nd;static Nd*bn;static int nn_,*bi;static uint32_t*TT;typedef struct{v3 a,e1,e2;}Tri;static Tri*tb_;
static float*cen;static int ax_;static int cmpc(const void*a,const void*b){float x=cen[*(int*)a*3+ax_],y=cen[*(int*)b*3+ax_];return x<y?-1:x>y;}
static void build(int k,int s,int n){Nd*d=bn+k;for(int c=0;c<3;c++)d->lo[c]=1e9,d->hi[c]=-1e9;float cl_[3]={1e9,1e9,1e9},ch[3]={-1e9,-1e9,-1e9};
 for(int i=s;i<s+n;i++){for(int v=0;v<3;v++){float*p=&Q[TT[bi[i]*3+v]].x;for(int c=0;c<3;c++){if(p[c]<d->lo[c])d->lo[c]=p[c];if(p[c]>d->hi[c])d->hi[c]=p[c];}}for(int c=0;c<3;c++){float q=cen[bi[i]*3+c];if(q<cl_[c])cl_[c]=q;if(q>ch[c])ch[c]=q;}}
 if(n<=4){d->l=s;d->n=n;return;}int a=0;for(int c=1;c<3;c++)if(ch[c]-cl_[c]>ch[a]-cl_[a])a=c;ax_=a;float m=.5f*(cl_[a]+ch[a]);int i=s,j=s+n-1;while(i<=j){if(cen[bi[i]*3+a]<m)i++;else{int t=bi[i];bi[i]=bi[j];bi[j--]=t;}}int h=i-s;if(h<=n/8||h>=n-n/8){qsort(bi+s,n,4,cmpc);h=n/2;}
 int l=nn_;nn_+=2;d->l=l;d->n=0;build(l,s,h);build(l+1,s+h,n-h);}
static float bvh(v3 o,v3 d,float T,int any,int*tri){if(nn_==1&&!bn[0].n)return -1;/* 小物がまだ無い初回 */float iv[3]={1/(fabsf(d.x)<1e-8f?1e-8f:d.x),1/(fabsf(d.y)<1e-8f?1e-8f:d.y),1/(fabsf(d.z)<1e-8f?1e-8f:d.z)},*op=&o.x;int st[64],sp=0;st[sp++]=0;float best=T;int hit=0;
 while(sp){Nd*k=bn+st[--sp];float a=0,b=best;for(int c=0;c<3;c++){float u=(k->lo[c]-op[c])*iv[c],v=(k->hi[c]-op[c])*iv[c];a=fmaxf(a,fminf(u,v));b=fminf(b,fmaxf(u,v));}if(a>b)continue;if(!k->n){st[sp++]=k->l;st[sp++]=k->l+1;continue;}
  for(int i=k->l;i<k->l+k->n;i++){Tri*t=tb_+i;v3 p=cr(d,t->e2);float dt_=dt(t->e1,p);if(fabsf(dt_)<1e-12f)continue;float q=1/dt_;v3 s=sb(o,t->a);float u=dt(s,p)*q;if(u<0||u>1)continue;v3 w=cr(s,t->e1);float v=dt(d,w)*q;if(v<0||u+v>1)continue;float r=dt(t->e2,w)*q;if(r>1e-4f&&r<best){best=r;hit=1;if(tri)*tri=bi[i];if(any)return r;}}}
 return hit?best:-1;}
uint32_t*T;int nt;
static float floorAt(float x,float z,float y){while(y>-6&&at(V(x,y,z))>0)y-=.02;return y;}
static float ceilAt(float x,float z,float y){while(y<11.5&&at(V(x,y,z))>0)y+=.02;return y;}
int main(){
 float bl[][4]={{-2.5,-2.3,1.3,.95},{-2.9,-1,.35,.9},{-4.2,-1.6,1.5,.9},{-5.6,-1.3,1.6,1.1},{-7,-1.4,2.6,1},{-7.6,-1.6,4.4,.9},{-7.8,-2,6.2,1},{-7.7,-2.6,8.2,.8},{-3.6,-.9,1,.7},{-6.3,0,.4,.8},{-4.6,-.1,.35,.5},{7.9,-1.4,1.6,.9},{8.1,-2.4,3.5,1},{8.9,-3,4.9,.8},{7.6,-.3,-1.4,.8},{8.3,.5,-3.2,.8},{-8.2,.3,-2.6,.5},{-3.2,.2,-7.2,.7},{-1,.2,-7.9,.7},{6.9,.2,-6.4,.7},{-5,-2.6,2.7,.6},{-6.2,-2.8,4,.6},{7,-2.8,2.6,.6}};
 for(int i=0;i<23;i++)B[nB++]=(Bo){bl[i][0],bl[i][1],bl[i][2],bl[i][3],i<2?1:.8,i+1};
 float fy=ground(FX,FZ);for(int i=0;i<9;i++){float a=i*.698+R(-.1,.1);B[nB++]=(Bo){FX+cosf(a)*.86f,fy+.08f,FZ+sinf(a)*.86f,R(.2,.29),.85,i+300};}
 float sp[][3]={{.6,8.6,.66},{0,7,.7},{-.7,5.5,.63},{-1.2,4,.72},{-1.8,2.65,.66}};for(int i=0;i<5;i++)P[nP++]=(St){sp[i][0],WATER+.17,sp[i][1],sp[i][2]};
 float pp[][3]={{-3,-1.1,.62},{-3.8,-2.35,.68},{-5.1,-2.95,.6},{-6.5,-3.6,.66},{-7.6,-4.6,.6}};for(int i=0;i<5;i++)P[nP++]=(St){pp[i][0],ground(pp[i][0],pp[i][1])+.13,pp[i][1],pp[i][2]};
 for(int i=0;i<150;i++){float x=R(-7,9.6),z=R(1,9.6);if(pool(x,z)<-.2)B[nB++]=(Bo){x,-5.62+(vn(x*.5,0,z*.5)-.5)*.3,z,R(.13,.46),R(.6,.85),i+40};}
 for(int i=0;i<60;i++){float a=R(0,6.283),r=R(2,8.4),x=cosf(a)*r,z=sinf(a)*r;if((i&1)||x+z>1.2||x+z<-11||hypotf(x+5,z+5)<1.7)continue;float q=caveq(x,z);L[nL++]=(Sl){x,9.3*sqrtf(fmaxf(0,1-q*q))+.3,z,R(.8,2.5),R(.18,.42)};}
 for(float t=-7.4;t<7.6;t+=.62){float s=R(.1,.8),x=(s+t)*.707,z=(s-t)*.707,q=caveq(x,z);L[nL++]=(Sl){x,9.3*sqrtf(fmaxf(0,1-q*q))+.5,z,R(.9,2.1),R(.2,.42)};}
 g=malloc(sizeof(float)*NX*NY*NZ);id=malloc(sizeof(int)*NX*NY*NZ);memset(id,255,sizeof(int)*NX*NY*NZ);
 #pragma omp parallel for schedule(dynamic,2)
 for(int k=0;k<NZ;k++)for(int j=0;j<NY;j++)for(int i=0;i<NX;i++)g[I3(i,j,k)]=rock(O[0]+i*H,O[1]+j*H,O[2]+k*H,1);
 {/* 浮いた欠片を除去：最大の塊だけ残す */int n=NX*NY*NZ,*q=malloc(4*n),best=0,bc=0,c=0;int*lb=calloc(n,4);int off[6]={1,-1,NX,-NX,NX*NY,-NX*NY};
  for(int a=0;a<n;a++)if(g[a]<0&&!lb[a]){c++;int h=0,t=0;q[t++]=a;lb[a]=c;while(h<t){int u=q[h++];for(int o=0;o<6;o++){int w=u+off[o];if(w>=0&&w<n&&g[w]<0&&!lb[w]){lb[w]=c;q[t++]=w;}}}if(t<120)for(int u=0;u<t;u++)g[q[u]]=.03;}(void)best;(void)bc;free(q);free(lb);}
 if(getenv("WALK")){/* 歩ける床：頭上に余裕のある一番下の面 */FILE*w=fopen("walk.raw","wb");for(int k=0;k<200;k++)for(int i=0;i<200;i++){float x=-9.95+i*.1,z=-9.95+k*.1,h=99;float y=-6.6;while(y<11){while(y<11&&at(V(x,y,z))<=0)y+=.04;if(y>=11)break;float y0=y;while(y<11.6&&at(V(x,y,z))>0)y+=.04;if(y-y0>2.7){h=y0;break;}}short v=cl(h,-20,20)*1000;fwrite(&v,2,1,w);}fclose(w);return 0;}
 Q=malloc(sizeof(v3)*1500000);T=malloc(4*9000000);
 for(int k=0;k<NZ-1;k++)for(int j=0;j<NY-1;j++)for(int i=0;i<NX-1;i++){float v[8];int m=0;for(int c=0;c<8;c++){v[c]=g[I3(i+(c&1),j+(c>>1&1),k+(c>>2))];if(v[c]<0)m|=1<<c;}if(!m||m==255)continue;float x=0,y=0,z=0;int n=0;
  for(int a=0;a<8;a++)for(int b=0;b<3;b++)if(!(a>>b&1)){int e=a|1<<b;if((m>>a&1)!=(m>>e&1)){float f=v[a]/(v[a]-v[e]);x+=mx(a&1,e&1,f);y+=mx(a>>1&1,e>>1&1,f);z+=mx(a>>2,e>>2,f);n++;}}
  id[I3(i,j,k)]=nv;Q[nv++]=V(O[0]+(i+x/n)*H,O[1]+(j+y/n)*H,O[2]+(k+z/n)*H);}
 int sv[3]={1,NX,NX*NY};for(int k=1;k<NZ-1;k++)for(int j=1;j<NY-1;j++)for(int i=1;i<NX-1;i++){int c=I3(i,j,k),s0=g[c]<0;for(int a=0;a<3;a++){if(s0==(g[c+sv[a]]<0))continue;int u=sv[(a+1)%3],w=sv[(a+2)%3];uint32_t A=id[c],b=id[c-u],C=id[c-u-w],D=id[c-w];
   uint32_t f[6]={A,b,C,A,C,D},r[6]={A,C,b,A,D,C};memcpy(T+nt*3,s0?f:r,24);nt+=2;}}
 fprintf(stderr,"verts %d tris %d\n",nv,nt);
 Nn=calloc(nv,sizeof(v3));for(int i=0;i<nt;i++){uint32_t*t=T+i*3;v3 n=cr(sb(Q[t[1]],Q[t[0]]),sb(Q[t[2]],Q[t[0]]));for(int c=0;c<3;c++)Nn[t[c]]=ad(Nn[t[c]],n);}for(int i=0;i<nv;i++)Nn[i]=nm(Nn[i]);
 /* 灯り */
 float*MO=calloc(nv,4),*SL=calloc(nv,4);
 #pragma omp parallel for
 for(int i=0;i<nv;i++){v3 p=Q[i],n=Nn[i];float s=(p.x+p.z)*.7071,t=(p.x-p.z)*.7071,in=ss(1.3,.0,s)*ss(1.03,.97,caveq(p.x,p.z));
  float slab=ss(9.2,9.9,p.y)*ss(7.8,6,fabsf(t))*ss(.55,.8,n.y);
  float mn=fbm(p.x*.75+20,p.y*.75,p.z*.75),edge=fmaxf(ss(5.6,8.3,fmaxf(fabsf(p.x),fabsf(p.z))),p.y>4&&in<.5?.95:0);
  float up=n.y+(mn-.5)*1.7;
  float mo=ss(.3,.72,up)*edge*ss(.38,.6,vn(p.x*.9+4,p.y*.9,p.z*.9)+.16+.3*ss(5.5,9,fabsf(p.x)>fabsf(p.z)?fabsf(p.x):fabsf(p.z))*(p.y>4))*(1-slab*1.2);
  if(p.y<WATER+.25)mo=0; if(s>6.5&&p.z>9.3)mo*=.3; if(p.y>8&&fmaxf(-p.x,-p.z)>8.6&&n.y>.3)mo=fmaxf(mo,.95);
  for(int k=0;k<nP;k++)if(hypotf(p.x-P[k].x,p.z-P[k].z)<P[k].r*1.15&&fabsf(p.y-P[k].y)<.6)mo*=.1;
  mo*=ss(1.5,2.4,hypotf(p.x-FX,p.z-FZ));if(p.x>-1.2&&p.x<5.6&&p.z>-6.9&&p.z<-.1&&p.y<1)mo*=.15;
  mo=cl(mo,0,1);MO[i]=mo;SL[i]=slab;}
 for(int i=0;i<nv;i++)if(MO[i]>.02){v3 p=Q[i];float h=0;for(int o=0;o<2;o++){float k=o?3.6:1.7;int a=floorf(p.x*k),b=floorf(p.y*k),c=floorf(p.z*k);float f=9;for(int q=0;q<27;q++){int u=a+q%3-1,v=b+q/3%3-1,w=c+q/9-1;uint32_t e=hs(u,v,w+o*77);float X=u+F(e)-p.x*k,Y=v+F(e*16807u)-p.y*k,Z=w+F(e*48271u)-p.z*k;f=fminf(f,X*X+Y*Y+Z*Z);}h+=(o?.09:.17)*sqrtf(fmaxf(0,1-f*1.15));}
  Q[i]=ad(p,ml(Nn[i],ss(.15,.75,MO[i])*(.03+h)));}
 memset(Nn,0,sizeof(v3)*nv);for(int i=0;i<nt;i++){uint32_t*t=T+i*3;v3 n=cr(sb(Q[t[1]],Q[t[0]]),sb(Q[t[2]],Q[t[0]]));for(int c=0;c<3;c++)Nn[t[c]]=ad(Nn[t[c]],n);}for(int i=0;i<nv;i++)Nn[i]=nm(Nn[i]);
 typedef struct{v3 p;float i,r;}Lm;Lm W[40],C[4];int nW=0;
 float ky=floorAt(6.7,-2.9,3);W[nW++]=(Lm){V(FX,fy+1.05,FZ),78,.42};W[nW++]=(Lm){V(6.7,ky+2.75,-2.9),36,.3};
 printf("{\"lamps\":[[%.3f,%.3f,%.3f],[6.7,%.3f,-2.9",FX,fy,FZ,ky);
 C[0]=(Lm){V(-8.1,3.4,-6.2),26,.7};C[1]=(Lm){V(-6.3,2.6,-8.1),18,.7};int nC=2;
 nr=nv;nrt=nt;{FILE*p=fopen("props.raw","rb");if(p){int h[2];if(fread(h,4,2,p)!=2)return 1;if(!fread(Q+nv,12,h[0],p))return 1;Nn=realloc(Nn,sizeof(v3)*(nv+h[0]));if(!fread(Nn+nv,12,h[0],p))return 1;if(!fread(T+nt*3,12,h[1],p))return 1;Oc=malloc(h[1]);if(!fread(Oc,1,h[1],p))return 1;for(int i=nt*3;i<(nt+h[1])*3;i++)T[i]+=nv;nv+=h[0];nt+=h[1];fclose(p);}}
 TT=T;{int n=0;bi=malloc(4*(nt-nrt+1));cen=malloc(12*(size_t)nt);for(int i=nrt;i<nt;i++)if(Oc[i-nrt]){bi[n++]=i;for(int c=0;c<3;c++)cen[i*3+c]=((&Q[T[i*3]].x)[c]+(&Q[T[i*3+1]].x)[c]+(&Q[T[i*3+2]].x)[c])/3;}bn=malloc(sizeof(Nd)*(2*n+2));nn_=1;build(0,0,n);tb_=malloc(sizeof(Tri)*n);for(int i=0;i<n;i++){uint32_t*t=T+bi[i]*3;tb_[i]=(Tri){Q[t[0]],sb(Q[t[1]],Q[t[0]]),sb(Q[t[2]],Q[t[0]])};}}
 float*E=calloc(nv*4,4),*Dv=calloc(nv*4,4);
 #define NR 80
 int*hit=malloc(sizeof(int)*(size_t)nv*NR);float*sky=calloc(nv,4),*ao=calloc(nv,4);
 v3 sun=nm(V(6,24,15)),rim=nm(V(-13,13,-3)),rim2=nm(V(3,12,-14));
 #pragma omp parallel for schedule(dynamic,500)
 for(int i=0;i<nv;i++){uint32_t s=i*2654435761u+7;
  #define RR (s=s*1664525u+1013904223u,F((s>>7)))
  v3 n=Nn[i],o=ad(Q[i],ml(n,i<nr?.1f:.05f)),ob=ad(Q[i],ml(n,i<nr?.02f:.004f));float w=0,c=0,sk=0;
  for(int l=0;l<nW+nC;l++){Lm*m=l<nW?W+l:C+l-nW;int ns=12;float e=0;v3 dv=sb(m->p,o);if(dt(dv,dv)>20*20)continue;for(int k=0;k<ns;k++){v3 q=ad(m->p,ml(V(RR-.5f,RR-.5f,RR-.5f),2*m->r)),d=sb(q,o);float r=sqrtf(dt(d,d));d=ml(d,1/r);float cs=dt(n,d);if(cs<=0)continue;if(bvh(ob,d,r-.25f,1,0)>=0)continue;if(tr(o,d,r-.3f)<0)e+=cs*m->i/(r*r+.25f);}
   if(l<nW)w+=e/ns;else c+=e/ns;}
  v3 S[3]={sun,rim,rim2};float si[3]={1.15,1.5,.9};for(int l=0;l<3;l++)for(int k=0;k<5;k++){v3 d=nm(ad(S[l],ml(V(RR-.5f,RR-.5f,RR-.5f),.16f)));float cs=dt(n,d);if(cs>0&&tr(o,d,40)<0&&bvh(ob,d,40,1,0)<0)sk+=cs*si[l]/5;}
  v3 t=nm(fabsf(n.y)<.9f?cr(n,V(0,1,0)):cr(n,V(1,0,0))),bt=cr(n,t);float A=0;
  for(int k=0;k<NR;k++){float u=(k+RR)/NR,ph=(k*.618034f+RR*.1f)*6.2831853f,r=sqrtf(u);v3 d=nm(ad(ad(ml(t,r*cosf(ph)),ml(bt,r*sinf(ph))),ml(n,sqrtf(1-u))));
   float T0=tr(o,d,40);int h=-1,tq=-1;float T1=bvh(ob,d,T0>=0?T0:40,0,&tq);if(T1>=0){A+=1-cl(T1/(i<nr?1.6f:1.0f),0,1);h=T[tq*3];}else if(T0>=0){A+=1-cl(T0/2.2f,0,1);v3 p=ad(o,ml(d,T0));int x=(p.x-O[0])/H,y=(p.y-O[1])/H,z=(p.z-O[2])/H;for(int q=0;q<27&&h<0;q++){int e=I3(x+(q%3+1)%3-1,y+(q/3%3+1)%3-1,z+(q/9+1)%3-1);if(e>=0&&e<NX*NY*NZ)h=id[e];}}
   else sk+=(d.y>0?.35f+.75f*d.y:.12f)/NR;hit[(size_t)i*NR+k]=h;}
  ao[i]=1-A/NR;Dv[i*4]=w;Dv[i*4+1]=sk;Dv[i*4+2]=c;}
 memcpy(E,Dv,16*(size_t)nv);float al[3]={.42,.16,.4};
 for(int b2=0;b2<3;b2++){float*N2=calloc(nv*4,4);
  #pragma omp parallel for
  for(int i=0;i<nv;i++){float q[3]={0};for(int k=0;k<NR;k++){int h=hit[(size_t)i*NR+k];if(h>=0)for(int c=0;c<3;c++)q[c]+=fminf(E[h*4+c],16);}for(int c=0;c<3;c++)N2[i*4+c]=q[c]/NR*al[c];}
  for(int it=0;it<3;it++){float*S=calloc(nv*4,4);for(int i=0;i<nt;i++)for(int c=0;c<3;c++){int a1=T[i*3+c],b1=T[i*3+(c+1)%3];for(int q=0;q<3;q++){S[a1*4+q]+=N2[b1*4+q];S[b1*4+q]+=N2[a1*4+q];}S[a1*4+3]++;S[b1*4+3]++;}for(int i=0;i<nv;i++)if(S[i*4+3]>0)for(int q=0;q<3;q++)N2[i*4+q]=.35*N2[i*4+q]+.65*S[i*4+q]/S[i*4+3];free(S);}
  for(int i=0;i<nv*4;i++)E[i]=Dv[i]+N2[i];free(N2);}
 /* 直接光の粒も軽くならす */
 {float*S=calloc(nv*4,4);for(int i=0;i<nt;i++)for(int c=0;c<3;c++){int a1=T[i*3+c],b1=T[i*3+(c+1)%3];for(int q=0;q<3;q++){S[a1*4+q]+=E[b1*4+q];S[b1*4+q]+=E[a1*4+q];}S[a1*4+3]++;S[b1*4+3]++;}for(int i=0;i<nv;i++)if(S[i*4+3]>0)for(int q=0;q<3;q++)E[i*4+q]=.6*E[i*4+q]+.4*S[i*4+q]/S[i*4+3];}
 float M[3]={40,5,14};
 {FILE*p=fopen("props.lit","wb");for(int i=nr;i<nv;i++){uint8_t b[4];for(int c=0;c<3;c++)b[c]=sqrtf(cl(E[i*4+c]/M[c],0,1))*255;b[3]=cl(ao[i],0,1)*255;fwrite(b,1,4,p);}fclose(p);}nv=nr;nt=nrt;
 FILE*f=fopen("rock.bin","wb");uint16_t*qp=malloc(nv*6);int8_t*qn=malloc(nv*4);uint8_t*qb=malloc(nv*4),*qm=malloc(nv*4);
 #pragma omp parallel for
 for(int i=0;i<nv;i++){v3 p=Q[i],n=Nn[i];float s=(p.x+p.z)*.7071,t=(p.x-p.z)*.7071;
  float in=ss(1.3,.0,s)*ss(1.03,.97,caveq(p.x,p.z))*ss(-.0,.12,.6-(p.y-topH(t)+1.6))*(p.y>-1.2?1:0);
  if(s<-7&&fmaxf(fabsf(p.x),fabsf(p.z))<9.25&&p.y<8)in=1;
  float slab=SL[i],mo=MO[i],curv=(at(ad(p,ml(n,.45)))/.45f);
  mo=cl(mo,0,1);float wet=fmaxf(slab,fmaxf(ss(WATER+1.1,WATER+.1,p.y),ss(.62,.4,vn(p.x*.35,p.y*.2,p.z*.35+7))*.8*(1-in)));if(in>.5&&s<-8)wet=.9;
  for(int k=5;k<nP;k++)if(hypotf(p.x-P[k].x,p.z-P[k].z)<P[k].r*1.1&&n.y>.6)wet=1,in=.0;
  qp[i*3]=(p.x+11)/22*65535;qp[i*3+1]=(p.y+11)/24*65535;qp[i*3+2]=(p.z+11)/22*65535;qn[i*4]=n.x*127;qn[i*4+1]=n.y*127;qn[i*4+2]=n.z*127;qn[i*4+3]=0;
  for(int c=0;c<3;c++)qb[i*4+c]=sqrtf(cl(E[i*4+c]/M[c],0,1))*255;qb[i*4+3]=cl(ao[i],0,1)*255;
  qm[i*4]=mo*255;qm[i*4+1]=in*255;qm[i*4+2]=cl(wet,0,1)*255;qm[i*4+3]=cl(curv*.8,0,1)*255;}
 /* 水面での岸までの距離 */
 uint8_t*sh=malloc(256*256);for(int j=0;j<256;j++)for(int i=0;i<256;i++)sh[i+j*256]=cl(at(V(-10+20*(i+.5)/256,WATER,-10+20*(j+.5)/256))/3,0,1)*255;
 fwrite(T,4,nt*3,f);fwrite(qp,6,nv,f);if(nv&1){uint16_t z=0;fwrite(&z,2,1,f);}fwrite(qn,4,nv,f);fwrite(qb,4,nv,f);fwrite(qm,4,nv,f);fwrite(sh,1,65536,f);fclose(f);
 printf("]],\"nv\":%d,\"ni\":%d,\"max\":[40,5,14]}\n",nv,nt*3);}
