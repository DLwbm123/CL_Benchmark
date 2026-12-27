// Orthographic mesh rasterizer with interpolated normals and local ambient occlusion.
// No modification of geometry. All methods use the same camera and view volume.
#include <cmath>
#include <algorithm>
#include <cstdint>
using namespace std;
static inline float sat(float x){return min(1.f,max(x,0.f));}
struct P3 {float x,y,z;};
extern "C" void draw(int L,int N,int classid,const P3 *p,const P3 *n,const int *f,float *depth,P3 *g,int *id){
 for(int j=0;j<N;j++){
  int ia=f[3*j],ib=f[3*j+1],ic=f[3*j+2];P3 a=p[ia],b=p[ib],c=p[ic];
  int x0=max(0,(int)ceilf(min(a.x,min(b.x,c.x)))),x1=min(L-1,(int)floorf(max(a.x,max(b.x,c.x))));
  int y0=max(0,(int)ceilf(min(a.y,min(b.y,c.y)))),y1=min(L-1,(int)floorf(max(a.y,max(b.y,c.y))));
  if(x1<x0||y1<y0)continue;
  float u=b.x-a.x,v=b.y-a.y,r=c.x-a.x,s=c.y-a.y;
  float det=u*s-v*r;if(abs(det)<1.e-8f)continue;
  float inv=1.f/det;
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
   float dx=x-a.x,dy=y-a.y,bb=(dx*s-r*dy)*inv,cc=(u*dy-dx*v)*inv,aa=1.f-bb-cc;
   if(min(aa,min(bb,cc))<-.00002f)continue;
   int i=y*L+x;
   float z=a.z*aa+b.z*bb+c.z*cc;
   if(z<depth[i])continue;
   depth[i]=z;id[i]=classid;
   float nx=n[ia].x*aa+n[ib].x*bb+n[ic].x*cc,ny=n[ia].y*aa+n[ib].y*bb+n[ic].y*cc,nz=n[ia].z*aa+n[ib].z*bb+n[ic].z*cc;
   float len=1.f/sqrtf(nx*nx+ny*ny+nz*nz+1.e-15f);
   g[i]={nx*len,ny*len,nz*len};
  }
 }
}
extern "C" void light(int L,float scale,int samples,const float *depth,const P3 *n,const int *id,const float *color,unsigned char *out){
 float vx[128],vy[128];
 for(int s=0;s<samples;s++){
  float r=(s+.47f)/samples;
  float h=(.65f+15*r*r)*scale;
  vx[s]=h*cosf(2.399963f*s);vy[s]=h*sinf(2.399963f*s);
 }
 for(int y=0;y<L;y++)for(int x=0;x<L;x++){
  int i=y*L+x;
  if(!id[i]){for(int c=0;c<3;c++)out[3*i+c]=255;continue;}
  float z=depth[i];P3 v=n[i];float o=0;
  for(int q=0;q<samples;q++){
   int x2=x+(int)roundf(vx[q]),y2=y+(int)roundf(vy[q]);
   if(x2<0||x2>=L||y2<0||y2>=L)continue;
   int p=y2*L+x2;if(!id[p])continue;
   float dz=depth[p]-z,dx=(x2-x)/scale,dy=(y2-y)/scale;
   float d=sqrtf(dx*dx+dy*dy+dz*dz+1.e-10f);
   o+=sat((v.x*dx+v.y*dy+v.z*dz)/d-.12f)*sat(1.f-d/27.f);
  }
  float ao=1.f-.62f*sat(3.6f*o/samples);
  float key=sat(-.45f*v.x-.55f*v.y+.7f*v.z);
  float fill=sat(.76f*v.x+.20f*v.y+.62f*v.z);
  float rim=sat(.55f*v.x-.72f*v.y-.4f*v.z);
  float diff=(.475f+.515f*key+.125f*fill+.19f*rim)*ao;
  float spec=ao*(.12f*powf(sat(-.239f*v.x-.294f*v.y+.925f*v.z),25.f)+.053f*key*key);
  for(int c=0;c<3;c++){
   float m=color[(id[i]-1)*3+c];
   float glow=diff*m+spec*(255.f-.36f*m);
   out[3*i+c]=(unsigned char)min(255.f,max(0.f,glow+.5f));
  }
 }
}
