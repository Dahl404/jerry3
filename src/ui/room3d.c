/* Jerry-3 UI — braille 3D room + low-poly floating hands.
   Face is flat particles drawn OVER this room with transparency:
   only ink cells are stamped, room shows through/around features.
   Baked lamp diffuse/AO/shadow-ray lightmaps, braille 2x4 subpixels.
   JERRY3_ROOM=0 disables (plain face + oval fade). */
#define _XOPEN_SOURCE_EXTENDED 1 /* mvaddnwstr wide-char prototypes */
#include "room3d.h"
#include "room_gpu.h"
#include "btext.h"
#include "ui.h"
#include "theme.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <wchar.h>
typedef struct { float x,y,z; } v3;
static v3 V(float x,float y,float z){ v3 v={x,y,z}; return v; }
static v3 vadd(v3 a,v3 b){ return V(a.x+b.x,a.y+b.y,a.z+b.z); }
static v3 vsub(v3 a,v3 b){ return V(a.x-b.x,a.y-b.y,a.z-b.z); }
static v3 vmul(v3 a,float s){ return V(a.x*s,a.y*s,a.z*s); }
static float vdot(v3 a,v3 b){ return a.x*b.x+a.y*b.y+a.z*b.z; }
static v3 vcross(v3 a,v3 b){ return V(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x); }
static float vlen(v3 a){ return sqrtf(vdot(a,a)); }
static v3 vnorm(v3 a){ float l=vlen(a); return l>1e-6f?vmul(a,1/l):V(0,1,0); }

/* materials: hue family index into palette */
enum { M_WALL,M_FLOOR,M_CEIL,M_WOOD,M_BOOK1,M_BOOK2,M_SCREEN,M_PAPER,M_SKIN,M_DARK,M_RUG,M_LAMP,M_GLOW,M_CABINET,M_KEY,
       M_BOARD,M_INK,M_RED,M_COUNT };
/* Structural albedos kept low: the left wall/floor face the
   lamp head-on and saturated to a solid white braille field
   at the old values (wall best 0.65-0.78, every bit on).
   M_BOARD = the wall todo board surface (dark slate), M_INK =
   chalk ink on it, M_RED = red marker (done items, strike). */
static const float MAT_ALBEDO[M_COUNT]={0.46,0.40,0.36,0.50,0.48,0.44,0.90,0.44,0.92,0.34,0.38,1.2,1.2,0.52,0.50,0.08,1.0,1.0};
/* palette: 13 families x 12 brightness, pairs 96..251.
   Disjoint from theme (1..31) and face ramps (32..95): the old
   base-60 palette overwrote face ink pairs every frame, which is
   why the eyes came out skin-coloured. */
#define ROOM_PAIR_BASE 96
/* ncurses' classic colour-pair space is 8 bits: COLOR_PAIR(n) wraps
   at 256 and init_pair fails above it, so the room palette has to fit
   between the face ramp (32..95) and 255. 18 materials x 8 levels =
   144 pairs, 96..239. */
#define ROOM_LEVELS 8
static int palette_sleeping=-1;
static void init_palette(int sleeping){
    /* Once per state change, NOT every frame: 144 init_pair/frame
       churns ncurses pair allocation at render rate on a device
       already holding the model -- prime OOM suspect. */
    if(palette_sleeping==sleeping) return;
    _Static_assert(ROOM_PAIR_BASE+M_COUNT*ROOM_LEVELS<=256,
                   "room palette exceeds the 256-pair ncurses space");
    if(COLORS<256||COLOR_PAIRS<=ROOM_PAIR_BASE+M_COUNT*ROOM_LEVELS) return;
    palette_sleeping=sleeping;
    /* rgb cube coords 0..5 per family at full bright */
    static const int fam[M_COUNT][3]={
        {0,2,2},{0,2,2},{0,2,2},{2,2,1},{3,1,1},{0,3,4},
        {0,5,2},{5,5,4},{5,3,2},{2,2,2},{0,2,2},{3,5,4},{2,5,5},{1,3,1},{2,3,2},
        {2,2,2},{4,5,5},{5,0,0}};
    for(int f=0;f<M_COUNT;f++)for(int i=0;i<ROOM_LEVELS;i++){
        float v=(i+1)/(float)ROOM_LEVELS; v=powf(v,0.75f); v*=sleeping?0.45f:0.82f;
        int r=(int)lroundf(fam[f][0]*v),g=(int)lroundf(fam[f][1]*v),b=(int)lroundf(fam[f][2]*v);
        init_pair(ROOM_PAIR_BASE+f*ROOM_LEVELS+i,16+36*r+6*g+b,-1);
    }
}

/* Room box. The back wall runs far to the right so the wall todo
   board and the computer fit beside Jerry; the left wall corner
   and the shelf stay where they were. */
#define RM_XL (-4.7f)
#define RM_XR ( 9.6f)
#define RM_YB (-3.0f)
#define RM_YT ( 4.6f)

/* framebuffer at braille subpixel res: SW=2*RW, SH=4*RH */
static int RW,RH,SW,SH,OX,OY;
static float *fb_depth,*fb_bright;
static unsigned char *fb_mat;
static float FOCAL; /* in subpixels x */
/* GPU path: tri() captures projected soup instead of rasterizing;
   room_gpu.c rasterizes it on Adreno Vulkan compute (TTT is
   sleep-only, GPU free by day). CPU rasterizer is the fallback. */
static room_tri_t *soup_cur; static int soup_n, soup_cap, soup_overflow;
static int CAPTURE_SOUP;
static v3 LAMP; static int SLEEPING;
static void fb_clear(void){
    for(int i=0;i<SW*SH;i++){ fb_depth[i]=1e9f; fb_bright[i]=0; fb_mat[i]=255; }
}
/* occluder AABBs for shadow rays */
typedef struct { v3 lo,hi; } aabb;
static aabb OCC[24]; static int NOCC;
static int ray_hit_aabb(v3 o,v3 d,float tmax,aabb b){
    float t0=0,t1=tmax;
    float ov[3]={o.x,o.y,o.z},dv[3]={d.x,d.y,d.z};
    float lov[3]={b.lo.x,b.lo.y,b.lo.z},hiv[3]={b.hi.x,b.hi.y,b.hi.z};
    for(int i=0;i<3;i++){
        if(fabsf(dv[i])<1e-8f){ if(ov[i]<lov[i]||ov[i]>hiv[i])return 0; }
        else{ float ta=(lov[i]-ov[i])/dv[i],tb=(hiv[i]-ov[i])/dv[i];
            if(ta>tb){float t=ta;ta=tb;tb=t;}
            if(ta>t0)t0=ta; if(tb<t1)t1=tb; if(t0>t1)return 0; }
    }
    return 1;
}
/* baked lighting at a vertex: lamp diffuse+atten+shadow ray+AO */
static float light_at(v3 p,v3 n,int mat){
    if(mat==M_GLOW) return 1.0f; /* memory book glow, even asleep */
    if(mat==M_LAMP) return SLEEPING?0.25f:1.0f;
    /* The CRT glass is a dim phosphor field, not a lit surface: the
       terminal text is drawn on it as bright dots (btext), so the
       field has to stay well below the text brightness. */
    if(mat==M_SCREEN) return SLEEPING?0.03f:0.06f;
    v3 to=vsub(LAMP,p); float dist=vlen(to); v3 dir=vmul(to,1/dist);
    float diff=vdot(n,dir); if(diff<0)diff=0;
    float atten=20.0f/(dist*dist+6.0f); if(atten>0.80f)atten=0.80f;
    float shadow=1.0f;
    v3 o=vadd(p,vmul(n,0.03f));
    for(int i=0;i<NOCC;i++) if(ray_hit_aabb(o,dir,dist-0.15f,OCC[i])){ shadow=0.52f; break; }
    /* AO: corners/edges of room darker */
    float ao=1.0f;
    float cx=fminf(p.x-RM_XL,RM_XR-p.x), cy=fminf(p.y-RM_YB,RM_YT-p.y);
    if(cx<1.2f)ao*=0.82f+0.18f*(cx/1.2f);
    if(cy<1.0f)ao*=0.84f+0.16f*(cy/1.0f);
    float amb=SLEEPING?0.08f:0.42f;
    float v=(amb+diff*atten*shadow*(SLEEPING?0.25f:1.0f))*ao*MAT_ALBEDO[mat];
    /* soft knee: surfaces facing the lamp (left wall, floor
       under it) compress instead of clipping to a solid field;
       emissive screen/lamp/glow returned above, unaffected */
    if(v>0.55f)v=0.55f+(v-0.55f)*0.25f;
    /* the green CRT is an emissive panel: the cabinet around it
       (housing, shelf, keys) catches a soft phosphor spill so the
       console reads against the wall instead of fading into it */
    if(mat==M_CABINET||mat==M_KEY){
        float front=-n.z;
        if(front>0.30f && mat==M_CABINET) v+=0.16f*(front-0.30f)/0.70f;
        float up=n.y;
        if(up>0.30f && p.x>1.1f && p.z>10.2f && p.z<13.7f) v+=0.16f*up;
    }
    if(mat==M_SKIN){ float fl=SLEEPING?0.45f:0.58f; if(v<fl)v=fl; }
    if(v>1)v=1; return v;
}

typedef struct { v3 p; float b; } vert;
static void tri(vert a,vert b,vert c,int mat){
    /* project: subpixel coords, y aspect: cell is ~1:2 w:h, subpixel 2x4
       => subpixel aspect ~ (1/2):(2/4)=1:1 square. good. */
    float xs[3],ys[3],zs[3],bs[3];
    vert vs[3]={a,b,c};
    for(int i=0;i<3;i++){
        if(vs[i].p.z<1.2f) return;
        xs[i]=SW/2.0f + vs[i].p.x*FOCAL/vs[i].p.z;
        ys[i]=SH/2.0f - vs[i].p.y*FOCAL/vs[i].p.z;
        zs[i]=vs[i].p.z; bs[i]=vs[i].b;
    }
    float area=(xs[1]-xs[0])*(ys[2]-ys[0])-(ys[1]-ys[0])*(xs[2]-xs[0]);
    if(fabsf(area)<0.01f) return;
    if(CAPTURE_SOUP){
        if(soup_n>=soup_cap){ soup_overflow=1; return; }
        room_tri_t *t=&soup_cur[soup_n++];
        for(int i=0;i<3;i++){
            float *v=i==0?t->a:i==1?t->b:t->c;
            v[0]=xs[i]; v[1]=ys[i]; v[2]=1.0f/zs[i]; v[3]=bs[i]/zs[i];
        }
        t->d[0]=(float)mat; t->d[1]=area; t->d[2]=t->d[3]=0;
        return;
    }
    int x0=(int)floorf(fminf(xs[0],fminf(xs[1],xs[2]))),x1=(int)ceilf(fmaxf(xs[0],fmaxf(xs[1],xs[2])));
    int y0=(int)floorf(fminf(ys[0],fminf(ys[1],ys[2]))),y1=(int)ceilf(fmaxf(ys[0],fmaxf(ys[1],ys[2])));
    if(x0<0)x0=0; if(y0<0)y0=0; if(x1>=SW)x1=SW-1; if(y1>=SH)y1=SH-1;
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
        float px=x+0.5f,py=y+0.5f;
        float w0=((xs[1]-px)*(ys[2]-py)-(ys[1]-py)*(xs[2]-px))/area;
        float w1=((xs[2]-px)*(ys[0]-py)-(ys[2]-py)*(xs[0]-px))/area;
        float w2=1-w0-w1;
        if(w0<-0.001f||w1<-0.001f||w2<-0.001f) continue;
        float iz=w0/zs[0]+w1/zs[1]+w2/zs[2];
        float z=1.0f/iz;
        int idx=y*SW+x;
        if(z<fb_depth[idx]){
            fb_depth[idx]=z; fb_mat[idx]=(unsigned char)mat;
            fb_bright[idx]=(w0*bs[0]/zs[0]+w1*bs[1]/zs[1]+w2*bs[2]/zs[2])*z;
        }
    }
}
static vert mkvert(v3 p,v3 n,int mat){ vert v; v.p=p; v.b=light_at(p,n,mat); return v; }
/* quad a-b-c-d (ccw), subdivided for baked light gradient */
static void quad_sub(v3 a,v3 b,v3 c,v3 d,int mat,int sub){
    v3 n=vnorm(vcross(vsub(b,a),vsub(d,a)));
    /* face camera-ish: if normal points away from camera flip lighting normal */
    v3 mid=vmul(vadd(vadd(a,b),vadd(c,d)),0.25f);
    if(vdot(n,vmul(mid,-1))<0) n=vmul(n,-1);
    for(int i=0;i<sub;i++)for(int j=0;j<sub;j++){
        float u0=(float)i/sub,u1=(float)(i+1)/sub,v0=(float)j/sub,v1=(float)(j+1)/sub;
        v3 p00=vadd(vadd(vmul(a,(1-u0)*(1-v0)),vmul(b,u0*(1-v0))),vadd(vmul(c,u0*v0),vmul(d,(1-u0)*v0)));
        v3 p10=vadd(vadd(vmul(a,(1-u1)*(1-v0)),vmul(b,u1*(1-v0))),vadd(vmul(c,u1*v0),vmul(d,(1-u1)*v0)));
        v3 p11=vadd(vadd(vmul(a,(1-u1)*(1-v1)),vmul(b,u1*(1-v1))),vadd(vmul(c,u1*v1),vmul(d,(1-u1)*v1)));
        v3 p01=vadd(vadd(vmul(a,(1-u0)*(1-v1)),vmul(b,u0*(1-v1))),vadd(vmul(c,u0*v1),vmul(d,(1-u0)*v1)));
        tri(mkvert(p00,n,mat),mkvert(p10,n,mat),mkvert(p11,n,mat),mat);
        tri(mkvert(p00,n,mat),mkvert(p11,n,mat),mkvert(p01,n,mat),mat);
    }
}
static void quad(v3 a,v3 b,v3 c,v3 d,int mat){ quad_sub(a,b,c,d,mat,1); }
/* axis-aligned box, all faces */
static void box3d(float x0,float y0,float z0,float x1,float y1,float z1,int mat){
    quad(V(x0,y0,z0),V(x1,y0,z0),V(x1,y1,z0),V(x0,y1,z0),mat); /* front */
    quad(V(x0,y1,z0),V(x1,y1,z0),V(x1,y1,z1),V(x0,y1,z1),mat); /* top */
    quad(V(x0,y0,z0),V(x1,y0,z0),V(x1,y0,z1),V(x0,y0,z1),mat); /* bottom */
    quad(V(x0,y0,z0),V(x0,y0,z1),V(x0,y1,z1),V(x0,y1,z0),mat); /* left */
    quad(V(x1,y0,z0),V(x1,y0,z1),V(x1,y1,z1),V(x1,y1,z0),mat); /* right */
    quad(V(x0,y0,z1),V(x1,y0,z1),V(x1,y1,z1),V(x0,y1,z1),mat); /* back */
}
/* oriented tapered segment (finger bone): box prism p0->p1 */
static void segment(v3 p0,v3 p1,float w0,float w1,float t0,float t1,v3 side,int mat){
    v3 dir=vnorm(vsub(p1,p0));
    v3 s=vnorm(vsub(side,vmul(dir,vdot(side,dir))));
    v3 n=vcross(dir,s);
    v3 c[8];
    c[0]=vadd(p0,vadd(vmul(s,-w0),vmul(n,-t0)));
    c[1]=vadd(p0,vadd(vmul(s, w0),vmul(n,-t0)));
    c[2]=vadd(p0,vadd(vmul(s, w0),vmul(n, t0)));
    c[3]=vadd(p0,vadd(vmul(s,-w0),vmul(n, t0)));
    c[4]=vadd(p1,vadd(vmul(s,-w1),vmul(n,-t1)));
    c[5]=vadd(p1,vadd(vmul(s, w1),vmul(n,-t1)));
    c[6]=vadd(p1,vadd(vmul(s, w1),vmul(n, t1)));
    c[7]=vadd(p1,vadd(vmul(s,-w1),vmul(n, t1)));
    int faces[6][4]={{0,1,5,4},{3,2,6,7},{0,3,7,4},{1,2,6,5},{4,5,6,7},{0,1,2,3}};
    for(int f=0;f<6;f++){
        v3 a=c[faces[f][0]],b=c[faces[f][1]],cc=c[faces[f][2]],d=c[faces[f][3]];
        v3 nn=vnorm(vcross(vsub(b,a),vsub(d,a)));
        tri(mkvert(a,nn,mat),mkvert(b,nn,mat),mkvert(cc,nn,mat),mat);
        tri(mkvert(a,nn,mat),mkvert(cc,nn,mat),mkvert(d,nn,mat),mat);
    }
}
/* low-poly sphere (knuckle/lamp bulb) */
static void sphere(v3 c,float r,int mat){
    int NL=6,NS=8;
    for(int i=0;i<NL;i++)for(int j=0;j<NS;j++){
        float th0=i*3.14159f/NL,th1=(i+1)*3.14159f/NL;
        float ph0=j*6.28318f/NS,ph1=(j+1)*6.28318f/NS;
        v3 p[4];
        float ths[2]={th0,th1},phs[2]={ph0,ph1};
        int k=0;
        for(int a=0;a<2;a++)for(int b=0;b<2;b++){
            v3 d=V(sinf(ths[a])*cosf(phs[b]),cosf(ths[a]),sinf(ths[a])*sinf(phs[b]));
            p[k++]=vadd(c,vmul(d,r));
        }
        /* p: (0,0)(0,1)(1,0)(1,1) */
        v3 n0=vnorm(vsub(p[0],c)),n1=vnorm(vsub(p[1],c)),n2=vnorm(vsub(p[2],c)),n3=vnorm(vsub(p[3],c));
        tri(mkvert(p[0],n0,mat),mkvert(p[2],n2,mat),mkvert(p[3],n3,mat),mat);
        tri(mkvert(p[0],n0,mat),mkvert(p[3],n3,mat),mkvert(p[1],n1,mat),mat);
    }
}

static int STATE; /*0 idle 1 talking 2 terminal 3 queued 4 sleeping/
                     learning 5 loading 6 recalling
                     7 reading input 8 thinking (both front)*/
static int QUEUED_N;
static int ACTIVITY;      /* UI_ROOM_ACT_* bits */
static float PROGRESS;    /* consolidation 0..1 or <0 */
static double T;
/* project a room-world point to terminal cells (for particles) */
static void proj_cell(v3 p,float *cx,float *cy){
    *cx=RW/2.0f + p.x*FOCAL/(2.0f*p.z);
    *cy=RH/2.0f - p.y*FOCAL/(4.0f*p.z);
}
/* The new book forming on the shelf while learning, and the book
   that glows while recalling, live in the gap the shelf books
   already skip (b==5). Shelf geometry: x=-4.28+b*0.21, rows
   y=-0.4+s*1.05, z 12.95..13.25. */
#define NEW_BOOK_X (-4.28f+5*0.21f)
/* Workbench geometry, shared by the room render and the working
   IK targets: his wrists are pinned to the keyboard's key
   clusters in world space, fingers along the keyboard toward
   the screen, so the hands are actually ON the terminal
   keyboard -- not typing at the air in front of the desk. */
#define KB_X0 1.42f
#define KB_X1 4.43f
#define KB_KEY_Y (-1.72f)      /* key tops on the slanted shelf */
#define KB_Z0 10.95f           /* shelf front edge */
#define KB_Z1 11.80f           /* shelf back edge, under the panel */
#define KB_WRIST_LX 2.10f      /* left key cluster centre */
#define KB_WRIST_RX 3.60f      /* right key cluster centre */
#define TERM_CX 2.79f          /* CRT screen centre x */
/* Monitor screen quad (the glass): terminal output is drawn on this
   rect in braille subpixel text (btext.c) on a FIXED character grid,
   so the screen keeps its place in the room at any terminal size and
   only the dot resolution changes when the user resizes. */
#define MON_X0 1.20f
#define MON_X1 4.38f
#define MON_Y0 (-1.02f)        /* bottom edge of the green glass */
#define MON_Y1 1.23f           /* top edge */
#define MON_Z  12.34f
/* Wall todo board (right of the computer, on the back wall). Same
   deal: fixed 13x8 character grid drawn in braille dots, so the list
   never reflows -- zooming the terminal only sharpens the glyphs. */
#define WB_X0 4.95f
#define WB_X1 8.93f
#define WB_Y0 (-1.49f)         /* bottom edge of the board surface */
#define WB_Y1 4.31f            /* top edge */
#define WB_Z  13.38f
static float learn_phase(void){
    if(PROGRESS>=0) return PROGRESS>1?1:PROGRESS;
    float ph=fmodf((float)T,7.0f)/7.0f; /* demo/no-progress cycle */
    return ph;
}
/* ---- hand mesh: palm + 4 fingers x3 + thumb x3, pose by curl ---- */
typedef enum { HP_OPEN,HP_TYPE,HP_HOLD,HP_REST } pose_t;
static void draw_hand3d(pose_t pose,v3 origin,v3 right,v3 up,v3 fwd,float scale,int mirror,float tap,float curl_override){
    /* local: x across palm (thumb side +x for right hand), y along fingers, z out of palm */
    float curl,spread;
    switch(pose){
        case HP_OPEN: curl=0.08f; spread=0.16f; break;
        case HP_TYPE: curl=0.55f; spread=0.05f; break;
        case HP_HOLD: curl=1.05f; spread=0.07f; break;
        default:      curl=0.14f; spread=0.025f; break; /* relaxed rest */
    }
    if(curl_override>=0) curl=curl_override;
    #define LP(x,y,z) vadd(origin,vadd(vadd(vmul(right,(mirror<0?-1:1)*(x)*scale),vmul(up,(y)*scale)),vmul(fwd,(z)*scale)))
    /* palm: tapered segment wrist->knuckles */
    segment(LP(0,0,0),LP(0,0.45f,0),0.24f*scale,0.34f*scale,0.13f*scale,0.11f*scale,right,M_SKIN);
    sphere(LP(0,0,0),0.25f*scale,M_SKIN); /* wrist */
    sphere(LP(0.20f,0.16f,0.03f),0.20f*scale,M_SKIN); /* thenar (thumb mound) */
    sphere(LP(-0.21f,0.20f,0),0.16f*scale,M_SKIN);    /* hypothenar */
    sphere(LP(0,0.42f,0.02f),0.24f*scale,M_SKIN);     /* knuckle pad */
    static const float fx[4]={-0.30f,-0.10f,0.10f,0.29f};
    static const float fl[4]={0.80f,0.94f,0.86f,0.64f}; /* finger lengths */
    for(int f=0;f<4;f++){
        float ang=spread*(f-1.5f);
        v3 dir=vadd(vmul(up,cosf(ang)),vmul(right,(mirror<0?-1:1)*sinf(ang)));
        v3 p=LP(fx[f],0.45f,0);
        /* natural cascade (pinky curls most) + per-finger typing tap */
        float c=curl*(0.82f+0.16f*f)+tap*sinf((float)T*11.0f+f*1.7f+(mirror<0?2.1f:0.0f));
        float segl[3]={0.42f,0.32f,0.26f};
        for(int s=0;s<3;s++){
            /* curl rotates dir toward -fwd (into palm) progressively */
            float ca=c*(s+1)*0.55f;
            v3 d=vnorm(vadd(vmul(dir,cosf(ca)),vmul(fwd,-sinf(ca))));
            v3 q=vadd(p,vmul(d,segl[s]*fl[f]*scale));
            float w=(0.068f-0.013f*s)*scale; /* gaps between fingers */
            segment(p,q,w,w*0.88f,w*0.92f,w*0.82f,right,M_SKIN);
            sphere(q,w*1.02f,M_SKIN);
            p=q;
        }
    }
    /* thumb: from palm side, angled */
    {
        v3 p=LP(0.30f,0.05f,0.06f);
        v3 dir=vnorm(vadd(vadd(vmul(up,0.55f),vmul(right,(mirror<0?-1:1)*0.78f)),vmul(fwd,0.38f)));
        float segl[3]={0.28f,0.22f,0.17f};
        for(int s=0;s<3;s++){
            float ca=curl*(s+1)*0.4f;
            v3 d=vnorm(vadd(vmul(dir,cosf(ca)),vmul(fwd,-sinf(ca))));
            v3 q=vadd(p,vmul(d,segl[s]*scale));
            float w=(0.080f-0.015f*s)*scale;
            segment(p,q,w,w*0.88f,w*0.95f,w*0.85f,up,M_SKIN);
            sphere(q,w*1.02f,M_SKIN);
            p=q;
        }
    }
    #undef LP
}
static void build_occluders(void){
    NOCC=0;
    OCC[NOCC++]=(aabb){V(0.94f,-3.0f,10.80f),V(4.60f,1.15f,13.32f)}; /* terminal cabinet */
    OCC[NOCC++]=(aabb){V(-4.45f,-0.55f,12.9f),V(-2.33f,2.74f,13.3f)}; /* shelf (actual geometry) */
    OCC[NOCC++]=(aabb){V(-4.3f,-3.0f,5.4f),V(-2.9f,-2.0f,6.9f)};  /* papers */
}
static void render_room(void){
    float XL=RM_XL,XR=RM_XR,YB=RM_YB,YT=RM_YT,Z0=5.2f,Z1=13.5f;
    /* interior surfaces subdivided for baked light/shadow/AO */
    quad_sub(V(XL,YB,Z1),V(XR,YB,Z1),V(XR,YT,Z1),V(XL,YT,Z1),M_WALL,18);   /* back */
    quad_sub(V(XL,YB,Z0),V(XL,YB,Z1),V(XL,YT,Z1),V(XL,YT,Z0),M_WALL,10);   /* left */
    quad_sub(V(XR,YB,Z1),V(XR,YB,Z0),V(XR,YT,Z0),V(XR,YT,Z1),M_WALL,10);   /* right */
    quad_sub(V(XL,YB,Z0),V(XR,YB,Z0),V(XR,YB,Z1),V(XL,YB,Z1),M_FLOOR,14);  /* floor */
    quad_sub(V(XL,YT,Z1),V(XR,YT,Z1),V(XR,YT,Z0),V(XL,YT,Z0),M_CEIL,10);   /* ceiling */
    /* back-wall panelling + baseboards: architecture reads at
       braille res instead of a flat dark void */
    for(float x=XL+1.57f;x<XR-0.5f;x+=1.57f)
        quad(V(x-0.035f,YB,Z1-0.03f),V(x+0.035f,YB,Z1-0.03f),V(x+0.035f,YT,Z1-0.03f),V(x-0.035f,YT,Z1-0.03f),M_DARK);
    quad(V(XL,0.55f,Z1-0.03f),V(XR,0.55f,Z1-0.03f),V(XR,0.64f,Z1-0.03f),V(XL,0.64f,Z1-0.03f),M_DARK);
    quad(V(XL,YB,Z1-0.03f),V(XR,YB,Z1-0.03f),V(XR,YB+0.28f,Z1-0.03f),V(XL,YB+0.28f,Z1-0.03f),M_WOOD);
    quad(V(XL+0.02f,YB,Z0),V(XL+0.02f,YB,Z1),V(XL+0.02f,YB+0.28f,Z1),V(XL+0.02f,YB+0.28f,Z0),M_WOOD);
    quad(V(XR-0.02f,YB,Z1),V(XR-0.02f,YB,Z0),V(XR-0.02f,YB+0.28f,Z0),V(XR-0.02f,YB+0.28f,Z1),M_WOOD);
    /* floor planks: thin dark strips */
    for(float x=XL+1.17f;x<XR;x+=1.17f)
        quad(V(x-0.03f,YB+0.01f,Z0),V(x+0.03f,YB+0.01f,Z0),V(x+0.03f,YB+0.01f,Z1),V(x-0.03f,YB+0.01f,Z1),M_DARK);
    /* rug */
    quad_sub(V(-2.2f,YB+0.02f,6.0f),V(2.2f,YB+0.02f,6.0f),V(2.2f,YB+0.02f,10.5f),V(-2.2f,YB+0.02f,10.5f),M_RUG,6);
    /* window on the LEFT wall (seen in perspective): dark pane, wooden
       frame, and a pale moon that stays when Jerry sleeps */
    quad(V(XL+0.03f,0.65f,12.75f),V(XL+0.03f,0.65f,9.45f),V(XL+0.03f,2.95f,9.45f),V(XL+0.03f,2.95f,12.75f),M_WOOD);
    quad(V(XL+0.05f,0.86f,12.50f),V(XL+0.05f,0.86f,9.70f),V(XL+0.05f,2.74f,9.70f),V(XL+0.05f,2.74f,12.50f),M_DARK);
    sphere(V(XL+0.12f,2.36f,12.05f),0.15f,M_LAMP);
    /* memory shelf back-left, facing camera */
    box3d(-4.45f,-0.55f,12.9f,-4.33f,2.65f,13.3f,M_WOOD);
    box3d(-2.45f,-0.55f,12.9f,-2.33f,2.65f,13.3f,M_WOOD);
    for(int s=0;s<3;s++){
        float y=-0.4f+s*1.05f;
        box3d(-4.45f,y,12.9f,-2.33f,y+0.09f,13.3f,M_WOOD);
        for(int b=0;b<9;b++){
            float x=-4.28f+b*0.21f, h=0.55f+((b*37+s*13)%10)*0.035f;
            if(b==5){
                /* the gap is where memory happens */
                if(s==1&&(ACTIVITY&UI_ROOM_ACT_LEARNING)){
                    /* new book materializes as he learns: grows
                       from a glowing spine to a full book */
                    float ph=learn_phase();
                    float bh=0.12f+0.62f*ph, bw=0.05f+0.10f*ph;
                    box3d(x+0.075f-bw/2,y+0.09f,12.95f,x+0.075f+bw/2,
                          y+0.09f+bh,13.25f,ph>0.85f?M_BOOK2:M_GLOW);
                } else if(s==2&&(ACTIVITY&UI_ROOM_ACT_RECALL)){
                    /* the remembered book glows on the shelf */
                    float pulse=0.5f+0.5f*sinf((float)T*4.0f);
                    box3d(x,y+0.09f,12.95f,x+0.15f,y+0.09f+0.68f,13.25f,
                          pulse>0.45f?M_GLOW:M_BOOK1);
                }
                continue;
            }
            box3d(x,y+0.09f,12.95f,x+0.15f,y+0.09f+h,13.25f,(b+s)%2?M_BOOK1:M_BOOK2);
        }
    }
    box3d(-4.45f,2.65f,12.9f,-2.33f,2.74f,13.3f,M_WOOD);
    /* terminal cabinet against the BACK WALL (reference photo):
       dark pedestal, slanted keyboard shelf, control panel with a
       louvred grille + knob rows, and a big green-phosphor CRT. */
    box3d(1.07f,YB,11.25f,4.43f,-1.95f,13.22f,M_DARK);         /* pedestal */
    box3d(2.15f,-2.64f,11.20f,3.37f,-2.52f,11.25f,M_CABINET);  /* drawer handle */
    /* slanted keyboard shelf (top slopes up toward the panel) */
    quad(V(0.95f,-1.80f,10.82f),V(4.55f,-1.80f,10.82f),V(4.55f,-1.48f,12.37f),V(0.95f,-1.48f,12.37f),M_CABINET);
    quad(V(0.95f,-1.92f,10.82f),V(4.55f,-1.92f,10.82f),V(4.55f,-1.78f,10.82f),V(0.95f,-1.78f,10.82f),M_DARK);
    quad(V(0.95f,-1.92f,10.82f),V(0.95f,-1.78f,10.82f),V(0.95f,-1.46f,12.37f),V(0.95f,-1.60f,12.37f),M_DARK);
    quad(V(4.55f,-1.92f,10.82f),V(4.55f,-1.78f,10.82f),V(4.55f,-1.46f,12.37f),V(4.55f,-1.60f,12.37f),M_DARK);
    /* keys on the slanted shelf: main block + numeric pad */
    for(int kx=0;kx<11;kx++)for(int kz=0;kz<3;kz++){
        float z0=10.98f+kz*0.24f, z1=z0+0.17f, x0=1.34f+kx*0.20f, x1=x0+0.16f;
        float y0=-1.80f+(z0-10.82f)*0.2065f+0.035f, y1=-1.80f+(z1-10.82f)*0.2065f+0.035f;
        quad(V(x0,y0,z0),V(x1,y0,z0),V(x1,y1,z1),V(x0,y1,z1),M_KEY);
    }
    for(int kx=0;kx<3;kx++)for(int kz=0;kz<3;kz++){
        float z0=10.98f+kz*0.24f, z1=z0+0.17f, x0=3.84f+kx*0.20f, x1=x0+0.16f;
        float y0=-1.80f+(z0-10.82f)*0.2065f+0.035f, y1=-1.80f+(z1-10.82f)*0.2065f+0.035f;
        quad(V(x0,y0,z0),V(x1,y0,z0),V(x1,y1,z1),V(x0,y1,z1),M_KEY);
    }
    /* control panel: dark recessed strip with louvre grille (left)
       and two rows of knobs (right) */
    box3d(1.05f,-1.48f,12.37f,4.55f,-1.02f,12.64f,M_DARK);
    for(int g=0;g<4;g++)
        box3d(1.23f,-1.42f+g*0.095f,12.34f,2.27f,-1.38f+g*0.095f,12.38f,M_CABINET);
    for(int ky=0;ky<2;ky++)for(int kx=0;kx<5;kx++){
        float cx=2.62f+kx*0.374f, cy=-1.36f+ky*0.19f;
        box3d(cx-0.07f,cy-0.045f,12.32f,cx+0.07f,cy+0.045f,12.37f,M_CABINET);
    }
    /* CRT housing + cap (bigger tube: the terminal text is drawn on
       the glass in braille dots on a fixed 10x4 character grid) */
    box3d(0.95f,-1.05f,12.37f,4.55f,1.32f,13.30f,M_CABINET);
    box3d(0.86f,1.32f,12.34f,4.64f,1.44f,13.34f,M_CABINET);
    /* dark bezel + green phosphor glass (rounded corners) */
    quad(V(1.08f,-1.10f,12.36f),V(4.50f,-1.10f,12.36f),V(4.50f,1.30f,12.36f),V(1.08f,1.30f,12.36f),M_DARK);
    {
        float sx0=MON_X0,sx1=MON_X1,sy0=MON_Y0,sy1=MON_Y1,ch=0.18f;
        quad(V(sx0,sy0+ch,MON_Z),V(sx1,sy0+ch,MON_Z),V(sx1,sy1-ch,MON_Z),V(sx0,sy1-ch,MON_Z),M_SCREEN);
        quad(V(sx0+ch,sy1-ch,MON_Z),V(sx1-ch,sy1-ch,MON_Z),V(sx1-ch,sy1,MON_Z),V(sx0+ch,sy1,MON_Z),M_SCREEN);
        quad(V(sx0+ch,sy0,MON_Z),V(sx1-ch,sy0,MON_Z),V(sx1-ch,sy0+ch,MON_Z),V(sx0+ch,sy0+ch,MON_Z),M_SCREEN);
        quad(V(sx0,sy1-ch,MON_Z),V(sx0+ch,sy1-ch,MON_Z),V(sx0+ch,sy1,MON_Z),V(sx0,sy1,MON_Z),M_SCREEN);
        quad(V(sx1-ch,sy1-ch,MON_Z),V(sx1,sy1-ch,MON_Z),V(sx1,sy1,MON_Z),V(sx1-ch,sy1,MON_Z),M_SCREEN);
        quad(V(sx0,sy0,MON_Z),V(sx0+ch,sy0,MON_Z),V(sx0+ch,sy0+ch,MON_Z),V(sx0,sy0+ch,MON_Z),M_SCREEN);
        quad(V(sx1-ch,sy0,MON_Z),V(sx1,sy0,MON_Z),V(sx1,sy0+ch,MON_Z),V(sx1-ch,sy0+ch,MON_Z),M_SCREEN);
    }
    /* The terminal text on the glass and the todo list on the wall
       board are real braille-subpixel text now (btext.c): drawn on
       these projected quads inside ui_room3d_draw, not ncurses cells. */
    /* wall todo board: wooden frame + dark slate surface + marker
       tray; the fixed 13x8 character grid is drawn on WB_X0..WB_X1 /
       WB_Y0..WB_Y1 in braille dots every frame. */
    quad(V(WB_X0-0.16f,WB_Y0-0.16f,WB_Z+0.05f),V(WB_X1+0.16f,WB_Y0-0.16f,WB_Z+0.05f),
         V(WB_X1+0.16f,WB_Y1+0.16f,WB_Z+0.05f),V(WB_X0-0.16f,WB_Y1+0.16f,WB_Z+0.05f),M_WOOD);
    quad_sub(V(WB_X0,WB_Y0,WB_Z),V(WB_X1,WB_Y0,WB_Z),V(WB_X1,WB_Y1,WB_Z),V(WB_X0,WB_Y1,WB_Z),M_BOARD,6);
    box3d(WB_X0-0.10f,WB_Y0-0.30f,WB_Z-0.02f,WB_X0+1.30f,WB_Y0-0.20f,WB_Z+0.16f,M_WOOD); /* marker tray */
    /* two markers on the tray: dark + red (the red one marks items off) */
    box3d(WB_X0+0.08f,WB_Y0-0.18f,WB_Z-0.10f,WB_X0+0.62f,WB_Y0-0.11f,WB_Z+0.02f,M_DARK);
    box3d(WB_X0+0.74f,WB_Y0-0.18f,WB_Z-0.10f,WB_X0+1.26f,WB_Y0-0.11f,WB_Z+0.02f,M_RED);
    /* queue papers left, set back so they read as a stack on the
       floor, not a white blob at the camera. Count = real queue. */
    int papers=2+QUEUED_N; if(papers>7)papers=7;
    for(int i=0;i<papers;i++){
        float y=YB+0.08f+i*0.13f, off=(i%2?0.07f:-0.04f);
        if(i==papers-1&&STATE==3) off+=sinf((float)T*2.2f)*0.05f; /* top sheet stirs */
        box3d(-4.35f+off,y,7.0f,-3.55f+off,y+0.07f,8.0f,M_PAPER);
    }
    /* stars in the window while sleeping, twinkling */
    if(SLEEPING) for(int i=0;i<14;i++){
        float sz=9.85f+((i*37)%100)/100.0f*2.5f, sy=0.98f+((i*53)%100)/100.0f*1.6f;
        if(((i+(int)(T*2.0))%3)==0) continue;
        float ss=0.03f;
        quad(V(XL+0.07f,sy-ss,sz-ss),V(XL+0.07f,sy-ss,sz+ss),V(XL+0.07f,sy+ss,sz+ss),V(XL+0.07f,sy+ss,sz-ss),M_LAMP);
    }
    /* hanging lamp: cord, shade cone (low-poly), bulb */
    segment(V(0,YT,9.5f),V(0,2.45f,9.5f),0.03f,0.03f,0.03f,0.03f,V(1,0,0),M_DARK);
    for(int i=0;i<10;i++){
        float a0=i*6.28318f/10,a1=(i+1)*6.28318f/10;
        v3 top=V(0,2.47f,9.5f);
        v3 p0=V(cosf(a0)*0.48f,2.05f,9.5f+sinf(a0)*0.48f);
        v3 p1=V(cosf(a1)*0.48f,2.05f,9.5f+sinf(a1)*0.48f);
        v3 n=vnorm(vcross(vsub(p0,top),vsub(p1,top)));
        tri(mkvert(top,n,M_LAMP),mkvert(p0,n,M_LAMP),mkvert(p1,n,M_LAMP),M_LAMP);
    }
    sphere(V(0,2.07f,9.5f),0.15f,M_LAMP);
    /* No visible lamp-cone shell: the rasterizer is opaque, so the
       old low-brightness cone occluded the room behind it and read
       as a huge dark shadow pyramid under the face. Shade, bulb
       and dust stay; the light itself is in the baked lighting. */
    /* dust motes in lamp cone: tiny emissive-ish quads */
    if(!SLEEPING) for(int i=0;i<30;i++){
        float a=i*2.399f+T*0.15f, t=(i%10)/9.0f;
        float r=0.25f+t*1.8f, yy=1.85f-t*3.4f;
        v3 c=V(cosf(a)*r,yy,9.5f+sinf(a)*r*0.55f);
        float s=0.035f;
        quad(V(c.x-s,c.y-s,c.z),V(c.x+s,c.y-s,c.z),V(c.x+s,c.y+s,c.z),V(c.x-s,c.y+s,c.z),M_PAPER);
    }
}
/* blit framebuffer as braille cells, coalescing same-pair runs
   into one mvaddnwstr: the old per-cell mvaddstr+attron/attroff
   was ~2000 ncurses calls/frame at phone size (10000 zoomed out)
   beside a model load -- on Termux that is the hang/OOM suspect,
   not the rasterizer (4ms/frame measured). */
/* Blended oval fade around the face, following Jerry around the
   room: soft elliptical pool, near-dark at face centre (original
   face contrast), full room at the edge. No square block. This
   is the agreed face blend -- not the hand drop-shadow
   or the lamp-cone shell, both of which stay removed. Applied
   per frame over the cached room so it tracks his movement;
   the GPU shader applies the identical formula. */
static void apply_oval_fade(float face_cx,float face_top,int fw,int fh,
                            float yaw,float pitch){
    float ocx=face_cx*2.0f, ocy=(face_top+fh/2.0f)*4.0f;
    /* blend pool foreshortens with the turned face plane */
    float orx=fw*0.56f*2.0f*(0.35f+0.65f*cosf(yaw));
    float ory=fh*0.62f*4.0f*(0.50f+0.50f*cosf(pitch));
    int x0=(int)(ocx-orx), x1=(int)(ocx+orx);
    int y0=(int)(ocy-ory), y1=(int)(ocy+ory);
    if(x0<0)x0=0; if(y0<0)y0=0; if(x1>=SW)x1=SW-1; if(y1>=SH)y1=SH-1;
    for(int sy=y0;sy<=y1;sy++)for(int sx=x0;sx<=x1;sx++){
        float nx=(sx-ocx)/orx, ny=(sy-ocy)/ory;
        float d=nx*nx+ny*ny;
        if(d<1.0f){
            float t=sqrtf(d);
            float sm=t*t*(3.0f-2.0f*t);
            if(fb_mat[sy*SW+sx]!=M_GLOW) /* memory book glows through the blend */
                fb_bright[sy*SW+sx]*=0.02f+0.98f*sm*sm;
        }
    }
}
static const int BRAILLE_BIT[4][2]={{0x01,0x08},{0x02,0x10},{0x04,0x20},{0x40,0x80}};
static void blit_braille(int only_filled){
    static const float BAYER[4][4]={{0,8,2,10},{12,4,14,6},{3,11,1,9},{15,7,13,5}};
    wchar_t run[512]; int run_len=0, run_pair=-1, run_x=0;
    for(int cy=0;cy<RH;cy++){
        run_len=0; run_pair=-1;
        for(int cx=0;cx<=RW;cx++){
            int bits=0,pair=-1;
            if(cx<RW){
                float best=-1,sum=0; int mat=0,nlit=0;
                for(int dy=0;dy<4;dy++)for(int dx=0;dx<2;dx++){
                    int idx=(cy*4+dy)*SW+(cx*2+dx);
                    if(fb_mat[idx]==255) continue;
                    float th=(BAYER[(cy*4+dy)%4][(cx*2+dx)%4]+0.5f)/16.0f;
                    /* density: lit surfaces ~0.2..0.55 after the
                       tone clamp; th*0.68 keeps walls/floor as
                       continuous fields without every bit on */
                    if(fb_bright[idx]>th*0.68f) bits|=BRAILLE_BIT[dy][dx];
                    if(fb_bright[idx]>best){ best=fb_bright[idx]; mat=fb_mat[idx]; }
                    sum+=fb_bright[idx]; nlit++;
                }
                if(bits){
                    /* level from mean subpixel brightness, not
                       the brightest: one hot subpixel at an edge
                       must not blow the whole cell to top level */
                    float mean=nlit?sum/nlit:best;
                    int lvl=(int)(mean*(ROOM_LEVELS-0.01f));
                    if(lvl<0)lvl=0; if(lvl>=ROOM_LEVELS)lvl=ROOM_LEVELS-1;
                    pair=ROOM_PAIR_BASE+mat*ROOM_LEVELS+lvl;
                } else if(!only_filled){ bits=-1; pair=0; } /* blank cell */
            }
            if(pair!=run_pair||run_len>=512){
                if(run_len){
                    /* attrset, not attron: a leaked A_BOLD from
                       dialogue/face draws brightens the whole
                       room field toward white */
                    attrset(run_pair>0?COLOR_PAIR(run_pair):A_NORMAL);
                    mvaddnwstr(OY+cy,OX+run_x,run,run_len);
                    run_len=0;
                }
                run_pair=pair; run_x=cx;
            }
            if(pair>=0&&cx<RW)
                run[run_len++]=(wchar_t)(bits>0?0x2800+bits:L' ');
        }
    }
}


/* Room auto-disable: if a frame ever takes absurdly long on
   device (Termux ncurses/braille path, not the rasterizer --
   4ms/frame measured on VM), fall back to face only for the
   session instead of hanging on the self-reexec message with
   curses never painting. JERRY3_ROOM=force bypasses. */
static int room_disabled, room_frames;
static double room_ms_total;
static double mono_ms(void){
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec*1000.0+ts.tv_nsec/1e6;
}

/* ── braille text on room surfaces ──────────────────────────────────────
   The CRT glass and the wall todo board both carry FIXED character
   grids (UI_MON_COLS x UI_MON_ROWS, UI_WB_COLS x UI_WB_ROWS) drawn as
   braille-subpixel text: 4.0 dot brightness forces the cell to the top
   palette level so the glyph reads at full ink brightness over any
   lit background, and the material picks the ink colour (phosphor
   green, chalk, red marker). */
#define BTEXT_LUM 4.0f
static int MON_DX,MON_DY,MON_DW,MON_DH; /* CRT glass rect, fb dots */
static int WB_DX,WB_DY,WB_DW,WB_DH;    /* board surface rect, fb dots */

/* ── todo board content + write animation ─────────────────────────────
   The list keeps its own rendered layout (row per wrapped line, marker
   in col 0). A change between frames -- a new item, or one marked
   done -- starts the write animation: Jerry walks to the board and
   the change appears under his hand (new text is written out, a done
   line is struck through in red). */
typedef struct {
    char text[UI_WB_COLS+1];
    unsigned char mat;
    short item;
    int len;
} wb_row_t;
static wb_row_t WB_ROWS[UI_WB_ROWS];
static int WB_NROWS;
static int WB_MORE;   /* items that did not fit on the board */
static int WB_FIRST[UI_TW_MAX_TODOS],WB_LAST[UI_TW_MAX_TODOS];

#define TW_WALK  0.75f   /* walk over to the board */
#define TW_WRITE 1.70f   /* hand moves along the line, ink appears */
#define TW_HOLD  0.45f   /* look at it, then go back */
#define TW_TOTAL (TW_WALK+TW_WRITE+TW_HOLD)

typedef struct { char text[96]; int prio,done; } tw_prev_t;
static tw_prev_t TW_PREV[UI_TW_MAX_TODOS];
static int TW_PREV_N=-1;   /* -1: no baseline yet (first frame) */
static double TW_T0=0;     /* animation start (seconds) */
static int TW_ITEM=-1;     /* todo index being written */
static int TW_KIND=0;      /* 0 none, 1 add (text reveal), 2 done (red strike) */

/* decode one text char into one grid cell (non-ASCII -> '?') */
static const char *wb_next_cell(const char *p,char *out){
    unsigned char c=(unsigned char)*p;
    if(c<0x80){ *out=(char)c; return p+1; }
    int nb=1;
    if((c&0xE0)==0xC0)nb=2; else if((c&0xF0)==0xE0)nb=3; else if((c&0xF8)==0xF0)nb=4;
    for(int k=1;k<nb;k++) if(((unsigned char)p[k]&0xC0)!=0x80){ nb=1; break; }
    *out='?'; return p+nb;
}
/* wrap one todo's text into grid lines: the first line is narrow by
   one cell (the marker sits in column 0), continuation lines use the
   full width. */
static int wb_wrap(const char *text,int wfirst,int wcont,char lines[][UI_WB_COLS+1],int maxlines){
    if(wfirst<1)wfirst=1;
    if(wcont<1)wcont=1;
    int nl=0;
    const char *p=text?text:"";
    while(*p&&nl<maxlines){
        while(*p==' '||*p=='\t'||*p=='\n'||*p=='\r')p++;
        if(!*p)break;
        int width=nl==0?wfirst:wcont;
        char cells[UI_WB_COLS+8]; int nc=0,lastsp=-1;
        const char *q=p;
        while(*q&&nc<width){
            if(*q=='\n'||*q=='\r')break;
            char c; const char *nq=wb_next_cell(q,&c);
            if(c==' '||c=='\t')lastsp=nc;
            cells[nc++]=(c=='\t')?' ':c;
            q=nq;
        }
        int cut=nc; const char *next=q;
        if(*q&&*q!=' '&&*q!='\n'&&*q!='\r'&&lastsp>0){
            cut=lastsp; next=p;
            for(int i=0;i<lastsp;i++){ char c; next=wb_next_cell(next,&c); }
        }
        while(cut>0&&cells[cut-1]==' ')cut--;
        if(cut<=0){ if(next==p)break; p=next; continue; }
        memcpy(lines[nl],cells,(size_t)cut); lines[nl][cut]=0; nl++;
        p=next;
    }
    return nl;
}
/* render the live todo list into board rows (marker + wrapped text).
   Items that do not fit end at the bottom row with a "+N" marker so the
   board never silently drops the tail of the list. */
static void wb_layout(const ui_todo_t *todos,int n){
    WB_NROWS=0;
    WB_MORE=0;
    if(n<0)n=0;
    if(n>UI_TW_MAX_TODOS)n=UI_TW_MAX_TODOS;
    int row=0,placed=0;
    for(int i=0;i<UI_TW_MAX_TODOS;i++){ WB_FIRST[i]=0; WB_LAST[i]=0; }
    for(int i=0;i<n;i++){
        WB_FIRST[i]=row; WB_LAST[i]=row;
        char lines[6][UI_WB_COLS+1];
        int nl=wb_wrap(todos[i].text?todos[i].text:"",UI_WB_COLS-1,UI_WB_COLS,lines,6);
        if(nl==0){ lines[0][0]=0; nl=1; }
        if(row>=UI_WB_ROWS)break;
        if(row>0&&row+nl>UI_WB_ROWS)break; /* leave it for the +N row */
        WB_FIRST[i]=row; WB_LAST[i]=row;
        for(int j=0;j<nl&&row<UI_WB_ROWS;j++,row++){
            wb_row_t *w=&WB_ROWS[row];
            memset(w,0,sizeof(*w));
            if(j==0){
                w->text[0]=todos[i].done?BTEXT_CHECK:BTEXT_BOX;
                snprintf(w->text+1,sizeof(w->text)-1,"%s",lines[j]);
            } else {
                snprintf(w->text,sizeof(w->text),"%s",lines[j]);
            }
            w->mat=todos[i].done?M_RED:M_INK;
            w->item=(short)i;
            w->len=(int)strlen(w->text);
            WB_LAST[i]=row;
        }
        placed=i+1;
    }
    WB_NROWS=row;
    WB_MORE=n-placed;
    if(WB_MORE>0&&WB_NROWS>0){ /* bottom row: "+N" */
        wb_row_t *w=&WB_ROWS[WB_NROWS-1];
        memset(w,0,sizeof(*w));
        snprintf(w->text,sizeof(w->text),"+%d more",WB_MORE);
        w->mat=M_INK; w->item=-1; w->len=(int)strlen(w->text);
    }
}
/* detect a list change between frames and start the write animation */
static void todo_track(const ui_todo_t *todos,int n,double now){
    if(n<0)n=0; if(n>UI_TW_MAX_TODOS)n=UI_TW_MAX_TODOS;
    if(TW_PREV_N<0){ /* first frame: baseline only, no animation */
        TW_PREV_N=n;
        for(int i=0;i<n;i++){
            snprintf(TW_PREV[i].text,sizeof(TW_PREV[i].text),"%s",todos[i].text?todos[i].text:"");
            TW_PREV[i].prio=(int)todos[i].priority; TW_PREV[i].done=todos[i].done?1:0;
        }
        return;
    }
    int hit=-1,kind=0;
    /* a fresh completion first (that is the one marked off in red) */
    for(int i=0;i<n&&i<TW_PREV_N;i++){
        if(!TW_PREV[i].done&&todos[i].done){ hit=i; kind=2; break; }
    }
    /* else a new or rewritten item */
    if(hit<0){
        for(int i=0;i<n&&i<TW_PREV_N;i++){
            const char *t=todos[i].text?todos[i].text:"";
            if(strcmp(TW_PREV[i].text,t)!=0){ hit=i; kind=1; break; }
        }
    }
    if(hit<0&&n>TW_PREV_N&&todos[TW_PREV_N].text&&*todos[TW_PREV_N].text){ hit=TW_PREV_N; kind=1; }
    if(hit>=0){
        TW_ITEM=hit; TW_KIND=kind; TW_T0=now;
    } else if(n<TW_PREV_N){
        TW_KIND=0; /* a shorter list (cleared/rewrote): nothing to write */
    }
    TW_PREV_N=n;
    for(int i=0;i<n;i++){
        snprintf(TW_PREV[i].text,sizeof(TW_PREV[i].text),"%s",todos[i].text?todos[i].text:"");
        TW_PREV[i].prio=(int)todos[i].priority; TW_PREV[i].done=todos[i].done?1:0;
    }
}
/* draw the board: rows in ink, the animating line under the hand */
static void wb_draw(double now){
    btext_surf_t s;
    btext_surface(&s,WB_DX,WB_DY,WB_DW,WB_DH,UI_WB_COLS,UI_WB_ROWS);
    if(!s.cols||s.w<1||s.h<1)return;
    int anim=TW_KIND&&TW_ITEM>=0&&TW_ITEM<UI_TW_MAX_TODOS&&(now-TW_T0)>=0&&(now-TW_T0)<TW_TOTAL;
    float ph=0.0f;
    int budget=0,total=0;
    if(anim){
        float dt=(float)(now-TW_T0);
        ph=(dt-TW_WALK)/TW_WRITE; if(ph<0)ph=0; if(ph>1)ph=1;
        for(int r=0;r<WB_NROWS;r++) if(WB_ROWS[r].item==TW_ITEM) total+=WB_ROWS[r].len;
        budget=(int)(ph*(float)total+0.999f);
    }
    for(int r=0;r<WB_NROWS;r++){
        wb_row_t *w=&WB_ROWS[r];
        int len=w->len;
        int skip=0;
        if(anim&&w->item==TW_ITEM){
            int show=budget; if(show>w->len)show=w->len; if(show<0)show=0;
            skip=1;
            if(TW_KIND==2){
                /* done: the red stroke moves along the line and the ink
                   turns red behind it */
                btext_text(fb_bright,fb_mat,SW,SH,&s,0,r,w->text,w->len,M_INK,BTEXT_LUM);
                if(show>0){
                    btext_text(fb_bright,fb_mat,SW,SH,&s,0,r,w->text,show,M_RED,BTEXT_LUM);
                    btext_hrule(fb_bright,fb_mat,SW,SH,&s,0,show,r,M_RED,BTEXT_LUM);
                }
                skip=0; len=0;
            } else {
                len=show>0?show:1; /* the box marker lands first */
            }
            budget-=w->len;
        }
        if(!skip&&len>0) btext_text(fb_bright,fb_mat,SW,SH,&s,0,r,w->text,len,w->mat,BTEXT_LUM);
    }
}
/* draw the terminal output on the CRT glass, bottom-aligned */
static void mon_draw(const ui_mon_line_t *lines,int n){
    btext_surf_t s;
    btext_surface(&s,MON_DX,MON_DY,MON_DW,MON_DH,UI_MON_COLS,UI_MON_ROWS);
    if(!s.cols||s.w<1||s.h<1)return;
    if(n<=0){
        btext_text(fb_bright,fb_mat,SW,SH,&s,0,UI_MON_ROWS-1,"$",1,M_SCREEN,BTEXT_LUM);
        return;
    }
    int start=n>UI_MON_ROWS?n-UI_MON_ROWS:0;
    int shown=n-start;
    int top=UI_MON_ROWS-shown;
    for(int r=0;r<shown;r++){
        const ui_mon_line_t *ln=&lines[start+r];
        unsigned char mat=ln->style==2?M_RED:M_SCREEN;
        btext_text(fb_bright,fb_mat,SW,SH,&s,0,top+r,ln->text,UI_MON_COLS,mat,BTEXT_LUM);
    }
}
/* point on the board plane for grid cell (col,row): the pen target */
static v3 wb_point(int col,int row){
    float u=((float)col+0.5f)/(float)UI_WB_COLS;
    float v=((float)row+0.5f)/(float)UI_WB_ROWS;
    return V(WB_X0+u*(WB_X1-WB_X0),WB_Y1-v*(WB_Y1-WB_Y0),WB_Z-0.05f);
}

void ui_room3d_draw(ui_ctx_t *ui,int y,int x,int h,int w,int state,int queued_n,
                    int activity,float progress,double now_ms,
                    void (*face_draw)(void*),void *face_ud,
                    const ui_todo_t *todos,int n_todos,
                    int (*monitor_lines)(void*,ui_mon_line_t*,int),void *monitor_ud){
    if(!ui||h<6||w<20) { if(face_draw)face_draw(face_ud); return; }
    /* state 5 = model loading: face only. Room/GPU init is
       deferred until the agent is ready so rendering never
       competes with model/adapter load (the startup stall). */
    if(state==5){ if(face_draw)face_draw(face_ud); return; }
    const char *env=getenv("JERRY3_ROOM");
    if(env&&!strcmp(env,"0")){ if(face_draw)face_draw(face_ud); return; }
    int force=env&&!strcmp(env,"force");
    if(room_disabled&&!force){ if(face_draw)face_draw(face_ud); return; }
    /* Palette pairs 96..239 must exist: if the terminal reports
       fewer pairs/colours, blitting COLOR_PAIR(239) into ncurses
       is undefined-ish and init_palette silently no-ops. Face
       instead, logged once to ui.log. */
    if(COLORS<256||COLOR_PAIRS<=ROOM_PAIR_BASE+M_COUNT*ROOM_LEVELS){
        if(!room_disabled)
            fprintf(stderr,"jerry3 room: COLORS=%d COLOR_PAIRS=%d too small, face only\n",
                    COLORS,COLOR_PAIRS);
        room_disabled=1;
        if(face_draw)face_draw(face_ud);
        return;
    }
    double frame_t0=mono_ms();
    STATE=state; SLEEPING=(state==4); T=now_ms/1000.0; QUEUED_N=queued_n<0?0:queued_n;
    ACTIVITY=activity; PROGRESS=progress;
    if(state==4) ACTIVITY|=UI_ROOM_ACT_LEARNING;
    if(state==6) ACTIVITY|=UI_ROOM_ACT_RECALL;
    if(state==2) ACTIVITY|=UI_ROOM_ACT_TERMINAL;
    /* Sanity cap only: a bogus layout size must never turn into a
       giant framebuffer next to a ~3GB model. The old 160x64 cap
       was a real resolution limit zoomed out (room stuck in the
       left of a wider terminal, face centred on the full width,
       oval pool offset from the face). 512x256 is beyond any
       terminal; GPU raster + cached CPU room scale with the
       actual size, and the slow-frame auto-disable still guards
       the CPU fallback. */
    if(w>512)w=512; if(h>256)h=256;
    OX=x; OY=y; RW=w; RH=h; SW=RW*2; SH=RH*4;
    {
        static size_t fb_cap; /* subpixels allocated, grow-only */
        size_t need=(size_t)SW*(size_t)SH;
        if(need>fb_cap){
            float *nd=realloc(fb_depth,need*sizeof(float));
            float *nb=realloc(fb_bright,need*sizeof(float));
            unsigned char *nm=realloc(fb_mat,need);
            if(nd)fb_depth=nd; if(nb)fb_bright=nb; if(nm)fb_mat=nm;
            if(!nd||!nb||!nm){ if(face_draw)face_draw(face_ud); return; }
            fb_cap=need;
        }
    }
    FOCAL=SW*(RW<80?0.72f:0.74f); /* room fills frame, face inside it */
    init_palette(SLEEPING);
    LAMP=V(0,2.05f,9.5f); build_occluders();
    /* Surface rects in braille subpixels: the CRT glass and the wall
       board are flat quads square to the camera, so the projection is
       a uniform scale and text lands dot-exact on the surface. */
    {
        float x0,y0,x1,y1;
        proj_cell(V(MON_X0,MON_Y1,MON_Z),&x0,&y0);
        proj_cell(V(MON_X1,MON_Y0,MON_Z),&x1,&y1);
        MON_DX=(int)lroundf(x0*2.0f); MON_DY=(int)lroundf(y0*4.0f);
        MON_DW=(int)lroundf((x1-x0)*2.0f); MON_DH=(int)lroundf((y1-y0)*4.0f);
        proj_cell(V(WB_X0,WB_Y1,WB_Z),&x0,&y0);
        proj_cell(V(WB_X1,WB_Y0,WB_Z),&x1,&y1);
        WB_DX=(int)lroundf(x0*2.0f); WB_DY=(int)lroundf(y0*4.0f);
        WB_DW=(int)lroundf((x1-x0)*2.0f); WB_DH=(int)lroundf((y1-y0)*4.0f);
    }
    /* todo board: track list changes (walk to the board + write) and
       lay the list out for this frame */
    todo_track(todos,n_todos,T);
    wb_layout(todos,n_todos);
    double tw_dt=T-TW_T0;
    int twriting=TW_KIND!=0&&TW_ITEM>=0&&tw_dt>=0&&tw_dt<TW_TOTAL;
    int working=state==2,talking=state==1,queued=state==3,recalling=state==6;
    int reading=state==7,thinking=state==8; /* front, no backing away */
    if(twriting){ /* at the board: he is there for the todo, not the terminal */
        working=0; queued=0; recalling=0; reading=0; thinking=0; talking=0;
        if(tw_dt>=TW_WALK+TW_WRITE+TW_HOLD)twriting=0;
    }
    /* Jerry is an entity IN the room, not a centred portrait:
       he drifts when idle, leans in to talk, moves to the
       workbench to work, to the papers when queued, and settles
       back to sleep. Face (ui.c face_cb), hands (IK below) and
       speech all follow this one smoothed transform, so state
       changes glide instead of snapping. Face art untouched. */
    static float cur_dx,cur_dy,cur_scale=1.0f,cur_jz=8.0f,last_ms=-1;
    static float cur_yaw,cur_pitch; /* face plane orientation, smoothed */
    float dt=last_ms<0?0.1f:(float)((now_ms-last_ms)/1000.0);
    if(dt<0)dt=0; if(dt>0.25f)dt=0.25f; last_ms=(float)now_ms;
    /* Zones in the room. He WANDERS between them: recall at the
       memory shelf (left), code/info output at the workbench
       terminal (right, deeper/smaller), then RETURNS to the main
       window (centre, front, bigger) to talk to the user. Idle
       he drifts between window/shelf/papers/centre, pausing at
       each -- an entity in a room, not a pinned portrait. */
    float tgt_dx,tgt_dy,tgt_scale,tgt_jz;
    if(twriting){     /* at the wall board, writing the todo change */
                      tgt_dx=w*0.100f; tgt_dy=-h*0.010f; tgt_scale=0.86f; tgt_jz=8.4f; }
    else if(talking){      /* main window: front and centre, lean in */
                      tgt_dx=sinf(T*0.8f)*w*0.020f; tgt_dy=-h*0.020f+sinf(T*2.2f)*h*0.012f; tgt_scale=1.14f; tgt_jz=7.0f; }
    else if(reading){ /* reading the user's input: stays at the
                         front, drops his gaze to the input box --
                         he does NOT back away from the camera to
                         process it */
                      tgt_dx=0; tgt_dy=h*0.035f; tgt_scale=1.06f; tgt_jz=7.3f; }
    else if(thinking){/* just thinking: front, near-still, small
                         movements only -- no retreat to the shelf,
                         no arm twirling */
                      tgt_dx=sinf(T*0.31f)*w*0.008f; tgt_dy=h*0.012f+sinf(T*0.9f)*h*0.006f;
                      tgt_scale=1.03f; tgt_jz=7.5f; }
    else if(working){ /* at the terminal, outputting code/info */
                      tgt_dx=w*0.20f;  tgt_dy=h*0.075f; tgt_scale=0.80f; tgt_jz=8.8f; }
    else if(recalling){/* at the memory shelf, turned to his books */
                      tgt_dx=-w*0.10f; tgt_dy=h*0.010f+sinf(T*1.4f)*h*0.010f; tgt_scale=0.84f; tgt_jz=8.8f; }
    else if(queued){  tgt_dx=-w*0.10f; tgt_dy=h*0.035f; tgt_scale=0.96f; tgt_jz=8.2f; }
    else if(SLEEPING){/* settled back, turned a little to the shelf
                         his learning is flowing into */
                      tgt_dx=-w*0.02f+sinf(T*0.25f)*w*0.015f; tgt_dy=h*0.065f+sinf(T*0.9f)*h*0.010f; tgt_scale=0.86f; tgt_jz=9.4f; }
    else {            /* idle wander: waypoint cycle with pauses */
        static const float WP[5][3]={ /* dx,dy (fractions), scale */
            {0.00f,0.00f,1.00f},   /* main window */
            {-0.11f,0.01f,0.90f},  /* memory shelf */
            {0.12f,-0.01f,0.92f},  /* window / terminal side */
            {-0.07f,0.05f,0.95f},  /* queue papers */
            {0.05f,0.03f,0.97f}};  /* drift centre-right */
        float cyc=fmodf((float)T,40.0f)/8.0f; /* 8s per waypoint */
        int wi=(int)cyc; float wf=cyc-wi;
        /* hold 55% of the leg, glide the rest (smoothstep) */
        float gt=wf<0.55f?0.0f:(wf-0.55f)/0.45f;
        gt=gt*gt*(3.0f-2.0f*gt);
        int wn=(wi+1)%5;
        tgt_dx=(WP[wi][0]+(WP[wn][0]-WP[wi][0])*gt)*w
              +sinf(T*0.37f)*w*0.012f;
        tgt_dy=(WP[wi][1]+(WP[wn][1]-WP[wi][1])*gt)*h
              +sinf(T*0.53f+1.0f)*h*0.014f;
        tgt_scale=(WP[wi][2]+(WP[wn][2]-WP[wi][2])*gt)
                 *(1.0f+sinf(T*1.7f)*0.008f);
        tgt_jz=8.0f+(1.0f-tgt_scale)*2.0f;
    }
    /* Face plane orientation: he TURNS toward what he is doing.
       Talking = square to the user at the main window (small sway);
       working = turned right and looking down at the terminal keys;
       recall = turned left to the memory shelf; queued = toward
       the papers; sleeping = head drooped, turned a little to the
       shelf his learning flows into; idle = gaze follows the
       wander. The plane, the IK arms and the speech all share
       this basis -- face and arms move as one entity in depth,
       not a flat portrait sliding over a 3D room. */
    float tgt_yaw,tgt_pitch;
    /* Reading scan: head sweeps LEFT -> RIGHT across the text,
       then resets to the left and sweeps again -- a sawtooth, not
       a back-and-forth swing. Period is one line at autoregressive
       reading speed (~44 chars/s: ~11 tok/s on device), so the
       sweep tracks how fast the language actually arrives. */
    float scan_input=fmodf((float)T,1.5f)/1.5f;              /* input line */
    float mon_period=0.65f+w*0.004f; if(mon_period>1.6f)mon_period=1.6f;
    float scan_mon=fmodf((float)T,mon_period)/mon_period;    /* monitor line */
    if(twriting){     tgt_yaw=0.60f+sinf(T*2.3f)*0.03f;    tgt_pitch=0.12f+sinf(T*1.7f)*0.03f; }
    else if(talking){      tgt_yaw=sinf(T*0.6f)*0.10f;        tgt_pitch=0.04f+sinf(T*1.3f)*0.03f; }
    else if(reading){ /* gaze down at the input box: the HEAD stays
                         still, only the EYES scan the line left to
                         right (ui->eye_scan), reset, left to right */
                      tgt_yaw=sinf(T*0.5f)*0.03f;
                      tgt_pitch=0.44f; }
    else if(thinking){/* little thinking movements: slow gaze
                         drift, small nods, nothing theatrical */
                      tgt_yaw=0.16f*sinf(T*0.45f)+0.07f*sinf(T*1.13f+1.7f);
                      tgt_pitch=0.16f+0.06f*sinf(T*0.62f+0.5f); }
    else if(working){ /* at the PC reading its output: turned to the
                         terminal, eyes scan the screen left to right
                         at autoregressive speed, reset, repeat */
                      tgt_yaw=0.52f+sinf(T*0.6f)*0.02f;
                      tgt_pitch=0.24f; }
    else if(recalling){tgt_yaw=-0.55f+sinf(T*0.8f)*0.05f;tgt_pitch=0.06f; }
    else if(queued){  tgt_yaw=-0.30f;                    tgt_pitch=0.20f; }
    else if(SLEEPING){tgt_yaw=-0.18f+sinf(T*0.25f)*0.04f;tgt_pitch=0.38f+sinf(T*0.9f)*0.03f; }
    else {            tgt_yaw=(tgt_dx/(w*0.14f))*0.42f+sinf(T*0.45f)*0.07f;
                      if(tgt_yaw>0.48f)tgt_yaw=0.48f; if(tgt_yaw<-0.48f)tgt_yaw=-0.48f;
                      tgt_pitch=0.07f+sinf(T*0.53f)*0.04f; }
    /* reading scan: eyes only (the face no longer turns left/right).
       scan_input / scan_mon run 0..1 = left to right, so eye_scan
       -1..+1 = left..right; everything else looks straight ahead. */
    if(reading)      ui->eye_scan=-1.0f+2.0f*scan_input;
    else if(working) ui->eye_scan=-1.0f+2.0f*scan_mon;
    else             ui->eye_scan=0.0f;
    /* travel speed: returning to talk is eager, wandering is lazy */
    float ek=1.0f-expf(-dt*(talking?2.6f:(working||recalling||twriting)?2.0f:1.35f));
    float prev_dx=cur_dx, prev_dy=cur_dy;
    cur_dx+=(tgt_dx-cur_dx)*ek; cur_dy+=(tgt_dy-cur_dy)*ek;
    cur_scale+=(tgt_scale-cur_scale)*ek; cur_jz+=(tgt_jz-cur_jz)*ek;
    /* journey arc + speed: he lifts a little while travelling
       between zones, hands trail (below) instead of teleporting
       poses. dist_to_target drives the travel pose. */
    float vel_x=dt>0.001f?(cur_dx-prev_dx)/dt:0;
    float vel_y=dt>0.001f?(cur_dy-prev_dy)/dt:0;
    float dist_tgt=sqrtf((tgt_dx-cur_dx)*(tgt_dx-cur_dx)+
                         (tgt_dy-cur_dy)*(tgt_dy-cur_dy)*4.0f);
    float travel=dist_tgt/(w*0.10f); if(travel>1)travel=1;
    float arc_dy=-travel*h*0.030f; /* lift while travelling */
    /* while travelling he faces where he is going, then settles
       into the zone's orientation on arrival */
    if(travel>0.25f && !SLEEPING && !working && !reading && !thinking && !twriting){
        float tb=(travel-0.25f)/0.75f; if(tb>1)tb=1;
        float vyaw=vel_x*0.022f; if(vyaw>0.65f)vyaw=0.65f; if(vyaw<-0.65f)vyaw=-0.65f;
        float vpitch=0.10f+vel_y*0.010f; if(vpitch>0.35f)vpitch=0.35f; if(vpitch<-0.10f)vpitch=-0.10f;
        tgt_yaw+=(vyaw-tgt_yaw)*tb;
        tgt_pitch+=(vpitch-tgt_pitch)*tb;
    }
    /* scan states track the sawtooth closely (the reset glides
       back left in ~0.15s, it does not swing); other states ease */
    float ek_yaw=1.0f-expf(-dt*((reading||working||twriting)?14.0f:3.0f));
    float ek_pitch=1.0f-expf(-dt*6.0f);
    cur_yaw+=(tgt_yaw-cur_yaw)*ek_yaw; cur_pitch+=(tgt_pitch-cur_pitch)*ek_pitch;
    int fw=(w<80?w*80/100:w*60/100);
    if(fw>h*124/100)fw=h*124/100;
    fw=(int)(fw*cur_scale);
    if(fw<20)fw=w<20?w:20; if(fw>w-2)fw=w-2;
    int fh=fw/2; if(fh<3)fh=3;
    /* keep the whole face inside the room while he moves */
    float max_dx=(w-fw)/2.0f-1.0f; if(max_dx<0)max_dx=0;
    if(cur_dx>max_dx)cur_dx=max_dx; if(cur_dx<-max_dx)cur_dx=-max_dx;
    float face_cx=w/2.0f+cur_dx;
    float face_top=h*20.0f/100.0f+cur_dy+arc_dy; /* room is full height now */
    if(face_top<0)face_top=0;
    if(face_top+fh>h-2)face_top=h-2-fh;
    ui->entity_dx=cur_dx; ui->entity_dy=face_top-h*20.0f/100.0f; /* incl. arc */
    ui->entity_scale=cur_scale;
    /* Entity basis: right/up/normal of the face plane at depth
       cur_jz. Everything attached to Jerry -- face particles
       (face_art), shoulder anchors, wrist targets, hand
       orientation, held sheet, speech origin -- is placed through
       this one transform, so turning/moving in depth carries the
       arms with the face. Plane is square in world units
       (half-width = half-height = fw*cur_jz/FOCAL). */
    float face_cy=face_top+fh/2.0f;
    float cyaw=cosf(cur_yaw),syaw=sinf(cur_yaw);
    float cpit=cosf(cur_pitch),spit=sinf(cur_pitch);
    v3 eR=V(cyaw,0,syaw);
    v3 eN=V(syaw*cpit,-spit,-cyaw*cpit); /* normal, toward camera when square */
    v3 eU=vcross(eR,eN);
    float plane_hw=fw*cur_jz/FOCAL; /* world half extent */
    v3 eC=V((face_cx-RW/2.0f)*2.0f*cur_jz/FOCAL,
            (RH/2.0f-face_cy)*4.0f*cur_jz/FOCAL,cur_jz);
    /* plane-local (u right, v up, front toward camera; 1 = plane
       half extent) -> room world -> terminal cells */
    #define ENTITY_WORLD(u,v,front) \
        vadd(eC,vadd(vadd(vmul(eR,(u)*plane_hw),vmul(eU,(v)*plane_hw)), \
                     vmul(eN,(front)*plane_hw)))
    ui->entity_plane=true;
    ui->entity_yaw=cur_yaw; ui->entity_pitch=cur_pitch;
    ui->entity_cx=x+face_cx; ui->entity_cy=y+face_cy;
    ui->entity_hw=fw/2.0f; ui->entity_hh=fh/2.0f;
    ui->entity_depth_k=plane_hw/cur_jz; /* = fw/FOCAL */
    ui->entity_ax=eC.x/cur_jz; ui->entity_ay=eC.y/cur_jz;
    {   /* mouth origin on the turned plane, for speech */
        float mx,my; proj_cell(ENTITY_WORLD(0,-0.64f,0.10f),&mx,&my);
        ui->entity_mouth_x=x+mx;
        ui->entity_mouth_y=y+(int)(my+0.5f);
        /* top of the plane: thinking text scrolls above his head */
        float tx,ty; proj_cell(ENTITY_WORLD(0,1.0f,0.10f),&tx,&ty);
        (void)tx;
        ui->entity_top_y=y+(int)(ty+0.5f);
    }
    /* The CRT terminal text and the wall todo board are braille
       subpixel text drawn into the CPU framebuffer after the room
       raster (btext.c), so the Vulkan cells path -- which only
       carries room+hands triangles -- stays off: it would blit the
       surfaces blank. CPU raster is ~4ms/frame at phone size. */
    int gpu_try=0;
    if(!gpu_try){
    /* Static room cache: walls/shelf/desk/lamp only change
       with size, state (papers/sleeping) or dust (2s bucket).
       Re-rasterizing ~2000 tris + shadow rays every 100ms frame
       beside model load was pure waste; hands/face stay live.
       Cache = bright+mat copy (depth not needed post-render). */
    {
        static float *cache_bright; static unsigned char *cache_mat;
        static size_t cache_cap; static int cache_key[5]={-1,-1,-1,-1,-1};
        size_t need=(size_t)SW*(size_t)SH;
        int bucket=(int)(now_ms/250.0);
        int act_key=ACTIVITY*16+(int)(learn_phase()*8);
        if(cache_key[0]!=RW||cache_key[1]!=RH||cache_key[2]!=state||cache_key[3]!=bucket||cache_key[4]!=act_key){
            if(need>cache_cap){
                float *nb=realloc(cache_bright,need*sizeof(float));
                unsigned char *nm=realloc(cache_mat,need);
                if(nb)cache_bright=nb; if(nm)cache_mat=nm;
                if(!nb||!nm){ if(face_draw)face_draw(face_ud); return; }
                cache_cap=need;
            }
            fb_clear(); render_room();
            memcpy(cache_bright,fb_bright,need*sizeof(float));
            memcpy(cache_mat,fb_mat,need);
            cache_key[0]=RW; cache_key[1]=RH; cache_key[2]=state; cache_key[3]=bucket; cache_key[4]=act_key;
        } else {
            memcpy(fb_bright,cache_bright,need*sizeof(float));
            memcpy(fb_mat,cache_mat,need);
        }
    }
    } /* !gpu_try CPU room cache */
    float bob=sinf(T*1.7f)*0.08f;
    float jz=cur_jz;
    float face_bot=face_top+fh;
    /* Human wireframe attached to the head: neck -> shoulders ->
       elbows -> wrists -> hands, two-bone IK per arm. The body
       itself is invisible; only faint sleeve/forearm segments and
       the hands render, so movement is anatomically constrained
       (elbows bend outward/down, wrists never detach) instead of
       floating hands at desk level. Proportions scale with the
       face: hand ~0.40 face-height (a real hand is ~0.8 head
       height; the face rect is features, roughly half a head),
       forearm 0.34, upper arm 0.36. */
    float hand_h=fh*0.36f; if(hand_h<3.5f)hand_h=3.5f;
    float hz=jz-0.4f; /* hands just in front of face plane */
    /* mesh local y extent ~1.30 (wrist 0 .. fingertip ~1.30);
       projected rows = world_h * FOCAL/(4*z) */
    float hscale=hand_h*4.0f*hz/(1.30f*FOCAL);
    #define CELL2WORLDZ(cx,cy,zz) V(((cx)-RW/2.0f)*2.0f*(zz)/FOCAL, \
                                (RH/2.0f-(cy))*4.0f*(zz)/FOCAL, (zz))
    float sway=sinf(T*0.9f)*fw*0.008f;
    float neck_x=face_cx+sway;
    float sho_y=face_bot+fh*0.07f;
    float sho_dx=fw*0.56f;
    /* wrist targets + hand orientation per state. Hand local:
       +y along fingers, curl toward -fwd. Orientation is pose-
       correct, not upside down: idle hands REST palms-down on
       the desk, fingers FORWARD, elbows bent (nobody idles with
       arms hanging fingers-down); sleeping hands rest in the
       lap, closer together and lower; open gesturing fingers UP
       beside chin, typing fingers FORWARD over keys, holding
       palm-up. */
    typedef struct { float wx,wy; pose_t pose; v3 up,fwd,right; int thumb; float tap; float hmul; float curl;
                     float wz,dscale; } arm_t; /* world depth + perspective scale, set by plane transform */
    arm_t arms[2];
    float bob_r=bob*fh*0.25f;
    for(int side=0;side<2;side++){
        float sgn=side?1.0f:-1.0f; /* 0 left, 1 right */
        arm_t *a=&arms[side];
        a->tap=0; a->hmul=1.0f; a->curl=-1;
        if(twriting){
            if(side==1){
                /* at the wall board: right hand up with the marker,
                   fingers at the board (the wrist is pinned to the
                   board plane below, in world space) */
                a->pose=HP_OPEN; a->hmul=0.62f;
                a->curl=0.44f+0.10f*sinf(T*7.0f);
                a->wx=face_cx+fw*0.62f;
                a->wy=face_bot-fh*0.32f;
                a->up=vnorm(V(0.30f,0.90f,-0.30f));
                a->fwd=vnorm(V(0.0f,0.30f,-0.95f));
                a->thumb=-1;
            } else {
                /* free hand rests at his side while he writes */
                a->pose=HP_REST; a->hmul=0.56f; a->curl=0.18f;
                a->wx=face_cx-fw*0.30f;
                a->wy=face_bot+fh*0.30f;
                a->up=vnorm(V(-0.10f,-0.58f,-0.82f));
                a->fwd=V(0,1,0);
                a->thumb=1;
            }
        } else if(working){
            /* at the workbench: fingers away over keys, wrists
               bobbing out of phase, per-finger taps in the mesh */
            a->pose=HP_TYPE; a->hmul=0.85f; a->curl=0.38f;
            /* steady targets: the hands live ON the keyboard
               (pinned below); no authored wander/bob for the
               smoothing to chase around the PC */
            a->wx=face_cx+fw*0.16f+sgn*fw*0.24f;
            a->wy=face_bot+fh*0.38f;
            a->up=vnorm(V(sgn*0.10f,0.30f,0.95f)); /* fingers away over keys, curling down */
            a->fwd=vnorm(V(0,1,-0.35f));            /* back of hand up to camera */
            a->thumb=side?-1:1;
            a->tap=0.12f; /* fingers tap, wrists stay put */
        } else if(thinking){
            /* one hand up near the chin, the other resting --
               small shifts only, no twirling */
            if(side==0){
                a->pose=HP_OPEN; a->hmul=0.50f;
                a->curl=0.45f+0.06f*sinf(T*0.8f);
                a->wx=face_cx-fw*0.30f+sinf(T*0.5f)*fw*0.012f;
                a->wy=face_bot-fh*0.14f+sinf(T*0.62f+0.5f)*fh*0.03f;
                a->up=vnorm(V(-0.35f,0.90f,0.10f));
                a->fwd=V(0,0,-1); a->thumb=1;
            } else {
                a->pose=HP_REST; a->hmul=0.55f; a->curl=0.18f;
                a->wx=face_cx+fw*0.32f;
                a->wy=face_bot+fh*0.32f;
                a->up=vnorm(V(0.10f,-0.58f,-0.82f));
                a->fwd=V(0,1,0); a->thumb=-1;
            }
        } else if(reading){
            /* both hands resting while he reads the input box */
            a->pose=HP_REST; a->hmul=0.56f; a->curl=0.16f;
            a->wx=face_cx+sgn*fw*0.30f;
            a->wy=face_bot+fh*0.30f;
            a->up=vnorm(V(sgn*0.10f,-0.58f,-0.82f));
            a->fwd=V(0,1,0);
            a->thumb=side?-1:1;
        } else if(talking){
            /* gesturing: hands arc beside the chin, out of phase,
               fingers opening/closing with the speech rhythm */
            a->pose=HP_OPEN; a->hmul=0.52f;
            a->curl=0.10f+0.22f*(0.5f+0.5f*sinf(T*3.1f+side*2.2f));
            a->wx=face_cx+sgn*(fw*0.52f+sinf(T*1.9f+side*2.6f)*fw*0.035f);
            a->wy=face_bot-fh*0.06f+(side?-bob_r:bob_r)+sinf(T*2.6f+side*1.8f)*fh*0.07f;
            a->up=vnorm(V(sgn*0.22f,1,0.08f));
            a->fwd=V(0,0,-1);
            a->thumb=side?-1:1;
        } else if(recalling && side==0){
            /* reaching toward the memory shelf, palm open to
               receive what flows off the books */
            a->pose=HP_OPEN; a->hmul=0.85f; a->curl=0.30f+0.15f*sinf(T*2.4f);
            a->wx=face_cx-fw*0.50f+sinf(T*1.8f)*fw*0.03f;
            a->wy=face_bot-fh*0.28f+sinf(T*2.4f)*fh*0.05f;
            a->up=vnorm(V(-0.55f,0.75f,0.10f));
            a->fwd=V(0,0,-1);
            a->thumb=1;
        } else if(recalling){
            /* free hand up at his side, not dangling below the plane */
            a->pose=HP_OPEN; a->hmul=0.52f; a->curl=0.30f;
            a->wx=face_cx+fw*0.44f;
            a->wy=face_bot-fh*0.02f-bob_r*0.2f;
            a->up=vnorm(V(0.30f,0.92f,0.10f));
            a->fwd=V(0,0,-1);
            a->thumb=-1;
        } else if((ACTIVITY&UI_ROOM_ACT_LEARNING) && side==0 && SLEEPING){
            /* one hand lifted toward the shelf while he learns in
               his sleep, guiding the stream into the new book */
            a->pose=HP_OPEN; a->hmul=0.78f; a->curl=0.35f+0.12f*sinf(T*1.6f);
            a->wx=face_cx-fw*0.48f;
            a->wy=face_bot-fh*0.10f+sinf(T*1.6f)*fh*0.04f;
            a->up=vnorm(V(-0.45f,0.85f,0.10f));
            a->fwd=V(0,0,-1);
            a->thumb=1;
        } else if(queued && side==0){
            a->pose=HP_HOLD; a->curl=0.95f;
            a->wx=face_cx-fw*0.40f;
            a->wy=face_bot+fh*0.22f+bob_r*0.5f;
            a->up=vnorm(V(-0.10f,0.28f,1));
            a->fwd=V(0,-1,0);
            a->thumb=1;
        } else if(queued){
            a->pose=HP_OPEN; a->hmul=0.75f; a->curl=0.25f;
            a->wx=face_cx+fw*0.55f;
            a->wy=face_bot+fh*0.02f-bob_r+sinf(T*2.0f)*fh*0.04f;
            a->up=vnorm(V(0.20f,1,0.08f));
            a->fwd=V(0,0,-1);
            a->thumb=-1;
        } else if(SLEEPING){ /* lap: palms down, fingers toward viewer, drooping */
            a->pose=HP_REST; a->hmul=0.55f; a->curl=0.22f;
            a->wx=face_cx+sgn*fw*0.28f;
            a->wy=face_bot+fh*0.22f+(side?-bob_r:bob_r)*0.15f;
            a->up=vnorm(V(-sgn*0.10f,-0.62f,-0.78f)); /* toward viewer, droop */
            a->fwd=V(0,1,0);
            a->thumb=side?-1:1;
        } else { /* idle desk rest: palms down on the desk, fingers
                    FORWARD TOWARD THE VIEWER (local +y = -z world).
                    The old up vector was mostly -y, which hung the
                    hands fingers-down like a zombie. */
            a->pose=HP_REST; a->hmul=0.58f;
            a->curl=0.16f+0.05f*sinf(T*0.7f+side*2.0f);
            a->wx=face_cx+sgn*fw*0.34f+sinf(T*0.43f+side*3.0f)*fw*0.020f;
            a->wy=face_bot+fh*0.34f+(side?-bob_r:bob_r)*0.25f;
            a->up=vnorm(V(sgn*0.10f,-0.58f,-0.82f));
            a->fwd=V(0,1,0);
            a->thumb=side?-1:1;
        }
        /* wrists stay inside the room, never clipped at the floor */
        if(a->wx<4)a->wx=4; if(a->wx>RW-4)a->wx=RW-4;
        if(a->wy<face_top+fh*0.45f)a->wy=face_top+fh*0.45f;
        if(a->wy>RH-3.5f)a->wy=RH-3.5f;
    }
    /* Travelling between zones: hands trail behind the movement,
       open, instead of holding the destination pose mid-flight.
       He arrives, then the pose (typing/gesturing/reaching) takes
       over. Blend by travel distance so there is no snap. */
    if(travel>0.30f && !SLEEPING && !working && !reading && !thinking && !twriting){
        float tb=(travel-0.30f)/0.70f; if(tb>1)tb=1;
        for(int side=0;side<2;side++){
            float sgn=side?1.0f:-1.0f;
            float trail_x=face_cx+sgn*fw*0.50f-vel_x*0.04f;
            if(trail_x<4)trail_x=4; if(trail_x>RW-4)trail_x=RW-4;
            float trail_y=face_bot+fh*0.16f+(side?-bob_r:bob_r);
            arms[side].wx+=(trail_x-arms[side].wx)*tb;
            arms[side].wy+=(trail_y-arms[side].wy)*tb;
            if(tb>0.5f){ arms[side].pose=HP_OPEN; arms[side].tap=0; }
            arms[side].curl=arms[side].curl*(1-tb)+0.28f*tb;
        }
    }
    /* smooth wrist + curl across state changes (no pose snaps) */
    {
        static float cur_wx[2],cur_wy[2],cur_curl[2]; static int arms_init;
        /* working wrists are pinned to the keyboard in world
           space below; smoothing them in face-relative cells made
           them lag and orbit all over/under the PC as the face
           moved, so they take their target directly */
        float wk=working?1.0f:1.0f-expf(-dt*6.0f);
        for(int side=0;side<2;side++){
            float tc=arms[side].curl>=0?arms[side].curl:0.15f;
            if(!arms_init){ cur_wx[side]=arms[side].wx; cur_wy[side]=arms[side].wy; cur_curl[side]=tc; }
            cur_wx[side]+=(arms[side].wx-cur_wx[side])*wk;
            cur_wy[side]+=(arms[side].wy-cur_wy[side])*wk;
            cur_curl[side]+=(tc-cur_curl[side])*wk;
            arms[side].wx=cur_wx[side]; arms[side].wy=cur_wy[side];
            arms[side].curl=cur_curl[side];
        }
        arms_init=1;
    }
    /* Carry the arms with the face plane: wrist targets (authored
       in face-relative cells above) and hand orientations are
       placed through the entity basis at the plane's depth, then
       projected. Turning toward the terminal/shelf foreshortens
       the far arm, brings the near hand closer/bigger, and the
       shoulders (IK anchors) rotate with the head instead of
       staying pinned to a flat portrait. */
    float sho_cx[2],sho_cy[2];
    /* write animation: where the marker is on the board this frame.
       The hand travels along the item's rows in step with the ink
       appearing (wb_draw uses the same progress), so the line is
       written right under his hand. */
    v3 penW=V(WB_X0,WB_Y1,WB_Z-0.06f); float pinK=0.0f;
    if(twriting){
        int it=TW_ITEM>=0&&TW_ITEM<UI_TW_MAX_TODOS?TW_ITEM:0;
        int r0=WB_FIRST[it],r1=WB_LAST[it];
        if(WB_NROWS<1){ r0=0; r1=0; }
        else { if(r0>=WB_NROWS)r0=WB_NROWS-1; if(r1>=WB_NROWS)r1=WB_NROWS-1; }
        if(r0<0)r0=0;
        if(r1<r0)r1=r0;
        int total=0; for(int r=r0;r<=r1;r++) total+=WB_ROWS[r].len;
        float dtp=(float)(tw_dt-TW_WALK)/TW_WRITE;
        float ph=dtp<0?0:dtp>1?1:dtp;
        int k=(int)(ph*(float)total+0.5f);
        int rr=r0,cc=0;
        for(int r=r0;r<=r1;r++){
            int l=WB_ROWS[r].len;
            if(k>l){ k-=l; } else { rr=r; cc=k; break; }
        }
        if(cc>=WB_ROWS[rr].len)cc=WB_ROWS[rr].len-1;
        if(cc<0)cc=0;
        v3 pt=wb_point(cc,rr);
        /* wobble: the hand does not glide like a printer */
        float wob=sinf(T*9.0f)*0.045f;
        /* wrist sits below-left of the marker tip */
        penW=V(pt.x-0.32f+sinf(T*1.9f)*0.06f,pt.y-0.52f+wob,pt.z-0.22f);
        /* pin once he has arrived at the board */
        pinK=(0.30f-travel)/0.30f; if(pinK<0)pinK=0; if(pinK>1)pinK=1;
        pinK=pinK*pinK*(3.0f-2.0f*pinK);
    }
    for(int side=0;side<2;side++){
        float sgn=side?1.0f:-1.0f;
        float su=sgn*sho_dx/(fw/2.0f), sv=-(sho_y-face_cy)/(fh/2.0f);
        proj_cell(ENTITY_WORLD(su,sv,-0.05f),&sho_cx[side],&sho_cy[side]);
        float u=(arms[side].wx-face_cx)/(fw/2.0f);
        float v=-(arms[side].wy-face_cy)/(fh/2.0f);
        v3 P=ENTITY_WORLD(u,v,0.45f/plane_hw); /* hands in front of plane */
        arms[side].right=eR;
        int wpin=(twriting&&side==1);
        if(working && travel<=0.30f){
            /* ON the keyboard: wrist pinned to the key cluster in
               world space (KB_* geometry), palm just above the key
               tops, fingers along the keyboard toward the screen,
               curling down onto the keys, per-finger taps. Blend
               in by travel so he glides onto the keys on arrival
               and lifts off when he leaves for the main window. */
            float bob_y=(side?cosf(T*7.0f):sinf(T*7.0f))*0.004f;
            v3 KP=V(side?KB_WRIST_RX:KB_WRIST_LX,
                    KB_KEY_Y+0.18f+bob_y,KB_Z0+0.02f);
            float kb=(0.30f-travel)/0.30f; if(kb>1)kb=1;
            kb=kb*kb*(3.0f-2.0f*kb);
            P=vadd(vmul(P,1.0f-kb),vmul(KP,kb));
            if(kb>0.5f){
                arms[side].right=V(1,0,0); /* across the key rows */
                arms[side].up=vnorm(V((side?1.0f:-1.0f)*0.06f,0.15f,0.99f));
                arms[side].fwd=vnorm(V(0,1,-0.20f)); /* palm down */
            }
        } else if(wpin){
            /* ON the board: wrist pinned to the marker point on the
               board plane, fingers toward the board, slight curl. */
            P=vadd(vmul(P,1.0f-pinK),vmul(penW,pinK));
            if(pinK>0.5f){
                arms[side].right=V(1,0,0);
                arms[side].up=vnorm(V(0.22f,0.94f,-0.24f));
                arms[side].fwd=vnorm(V(0.0f,0.24f,-0.97f));
            }
        }
        proj_cell(P,&arms[side].wx,&arms[side].wy);
        if(arms[side].wx<3)arms[side].wx=3; if(arms[side].wx>RW-3)arms[side].wx=RW-3;
        if(arms[side].wy<2)arms[side].wy=2; if(arms[side].wy>RH-3)arms[side].wy=RH-3;
        arms[side].wz=P.z;
        arms[side].dscale=cur_jz/(P.z>1.5f?P.z:1.5f);
        if(arms[side].dscale>1.20f)arms[side].dscale=1.20f; /* near hand must not balloon */
        if(working && travel<=0.30f){
            /* hand sized to the keyboard it sits on: fingertip
               extent ~0.62 world from the wrist at the front
               edge, so fingertips land on the keys (back edge
               KB_Z1) instead of sliding under the monitor --
               the old 0.85 extent overshot the whole keyboard */
            arms[side].hmul=(0.62f/1.30f)/(hscale*arms[side].dscale);
        } else if(wpin && pinK>0.5f){
            /* hand sized to the board: about two text lines tall,
               so writing stays readable as a hand on the board */
            arms[side].hmul=(0.80f/1.30f)/(hscale*arms[side].dscale);
        } else {
            /* rotate hand orientation with the entity (local +z,
               away from camera in the authored poses, maps to
               -normal) */
            v3 up=arms[side].up, fw2=arms[side].fwd;
            arms[side].up=vnorm(vadd(vadd(vmul(eR,up.x),vmul(eU,up.y)),vmul(eN,-up.z)));
            arms[side].fwd=vnorm(vadd(vadd(vmul(eR,fw2.x),vmul(eU,fw2.y)),vmul(eN,-fw2.z)));
        }
    }
    (void)neck_x;
    /* two-bone IK in physical cell units (x=cols, y=rows*2),
       bone lengths scaled by each arm's depth */
    v3 sho_w[2],elb_w[2],wri_w[2];
    for(int side=0;side<2;side++){
        float L1=fh*0.31f*2.0f*arms[side].dscale, L2=fh*0.29f*2.0f*arms[side].dscale;
        float sgn=side?1.0f:-1.0f;
        float sx=sho_cx[side], sy=sho_cy[side];
        float wx=arms[side].wx, wy=arms[side].wy;
        float dx=wx-sx, dy=(wy-sy)*2.0f;
        float d=sqrtf(dx*dx+dy*dy);
        float maxd=(L1+L2)*0.985f, mind=fabsf(L1-L2)*1.05f+0.01f;
        if((working && travel<=0.30f) || (twriting && side==1 && pinK>0.5f)){
            /* wrist is pinned (keyboard / board): extend the
               (invisible) bones to reach it, never clamp the
               hand off the keys or the board */
            if(d>maxd){ float ext=d/maxd; L1*=ext; L2*=ext; maxd=d; }
        }
        if(d>maxd){ dx*=maxd/d; dy*=maxd/d; d=maxd; wx=sx+dx; wy=sy+dy/2.0f; arms[side].wx=wx; arms[side].wy=wy; }
        if(d<mind){ dx*=mind/(d+1e-4f); dy*=mind/(d+1e-4f); d=mind; }
        float a1=(L1*L1-L2*L2+d*d)/(2*d);
        float hh=sqrtf(fmaxf(0.0f,L1*L1-a1*a1));
        float ux=dx/d, uy=dy/d;
        /* elbow pole: outward + down, never across the face */
        float px=-uy*sgn, py=ux*sgn;
        if(py<0){ px=-px; py=-py; }
        float ex=sx+ux*a1+px*hh, ey=sy+(uy*a1+py*hh)/2.0f;
        sho_w[side]=CELL2WORLDZ(sx,sy,arms[side].wz+0.35f);
        elb_w[side]=CELL2WORLDZ(ex,ey,arms[side].wz+0.10f);
        wri_w[side]=CELL2WORLDZ(wx,wy,arms[side].wz);
    }
    (void)sho_w; (void)elb_w; /* invisible: bounds only */
    #undef CELL2WORLDZ
    /* Invisible wireframe: the IK chain above only BOUNDS hand
       movement anatomically. Nothing of it renders. Hands only,
       behind face ink. No drop shadow, no square border. */

    /* hands + held queue sheet; one path for GPU soup and CPU */
    #define DRAW_HANDS() do{ \
        for(int side=0;side<2;side++) \
            draw_hand3d(arms[side].pose,wri_w[side],arms[side].right,arms[side].up,arms[side].fwd, \
                        hscale*arms[side].hmul*arms[side].dscale,arms[side].thumb,arms[side].tap,arms[side].curl); \
        if(queued){ /* the sheet he is holding, bent slightly */ \
            v3 o=wri_w[0]; float ps=hscale*1.15f*arms[0].dscale; \
            v3 r=eR,u=eU; /* sheet held up in his plane, turned with him */ \
            v3 c0=vadd(o,vadd(vmul(r,-0.42f*ps),vmul(u,0.28f*ps))); \
            v3 c1=vadd(o,vadd(vmul(r, 0.42f*ps),vmul(u,0.28f*ps))); \
            v3 c2=vadd(o,vadd(vmul(r, 0.46f*ps),vmul(u,1.25f*ps))); \
            v3 c3=vadd(o,vadd(vmul(r,-0.46f*ps),vmul(u,1.25f*ps))); \
            quad(c0,c1,c2,c3,M_PAPER); \
            for(int ln=0;ln<3;ln++){ float t=0.55f+ln*0.22f; \
                v3 l0=vadd(o,vadd(vmul(r,-0.32f*ps),vmul(u,t*ps))); \
                v3 l1=vadd(o,vadd(vmul(r,(0.05f+ln*0.08f)*ps),vmul(u,t*ps))); \
                v3 l2=vadd(l1,vmul(u,0.05f*ps)); v3 l3=vadd(l0,vmul(u,0.05f*ps)); \
                quad(l0,l1,l2,l3,M_DARK); } \
        } \
    }while(0)
    /* room (CPU raster) -> braille text on the CRT glass and the wall
       board -> oval fade -> blit -> hands over everything -> face ink.
       Hands are a second framebuffer pass, so they naturally occlude
       the monitor text and the todo list like real depth. */
    {
        ui_mon_line_t mlines[24];
        int mn=0;
        if(monitor_lines) mn=monitor_lines(monitor_ud,mlines,24);
        mon_draw(mlines,mn);
        wb_draw(T);
    }
    apply_oval_fade(face_cx,face_top,fw,fh,cur_yaw,cur_pitch);
    attrset(A_NORMAL); /* tone clamp guard: no leaked A_BOLD brightening walls */
    blit_braille(0);
    fb_clear();
    DRAW_HANDS();
    blit_braille(1);
    /* ---- memory / terminal particle streams ----
       Learning: particles flow Jerry -> shelf and converge on
       the new book forming there. Recall: particles flow shelf
       -> Jerry, off the glowing book into his head. Terminal:
       code particles stream from his hands into the screen
       while he outputs code/info there. Quadratic bezier paths
       with per-particle phase/jitter, glyphs brightening toward
       the destination. Drawn over the room, under the face ink. */
    {
        typedef struct { float x0,y0,x1,y1,lift,speed; int n,col; } stream_t;
        stream_t streams[3]; int nstreams=0;
        /* stream endpoints on the turned face plane / his hands */
        float head_x,head_y;
        proj_cell(ENTITY_WORLD(-0.60f,0.16f,0.10f),&head_x,&head_y);
        if(ACTIVITY&UI_ROOM_ACT_LEARNING){
            float bx,by; proj_cell(V(NEW_BOOK_X+0.075f,-0.4f+1.05f+0.45f,13.1f),&bx,&by);
            streams[nstreams++]=(stream_t){head_x,head_y,bx,by,
                -h*0.10f,0.16f,56,UI_COL_JERRY_TXT};
        }
        if(ACTIVITY&UI_ROOM_ACT_RECALL){
            float bx,by; proj_cell(V(NEW_BOOK_X+0.075f,-0.4f+2.10f+0.45f,13.1f),&bx,&by);
            streams[nstreams++]=(stream_t){bx,by,head_x,head_y,
                -h*0.12f,0.20f,56,UI_COL_STREAM};
        }
        if((ACTIVITY&UI_ROOM_ACT_TERMINAL)&&working){
            float tx,ty; proj_cell(V(TERM_CX,-0.30f,12.35f),&tx,&ty);
            streams[nstreams++]=(stream_t){arms[1].wx,arms[1].wy,tx,ty,
                -h*0.05f,0.30f,36,UI_COL_STREAM};
        }
        static const char *glyphs[5]={"·",":","*","+","*"};
        for(int si=0;si<nstreams;si++){
            stream_t *st=&streams[si];
            float mx=(st->x0+st->x1)/2.0f, my=(st->y0+st->y1)/2.0f+st->lift;
            for(int i=0;i<st->n;i++){
                float ph=fmodf((float)T*st->speed+(float)i/st->n,1.0f);
                float u=1-ph;
                float px=u*u*st->x0+2*u*ph*mx+ph*ph*st->x1;
                float py=u*u*st->y0+2*u*ph*my+ph*ph*st->y1;
                /* jitter + swirl, widest mid-flight */
                float sw=sinf(ph*3.14159f);
                px+=sinf(i*12.9898f+T*2.7f)*1.6f*sw;
                py+=cosf(i*78.233f+T*2.1f)*0.8f*sw;
                int ix=x+(int)lroundf(px), iy=y+(int)lroundf(py);
                if(ix<x+1||ix>=x+w-1||iy<y+1||iy>=y+h-1) continue;
                int gi=(int)(ph*5); if(gi>4)gi=4;
                attr_t a=ui_col(st->col)|A_BOLD;
                attron(a); mvaddstr(iy,ix,glyphs[gi]); attroff(a);
            }
        }
    }
    /* face: original art/palette/glyphs, ink particles only over
       the room and its blended oval fade -- no square block. The
       particles sit on the entity plane (ui->entity_*) and are
       perspective-projected by face_art, relief and all. */
    ui->face_over_room=true;
    if(face_draw)face_draw(face_ud);
    ui->face_over_room=false;
    if(SLEEPING){ /* zzz drift up from his head, cycling */
        float zbase_x,zbase_y;
        proj_cell(ENTITY_WORLD(0.76f,0.50f,0.10f),&zbase_x,&zbase_y);
        attron(COLOR_PAIR(UI_COL_INFO)|A_DIM);
        for(int i=0;i<3;i++){
            float ph=fmodf((float)T*0.35f+i/3.0f,1.0f);
            int zx=x+(int)(zbase_x+ph*4.0f);
            int zy=y+(int)(zbase_y-ph*4.0f);
            if(zy>y&&zx<x+w-1) mvaddstr(zy,zx,ph<0.4f?"z":ph<0.75f?"z":"Z");
        }
        attroff(COLOR_PAIR(UI_COL_INFO)|A_DIM);
    }
    /* No square border around the face: blended oval fade only.
       (Hand drop-shadow and lamp cone stay removed.) */
    {
        double ms=mono_ms()-frame_t0;
        room_frames++; room_ms_total+=ms;
        if(room_frames<=10||room_frames%50==0||getenv("JERRY3_ROOM_DEBUG"))
            if(getenv("JERRY3_ROOM_DEBUG")) fprintf(stderr,"jerry3 room: frame %d %.1fms %dx%d COLORS=%d COLOR_PAIRS=%d\n",room_frames,ms,w,h,COLORS,COLOR_PAIRS);
        if(!force&&room_frames>=10&&room_ms_total/room_frames>80.0){
            room_disabled=1;
            fprintf(stderr,"jerry3 room: avg %.1fms/frame too slow, disabling room (face only), JERRY3_ROOM=force overrides\n",
                    room_ms_total/room_frames);
        }
    }
}
