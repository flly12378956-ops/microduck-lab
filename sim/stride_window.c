/* Optional Linux CPU acceleration for the pinned, offline F00 MuJoCo model.
 * Advance only five simulated milliseconds per call. The isolated Python
 * policy consumes a sensor reading before the next window can be simulated.
 * All observations for scoring stay on the physics side of that boundary.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <mujoco/mujoco.h>

enum { WINDOWS=2800, GOALS=1400, JOINTS=10, SUBSTEPS=20 };

static const int pads[]={16,17,18,19,30,31,32,33};
static const int foot[]={6,11};

static void surface(mjModel *m, const mjData *d, int i, const double *a) {
    if (a[0]==2) {
        for (int j=0;j<8;j++) {
            const int g=pads[j];
            const double x=d->geom_xpos[3*g] - .053;
            m->geom_friction[3*g]=(x>=0 && x<.027) ? .41 : a[1];
        }
    } else if (a[0]==1) {
        const int t=i-2*(int)a[3];
        if (t==9470 || t==11110) {
            const double v=(t==9470) ? a[2] : a[1];
            for (int j=0;j<m->ngeom;j++) m->geom_friction[3*j]=v;
        }
    }
}

static int record(const mjModel *m, const mjData *d, double *r) {
    r[0]=r[1]=0;
    for (int j=0;j<d->ncon;j++) {
        const mjContact *c=d->contact+j;
        const int g=c->geom[0]==0 ? c->geom[1] : c->geom[1]==0 ? c->geom[0] : -1;
        int leg;
        if (g>=16 && g<=19) leg=0;
        else if (g>=30 && g<=33) leg=1;
        else continue;
        const double nz=c->frame[2]*(c->geom[0]==0 ? 1.0 : -1.0);
        double wrench[6];
        mj_contactForce(m,d,j,wrench);
        if (nz>.5 && wrench[0]>0) r[leg]+=wrench[0]*nz;
    }
    for (int leg=0;leg<2;leg++) {
        const int b=foot[leg];
        memcpy(r+2+9*leg,d->xmat+9*b,9*sizeof(double));
        memcpy(r+20+3*leg,d->xpos+3*b,3*sizeof(double));
        double z=INFINITY;
        for (int j=0;j<4;j++) {
            const int p=pads[4*leg+j], k=m->geom_dataid[p];
            if (k<0 || k>=m->nmesh) return -1;
            const double *u=d->geom_xmat+9*p+6;
            const float *v=m->mesh_vert+3*m->mesh_vertadr[k];
            double local=INFINITY;
            for (int l=0;l<m->mesh_vertnum[k];l++,v+=3) {
                const double h=u[0]*v[0]+u[1]*v[1]+u[2]*v[2];
                if(h<local) local=h;
            }
            const double h=d->geom_xpos[3*p+2]+local;
            if(h<z) z=h;
        }
        r[26+leg]=z;
    }
    return 0;
}

int md_window(mjModel *m, mjData *d, int window, const double *a, const int32_t *order,
              const double *commands, double *history, double *contacts) {
    if (!m || !d || mj_version()!=mjVERSION_HEADER || sizeof(mjtNum)!=sizeof(double) ||
        m->nq!=17 || m->nv!=16 || m->nu!=JOINTS || m->ngeom!=36 || m->nbody!=12 ||
        window < -1 || window>=WINDOWS) return -2;
    if (window<0) {
        surface(m,d,0,a);
        mj_forward(m,d);
        return 0;
    }
    const int sample=window/2;
    double *r=history+sample*43;
    for (int i=window*10;i<window*10+10;i++) {
        if (order[i]<0 || order[i]>sample+1) return -3;
        const double *u=commands+order[i]*JOINTS;
        const int active=i>=2*a[7] && i<2*a[8];
        const double limit=active ? a[4] : 1.43825;
        const double intercept=active ? a[5] : 4.0425;
        const double speed=active ? a[6] : 6.5633333333;
        int saturated=0;
        for (int j=0;j<JOINTS;j++) {
            const double v=d->qvel[j+6];
            const double demand=40.0*(u[j]-d->qpos[j+7])-.6*v;
            double cap=limit;
            if(demand*v>0) {
                const double candidate=intercept*(1.0-fabs(v)/speed);
                if(candidate<cap) cap=candidate<0 ? 0.0 : candidate;
            }
            m->actuator_forcerange[2*j]=-cap;
            m->actuator_forcerange[2*j+1]=cap;
            d->ctrl[j]=u[j];
            if (fabs(demand)>cap+1e-6) saturated=1;
            if (fabs(demand)>r[j+33]) r[j+33]=fabs(demand);
        }
        mj_step(m,d);
        if (saturated) {
            if (r[31]==0) r[32]=.5*i;
            r[31]+=1;
        }
        for (int j=0;j<JOINTS;j++) {
            const double y=fabs(d->actuator_force[j]);
            if(y>r[17+j]) r[17+j]=y;
        }
        if (i%2==0 && record(m,d,contacts+28*(i/2))) return -4;
        if (i%SUBSTEPS==0) {
            mj_forward(m,d);
            memcpy(r,d->qpos,17*sizeof(double));
            memcpy(r+27,d->subtree_com+3,3*sizeof(double));
            r[30]=d->xmat[17];
            if(d->qpos[2]<.145 || r[30]<.8660254037844386) return 1;
        }
        if(i+1<GOALS*SUBSTEPS) {
            surface(m,d,i+1,a);
            if((i+1)%10==0) mj_forward(m,d);
        }
    }
    return 0;
}
