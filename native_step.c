/* Numerically identical to the archived Python mj_step loop; all decisions,
   signal processing and data splits live in Python. Compile against MuJoCo 3.3.7. */
#include <math.h>
#include <mujoco/mujoco.h>

int push_rollout(const mjModel *model, mjData *data, int count,
                 const double *tip, const double *velocity, const double *initial,
                 int block, int rod, double *poses, double *forces) {
    mj_resetData(model, data);
    for (int j = 0; j < 7; ++j) data->qpos[j] = initial[j];
    for (int i = 0; i < count; ++i) {
        data->qpos[7] = tip[2*i];
        data->qpos[8] = tip[2*i+1];
        data->qvel[6] = velocity[2*i];
        data->qvel[7] = velocity[2*i+1];
        mj_step(model, data);
        double fx = 0, fy = 0;
        for (int j = 0; j < data->ncon; ++j) {
            const mjContact *c = data->contact+j;
            if (!((c->geom1==block && c->geom2==rod) ||
                  (c->geom1==rod && c->geom2==block))) continue;
            mjtNum wrench[6];
            mj_contactForce(model, data, j, wrench);
            const int sign = c->geom2==rod ? 1 : -1;
            fx += sign*(c->frame[0]*wrench[0]+c->frame[3]*wrench[1]+c->frame[6]*wrench[2]);
            fy += sign*(c->frame[1]*wrench[0]+c->frame[4]*wrench[1]+c->frame[7]*wrench[2]);
        }
        forces[2*i] = fx;
        forces[2*i+1] = fy;
        const double w=data->qpos[3], x=data->qpos[4], y=data->qpos[5], z=data->qpos[6];
        poses[3*i] = data->qpos[0];
        poses[3*i+1] = data->qpos[1];
        poses[3*i+2] = atan2(2*(w*z+x*y), 1-2*(y*y+z*z));
        if (!isfinite(poses[3*i]+poses[3*i+1]+poses[3*i+2]+fx+fy)) return -1;
    }
    for (int k = mjWARN_BADQPOS; k <= mjWARN_BADCTRL; ++k)
        if (data->warning[k].number) return -(k+2);
    return 0;
}
