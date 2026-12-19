#include "world.hpp"

API int version(){
#ifdef SPECIALIZED
    return -int(sizeof(Job));
#else
    return int(sizeof(Job));
#endif
}

API int masks_overlap(int a,int b,int dx,int dy){ return pixels(a,b,dx,dy); }

API World* begin_replay(Job *j){
    try { return new World(*j); } catch(...){return nullptr;}
}
API int advance(World *w,int count){
    try {
        if(!w || w->tick+count>w->job.frames)return -1;
        while(count--)w->step(w->job.controls+2*w->tick);
        return 0;
    } catch(...){return -2;}
}
API void end_replay(World *w){w->finish();delete w;}

static void run(Job &j){
    World w(j);
    w.snapshot();
    for(int i=0;i<j.frames;i++){
        w.step(j.controls+i*2);
        w.snapshot();
    }
    w.finish();
}

API int batch(Job *jobs,int count,int threads){
    try {
        for(int i=0;i<count;i++)run(jobs[i]);
        return 0;
    }catch(...){return -1;}
}
