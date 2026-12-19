#include "sample.hpp"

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
    Recorder rec;
    w.snapshot();
    for(int i=0;i<j.frames;i++){
        if(!j.controls)throw std::logic_error("missing actions");
        const int *ctl=j.controls+i*2;
        if(j.rows){
            Body before[]={w.ships[0],w.ships[1]};
            for(int k=0;k<2;k++)if(before[k].active()){
                double raw[682]; float row[682];
                observe(w,k,rec.history[k],raw);
                if(!k){
                    standardize(j.pilot[k],raw,row);
                    int idx=int(std::find(actions,actions+24,ctl[k])-actions);
                    if(idx==24)throw std::logic_error("invalid mask");
                    rec.save(j,row,idx);
                }
            }
            w.step(ctl);
            rec.score(w,before);
        }else w.step(ctl);
        w.snapshot();
    }
    if(j.rows)rec.finish(w);
    w.finish();
}

API int batch(Job *jobs,int count,int threads){
    try {
        for(int i=0;i<count;i++)run(jobs[i]);
        return 0;
    }catch(...){return -1;}
}
