#include "policy.hpp"
#include "coded.hpp"

API int version(){
#ifdef SPECIALIZED
    return -int(sizeof(Job));
#else
    return int(sizeof(Job));
#endif
}

API int masks_overlap(int a,int b,int dx,int dy){ return pixels(a,b,dx,dy); }

static bool supported(const Job &j){
#ifdef SPECIALIZED
    if(j.first)return false;
#endif
    return j.frames>0 && j.frames<=7200 && j.seeds && (j.controls||
        (j.rows && !(j.first&&j.mode) && j.pilot[0].weights && (j.mode||j.pilot[1].weights)));
}
API World* begin_replay(Job *j){
    if(!supported(*j)||!j->controls)return nullptr;
    try { return new World(*j); } catch(...){return nullptr;}
}
API int advance(World *w,int count){
    try {
        if(!w || count<0 || count>w->job.frames-w->tick)return -1;
        while(count--)w->step(w->job.controls+2*w->tick);
        return 0;
    } catch(...){return -2;}
}
API void end_replay(World *w){w->finish();delete w;}

API int fixed_script(Job *j)try{
    Memory m;
    Random rng;
    rng.seed(j->seeds+1250);
    for(int i=0;i<j->frames;i++){
        auto raw=j->raw+(i*2+1)*682;
        if(!raw[25]){m={};j->applied[i*2+1]=-1;}
        else j->applied[i*2+1]=j->mode==2?View(raw).original(rng):Coded(raw,m).decide();
    }
    return 0;
}catch(...){return -1;}

struct Control {
    std::atomic<bool> stop{false};
    std::atomic<int> done{0};
};
API Control* control_new(){return new(std::nothrow) Control();}
API void cancel(Control *c){c->stop=true;}
API int completed(Control *c){return c->done.load();}
API void control_free(Control *c){delete c;}

static bool run(Job &j, Control &control){
    if(!supported(j))throw std::invalid_argument("unsupported job");
    World w(j);
    Random rng;
    rng.seed(j.seeds+1250);
    Recorder rec;
    Memory memory;
    w.snapshot();
    for(int i=0;i<j.frames;i++){
        if(!(i%16)&&control.stop)return false;
        int picks[]={-1,-1};
        const int *ctl=j.controls?j.controls+i*2:picks;
        if(!j.rows){ w.step(ctl);w.snapshot();continue; }
        Body before[]={w.ships[0],w.ships[1]};
        for(int k=0;k<2;k++)if(before[k].active()){
            double raw[682]; float row[682];
            observe(w,k,rec.history[k],raw);
            if(k&&j.mode){
                if(!j.controls){
                    if(j.mode==2)picks[k]=View(raw).original(rng);
                    else picks[k]=Coded(raw,memory).decide();
                }
                continue;
            }
            standardize(j.pilot[k],raw,row);
            int idx;
            if(j.controls)idx=int(std::find(actions,actions+24,ctl[k])-actions);
            else {
                idx=neural(j.pilot[k],row,j.logits?j.logits+24*(i*2+k):nullptr);
                picks[k]=actions[idx];
            }
            if(idx==24)throw std::logic_error("invalid mask");
            if(!k)rec.save(j,row,idx);
        }
        if(j.applied)std::copy_n(ctl,2,j.applied+i*2);
        w.step(ctl);
        rec.score(w,before);
        if(before[1].id!=w.ships[1].id)memory={};
        w.snapshot();
    }
    if(j.rows)rec.finish(w);
    w.finish();
    return true;
}

// No worker ever borrows another job's output or RNG. Join even after failure.
API int generate(Job *jobs,int count,int threads,Control *control){
    if(!control||count<0||threads<1)return -1;
    std::atomic<int> next{0};
    std::atomic<bool> failed{false};
    auto worker=[&](){
        try {
            while(!control->stop){
                int index=next++;
                if(index>=count || !run(jobs[index],*control))break;
                ++control->done;
            }
        }catch(...){failed=true;control->stop=true;}
    };
    std::vector<std::thread> pool;
    try {
        pool.reserve(min(count,threads));
        for(int i=1;i<min(count,threads);i++)pool.emplace_back(worker);
        worker();
    }catch(...){failed=true;control->stop=true;}
    for(auto &thread:pool)thread.join();
    return failed?-1:control->stop?1:0;
}
API int batch(Job *jobs,int count,int threads){
    Control control;
    return generate(jobs,count,threads,&control);
}
