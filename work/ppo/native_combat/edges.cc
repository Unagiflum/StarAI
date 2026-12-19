// Native invariants in small worlds which are rare in the random grid.
#include "coded.hpp"
#include <cstdio>
#define CHECK(test) do { if(!(test)) { std::printf("line %d failed\n",__LINE__); return 1; } } while(0)

int main(){
    u32 seeds[1875],expected[2048];
    FILE *input=nullptr;
    CHECK(!fopen_s(&input,"states.bin","rb"));
    CHECK(fread(seeds,4,1875,input)==1875);
    CHECK(fread(expected,4,2048,input)==2048);
    fclose(input);
    Random r;
    r.seed(seeds);
    for(u32 value:expected)CHECK(r.next()==value);
    CHECK(axis(4000)==4000 && axis(-4000)==-4000);
    CHECK(delta({7999,0},{1,7999}).x==2);
    CHECK(rounded(2.5)==2 && rounded(-3.5)==-4);
    CHECK(half(-0.f)==0x8000 && half(1.f)==0x3c00 && half(0x1p-24f)==1);
    Job j{};
    j.frames=7200;j.seeds=seeds;j.hp[0]=20;j.hp[1]=18;
    World w(j);
    Body &a=w.ships[0],&b=w.ships[1];
    a.p=a.prev={2000,2000}; b.p=b.prev={6000,6000}; a.v=b.v={};
    a.energy=3;
    w.input<Yehat>(0,16);
    CHECK(!a.energy && w.shielded(a));
    w.damage(a,4,2);
    CHECK(a.hp==20 && !w.hits[0].amount);
    ++w.tick;
    w.update();
    CHECK(w.shielded(a));
    a.energy=3;a.a2=1;
    w.input<Yehat>(0,16); w.prune();
    CHECK(w.shielded(a) && w.objects.count==9);
    for(int k=0;k<10;k++){++w.tick;w.update();w.prune();}
    CHECK(!w.shielded(a));
    w.input<Earthling>(1,8);
    Body &shot=*w.objects.items[w.objects.count-1];
    CHECK(shot.kind==Nuke && shot.ttl==60);
    w.track(shot); CHECK(abs(shot.v.length()-40)<1e-10);
    w.tick+=23;
    shot.ttl=37; w.track(shot); CHECK(abs(shot.v.length()-80)<1e-10);
    for(auto o:w.objects)if(o->kind==Rock)o->p={4000,4000};
    shot.p=b.p;
    CHECK(!w.defend(b,a));
    ++w.tick;--shot.ttl;
    CHECK(w.defend(b,a));
    int old=a.id,other=b.id;
    w.damage(a,20,2);w.damage(b,18,1);
    w.aftermath();
    CHECK(a.id!=old && b.id!=other && !w.wait && a.entry==35 && b.entry==35);
    for(auto o:w.objects)CHECK(o->owner!=old && o->owner!=other);
    for(int k=0;k<35;k++){++w.tick;w.aftermath();}
    CHECK(a.active() && b.active());
    w.damage(b,18,1);w.aftermath();
    CHECK(b.absent && w.wait==w.tick+72);
    for(int k=0;k<71;k++){++w.tick;w.aftermath();CHECK(b.absent);}
    ++w.tick;w.aftermath();
    CHECK(!b.absent && b.entry==35);
    History h;double row[682];
    observe(w,0,h,row);CHECK(!row[127]);
    for(int k=0;k<22;k++){++w.tick;w.aftermath();}
    observe(w,0,h,row);CHECK(row[127] && !b.active());
    // Coded Earthling must ignore a revealed hull until it is trackable.
    // The controller may still request point defence against incoming fire.
    double x[682]{};
    x[127]=x[131]=1;x[132]=.5;
    x[140]=x[144]=1;x[145]=.025;
    Memory memory;
    CHECK(!(Coded(x,memory).decide()&16));
    x[107]=1;
    CHECK(Coded(x,memory).decide()&16);
    x[107]=0;x[153]=x[157]=1;x[158]=1;
    CHECK(Coded(x,memory).decide()&16);
    Recorder empty;
    empty.finish(w);
    CHECK(!j.result[10] && !j.result[12]);
    bool stopped=false;
    try{for(int i=0;i<=capacity;i++)w.create(Bolt,1);}
    catch(const std::overflow_error &){stopped=true;}
    CHECK(stopped);
    std::puts("Native edge checks passed");
}
