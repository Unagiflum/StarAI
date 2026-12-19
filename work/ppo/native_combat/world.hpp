#pragma once
#include "core.hpp"

struct Group {
    Body *items[capacity];
    int count=0;
    void add(Body &b) {
        if(count>=capacity) throw std::overflow_error("world capacity");
        items[count++]=&b;
    }
    auto begin() const { return items; }
    auto end() const { return items+count; }
};

struct Hit { int victim,source,amount; bool kill; };

struct World {
    Job &job;
    Random rng;
    int tick=0,sequence=0,events=0,wait=0,pending=0,peak=0,contacts=0;
    Body ships[2]{}, pool[capacity]{};
    Group objects;
    // Point defence uses the previous tracking lists. Natural expiry removes
    // a projectile from the world but leaves the last tracked object alive.
    Body expired[capacity];
    int expiredCount=0;
    Hit hits[capacity];
    int hitCount=0;

    Body &create(int kind,int side=0){
        for(auto &b:pool) if(!b.id) {
            b={}; b.kind=kind; b.side=side; b.born=tick; b.id=++sequence;
            objects.add(b); return b;
        }
        throw std::overflow_error("body pool");
    }
    void prune(){
        int n=0;
        for(auto b:objects){
            if(b->removed){
                if(b->shot()||b->kind==Laser) ++events;
                b->id=0;
            } else objects.items[n++]=b;
        }
        objects.count=n;
    }
    bool shielded(const Body &s) const {
        for(auto b:objects) if(b->kind==Shield && b->owner==s.id && !b->removed)return true;
        return false;
    }
    void spawn(int i,int heading) {
        Body &s=ships[i]; s={};
#ifdef SPECIALIZED
        s.kind=i;
#else
        s.kind=job.first^i;
#endif
        s.id=++sequence; s.side=i+1; s.born=tick; s.heading=heading;
        s.hp=job.hp[i]; s.energy=s.maxEnergy(); s.credits=4;s.spend=s.cooldown();
        for(int attempt=0;attempt<1000;attempt++){
            s.p=s.prev=rng.position();
            bool ok=true;
            for(auto other:objects)
                if(other->kind!=Shield && other->kind!=Laser && overlap(s,*other,s.p,other->p)){
                    ok=false;break;
                }
            if(ok){ objects.add(s);return; }
        }
        throw std::runtime_error("ship placement");
    }
    // Conservative swept camera bounds, including the discontinuous half-arena crossing.
    bool visible(Vec p){
        Body &a=ships[0],&b=ships[1];
        if(a.absent||b.absent){
            Body &s=a.absent?b:a;
            Vec v=delta(s.prev,s.p),d=delta((s.prev+v*.5).wrapped(),p);
            double margin=54.5+(1440+max(abs(v.x),abs(v.y)))/960;
            return abs(d.x)<=720+abs(v.x)*.5+margin && abs(d.y)<=720+abs(v.y)*.5+margin;
        }
        Vec before=delta(a.prev,b.prev),after=delta(a.p,b.p);
        Vec va=delta(a.prev,a.p),vb=delta(b.prev,b.p),v=(va+vb)*.5;
        Vec mid=((a.prev+before*.5).wrapped()+v*.5).wrapped();
        bool x=abs(after.x-before.x)>4000, y=abs(after.y-before.y)>4000;
        double size=(x||y)?4000:min(4000.,max(960.,max(before.length(),after.length())/.8));
        double margin=54.5+(size+max(abs(v.x),abs(v.y)))/960;
        auto inside=[&](){
            Vec d=delta(mid,p);
            return abs(d.x)<=(size+abs(v.x))*.5+margin && abs(d.y)<=(size+abs(v.y))*.5+margin;
        };
        if(inside())return true;
        bool yfirst=x&&y&&(4000-abs(before.y))/abs(vb.y-va.y)<(4000-abs(before.x))/abs(vb.x-va.x);
        if(yfirst){mid.y=mod(mid.y+4000,8000);if(inside())return true;}
        if(x){mid.x=mod(mid.x+4000,8000);if(inside())return true;}
        if(y&&!yfirst){mid.y=mod(mid.y+4000,8000);if(inside())return true;}
        return false;
    }
    void asteroid(){
        auto &r=create(Rock);
        rng.uniform();
        r.sprite=rng.pick(ROCK_MASK_COUNT);
        r.spinDelay=rng.pick(4); r.spinDir=2*rng.pick(2)-1;
        double speed=16+4*rng.pick(8),a=rng.uniform()*(2*pi);
        r.v={speed*cos(a),speed*sin(a)};
        for(int t=0;t<4000;t++){
            Vec p=rng.position();
            if(tick && visible(p))continue;
            if(t<2000 && delta(p,centre).length()<1020+r.radius())continue;
            bool ok=true;
            if(t/1000%2==0)for(auto b:objects){
                if(b==&r || b->removed || b->entry || b->kind==Planet || b->kind==Shield)continue;
                if(t>=2000 && !b->ship())continue;
                if(delta(p,b->p).sq()<90000){ok=false;break;}
            }
            if(ok){r.p=r.prev=p;return;}
        }
        throw std::runtime_error("rock placement");
    }
    explicit World(Job &j):job(j){
        rng.seed(j.seeds);
        Body &planet=create(Planet);
        planet.sprite=int(rng.uniform()*PLANET_MASK_COUNT);
        planet.p=planet.prev=centre;
        for(int i=0;i<5;i++)asteroid();
        int h=rng.pick(64),h2=rng.pick(64);
        spawn(0,h); spawn(1,h2);
        for(auto &s:ships){
            double speed=sqrt(rng.uniform())*s.top(),a=rng.uniform()*(2*pi);
            s.v={sin(a)*speed,-cos(a)*speed};
        }
        Random quick;quick.seed(j.seeds+625);
        if(quick.uniform()<.2){
            auto &s=ships[quick.pick(2)];
            double lo=1.10*s.top(),hi=1.75*s.top();
            double speed=lo+(hi-lo)*quick.uniform(),v=s.v.length();
            if(v)s.v=s.v*speed/v;
            else {double a=quick.uniform()*2*pi;s.v={sin(a)*speed,-cos(a)*speed};}
        }
    }
    void launch(Body &s,int k,int g){
        Body &p=create(k,s.side);
        p.owner=s.id; p.hp=k==Shield?0:1;
        p.ttl=k==Nuke?60:k==Laser?1:10;
        if(k==Shield)return;
        ++events;
        p.p=gun(s,g);
        if(k!=Laser){
            p.heading=s.heading;
            Vec d=forward[s.heading];
            p.p=(p.p+d*(k==Bolt?YehatA1Gap:EarthlingA1Gap)[p.heading]).wrapped();
            p.v=d*(k==Bolt?80:40);
        }
        p.prev=p.p;
    }
    bool defend(Body &s,Body &enemy){
        Group targets;
        if(enemy.active() && delta(s.p,enemy.p).length()<=400)targets.add(enemy);
        for(int group=0;group<3;group++){
            int start=targets.count;
            for(int t=-expiredCount;t<objects.count;t++){
                auto b=t<0?&expired[t+expiredCount]:objects.items[t];
                if(b->born==tick || tick<=s.born+1 || (b->kind==Rock && b->born==tick-1))continue;
                if(group==2 ? b->kind!=Rock : (!b->shot() || (s.side==b->side)!=bool(group)))continue;
                if(group==1 && (b->owner!=s.id || 60-b->ttl<24))continue;
                double dist=delta(s.p,b->p).length();
                if(dist>400)continue;
                int i=targets.count;
                targets.add(*b);
                while(i>start && delta(s.p,targets.items[i-1]->p).length()>dist){
                    targets.items[i]=targets.items[i-1];--i;
                }
                targets.items[i]=b;
            }
        }
        for(auto target:targets){
            launch(s,Laser,3);
            objects.items[objects.count-1]->target=target->id;
        }
        return targets.count!=0;
    }
    template<int fixed> void input(int side,int mask){
        Body &s=ships[side],&enemy=ships[1-side];
        if(!s.active())return;
        if(mask<0)throw std::runtime_error("missing action");
        bool y=(fixed<0?s.kind:fixed)==Yehat;
        if(s.a1)--s.a1;
        if(s.a2)--s.a2;
        if(s.thrust)--s.thrust;
        int period=y?3:2, energy=y?10:18, top=y?30:24;
        s.accrue(period);
        if(++s.regen>(y?6:8)){
            if(s.energy<energy){s.energy=min(energy,s.energy+(y?2:1));++events;}
            s.regen=0;
        }
        if(mask&6){
            int k=(mask&2)?-1:1,c=period;
            int steps=min(s.spend/c,(s.held&mask&6)?s.credits:1);
            for(int i=0;i<steps;i++){
                int old=s.heading;s.heading=(s.heading+k+64)%64;
                bool blocked=false;
                for(auto o:objects){
                    if(o==&s || (!o->ship() && o->kind!=Planet &&
                        !(o->kind==Rock && o->born<tick-1 && tick>s.born+1))) continue;
                    if(overlap(s,*o,s.p,o->p)){blocked=true;break;}
                }
                if(blocked){s.heading=old;break;}
                --s.credits; s.spend-=c;
            }
        }
        s.held=mask;
        if(mask&1 && !s.thrust){
            s.thrust=y?3:5;
            double acc=y?6:3;
            Vec v=s.v+forward[s.heading]*acc;
            double speed=sqrt(std::pow(v.x,2.)+std::pow(v.y,2.));
            if(speed>72)v=v*(72/speed);
            else if(speed>top && delta(s.p,centre).norm()>1020)v=v*(top/speed);
            s.v=s.v+limited(v-s.v,acc);
        }
        if(mask&8 && !s.a1 && s.energy>=(y?1:9)){
            s.energy-=y?1:9; s.regen=0;s.a1=y?1:11;events+=2;
            if(y){launch(s,Bolt,0);launch(s,Bolt,1);}
            else launch(s,Nuke,2);
        }
        if(mask&16 && !s.a2 && s.energy>=(y?3:4)){
            if(y){
                for(auto o:objects) if(o->kind==Shield && o->owner==s.id)o->removed=true;
                launch(s,Shield,0);
            } else if(!defend(s,enemy))return;
            s.regen=0;s.energy-=y?3:4;s.a2=y?2:10;events+=2;
        }
    }
    void track(Body &b){
        b.accrue();
        Body &enemy=ships[2-b.side];
        if(enemy.active()){
            Vec d=delta(b.p,enemy.p);
            int goal=rounded(mod(deg(atan2(d.x,-d.y)),360)/turn);
            int diff=(goal-b.heading+96)%64-32;
            int n=min(abs(diff),min(b.credits,b.spend/4));
            if(n){
                int dir=(diff==-32)?2*rng.pick(2)-1:diff>0?1:-1;
                b.heading=(b.heading+64+dir*n)%64;
                b.credits-=n;b.spend-=4*n;
            }
        }
        b.v=forward[b.heading]*min(80,40+4*(60-b.ttl));
    }
    void update(){
        for(auto p:objects) {
            Body &b=*p;
            if(b.entry||b.removed||b.kind==Planet)continue;
            b.prev=b.p;
            if(b.kind==Shield){
                Body &s=ships[b.side-1];
                b.p=s.p;b.heading=s.heading;
                b.removed=b.born<tick && --b.ttl<=0;
                continue;
            }
            if(b.kind==Laser){
                b.p=gun(ships[b.side-1],3);
                b.removed=--b.ttl<0;
                continue;
            }
            if(b.kind==Nuke)track(b);
            fly(b);
            if(b.shot())b.removed=--b.ttl<=0;
            if(b.kind==Rock && ++b.spin>=b.spinDelay){
                b.spin=0;
                int old=b.sprite;
                b.sprite=(old+b.spinDir+ROCK_MASK_COUNT)%ROCK_MASK_COUNT;
                for(auto q:objects)if(q!=p && (q->kind==Rock || (q->ship()&&!q->entry))
                    && overlap(b,*q,b.p,q->p,true)){b.sprite=old;break;}
            }
        }
    }
    void damage(Body &s,int amount,int source){
        if(!s.hp)return;
        int loss=shielded(s)?0:min(amount,s.hp);
        s.hp-=loss;
        if(loss)events+=1+(s.hp==0);
        if(hitCount==capacity)throw std::overflow_error("hits");
        hits[hitCount++]={s.side,source,loss,s.hp==0};
    }
    void solid(Body &a,Body &b){
        if(!sweep(a,b,true)){
            if(b.kind==Planet && a.planetContact && delta(a.p,b.p).length()>a.radius()+154)
                a.planetContact=false;
            return;
        }
        ++contacts;
        Vec d=delta(b.p,a.p);
        double len=d.length(),depth=a.radius()+b.radius()-len;
        Vec n=len?d/len:Vec{1,0};
        if(b.kind==Planet){
            if(a.kind==Rock){a.removed=true;return;}
            double approach=a.v.dot(n);
            if(approach<0){
                a.v=a.v-n*((a.planetContact?1:2)*approach);
                if(!a.planetContact)damage(a,max(1,a.hp/4),0);
            }
            a.planetContact=true;
            for(int i=0;i<=ceil((a.size().length()+b.size().length())*.5)+1 && overlap(a,b,a.p,b.p);i+=2)
                a.p=(a.p+n*2).wrapped();
            return;
        }
        double va=(a.v-b.v).dot(n),m=a.kind==Earthling?6:3,k=b.kind==Earthling?6:3;
        if(va<0){
            Vec impulse=n*(-2*va/(1/m+1/k));
            a.v=a.v+impulse/m;b.v=b.v-impulse/k;
        }
        if(depth>0){
            a.p=(a.p+n*(depth*(k/(m+k)))).wrapped();
            b.p=(b.p-n*(depth*(m/(m+k)))).wrapped();
        }
    }
    void collide(){
        Group hulls,rocks,shots;
        expiredCount=0;
        for(auto b:objects)if(b->shot() && !b->ttl)expired[expiredCount++]=*b;
        Body &planet=*objects.items[0];
        for(auto o:objects){
            if(o->removed||o->entry)continue;
            if(o->ship())hulls.add(*o);
            if(o->kind==Rock)rocks.add(*o);
            if(o->shot())shots.add(*o);
            if(o->kind==Laser){
                o->p=gun(ships[o->side-1],3);
                for(int i=-expiredCount;i<objects.count;++i){
                    auto target=i<0?&expired[i+expiredCount]:objects.items[i];
                    if(target->id==o->target && !target->entry &&
                        (!target->ship()||target->hp) && beam(ships[o->side-1].p,*target)){
                        ++contacts;
                        if(target->ship())damage(*target,1,o->side);
                        else target->removed=true;
                        break;
                    }
                }
            }
        }
        if(hulls.count==2)solid(*hulls.items[0],*hulls.items[1]);
        for(auto s:hulls)for(auto r:rocks)if(!r->removed)solid(*s,*r);
        for(int i=0;i<rocks.count;i++)for(int j=i+1;j<rocks.count;j++){
            Body &a=*rocks.items[i],&b=*rocks.items[j];
            if(!a.removed&&!b.removed)solid(a,b);
        }
        for(auto s:hulls)solid(*s,planet);
        for(auto r:rocks)if(!r->removed)solid(*r,planet);
        for(int i=0;i<shots.count;i++){
            Body &a=*shots.items[i];
            for(int j=i+1;!a.removed && j<shots.count;j++){
                Body &b=*shots.items[j];
                if(b.removed || (a.side==b.side && a.kind!=Nuke))continue;
                if(sweep(a,b,false)){++contacts;a.removed=b.removed=true;}
            }
        }
        for(auto a:shots)for(auto s:hulls)
            if(!a->removed && s->hp && (a->side!=s->side || (a->kind==Nuke && s->id==a->owner))
                    && sweep(*a,*s,false)){
                ++contacts;damage(*s,a->damage(),a->side);a->removed=true;
            }
        for(auto a:shots)for(auto r:rocks)
            if(!a->removed && !r->removed && sweep(*a,*r,false)){
                ++contacts;a->removed=r->removed=true;
            }
        for(auto a:shots)if(!a->removed && sweep(*a,planet,false)){++contacts;a->removed=true;}
        for(auto r:rocks)pending+=r->removed;
        if(ships[0].entry<=14 && ships[1].entry<=14)
            while(pending){asteroid();--pending;}
        prune();
    }
    void aftermath(){
        bool dead[2]={ships[0].hp<=0,ships[1].hp<=0};
        if(dead[0]||dead[1]){
            if(wait){wait=0;ships[1].absent=false;objects.add(ships[1]);}
            for(auto &s:ships)if(!s.hp){
                // Death still consumes three draws per scheduled explosion in headless play.
                for(int i=0;i<(s.kind==Yehat?15:18);++i)rng.uniform();
                for(auto o:objects)if(o==&s||o->owner==s.id)o->removed=true;
            }
            prune();
            for(int i=0;i<2;i++)if(dead[i]){
                spawn(i,rng.pick(64));
                if(i==1 && !dead[0]){
                    --objects.count;ships[i].absent=true;wait=tick+72;
                }else ships[i].entry=36;
            }
        } else if(wait && tick>=wait){
            wait=0; ships[1].absent=false;ships[1].entry=36;objects.add(ships[1]);
        }
        for(auto &s:ships)if(s.entry)--s.entry;
    }
    void snapshot(){
        if(!job.trace)return;
        auto dst=job.trace+size_t(tick)*stride;
        int head[]={objects.count,rng.idx,wait!=0,ships[0].hp,ships[1].hp,ships[0].quiet,ships[1].quiet,events};
        for(int k:head)*dst++=k;
        for(auto b:objects){
            auto &o=*b;
            *dst++=o.kind;*dst++=o.side;*dst++=o.born;*dst++=o.p.x;*dst++=o.p.y;
            *dst++=o.v.x;*dst++=o.v.y;
            int info[]={o.heading,o.hp,o.energy,o.ttl,0,o.credits,o.progress,o.spend,o.regen,o.a1,o.a2,
                o.thrust,o.entry,o.kind==Rock?o.sprite:0,o.spin,o.ship()&&!o.entry,o.kind==Nuke||o.kind==Laser};
            for(int k:info)*dst++=k;
            *dst++=o.prev.x;*dst++=o.prev.y;
        }
    }
    void step(const int *controls){
        ++tick;hitCount=0;
#ifdef SPECIALIZED
        input<Yehat>(0,controls[0]); input<Earthling>(1,controls[1]);
#else
        input<-1>(0,controls[0]); input<-1>(1,controls[1]);
#endif
        expiredCount=0;
        peak=max(peak,objects.count);
        update();collide();aftermath();
    }
    void finish(){
        double totals[]={ships[0].p.x,ships[0].p.y,ships[1].p.x,ships[1].p.y,
            double(ships[0].hp),double(ships[1].hp),double(rng.idx),double(events),double(contacts),double(peak)};
        std::copy(totals,totals+10,job.result);
    }
};
