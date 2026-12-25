#pragma once
#include "fighters.hpp"

struct Group {
    Body *items[capacity];
    int count = 0;
    void add(Body &b) {
        if (count >= capacity) throw std::overflow_error("world capacity");
        items[count++] = &b;
    }
    auto begin() const { return items; }
    auto end() const { return items + count; }
};

struct Hit {
    int victim, source, amount;
    bool kill;
    // The evaluation ledger interleaves limpets and satellites with crew.
    enum Kind { CrewChange, LimpetHit, OrbiterLoss } kind = CrewChange;
    int destroyed = 0;
};

struct World {
    Job &job;
    Random rng;
    int tick = 0, sequence = 0, events = 0, wait = 0, pending = 0;
    int deployment[2]{};
    Body ships[2]{}, pool[capacity]{};
    Group objects, spawns;
    // Point defence uses the previous tracking lists. Natural expiry removes
    // a projectile from the world but leaves the last tracked object alive.
    Body expired[capacity];
    int expiredCount = 0;
    Hit hits[capacity];
    int hitCount = 0;
    double satelliteHarm[2]{};
    bool satelliteHit[2]{}, satelliteRam[2]{};

    Body &create(int kind, int side = 0) {
        for (auto &b : pool)
            if (!b.id) {
                b = {};
                b.kind = kind;
                b.side = side;
                b.born = tick;
                b.id = ++sequence;
                objects.add(b);
                return b;
            }
        throw std::overflow_error("body pool");
    }
    void crewLoss(Body &b) {
        if (b.recovered) return;
        auto &s = ships[b.side - 1];
        --s.deployed;
        b.recovered = true;
        if (hitCount == capacity) throw std::overflow_error("unit losses");
        hits[hitCount++] = {b.side, b.lostBy, 1, false};
        ++events;
    }
    void prune() {
        int n = 0;
        for (auto b : objects) {
            if (b->removed) {
                if (b->launchedCrew()) crewLoss(*b);
                if (b->kind == AvatarBeam || b->kind == Zap || b->kind == FighterLaser || b->shot() ||
                    b->special() || b->kind == Harvest || b->kind == Lightning || b->kind == VuxLaser ||
                    b->kind == TwinLaser || b->kind == AutoLaser || b->kind == Song || b->kind == Laser ||
                    b->kind == Glory || b->kind == Tongue || b->kind == Cone)
                    events += !b->removalRecorded;
                b->id = 0;
            } else
                objects.items[n++] = b;
        }
        objects.count = n;
    }
    bool shielded(const Body &s) const {
        for (auto b : objects)
            if (b->shield() && b->owner == s.id && !b->removed) return true;
        return false;
    }
    bool clearSpawn(const Body &s, Vec p) const {
        for (auto other : objects)
            if (other != &s && !other->removed &&
                ((other->ship() && other->hp) || other->kind == Rock || other->kind == Planet ||
                 other->shot() || other->special()) &&
                overlap(s, *other, p, other->p))
                return false;
        return true;
    }
    void closeStart(bool first, bool second) {
        if (job.kinds[0] != Vux && job.kinds[1] != Vux) return;
        Body prior[] = {ships[0], ships[1]};
        for (int i = 0; i < 2; ++i) {
            auto &s = ships[i], &other = ships[1 - i];
            if (!(i ? second : first) || s.kind != Vux || !other.hp || rng.uniform() >= 1. / 3) continue;
            double phase = rng.uniform() * (2 * pi);
            for (int dist = 500; dist <= 5675 && !s.close; dist += 25) {
                int samples = max(32, int(ceil(2 * pi * dist / 50)));
                for (int k = 0; k < samples; ++k) {
                    double a = phase + k * 2 * pi / samples;
                    Vec p = (other.p + Vec{sin(a), -cos(a)} * dist).wrapped();
                    if (clearSpawn(s, p)) {
                        s.p = s.prev = p;
                        s.close = true;
                        break;
                    }
                }
            }
        }
        for (auto &s : ships)
            if ((s.side == 1 ? first : second) && s.close) {
                Vec d = delta(s.p, ships[2 - s.side].p);
                s.heading = 4 * (rounded(mod(deg(atan2(d.x, -d.y)), 360) / 22.5) % 16);
            }
        for (auto &s : ships)
            if ((s.side == 1 ? first : second) && s.close && !clearSpawn(s, s.p)) {
                ships[0] = prior[0];
                ships[1] = prior[1];
                return;
            }
    }
    void evaluationHit(Hit hit) {
        if (hitCount == capacity) throw std::overflow_error("evaluation events");
        hits[hitCount++] = hit;
    }
    void attach(Body &s) {
        if (s.blazing()) return;
        ++events;
        ++s.limpets[s.alt];
        ++s.attached;
        if (job.evaluation) evaluationHit({s.side, 3 - s.side, 1, false, Hit::LimpetHit});
        auto m = masks[ALPHA_MASK + (s.alt ? Bolt + (s.kind == Mmrnmrhm) : s.kind)];
        // Decorative attachment placement still uses battle RNG in headless play.
        for (int t = 0; t < 50; ++t) {
            int x = rng.pick(m.w), y = rng.pick(m.h);
            if (window(m, x, y) & 1) break;
        }
    }
    void spawn(int i, int heading) {
        Body &s = ships[i];
        s = {};
        s.kind = job.kinds[i];
        s.id = ++sequence;
        s.side = i + 1;
        s.born = tick;
        s.heading = heading;
        s.hp = job.hp[i];
        s.energy = hulls[s.kind].startEnergy;
        s.credits = 4;
        s.spend = s.cooldown();
        for (int attempt = 0; attempt < 1000; attempt++) {
            s.p = s.prev = rng.position();
            if (clearSpawn(s, s.p)) {
                if (s.kind == Slylandro && tick) {
                    s.spinDir = 2 * rng.pick(2) - 1;
                    s.v = forward[heading] * s.top();
                }
                objects.add(s);
                return;
            }
        }
        throw std::runtime_error("ship placement");
    }
    // Conservative swept camera bounds, including the discontinuous half-arena crossing.
    bool visible(Vec p) {
        Body &a = ships[0], &b = ships[1];
        if (a.absent || b.absent) {
            Body &s = a.absent ? b : a;
            Vec v = delta(s.prev, s.p), d = delta((s.prev + v * .5).wrapped(), p);
            double margin = 54.5 + (1440 + max(abs(v.x), abs(v.y))) / 960;
            return abs(d.x) <= 720 + abs(v.x) * .5 + margin && abs(d.y) <= 720 + abs(v.y) * .5 + margin;
        }
        Vec before = delta(a.prev, b.prev), after = delta(a.p, b.p);
        Vec va = delta(a.prev, a.p), vb = delta(b.prev, b.p), v = (va + vb) * .5;
        Vec mid = ((a.prev + before * .5).wrapped() + v * .5).wrapped();
        bool x = abs(after.x - before.x) > 4000, y = abs(after.y - before.y) > 4000;
        double size = (x || y) ? 4000 : min(4000., max(960., max(before.length(), after.length()) / .8));
        double margin = 54.5 + (size + max(abs(v.x), abs(v.y))) / 960;
        auto inside = [&]() {
            Vec d = delta(mid, p);
            return abs(d.x) <= (size + abs(v.x)) * .5 + margin &&
                   abs(d.y) <= (size + abs(v.y)) * .5 + margin;
        };
        if (inside()) return true;
        bool yfirst =
            x && y && (4000 - abs(before.y)) / abs(vb.y - va.y) < (4000 - abs(before.x)) / abs(vb.x - va.x);
        if (yfirst) {
            mid.y = mod(mid.y + 4000, 8000);
            if (inside()) return true;
        }
        if (x) {
            mid.x = mod(mid.x + 4000, 8000);
            if (inside()) return true;
        }
        if (y && !yfirst) {
            mid.y = mod(mid.y + 4000, 8000);
            if (inside()) return true;
        }
        return false;
    }
    void asteroid() {
        auto &r = create(Rock);
        rng.uniform();
        r.sprite = rng.pick(ROCK_MASK_COUNT);
        r.spinDelay = rng.pick(4);
        r.spinDir = 2 * rng.pick(2) - 1;
        double speed = 16 + 4 * rng.pick(8), a = rng.uniform() * (2 * pi);
        r.v = {speed * cos(a), speed * sin(a)};
        for (int t = 0; t < 4000; t++) {
            Vec p = rng.position();
            if (tick && visible(p)) continue;
            if (t < 2000 && delta(p, centre).length() < 1020 + r.radius()) continue;
            bool ok = true;
            if (t / 1000 % 2 == 0)
                for (auto b : objects) {
                    if (b == &r || b->removed || b->entry || b->kind == Planet || b->shield() ||
                        b->kind == Pulse || b->boarded || (b->ship() && !b->hp))
                        continue;
                    if (t >= 2000 && !b->ship()) continue;
                    if (delta(p, b->p).sq() < 90000) {
                        ok = false;
                        break;
                    }
                }
            if (ok) {
                r.p = r.prev = p;
                return;
            }
        }
        throw std::runtime_error("rock placement");
    }
    explicit World(Job &j) : job(j) {
        rng.seed(j.seeds);
        Body &planet = create(Planet);
        planet.sprite = int(rng.uniform() * PLANET_MASK_COUNT);
        planet.p = planet.prev = centre;
        for (int i = 0; i < 5; i++)
            asteroid();
        int h = rng.pick(64), h2 = rng.pick(64);
        spawn(0, h);
        spawn(1, h2);
        for (auto &s : ships)
            if (s.kind == Slylandro) s.spinDir = 2 * rng.pick(2) - 1;
        for (auto &s : ships)
            if (s.kind == Chmmr) orbiters(s);
        closeStart(true, true);
        for (auto &s : ships) {
            if (s.close) continue;
            double speed = sqrt(rng.uniform()) * s.top(), a = rng.uniform() * (2 * pi);
            s.v = {sin(a) * speed, -cos(a) * speed};
        }
        if (j.evaluation) return; // Standard opening, without the training speed draw.
        Random quick;
        quick.seed(j.seeds + 625);
        if (quick.uniform() < .2) {
            Body *selected[2];
            int count = 0;
            for (auto &b : ships)
                if (b.inertial() && b.top() < 72 && !b.close) selected[count++] = &b;
            if (!count) return;
            auto &s = *selected[quick.pick(count)];
            double lo = min(72., 1.10 * s.top()), hi = min(72., 1.75 * s.top());
            double speed = s.kind == Druuge      ? recoilMax
                           : s.kind == Thraddash ? 72.
                                                 : lo + (hi - lo) * quick.uniform(),
                   v = s.v.length();
            if (v)
                s.v = s.v * speed / v;
            else {
                double a = quick.uniform() * 2 * pi;
                s.v = {sin(a) * speed, -cos(a) * speed};
            }
        }
    }
    static Vec orbit(const Body &s, double phase) {
        double angle = 2 * pi * (phase / 64);
        return (s.p + Vec{sin(angle), -cos(angle)} * 256).wrapped();
    }
    void orbiters(Body &s) {
        int side = s.side - 1;
        if (!job.deployments[side] || deployment[side] > job.frames / 35 + 1)
            throw std::runtime_error("satellite stream");
        for (int i = 0; i < (job.hp[side] == hulls[Chmmr].hp ? 3 : 1); ++i) {
            auto &b = create(Satellite, s.side);
            b.owner = s.id;
            b.hp = 10;
            b.spinDir = job.deployments[side][deployment[side]];
            b.course = i * 64. / 3;
            b.p = b.prev = orbit(s, b.course);
            b.counter = -2;
            ++events;
        }
    }
    void orbitStep(Body &b) {
        auto &s = ships[b.side - 1], &target = ships[2 - b.side];
        b.course = mod(b.course + b.spinDir, 64);
        b.frame = (b.frame + b.spinDir + 8) % 8;
        Vec d = delta(b.p, orbit(s, b.course));
        double length = d.length();
        if (length) b.p = (b.p + d / length * min(80., length)).wrapped();
        if (b.weaponTimer) {
            --b.weaponTimer;
            return;
        }
        Body *aim = nullptr;
        double nearest = 0.;
        auto consider = [&](Body &o) {
            if (!o.hp || (o.removed && o.ttl) || o.teleport) return;
            double r = delta(b.p, o.p).length();
            if (r > 256 || (aim && (o.hp > aim->hp || (o.hp == aim->hp && r >= nearest)))) return;
            aim = &o;
            nearest = r;
        };
        if (target.trackable()) consider(target);
        for (auto other : objects)
            if (other->side != s.side && (other->shot() || other->kind == Satellite) &&
                other->kind != Confuse)
                consider(*other);
        if (!aim) return;
        auto &beam = create(Zap, b.side);
        beam.owner = b.owner;
        beam.index = b.id;
        beam.target = aim->id;
        beam.p = beam.prev = b.p;
        beam.hp = beam.ttl = 1;
        b.weaponTimer = 2;
        ++events;
    }
    void hurtSatellite(Body &b, int amount, int source) {
        int loss = min(amount, b.hp);
        if (loss <= 0 || b.removed) return;
        b.removed = b.hurt(loss);
        ++events;
        if (ships[b.side - 1].hp && (b.side == 1 || source == 1)) {
            satelliteHarm[b.side - 1] += loss / 120. + (b.removed ? 1. / 6 : 0.);
            if (job.evaluation)
                evaluationHit({b.side, source, loss, false, Hit::OrbiterLoss, int(b.removed)});
        }
        if (source && source != b.side) satelliteHit[source - 1] = true;
    }
    void positionCone(Body &p, Body &s) {
        p.heading = s.heading;
        Vec d = forward[s.heading], a = anchors[p.frame];
        p.p = (gun(s, coneGun) - Vec{-d.y * a.x - d.x * a.y, d.x * a.x - d.y * a.y}).wrapped();
    }
    void mount(Body &b, Body &s, int age) {
        b.heading = s.heading;
        b.frame = age;
        b.p = (gun(s, tongueGun) + forward[s.heading] * (extension[age] / 2.)).wrapped();
    }
    void placeCharge(Body &p, Body &s, bool reset) {
        auto &spec = shots[Charge - Bolt];
        p.p = (gun(s, spec.gun) + forward[s.heading] * chargeDistance).wrapped();
        p.rotation = s.heading;
        p.v = s.v;
        if (reset) {
            p.prev = p.p;
            p.charging = true;
            p.removed = false;
            p.ttl = spec.life;
            p.hp = p.power = spec.hp;
            p.animationTimer = 2;
            p.frame = p.counter = p.level = 0;
        }
    }
    void recoverCharge(Body *b) {
        if (!b->charging || !b->removed) return;
        auto &s = ships[b->side - 1];
        int cost = s.stats().cost1;
        if (s.hp && s.energy >= cost) {
            s.energy -= cost;
            s.regen = 0;
            events += 1 + !b->removalRecorded;
            b->removalRecorded = true;
            placeCharge(*b, s, true);
        }
    }
    void launch(Body &s, int k, int offset = 0) {
        Body &p = create(k, s.side);
        p.owner = s.id;
        if (k == UtwigShield) {
            p.hp = 1;
            p.ttl = 14;
            s.counter = 11;
            return;
        }
        if (k == Shield) {
            p.ttl = 10;
            return;
        }
        ++events;
        if (k == AvatarBeam || k == Tractor) {
            p.p = p.prev = gun(s, avatarGun);
            p.hp = k == Tractor ? 100 : 1;
            p.ttl = 1;
            if (k == AvatarBeam) {
                p.heading = s.heading;
                p.course = rng.uniform() * 600;
            } else
                --events;
            return;
        }
        if (k == Charge) {
            placeCharge(p, s, true);
            return;
        }
        if (k == Lightning || k == Harvest) {
            p.hp = k == Lightning ? 1 : 100;
            p.counter = 17;
            p.ttl = 1;
            p.p = s.p;
        } else if (k == VuxLaser) {
            p.hp = p.ttl = 1;
            p.heading = s.heading;
            p.p = gun(s, vuxGun);
            return;
        } else if (k == TwinLaser) {
            p.hp = p.ttl = 1;
            p.heading = s.heading;
            p.target = twinGun + offset;
            p.p = gun(s, p.target);
            return;
        } else if (k == AutoLaser) {
            p.hp = p.ttl = 1;
            p.p = gun(s, autoGun);
            return;
        } else if (k == Song) {
            p.hp = 100;
            p.ttl = 2;
            p.p = gun(s, songGun);
            p.spinDir = 2 * rng.pick(2) - 1;
            return;
        } else if (k == Cone) {
            p.hp = 100;
            p.ttl = 1;
            p.frame = s.frame++ % 3;
            positionCone(p, s);
        } else if (k == Tongue) {
            p.hp = 1;
            p.ttl = 10;
            mount(p, s, 0);
        } else if (k == Glory) {
            p.hp = 100;
            p.ttl = 1;
            p.p = gun(s, gloryGun);
        } else if (k == Gas) {
            double a = rad(s.heading * turn + offset * 22.5);
            Vec d{sin(a), -cos(a)};
            p.p = s.p + d * (projectileGap + (s.size().y + sizes[Gas].y) / 2);
            p.v = d * shots[Gas - Bolt].speed + s.v;
            p.hp = shots[Gas - Bolt].hp;
            p.ttl = shots[Gas - Bolt].life;
            p.animationTimer = shots[Gas - Bolt].frameWait + 1;
        } else if (k == Laser) {
            p.hp = p.ttl = 1;
            p.p = gun(s, laserGun);
        } else {
            auto &shot = shots[k - Bolt];
            p.power = shot.damage;
            p.animationTimer = shot.frameWait + (k != Confuse);
            p.hp = shot.hp;
            p.ttl = shot.life;
            int direction = k == Burst && offset ? (offset == 1 ? -16 : 16) : shot.direction;
            if (k == Missile && offset) direction = 4;
            if (k == Fighter) {
                if (offset) direction = 24;
                p.index = s.index++;
                p.formation = s.formation;
                p.launchTimer = p.weaponTimer = 7;
                p.jitterAngle = !rng.pick(2);
                p.jitterDistance = !rng.pick(2);
                p.spinDir = rng.pick(2) * 2 - 1;
            }
            if (k == Howitzer) direction = s.turret;
            if (k == Dogi || k == Marine) p.spinDir = 2 * rng.pick(2) - 1;
            if (k == Bubble) p.animationTimer = 0;
            p.heading = (s.heading + direction + 64) % 64;
            if (k == Limpet && ships[2 - s.side].trackable()) {
                Vec v = delta(gun(s, shot.gun), ships[2 - s.side].p);
                p.heading = rounded(mod(deg(atan2(v.x, -v.y)), 360) / turn) % 64;
            }
            Vec d = forward[p.heading];
            if (k == Spit) p.frame = rng.pick(16);
            double gap = k == Spit ? spitLaunch[p.frame * 64 + p.heading] : shot.gap[p.heading];
            if (k == Howitzer) {
                Body turret = s;
                turret.heading = p.heading;
                p.p = (gun(turret, shot.gun) + d * gap).wrapped();
            } else
                p.p = (gun(s, shot.gun + offset) + d * gap).wrapped();
            p.v = d * shot.speed + s.v * shot.inherit;
            p.rotation = p.heading;
            if (k == Marine) p.v = {};
            if (k == Fighter) p.course = p.heading * turn;
            if (shot.omni) p.heading = 0;
        }
        p.prev = p.p;
    }
    bool defend(Body &s, Body &enemy) {
        Group targets;
        if (enemy.trackable() && !enemy.teleport && delta(s.p, enemy.p).length() <= 400) targets.add(enemy);
        for (int group = 0; group < 3; group++) {
            int start = targets.count;
            for (int t = -expiredCount; t < objects.count; t++) {
                auto b = t < 0 ? &expired[t + expiredCount] : objects.items[t];
                if (b->boarded || b->kind == Confuse || b->born == tick || tick <= s.born + 1 ||
                    ((b->kind == Rock || b->kind == Crew) && b->born == tick - 1))
                    continue;
                if (group == 2 ? b->kind != Rock
                               : ((!b->shot() && !b->special()) || (s.side == b->side) != bool(group)))
                    continue;
                if (group == 1 && (b->owner != s.id || 60 - b->ttl < 24)) continue;
                double dist = delta(s.p, b->p).length();
                if (dist > 400) continue;
                int i = targets.count;
                targets.add(*b);
                while (i > start && delta(s.p, targets.items[i - 1]->p).length() > dist) {
                    targets.items[i] = targets.items[i - 1];
                    --i;
                }
                targets.items[i] = b;
            }
        }
        for (auto target : targets) {
            launch(s, Laser);
            objects.items[objects.count - 1]->target = target->id;
        }
        return targets.count != 0;
    }
    void accelerate(Body &s, double top, double increment, double offset) {
        double a = rad(s.heading * turn + offset);
        if (!s.inertial()) {
            s.impulse = s.impulse + Vec{sin(a), -cos(a)} * top;
            return;
        }
        Vec v = s.v + Vec{sin(a), -cos(a)} * increment;
        double speed = sqrt(std::pow(v.x, 2.) + std::pow(v.y, 2.));
        if (speed > 72)
            v = v * (72 / speed);
        else if (speed > top && delta(s.p, centre).norm() > 1020)
            v = v * (top / speed);
        // Thrust, recoil and impact all see the original velocity until physics runs.
        s.impulse = s.impulse + limited(v - s.v, increment);
    }
    void drain(Body &s, bool held) {
        if (s.absorbed) {
            if (s.energy < s.maxEnergy()) ++events;
            s.energy = min(s.maxEnergy(), s.energy + s.absorbed);
            s.regen = s.absorbed = 0;
        }
        for (auto b : objects) {
            if (b->kind != UtwigShield || b->owner != s.id) continue;
            if (held && s.counter % 6 == 0 && s.energy) {
                --s.energy;
                s.regen = 0;
                ++events;
                if (!s.counter) s.counter = 12;
            }
            if (!held || !s.counter) {
                s.counter = 0;
                b->removed = true;
            } else
                --s.counter;
        }
    }
    Vec predict(const Body &b, int frames) const {
        if (b.kind == Slylandro) {
            Vec v = (b.drift.sq() ? b.drift : b.v) + b.impulse;
            int h = v.sq() ? rounded(mod(deg(atan2(v.x, -v.y)), 360) / turn) % 64 : b.heading;
            return (b.p + forward[h] * b.stats().top * frames).wrapped();
        }
        if (!b.inertial()) return (b.p + (b.drift.sq() ? b.drift : b.impulse)).wrapped();
        Vec v = b.v + b.impulse, p = b.p;
        for (int i = 0; i < frames; ++i) {
            v = limited(v + gravity(p), 200);
            p = (p + v).wrapped();
        }
        return p;
    }
    void reveal(Body &s) {
        s.fadeDirection = s.fade ? -1 : 0;
        s.cloaked = false;
    }
    bool blocked(const Body &s, Vec position) const {
        for (auto o : objects) {
            if (o == &s || (o->ship() && !o->hp) ||
                (!o->ship() && o->kind != Planet && !(o->kind == Dogi && o->born < tick) &&
                 !(o->kind == Rock && o->born < tick - 1 && tick > s.born + 1)))
                continue;
            if (overlap(s, *o, position, o->p)) return true;
        }
        return false;
    }
    void teleport(Body &s) {
        s.v = s.impulse = s.drift = {};
        for (int i = 0; i < 100; ++i) {
            s.destination = rng.position();
            if (!blocked(s, s.destination)) break;
        }
        s.teleport = 5;
        Body &p = create(Warp, s.side);
        p.hp = 1;
        p.owner = s.id;
        p.p = s.p;
        p.ttl = 8;
        s.energy -= hulls[s.kind].cost2;
        s.a2 = hulls[s.kind].wait2 + 1;
        s.regen = 0;
        events += 2;
    }
    void input(int side, int mask) {
        Body &s = ships[side], &enemy = ships[1 - side];
        if (!s.active()) return;
        if (mask < 0) throw std::runtime_error("missing action");
        auto h = s.stats();
        Body *charge = nullptr;
        if (s.kind == Melnorme)
            for (auto p : objects)
                if (p->owner == s.id && p->charging) charge = p;
        if (s.kind == Utwig) drain(s, !s.confused && (mask & 16));
        if (s.teleport) {
            s.pressed |= mask & ~s.held;
            s.held = mask;
            return;
        }
        int buffered = s.pressed;
        s.pressed = 0;
        if (s.kind == Slylandro && (mask & 1) && !(s.held & 1)) s.heading = (s.heading + 32) % 64;
        bool strafe = !s.confused && s.kind == Supox && (mask & 16);
        if (s.a1) --s.a1;
        if (s.a2) --s.a2;
        if (s.a3) --s.a3;
        if (s.thrust) --s.thrust;
        if (s.turnTimer) --s.turnTimer;
        int period = s.cooldown();
        s.accrue(period);
        if (!charge && ++s.regen > h.regenWait) {
            if (s.energy < h.energy || h.regen < 0) {
                s.energy = std::clamp(s.energy + h.regen, 0, h.energy);
                if (h.regen) ++events;
            }
            s.regen = 0;
        }
        if (s.blazing() && !s.energy) {
            s.alt = false;
            s.thrust = 0;
            s.v = s.drift = {};
            h = s.stats();
            // This tick still spends the credits accrued in the old form.
        }
        if (!s.inertial()) {
            if (!s.thrust && !(mask & 1)) s.v = {};
            if (s.kind == Arilou && !s.confused && ((mask | buffered) & 16) && !s.a2 &&
                s.energy >= h.cost2) {
                s.held = mask;
                teleport(s);
                return;
            }
        }
        if (!s.turnTimer && (s.confused || ((mask & 6) && !strafe && !(s.kind == Orz && (mask & 16))))) {
            int k = (mask & 2) ? -1 : 1, c = period;
            if (s.confused) k = s.forcedTurn;
            int steps = min(s.spend / c, s.confused || (s.held & mask & ~buffered & 6) ? s.credits : 1);
            for (int i = 0; i < steps; i++) {
                int old = s.heading;
                s.heading = (s.heading + k + 64) % 64;
                if (blocked(s, s.p)) {
                    s.heading = old;
                    break;
                }
                --s.credits;
                s.spend -= c;
            }
        }
        int previous = s.held;
        s.held = mask;
        if (s.kind == Chenjesu && !(mask & 8) && s.counter) {
            s.counter = 0;
            for (auto b : objects)
                if (b->kind == Crystal && b->owner == s.id) {
                    b->releaseTick = tick;
                    ++events;
                }
        }
        if (charge && !(mask & 8)) {
            charge->charging = false;
            charge->releaseTick = tick;
            charge->v =
                forward[charge->rotation] * shots[Charge - Bolt].speed + s.v * shots[Charge - Bolt].inherit;
            ++events;
        }
        if (s.kind == KohrAh && !(mask & 8) && (previous & 8)) {
            bool released = false;
            for (auto b : objects)
                if (b->kind == Saw && b->owner == s.id && !b->counter) {
                    b->counter = 12;
                    released = true;
                }
            events += released;
        }
        if (s.kind == Slylandro)
            s.v = forward[s.heading] * h.top;
        else if (!s.thrust && (s.blazing() || (mask & 1) || (strafe && (mask & 6)))) {
            s.thrust = h.thrustWait + 1;
            double offset = 0;
            if (strafe) offset = (mask & 6) ? ((mask & 2) ? -1 : 1) * ((mask & 1) ? 135 : 90) : 180;
            accelerate(s, h.top, h.acceleration, offset);
        }
        if (s.blazing()) return;
        if (s.kind == Orz && !s.confused && (mask & 16)) {
            if (mask & 8) {
                if (!s.a3 && ((wait && enemy.absent) || enemy.returnAt)) {
                    s.a3 = 13;
                    s.regen = 0;
                    ++events;
                } else if (!s.a3 && s.hp > 1 && s.deployed < 8 && enemy.trackable()) {
                    launch(s, Marine);
                    s.a3 = 13;
                    s.regen = 0;
                    --s.hp;
                    ++s.deployed;
                    ++events;
                }
            } else if ((mask & 6) && !s.a2) {
                s.turret = (s.turret + (mask & 2 ? 60 : 4)) % 64;
                s.a2 = h.wait2 + 1;
                s.regen = 0;
                ++events;
            }
            return;
        }
        bool guarding = s.kind == Utwig && (shielded(s) || (!s.confused && (mask & 16) && s.energy));
        if (((mask | buffered) & 8) && !s.a1 && s.energy >= h.cost1 && !guarding && !charge &&
            !(s.kind == Chenjesu && s.counter) && !(s.kind == KohrAh && (previous & 8))) {
            if (s.kind == KohrAh) {
                int count = 0;
                Body *oldest = nullptr;
                for (auto b : objects)
                    if (b->kind == Saw && b->owner == s.id) {
                        if (!count++) oldest = b;
                    }
                if (count >= 8) oldest->removed = true;
            }
            s.energy -= h.cost1;
            s.regen = 0;
            s.a1 = h.wait1 + 1;
            events += 1 + (h.cost1 != 0);
            if (s.kind == Ilwrath) {
                if (s.cloaked && enemy.trackable()) {
                    Vec d = delta(predict(s, 4), predict(enemy, 4));
                    s.heading = int(mod(deg(atan2(d.x, -d.y)), 360) / turn + .5) % 64;
                }
                reveal(s);
            }
            if (s.kind == Chenjesu) s.counter = 1;
            int k = primary[s.kind];
            if (s.kind == Mmrnmrhm) {
                for (int i = 0; i < 2; ++i)
                    launch(s, s.alt ? Missile : TwinLaser, i);
            } else if (s.kind == Chmmr)
                launch(s, AvatarBeam);
            else if (s.kind == Slylandro)
                launch(s, Lightning);
            else if (s.kind == Arilou)
                launch(s, AutoLaser);
            else if (s.kind == Vux)
                launch(s, VuxLaser);
            else if (s.kind == Umgah)
                launch(s, Cone);
            else
                for (int i = 0; i < shots[k - Bolt].guns; i++)
                    launch(s, k, i);
            if (s.kind == Druuge) accelerate(s, recoilMax, recoilStep, 180);
        }
        if (!(mask & 16) || s.a2 || s.confused) return;
        if (s.kind == Ilwrath) {
            if (previous & 16) return;
            if (s.fade || s.fadeDirection > 0) {
                reveal(s);
                ++events;
                return;
            }
        }
        if (s.energy < h.cost2) return;
        switch (s.kind) {
        case Chmmr:
            launch(s, Tractor);
            break;
        case KzerZa: {
            if (s.hp <= 1) return;
            if (!s.formation) s.formation = 2 * rng.pick(2) - 1;
            int n = min(2, s.hp - 1);
            for (int i = 0; i < n; ++i)
                launch(s, Fighter, s.formation < 0 ? 1 - i : i);
            s.hp -= n;
            s.deployed += n;
            break;
        }
        case Chenjesu: {
            int count = 0;
            for (auto b : objects)
                count += b->kind == Dogi && b->owner == s.id;
            if (count >= 4) return;
            launch(s, Dogi);
            break;
        }
        case Melnorme:
            launch(s, Confuse);
            break;
        case Slylandro:
            for (auto b : objects) {
                if (b->kind == Rock && b->born < tick - 1 && tick > s.born + 1 &&
                    delta(s.p, b->p).length() <= 312) {
                    launch(s, Harvest);
                    events += 1 + (s.energy != h.energy);
                    s.energy = h.energy;
                    s.regen = 0;
                    s.a2 = h.wait2 + 1;
                    return;
                }
            }
            return;
        case Vux:
            launch(s, Limpet);
            break;
        case Mmrnmrhm:
        case Androsynth:
            s.alt = !s.alt;
            if (blocked(s, s.p))
                s.alt = !s.alt;
            else if (s.blazing()) {
                s.thrust = 0;
                s.v = s.drift = forward[s.heading] * s.v.length();
            } else
                s.a1 = 0;
            if (s.kind == Androsynth) {
                s.regen = 0;
                s.a2 = 1;
                ++events;
                return;
            }
            break;
        case Syreen:
            launch(s, Song);
            break;
        case Umgah:
            if (s.thrust) return;
            s.v = forward[s.heading] * (-160.);
            s.impulse = {};
            s.reversing = true;
            break;
        case Pkunk:
            if (s.energy == h.energy) return;
            s.energy = min(h.energy, s.energy + 2);
            break;
        case Ilwrath:
            s.fadeDirection = 1;
            break;
        case ZoqFotPik:
            for (auto b : objects)
                if (b->kind == Tongue && b->owner == s.id) return;
            launch(s, Tongue);
            break;
        case Shofixti:
            if (previous & 16) return;
            launch(s, Glory);
            damage(s, s.hp, s.side);
            ++events;
            return;
        case KohrAh:
            for (int i = 0; i < 16; ++i)
                launch(s, Gas, i);
            break;
        case Utwig:
            if (shielded(s)) return;
            launch(s, UtwigShield);
            break;
        case Thraddash:
            launch(s, Flame);
            accelerate(s, 72, 12, 0);
            break;
        case Mycon:
            if (s.hp >= h.hp) return;
            damage(s, -min(4, h.hp - s.hp), s.side);
            break;
        case Yehat:
            for (auto o : objects)
                if (o->shield() && o->owner == s.id) o->removed = true;
            launch(s, Shield);
            break;
        case Earthling:
            if (!defend(s, enemy)) return;
            break;
        case Spathi:
            launch(s, Butt);
            break;
        case Druuge:
            if (s.hp <= 1 || s.energy >= h.energy) return;
            s.energy = min(h.energy, s.energy + furnaceGain);
            damage(s, 1, s.side);
            break;
        default:
            return;
        }
        s.regen = 0;
        s.energy -= h.cost2;
        s.a2 = (s.kind == Utwig || s.kind == Ilwrath) ? 0 : h.wait2 + (s.kind != Yehat);
        events += 2;
    }
    void track(Body &b) {
        b.accrue();
        b.heading = b.rotation;
        Body &enemy = ships[2 - b.side];
        if (enemy.trackable()) {
            Vec d = delta(b.p, enemy.p);
            int goal = rounded(mod(deg(atan2(d.x, -d.y)), 360) / turn);
            int diff = (goal - b.heading + 96) % 64 - 32;
            int n = min(abs(diff), min(b.credits, b.spend / b.cooldown()));
            if (n) {
                int dir = (diff == -32) ? 2 * rng.pick(2) - 1 : diff > 0 ? 1 : -1;
                b.heading = (b.heading + 64 + dir * n) % 64;
                b.credits -= n;
                b.spend -= b.cooldown() * n;
            }
        }
        if (b.kind == Nuke)
            b.v = forward[b.heading] * min(80, 40 + 4 * (60 - b.ttl));
        else if (enemy.trackable())
            b.v = forward[b.heading] * shots[b.kind - Bolt].speed;
        b.rotation = b.heading;
        if (!enemy.trackable() && shots[b.kind - Bolt].omni) b.heading = 0;
    }
    void driftBubble(Body &b) {
        if (b.counter) {
            --b.counter;
            return;
        }
        Body &enemy = ships[2 - b.side];
        if (!enemy.trackable())
            b.rotation = rng.pick(64);
        else {
            Vec d = delta(b.p, enemy.p);
            int target = int((mod(deg(atan2(d.x, -d.y)), 360) + turn * .5) / turn) % 64;
            int diff = (target - b.rotation + 64) % 64;
            int side = diff == 0 || diff == 32 ? 2 * rng.pick(2) - 1 : diff < 32 ? 1 : -1;
            b.rotation = (b.rotation + side * ((diff != 0) + rng.pick(32)) + 64) % 64;
        }
        b.v = forward[b.rotation] * shots[Bubble - Bolt].speed;
        b.counter = b.cooldown();
    }
    void steerSaw(Body &b) {
        if (b.counter > 0) {
            b.v = {std::trunc(b.v.x * 16) / 32, std::trunc(b.v.y * 16) / 32};
            if (!--b.counter || !b.v.sq()) {
                b.v = {};
                b.counter = -1;
            }
        } else if (b.counter < 0) {
            if (b.a1)
                --b.a1;
            else {
                auto &enemy = ships[2 - b.side];
                Vec d = delta(b.p, enemy.p);
                if (enemy.trackable() && d.norm() <= 896) {
                    double angle = rad(mod(deg(atan2(d.x, -d.y)), 360));
                    b.v = Vec{sin(angle), -cos(angle)} * 8;
                    b.a1 = 4;
                } else
                    b.v = {};
            }
        }
        if (b.animationTimer-- <= 0) {
            b.frame ^= 1;
            b.animationTimer = 1;
        }
    }
    void sing(Body &a, Body &target) {
        Vec d = delta(target.p, a.p);
        double dist = d.length();
        if (target.kind == Slylandro || a.side == target.side || dist > 832 || target.hp <= 1) return;
        int count = min(target.hp - 1, 1 + int(8 * (1 - dist / 832)));
        damage(target, count, a.side, true);
        double base = mod(deg(atan2(d.x, -d.y)), 360);
        for (int i = 0; i < count; ++i) {
            double dir = rad(mod(base + (i % 2 ? 1 : -1) * a.spinDir * ((i + 1) / 2) * 25, 360));
            Vec f{sin(dir), -cos(dir)};
            Body &crew = create(Crew, a.side);
            crew.owner = a.owner;
            crew.target = target.id;
            crew.hp = 1;
            crew.ttl = 300;
            crew.p = (target.p + f * (front(target.mask(), f) + front(CREW_MASK, f * -1) + 3)).wrapped();
            crew.prev = crew.p;
            --objects.count;
            spawns.add(crew);
        }
    }
    void moveCrew(Body &b) {
        Body &parent = ships[b.side - 1], &origin = ships[2 - b.side];
        Body *seek = parent.id == b.owner && parent.hp                       ? &parent
                     : origin.id == b.target && origin.hp && !origin.cloaked ? &origin
                                                                             : nullptr;
        Vec v{};
        if (seek) {
            Vec d = delta(b.p, seek->p);
            int heading = rounded(mod(deg(atan2(d.x, -d.y)), 360) / 45) % 8;
            v = forward[heading * 8] * 5;
        }
        Vec base = limited(v + (b.drift + gravity(b.p)), 200);
        b.drift = base - v;
        b.v = limited(base + b.impulse, 200);
        b.impulse = {};
        b.p = (b.p + b.v).wrapped();
        b.removed = --b.ttl <= 0;
    }
    // Lightning refreshes its full polyline before the collision pass.
    Vec arcs[2][10];
    void lightning(Body &b) {
        auto &s = ships[b.side - 1], &enemy = ships[2 - b.side];
        b.p = s.p;
        if (b.born == tick) return;
        if (--b.counter <= 0) {
            b.removed = true;
            return;
        }
        rng.pick(4);
        b.frame = min(b.counter, 17 - b.counter) + 1;
        Vec *path = arcs[b.side - 1];
        path[0] = b.p;
        int heading = rounded(s.heading / 4.) % 16;
        for (int i = 0; i < b.frame; ++i) {
            if (!enemy.trackable())
                heading = rng.pick(16);
            else if (i) {
                Vec d = delta(path[i], enemy.p);
                int goal = rounded(mod(deg(atan2(d.x, -d.y)), 360) / 22.5) % 16;
                int diff = (goal - heading + 24) % 16 - 8;
                int adjust = diff == -8      ? 3 * (2 * rng.pick(2) - 1)
                             : abs(diff) > 1 ? std::clamp(diff, -3, 3)
                                             : 2 * rng.pick(2) - 1;
                heading = (heading + adjust + 16) % 16;
            }
            path[i + 1] = (path[i] + forward[heading * 4] * ((4 + rng.pick(32)) * 4)).wrapped();
        }
    }
    void driveProbe(Body &s) {
        Vec v = (s.drift.sq() ? s.drift : s.v) + s.impulse;
        double top = s.stats().top;
        if (v.sq() && (v - forward[s.heading] * top).length() > 1e-6)
            s.heading = rounded(mod(deg(atan2(v.x, -v.y)), 360) / turn) % 64;
        s.impulse = s.drift = {};
        s.v = forward[s.heading] * top;
        s.p = (s.p + s.v).wrapped();
        int old = s.frame;
        s.frame = (old + s.spinDir + 32) % 32;
        s.testing = true;
        if (blocked(s, s.p)) s.frame = old;
        s.testing = false;
    }
    // A marine estimates contact by coasting toward the planet. It only
    // predicts interception when the coast would actually reach the surface.
    bool avoidPlanet(Body &b, Body *target) {
        Vec p = b.p, v = b.v;
        if (delta(p, centre).length() > 1020 + 45 * v.length()) return false;
        int impact = 0;
        for (; impact < 45; ++impact) {
            Vec d = delta(p, centre);
            double r = d.length();
            if (r < 166) break;
            if (r < 1020) v = v + d / r;
            p = (p + limited(v, 200)).wrapped();
        }
        if (impact == 45) return false;
        if (!target) return true;
        p = b.p;
        v = b.v;
        for (int i = 0; i <= impact; ++i) {
            Vec d = delta(p, predict(*target, i + 1));
            double r = d.length();
            if (r < (16 + target->size().x) * .5) return false;
            v = v + d / r * 8;
            double speed = v.length();
            if (speed > 32) v = v * 32 / speed;
            v = v + gravity(p);
            p = (p + v).wrapped();
        }
        return true;
    }
    void moveMarine(Body &b) {
        b.lostBy = 0;
        auto &s = ships[b.side - 1], &enemy = ships[2 - b.side];
        if (b.boarded) {
            if (!enemy.hp || enemy.id != b.target) {
                b.boarded = false;
                b.counter = 0;
                b.returning = true;
                return;
            }
            b.p = enemy.p;
            b.v = {};
            if (!enemy.teleport && !--b.counter) {
                b.counter = 12;
                int roll = rng.pick(256);
                if (roll < 16)
                    b.removed = true;
                else if (roll < 144) {
                    damage(enemy, 1, b.side, true);
                    if (!enemy.hp) {
                        b.boarded = false;
                        b.counter = 0;
                        b.returning = true;
                    }
                }
            }
            return;
        }
        if (b.offStation)
            --b.offStation;
        else {
            if (!enemy.trackable()) b.returning = true;
            Body &target = b.returning ? s : enemy;
            Vec d;
            if (avoidPlanet(b, b.returning ? nullptr : &target)) {
                d = delta(b.p, centre);
                double speed = b.v.length();
                if (speed < 4)
                    d = d * (-1) / d.length();
                else {
                    double cross = -b.v.y * d.x + b.v.x * d.y;
                    bool left = abs(cross) <= 1e-9 ? b.spinDir < 0 : cross < 0;
                    d = Vec{-b.v.y, b.v.x} * (left ? 1 : -1) / speed;
                }
            } else {
                int lead = max(1, int(delta(b.p, target.p).length() / 64));
                d = delta(b.p, (target.p + target.v * lead).wrapped());
            }
            if (d.sq()) {
                int goal = (rounded(deg(atan2(d.x, -d.y)) / turn) + 64) % 64;
                int diff = (goal - b.rotation + 96) % 64 - 32;
                if (abs(diff) > 2) {
                    if (diff == -32) diff = 32 * b.spinDir;
                    b.rotation = (b.rotation + 64 + std::clamp(diff, -4, 4)) % 64;
                } else {
                    b.rotation = goal;
                    accelerate(b, 32, 8, b.rotation * turn);
                }
            }
        }
        b.v = b.v + b.impulse;
        b.impulse = {};
        fly(b);
    }
    void marineBounce(Body &b, Vec normal) {
        normal = normal.sq() ? normal / normal.length() : Vec{1, 0};
        b.v = b.v - normal * (2 * b.v.dot(normal));
        b.p = b.prev;
        b.offStation = 5;
    }
    void steerDogi(Body &b) {
        if (b.born != tick && !b.counter) {
            auto &target = ships[2 - b.side];
            Vec d = delta(b.p, target.p);
            double a = b.rotation * turn;
            if (!target.trackable())
                a = rng.uniform() * 360;
            else if (d.sq()) {
                double radial = mod(deg(atan2(-d.x, d.y)), 360);
                double offset = mod(radial - target.heading * turn + 180, 360) - 180;
                if (abs(offset) <= 33.75)
                    a = mod(radial + 90 * (abs(offset) < 4.5e-8 ? b.spinDir : offset < 0 ? -1 : 1), 360);
                else
                    a = mod(deg(atan2(d.x, -d.y)), 360);
            }
            b.rotation = rounded(a / turn) % 64;
            b.v = forward[b.rotation] * 32;
        } else if (b.counter)
            --b.counter;
        b.p = (b.p + b.v).wrapped();
    }
    void fragment(Body &crystal) {
        for (int i = 0; i < 64; i += 8) {
            auto &p = create(Shard, crystal.side);
            p.owner = crystal.owner;
            p.hp = shots[Shard - Bolt].hp;
            p.ttl = shots[Shard - Bolt].life;
            p.p = p.prev = crystal.p;
            p.v = forward[i] * shots[Shard - Bolt].speed;
            ++events;
        }
        crystal.removed = true;
    }
    void update() {
        for (auto p : objects) {
            Body &b = *p;
            if (b.entry || b.removed || b.kind == Planet || (b.ship() && !b.hp)) continue;
            if (b.kind != Pulse) b.prev = b.p;
            if (b.kind == Ilwrath && b.fadeDirection) {
                b.fade += b.fadeDirection;
                if (!b.fade || b.fade >= 5) {
                    b.fadeDirection = 0;
                    b.cloaked = b.fade == 5;
                }
            }
            if (b.kind == Slylandro) {
                driveProbe(b);
                continue;
            }
            if (b.kind == Lightning) {
                lightning(b);
                continue;
            }
            if (b.kind == Harvest) {
                b.p = ships[b.side - 1].p;
                b.removed = b.born < tick;
                continue;
            }
            if (b.teleport) {
                --b.teleport;
                if (b.teleport == 2) b.prev = b.p = b.destination;
                continue;
            }
            if (b.confused && !--b.confused) b.forcedTurn = 0;
            if (b.kind == Satellite) {
                orbitStep(b);
                continue;
            }
            if (b.kind == Zap) {
                b.removed = --b.ttl < 0;
                continue;
            }
            if (b.kind == AvatarBeam) {
                if (--b.ttl < 0)
                    b.removed = true;
                else {
                    auto &spark = create(Pulse);
                    spark.counter = 16;
                    spark.prev = spark.p = (b.p + forward[b.heading] * b.course).wrapped();
                    b.target = spark.id;
                }
                continue;
            }
            if (b.kind == Tractor) {
                auto &s = ships[b.side - 1], &enemy = ships[2 - b.side];
                b.p = gun(s, avatarGun);
                b.removed = --b.ttl < 0;
                if (!b.removed && enemy.trackable() && enemy.inertial()) {
                    Vec d = delta(enemy.p, (s.p + forward[s.heading] * 272).wrapped());
                    if (d.length() >= 1e-9)
                        enemy.impulse = enemy.impulse + d / d.length() * (12. / enemy.mass());
                }
                continue;
            }
            if (b.kind == Marine) {
                moveMarine(b);
                continue;
            }
            if (b.kind == FighterLaser) {
                b.removed = true;
                continue;
            }
            if (b.kind == Fighter) {
                if (!b.ttl) {
                    b.removed = true;
                    continue;
                }
                if (b.launchTimer && !b.avoiding) launchTracking(b, ships[2 - b.side], rng);
                if (fighterStep(b, ships[b.side - 1], ships[2 - b.side], rng)) {
                    auto &laser = create(FighterLaser, b.side);
                    laser.owner = b.owner;
                    laser.target = b.id;
                    laser.hp = 1;
                    laser.p = laser.prev = b.p;
                    ++events;
                }
                continue;
            }
            if (b.kind == Dogi) {
                steerDogi(b);
                continue;
            }
            if (b.kind == Charge) {
                if (b.charging) {
                    b.hp = b.power;
                    placeCharge(b, ships[b.side - 1], false);
                    if (++b.counter >= chargePeriod && b.level < chargeMax) {
                        ++b.level;
                        b.counter = b.frame = 0;
                        b.animationTimer = 2;
                        b.hp = b.power *= chargeGrowth;
                    }
                } else {
                    b.p = (b.p + b.v).wrapped();
                    b.removed = --b.ttl <= 0;
                }
                if (--b.animationTimer <= 0) {
                    b.frame = (b.frame + 1) % shots[Charge - Bolt].frames;
                    b.animationTimer = 1;
                }
                continue;
            }
            if (b.kind == Warp) {
                auto &s = ships[b.side - 1];
                if (!s.teleport)
                    b.removed = true;
                else if (s.teleport <= 2)
                    b.prev = b.p = s.p;
                continue;
            }
            if (b.kind == VuxLaser) {
                b.removed = --b.ttl < 0;
                continue;
            }
            if (b.kind == TwinLaser) {
                auto &s = ships[b.side - 1];
                fly(b);
                b.heading = s.heading;
                b.p = gun(s, b.target);
                b.removed = --b.ttl < 0;
                continue;
            }
            if (b.kind == AutoLaser) {
                b.p = gun(ships[b.side - 1], autoGun);
                b.removed = --b.ttl < 0;
                continue;
            }
            if (!b.inertial()) {
                if (b.drift.sq())
                    b.v = b.drift;
                else if (b.impulse.sq())
                    b.v = b.impulse;
                else if (!b.thrust && !(b.held & 1))
                    b.v = {};
                b.drift = b.impulse = {};
                b.v = b.v + Vec{};
                b.p = (b.p + b.v).wrapped();
                b.v = limited(b.v, 200);
                continue;
            }
            if (b.kind == Pulse) {
                b.removed = tick >= b.born + (b.counter ? b.counter : 7);
                continue;
            }
            if (b.kind == Crew) {
                moveCrew(b);
                continue;
            }
            if (b.kind == Song) {
                if (b.born == tick) {
                    auto &pulse = create(Pulse);
                    pulse.p = pulse.prev = b.prev;
                }
                b.p = gun(ships[b.side - 1], songGun);
                b.removed = --b.ttl <= 0;
                continue;
            }
            if (b.kind == Cone) {
                if (b.born != tick)
                    b.removed = true;
                else
                    positionCone(b, ships[b.side - 1]);
                continue;
            }
            if (b.kind == Tongue) {
                if (b.frame >= 9)
                    b.removed = true;
                else
                    mount(b, ships[b.side - 1], b.frame + 1);
                continue;
            }
            if (b.kind == Spit) {
                int age = 10 - b.ttl;
                if (age && !(age % 3)) {
                    if (age == 3) b.rotation = (b.rotation + rng.pick(3) + 63) % 64;
                    b.v = forward[b.rotation] * (96 - 8 * (age / 3));
                }
            }
            if (b.kind == Glory) {
                b.p = gun(ships[b.side - 1], gloryGun);
                continue;
            }
            if (b.kind == Saw) steerSaw(b);
            if (b.shield()) {
                Body &s = ships[b.side - 1];
                b.p = s.p;
                b.heading = s.heading;
                b.removed = b.kind == Shield && b.born < tick && --b.ttl <= 0;
                continue;
            }
            if (b.kind == Laser) {
                b.p = gun(ships[b.side - 1], laserGun);
                b.removed = --b.ttl < 0;
                continue;
            }
            if (b.kind == Plasma) {
                if (b.power > b.hp)
                    b.ttl = min(b.ttl, b.hp * 13);
                else
                    b.hp = max(1, (b.ttl * 10 + 142) / 143);
                b.power = b.hp;
                b.frame = std::clamp(11 - (b.ttl + 12) / 13, 0, 10);
            }
            if (b.kind == Bubble)
                driftBubble(b);
            else if (b.homing())
                track(b);
            if (b.ship() || b.shot()) {
                b.v = b.v + b.impulse;
                b.impulse = {};
            }
            if (b.reversing || (b.shot() && !shots[b.kind - Bolt].inertia))
                b.p = (b.p + b.v).wrapped();
            else
                fly(b);
            if (b.shot() && !b.permanent()) {
                b.removed = --b.ttl <= 0;
                auto &spec = shots[b.kind - Bolt];
                if (b.kind == Bubble) {
                    if (b.animationTimer)
                        --b.animationTimer;
                    else {
                        b.frame ^= 1;
                        b.animationTimer = rng.pick(4);
                    }
                } else if (spec.frames > 1 && b.kind != Spit && b.kind != Plasma &&
                           --b.animationTimer <= 0) {
                    b.frame = min(b.frame + 1, spec.frames - 1);
                    b.animationTimer = spec.frameWait;
                }
            }
            if (b.kind == Rock && ++b.spin >= b.spinDelay) {
                b.spin = 0;
                int old = b.sprite;
                b.sprite = (old + b.spinDir + ROCK_MASK_COUNT) % ROCK_MASK_COUNT;
                for (auto q : objects)
                    if (q != p && (q->kind == Rock || (q->ship() && !q->entry)) &&
                        overlap(b, *q, b.p, q->p, true)) {
                        b.sprite = old;
                        break;
                    }
            }
        }
    }
    void damage(Body &s, int amount, int source, bool bypass = false) {
        if (!s.hp) return;
        int loss = !bypass && amount > 0 && shielded(s) ? 0 : min(amount, s.hp);
        if (bypass) s.bypass += loss;
        if (!loss && s.kind == Utwig && source && amount > 0) s.absorbed += amount;
        s.hp -= loss;
        if (loss) events += 1 + (s.hp == 0);
        if (hitCount == capacity) throw std::overflow_error("hits");
        hits[hitCount++] = {s.side, source, loss, s.hp == 0};
        if (!s.hp && s.kind == Chmmr && (s.side == 1 || source == 1)) {
            // Weak starts add only the first orbiter to the world. The
            // Python ship still retains all three for its death ledger.
            int count = job.hp[s.side - 1] < hulls[Chmmr].hp ? 2 : 0;
            int hp = count * 10;
            if (count) satelliteHarm[s.side - 1] += .5;
            for (auto b : objects)
                if (b->kind == Satellite && b->owner == s.id && !b->removed) {
                    satelliteHarm[s.side - 1] += b->hp / 120. + 1. / 6;
                    ++count;
                    hp += b->hp;
                }
            if (job.evaluation) evaluationHit({s.side, source, hp, false, Hit::OrbiterLoss, count});
        }
        if (!s.hp && s.deployed)
            for (auto b : objects)
                if (b->owner == s.id && b->launchedCrew() && !b->recovered) {
                    if (!b->removed) b->lostBy = source;
                    crewLoss(*b);
                }
    }
    void recoverDogi(Body &b) {
        if (b.counter <= 3) b.counter += 6;
    }
    void solid(Body &a, Body &b) {
        Vec impact;
        if (!sweep(a, b, !a.special(), &impact)) {
            if (b.kind == Planet && a.planetContact && delta(a.p, b.p).length() > a.radius() + 154)
                a.planetContact = false;
            return;
        }

        Vec d = delta(b.p, a.p);
        double len = d.length(), depth = a.radius() + b.radius() - len;
        if (a.kind == Fighter) {
            Vec n = impact.length() ? impact / impact.length() : Vec{1, 0};
            for (int moved = 0;
                 moved <= ceil((a.size().length() + b.size().length()) * .5) + 1 && overlap(a, b, a.p, b.p);
                 moved += 2)
                a.p = (a.p + n * 2).wrapped();
            a.p = (a.p + n).wrapped();
            a.avoiding = 2;
            return;
        }
        if (a.kind == Dogi) {
            if (b.kind != Dogi) {
                d = impact;
                len = d.length();
            }
            recoverDogi(a);
            if (b.kind == Dogi)
                recoverDogi(b);
            else if (b.ship()) {
                if (b.blazing()) a.removed = a.hurt(3);
                b.thrust = max(4, b.thrust);
                b.turnTimer = max(2, b.turnTimer);
                if (a.side != b.side) {
                    events += 1 + (b.energy > 0);
                    b.regen = 0;
                    b.energy = max(0, b.energy - 10);
                }
            }
        }
        Vec n = len ? d / len : Vec{1, 0};
        if (b.kind == Planet) {
            if (a.kind == Rock) {
                a.removed = true;
                return;
            }
            double approach = a.v.dot(n);
            if (approach < 0) {
                a.v = a.v - n * ((a.planetContact ? 1 : 2) * approach);
                if (!a.inertial() && !a.planetContact) a.drift = a.v;
                if (a.ship() && !a.planetContact) damage(a, max(1, a.hp / 4), 0);
            }
            if (a.kind == Dogi)
                a.removed = a.hurt(1);
            else
                a.planetContact = true;
            for (int i = 0;
                 i <= ceil((a.size().length() + b.size().length()) * .5) + 1 && overlap(a, b, a.p, b.p);
                 i += 2)
                a.p = (a.p + n * 2).wrapped();
            return;
        }
        double va = (a.v - b.v).dot(n), m = a.mass(), k = b.mass();
        if (va < 0) {
            Vec impulse = n * (-2 * va / (1 / m + 1 / k));
            a.v = a.v + impulse / m;
            b.v = b.v - impulse / k;
            if (a.reversing) a.v = {};
            if (b.reversing) b.v = {};
        }
        for (auto s : {&a, &b})
            if (s->kind == Slylandro && a.kind != Dogi) {
                if (s->v.sq()) s->heading = rounded(mod(deg(atan2(s->v.x, -s->v.y)), 360) / turn) % 64;
                s->v = forward[s->heading] * s->stats().top;
            }
        if (a.blazing()) {
            if (b.ship()) damage(b, 3, a.side);
            if (b.kind == Rock) b.removed = true;
        }
        if (b.blazing() && a.ship()) damage(a, 3, b.side);
        if (depth > 0) {
            a.p = (a.p + n * (depth * (k / (m + k)))).wrapped();
            b.p = (b.p - n * (depth * (m / (m + k)))).wrapped();
        }
    }
    void ray(Body &laser, int direction, double reach, int width, int power) {
        auto &s = ships[laser.side - 1];
        Vec f = forward[direction], g = delta(s.p, laser.p);
        double across = g.x * f.y - g.y * f.x;
        Vec tip = laser.p + f * (sqrt(max(0., reach * reach - across * across)) - g.dot(f));
        if (laser.kind == TwinLaser) tip = s.p + f * reach;
        cast(laser, laser.p, delta(laser.p, tip), width, power);
    }
    int cast(Body &laser, Vec start, Vec segment, int width, int power) {
        auto &s = ships[laser.side - 1];
        Body *target = nullptr;
        double first = INFINITY;
        for (auto b : objects) {
            if (b->removed || b->boarded || b->entry || b->teleport ||
                (laser.kind == Lightning && b->side == s.side))
                continue;
            if (b->kind == Satellite && b->side == s.side && laser.kind == AvatarBeam) continue;
            bool eligible = b->ship()
                                ? b->hp && b->side != s.side
                                : (b->shot() && !b->special()) || b->kind == Dogi || b->kind == Marine ||
                                      b->kind == Planet || b->kind == Rock || b->kind == Cone ||
                                      b->kind == Tongue || (b->special() && !b->shot() && b->kind != Crew);
            if (!eligible) continue;
            double distance = beam(start, segment, *b, width);
            if (distance < first) {
                first = distance;
                target = b;
            }
        }
        int hit = 0;
        for (auto b : objects)
            if (b->special() && b->kind != Satellite && b->kind != Dogi && b->kind != Marine &&
                b->kind != Confuse && b->id != laser.target && !b->removed &&
                (laser.kind != Lightning || b->side != s.side) && beam(start, segment, *b, width) < first) {
                b->removed = true;
                b->lostBy = s.side;
                hit = 1;
            }
        if (target) {
            if (target->kind == Marine) target->lostBy = s.side;
            if (laser.kind == AvatarBeam && laser.course > first)
                for (auto spark : objects)
                    if (spark->id == laser.target)
                        spark->p = (start + forward[laser.heading] * first).wrapped();
            if (target->kind == Satellite)
                hurtSatellite(*target, power, s.side);
            else if (target->ship())
                damage(*target, power, s.side);
            else if (target->kind != Planet && (target->kind == Rock || target->hurt(power)))
                target->removed = true;
            recoverCharge(target);
        }
        return target ? 2 : hit;
    }
    void collide() {
        Group hulls, rocks, shots, units;
        expiredCount = 0;
        for (auto b : objects)
            if ((b->shot() || b->special()) && !b->permanent() && !b->ttl) expired[expiredCount++] = *b;
        Body &planet = *objects.items[0];
        for (auto b : objects)
            if (b->ship() && b->active() && !b->teleport) hulls.add(*b);
        for (auto b : objects)
            if (b->special() && !b->boarded && !b->removed) units.add(*b);
        for (auto a : objects)
            if (!a->removed && (a->kind == Harvest || a->kind == Song || a->kind == Glory ||
                                a->kind == Tongue || a->kind == Cone)) {
                for (auto b : objects) {
                    if (b->removed || b->boarded || b->entry || b->teleport || b->kind == Confuse) continue;
                    if (a->kind == Harvest) {
                        if (b->kind == Rock && delta(b->p, a->p).length() <= 312) b->removed = true;
                        continue;
                    }
                    if (a->kind == Song) {
                        if (b->ship()) sing(*a, *b);
                        continue;
                    }
                    double dist = delta(a->p, b->p).length();
                    int hit;
                    if (a->kind == Tongue || a->kind == Cone) {
                        if ((b->side == a->side) ||
                            !(b->ship() || b->shot() || b->special() || b->kind == Rock ||
                              b->kind == Planet || b->kind == Tongue))
                            continue;
                        if (!overlap(*a, *b, a->p, b->p)) continue;
                        hit = a->damage();
                        a->removed = a->kind == Tongue && !b->special();
                    } else {
                        if (dist > gloryRange) continue;
                        hit = 1 + int(18 * (1. - dist / gloryRange));
                    }
                    if (b->kind == Satellite) {
                        hurtSatellite(*b, hit, a->side);
                        continue;
                    }
                    if (b->ship()) damage(*b, hit, a->side);
                    if (b->launchedCrew()) b->lostBy = a->side;
                    if (b->kind == Rock ||
                        ((b->shot() || b->special() || b->kind == Tongue) && b->hurt(hit)))
                        b->removed = true;
                    if (a->removed) break;
                }
            }
        for (auto o : objects) {
            if (o->removed || o->entry || (o->ship() && !o->hp)) continue;
            if (o->kind == Rock) rocks.add(*o);
            if (o->shot() && !o->special()) shots.add(*o);
            if (o->kind == AvatarBeam) {
                o->p = gun(ships[o->side - 1], avatarGun);
                Vec end = o->p + forward[o->heading] * 600;
                cast(*o, o->p, delta(o->p, end), 6, 2);
            }
            if (o->kind == Zap) {
                Body *target = nullptr;
                for (auto b : objects) {
                    if (b->id == o->index) o->p = b->p;
                    if (b->id == o->target) target = b;
                }
                if (!target || target->removed || target->entry || target->teleport || target->boarded)
                    continue;
                if (!std::isfinite(beam(o->p, delta(o->p, target->p), *target))) continue;
                if (target->ship())
                    damage(*target, 1, o->side);
                else if (target->kind == Satellite)
                    hurtSatellite(*target, 1, o->side);
                else if (target->hurt(1)) {
                    target->lostBy = o->side;
                    target->removed = true;
                    recoverCharge(target);
                }
            }
            if (o->kind == FighterLaser) {
                Vec d = delta(o->p, ships[2 - o->side].p);
                double a = rad(rounded(mod(deg(atan2(d.x, -d.y)), 360) / turn) * turn);
                Vec end = (o->p + Vec{sin(a), -cos(a)} * 176).wrapped();
                cast(*o, o->p, delta(o->p, end), 2, 1);
            }
            if (o->kind == Lightning) {
                Vec *path = arcs[o->side - 1];
                for (int i = 0; i < o->frame; ++i) {
                    int hit = cast(*o, path[i], delta(path[i], path[i + 1]), 6, 1);
                    if (!hit) continue;
                    o->counter = min(o->counter, i);
                    auto &s = ships[o->side - 1];
                    s.a1 = min(s.a1, o->counter + 1);
                    if (hit == 2) break;
                }
            }
            if (o->kind == VuxLaser) {
                o->p = gun(ships[o->side - 1], vuxGun);
                ray(*o, o->heading, 648, 6, 1);
            }
            if (o->kind == TwinLaser) ray(*o, o->heading, 580, 6, 1);
            if (o->kind == AutoLaser) {
                auto &s = ships[o->side - 1], &enemy = ships[2 - o->side];
                o->p = gun(s, autoGun);
                Vec d = delta(o->p, enemy.p);
                int h =
                    enemy.trackable() ? (rounded(atan2(d.x, -d.y) / (2 * pi) * 64) + 64) % 64 : s.heading;
                ray(*o, h, 436, 6, 1);
            }
            if (o->kind == Laser) {
                o->p = gun(ships[o->side - 1], laserGun);
                for (int i = -expiredCount; i < objects.count; ++i) {
                    auto target = i < 0 ? &expired[i + expiredCount] : objects.items[i];
                    if (target->id != o->target || target->teleport || target->entry ||
                        (target->ship() && !target->hp))
                        continue;
                    Vec start = ships[o->side - 1].p, d = delta(start, target->p);
                    double closest = beam(start, d, *target);
                    for (auto b : objects) {
                        if ((b->kind != Cone && b->kind != Tongue && b->kind != Satellite &&
                             b->kind != Marine && b->kind != Dogi) ||
                            b == target || b->removed || b->boarded)
                            continue;
                        double distance = beam(start, d, *b);
                        if (distance < closest) {
                            target = b;
                            closest = distance;
                        }
                    }
                    for (auto b : units)
                        if (b != target && b->kind != Satellite && b->kind != Dogi && b->kind != Marine &&
                            b->kind != Confuse && !b->removed && beam(start, d, *b) < closest) {
                            b->removed = true;
                            b->lostBy = o->side;
                        }
                    if (std::isfinite(closest)) {
                        if (target->launchedCrew()) target->lostBy = o->side;
                        if (target->kind == Satellite)
                            hurtSatellite(*target, 1, o->side);
                        else if (target->ship())
                            damage(*target, 1, o->side);
                        else if (target->kind != Confuse && (target->kind == Rock || target->hurt(1)))
                            target->removed = true;
                        recoverCharge(target);
                    }
                    break;
                }
            }
        }
        if (hulls.count == 2) solid(*hulls.items[0], *hulls.items[1]);
        for (auto s : hulls)
            for (auto r : rocks)
                if (!r->removed) solid(*s, *r);
        for (int i = 0; i < rocks.count; i++)
            for (int j = i + 1; j < rocks.count; j++) {
                Body &a = *rocks.items[i], &b = *rocks.items[j];
                if (!a.removed && !b.removed) solid(a, b);
            }
        for (auto s : hulls)
            solid(*s, planet);
        for (auto r : rocks)
            if (!r->removed) solid(*r, planet);
        for (int i = 0; i < shots.count; i++) {
            Body &a = *shots.items[i];
            for (int j = i + 1; !a.removed && j < shots.count; j++) {
                Body &b = *shots.items[j];
                if (b.removed ||
                    (a.side == b.side && (a.kind != b.kind || !::shots[a.kind - Bolt].hitSelf)))
                    continue;
                if (sweep(a, b, false)) {

                    if (a.charging || b.charging) {
                        a.removed = a.hurt(b.damage());
                        b.removed = b.hurt(a.damage());
                        continue;
                    }
                    if (a.kind == b.kind) {
                        a.removed = b.removed = true;
                        continue;
                    }
                    a.hurt(b.damage());
                    b.hurt(a.damage());
                    a.removed = a.hp <= 0 || a.hp <= b.hp;
                    b.removed = b.hp <= 0 || b.hp <= a.hp;
                }
            }
        }
        for (auto a : shots)
            for (auto s : hulls)
                if (!a->removed && s->hp &&
                    (a->side != s->side || (::shots[a->kind - Bolt].hitParent && s->id == a->owner)) &&
                    sweep(*a, *s, false)) {
                    damage(*s, a->damage(), a->side);
                    a->removed = true;
                    if (a->kind == Shell && a->v.sq() > 0)
                        accelerate(*s, recoilMax, recoilStep,
                                   deg(atan2(a->v.x, -a->v.y)) - s->heading * turn);
                }
        for (auto a : shots)
            for (auto r : rocks)
                if (!a->removed && !r->removed && sweep(*a, *r, false)) {
                    a->removed = r->removed = true;
                }
        for (auto a : shots)
            if (!a->removed && sweep(*a, planet, false)) {
                a->removed = true;
            }
        for (int i = 0; i < units.count; ++i)
            for (int j = i + 1; j < units.count; ++j) {
                Body &a = *units.items[i], &b = *units.items[j];
                if (a.removed || b.removed || a.kind == Satellite || b.kind == Satellite ||
                    a.kind == Confuse || b.kind == Confuse)
                    continue;
                if (a.kind == Marine || b.kind == Marine) {
                    Body &m = a.kind == Marine ? a : b, &other = a.kind == Marine ? b : a;
                    if (other.kind == Marine || !sweep(a, b, false)) continue;
                    if (other.kind == Dogi) {
                        Vec d = delta(other.p, m.p);
                        Vec n = d.sq() ? d / d.length() : Vec{1, 0};
                        if (m.v.dot(n) < 0) m.v = m.v - n * (2 * m.v.dot(n));
                        for (int moved = 0; moved < 64 && overlap(m, other, m.p, other.p); moved += 2)
                            m.p = (m.p + n * 2).wrapped();
                        recoverDogi(other);
                    } else {
                        other.lostBy = m.side;
                        other.removed = true;
                    }
                    continue;
                }
                if ((a.kind == Fighter || b.kind == Fighter) && a.kind != Dogi && b.kind != Dogi) continue;
                if ((a.kind == Crew || a.kind == Dogi) && b.kind == a.kind)
                    solid(a, b);
                else if (a.kind == Dogi || b.kind == Dogi) {
                    if (sweep(a, b, false)) {
                        auto &other = a.kind == Dogi ? b : a;
                        other.lostBy = a.kind == Dogi ? a.side : b.side;
                        other.removed = true;
                    }
                } else if (sweep(a, b, false))
                    a.removed = b.removed = true;
            }
        for (auto b : units)
            for (auto p : shots)
                if (!b->removed && !p->removed && sweep(*b, *p, false)) {
                    if (b->kind == Satellite) {
                        if (b->side == p->side) continue;
                        hurtSatellite(*b, p->damage(), p->side);
                        p->removed = true;
                        break;
                    } else if (b->kind == Dogi || b->kind == Marine) {
                        b->lostBy = p->side;
                        b->removed = b->hurt(p->damage());
                        p->removed = true;
                        break;
                    } else if (b->kind == Confuse) {
                        if (b->side != p->side) {
                            b->removed = b->hurt(p->damage());
                            break;
                        }
                    } else {
                        b->lostBy = p->side;
                        b->removed = true;
                    }
                }
        for (auto b : units)
            for (auto s : hulls)
                if (!b->removed && s->hp && b->kind == Dogi)
                    solid(*b, *s);
                else if (b->kind == Satellite) {
                    if (b->removed || b->side == s->side || !s->blazing() || !sweep(*b, *s, false))
                        continue;
                    if (b->counter < tick - 1) hurtSatellite(*b, 3, s->side);
                    b->counter = tick;
                    Vec n = delta(b->p, s->p);
                    n = n.sq() ? n / n.length() : Vec{1, 0};
                    if (s->v.dot(n) < 0) s->drift = s->v = s->v - n * (2 * s->v.dot(n));
                    for (int k = 0; k < 180 && overlap(*s, *b, s->p, b->p); k += 2)
                        s->p = (s->p + n * 2).wrapped();
                } else if (!b->removed && s->hp && b->kind == Marine) {
                    Vec impact;
                    if ((s->side == b->side) != b->returning || !sweep(*b, *s, false, &impact)) continue;
                    if (b->returning) {
                        s->hp = min(s->hp + 1, s->stats().hp);
                        --s->deployed;
                        b->recovered = b->removed = true;
                    } else if (shielded(*s))
                        marineBounce(*b, impact);
                    else {
                        if (s->blazing()) {
                            b->removed = true;
                            b->lostBy = s->side;
                            break;
                        }
                        damage(*s, 1, b->side, true);
                        if (!s->hp)
                            b->returning = true;
                        else {
                            b->boarded = true;
                            b->target = s->id;
                            b->p = s->p;
                            b->v = {};
                            b->counter = 12;
                            ++events;
                        }
                    }
                    break;
                } else if (!b->removed && s->hp && b->kind == Fighter &&
                           (b->side != s->side || b->returning) && sweep(*b, *s, false)) {
                    if (b->side == s->side) {
                        s->hp = min(s->hp + 1, s->stats().hp);
                        --s->deployed;
                        b->recovered = true;
                    } else
                        b->lostBy = s->side;
                    b->removed = true;
                } else if (!b->removed && s->hp && (b->kind == Crew || s->side != b->side) &&
                           sweep(*b, *s, false)) {
                    if (b->kind == Confuse) {
                        s->confused = confusionFrames;
                        s->forcedTurn = rng.pick(2) * 2 - 1;
                        ++events;
                    } else if (b->kind == Limpet)
                        attach(*s);
                    else if (s->kind != Slylandro && !s->blazing() && s->hp < ::hulls[s->kind].hp)
                        damage(*s, -1, 0);
                    b->removed = true;
                }
        for (auto b : units) {
            if (b->kind == Satellite || b->kind == Confuse || b->boarded) continue;
            if (b->kind == Marine) {
                Vec impact;
                for (auto r : rocks)
                    if (!b->removed && !r->removed && sweep(*b, *r, false, &impact)) {
                        marineBounce(*b, impact);
                        break;
                    }
                if (!b->removed && sweep(*b, planet, false)) {
                    b->removed = true;
                    b->lostBy = 0;
                }
                continue;
            }
            if (b->kind == Dogi) {
                for (auto r : rocks)
                    if (!b->removed && !r->removed) solid(*b, *r);
                if (!b->removed) solid(*b, planet);
                continue;
            }
            for (auto r : rocks)
                if (!b->removed && !r->removed && sweep(*b, *r, false)) b->removed = true;
            if (!b->removed && b->kind == Fighter)
                solid(*b, planet);
            else if (!b->removed && sweep(*b, planet, false))
                b->removed = true;
        }
        for (auto b : objects)
            if (b->charging && b->removed) recoverCharge(b);
        // A laser whose parent unit is already gone lives through its own
        // remaining frames even when the carrier dies.
        for (auto b : objects)
            if ((b->kind == Satellite || b->kind == Fighter) && b->removed)
                for (auto beam : objects)
                    if ((beam->kind == Zap && beam->index == b->id) ||
                        (beam->kind == FighterLaser && beam->target == b->id))
                        beam->owner = 0;
        for (auto &s : ships)
            if (s.reversing) {
                s.v = s.impulse = {};
                s.reversing = false;
            }
        for (auto r : objects)
            pending += r->kind == Rock && r->removed;
        if (ships[0].entry <= 14 && ships[1].entry <= 14)
            while (pending) {
                asteroid();
                --pending;
            }
        for (auto b : objects)
            if (b->kind == Crystal && b->releaseTick && !b->removed) fragment(*b);
        prune();
    }
    void explosions(Body &s) {
        int count = std::clamp(int(s.radius() * 2 / 35) + 3, 4, 9);
        for (int i = 0; i < count * 3; ++i)
            rng.uniform();
        s.hideAt = tick + 3 * (count - 1);
    }
    bool reentryClear(const Body &s, Vec p) const {
        if (delta(p, centre).length() <= 1020) return false;
        for (auto b : objects) {
            if (b->kind == Planet || b->shield()) continue;
            double dist = delta(p, b->p).length();
            if ((b->kind == Rock && dist < b->radius() + s.radius()) ||
                ((b->shot() || b->special()) && b->side != s.side && dist < 1000) ||
                (b->ship() && b->hp && dist < 2000))
                return false;
        }
        return true;
    }
    void rebirth() {
        int ready = 0;
        Vec pos[2];
        for (int i = 0; i < 2; i++) {
            auto &s = ships[i];
            pos[i] = s.p;
            if (!s.returnAt) continue;
            if (s.hideAt == tick) {
                // Keep the same pilot, quiet clock and PPO episode across rebirth.
                int id = s.id;
                for (auto b : objects)
                    if (b == &s || b->owner == id) b->removed = true;
                prune();
                s.id = id;
                s.absent = true;
            }
            if (s.returnAt == tick) ready |= 1 << i;
        }
        if (!ready) return;
        bool found = false;
        for (int t = 0; t < 1000 && !found; ++t) {
            for (int i = 0; i < 2; ++i)
                if (ready & (1 << i)) pos[i] = rng.position();
            found = delta(pos[0], pos[1]).length() >= 2000;
            for (int i = 0; i < 2 && found; ++i)
                if (ready & (1 << i)) found = reentryClear(ships[i], pos[i]);
        }
        if (!found) throw std::runtime_error("rebirth placement");
        for (int i = 0; i < 2; i++)
            if (ready & (1 << i)) {
                Body &s = ships[i], old = s;
                s = {};
                s.kind = Pkunk;
                s.id = old.id;
                s.quiet = old.quiet;
                s.side = i + 1;
                s.reborn = old.reborn;
                s.born = tick;
                s.p = s.prev = pos[i];
                s.heading = rng.pick(64);
                s.hp = hulls[Pkunk].hp;
                s.energy = s.maxEnergy();
                s.credits = 4;
                s.spend = s.cooldown();
                s.entry = 36;
                objects.add(s);
                ++events;
            }
    }
    void aftermath() {
        bool dead[2]{};
        for (int i = 0; i < 2; ++i) {
            auto &s = ships[i];
            if (s.hp || s.returnAt) continue;
            auto &enemy = ships[1 - i];
            enemy.confused = enemy.forcedTurn = 0;
            for (auto b : objects)
                if (b->owner == enemy.id && b->kind == Marine && !b->boarded) b->returning = true;
            for (auto b : objects)
                if (b->owner == enemy.id && b->kind == Fighter && !b->launchTimer) {
                    b->returning = true;
                    b->offStation = 0;
                }
            if (s.kind == Pkunk && !job.student) {
                ++events;
                if (!job.deployments[i] || deployment[i] > job.frames / 35 + 1)
                    throw std::runtime_error("rebirth stream");
                if (s.reborn < job.deployments[i][deployment[i]]) {
                    ++s.reborn;
                    explosions(s);
                    s.returnAt = s.hideAt + 48;
                    s.held = 0;
                    s.prev = s.p;
                    continue;
                }
            }
            dead[i] = true;
        }
        if (dead[0] || dead[1]) {
            if (wait) {
                wait = 0;
                ships[1].absent = false;
                ships[1].entry = 36;
                objects.add(ships[1]);
            }
            for (auto &s : ships)
                if (dead[s.side - 1]) {
                    explosions(s);
                    ++deployment[s.side - 1];
                    for (auto o : objects)
                        if (o == &s || (o->owner == s.id && o->kind != Crew)) o->removed = true;
                }
            prune();
            for (int i = 0; i < 2; i++)
                if (dead[i]) {
                    spawn(i, rng.pick(64));
                    if (i == 1 && !dead[0] && ships[0].hp) {
                        --objects.count;
                        ships[i].absent = true;
                        wait = tick + 72;
                    } else
                        ships[i].entry = 36;
                }
            closeStart(dead[0], dead[1]);
        } else if (wait && tick >= wait) {
            wait = 0;
            ships[1].absent = false;
            ships[1].entry = 36;
            objects.add(ships[1]);
        }
        if (ships[0].returnAt || ships[1].returnAt) rebirth();
        for (auto &s : ships)
            if (s.entry && !--s.entry && s.kind == Chmmr) orbiters(s);
    }
    void snapshot() {
        if (!job.trace) return;
        auto dst = job.trace + size_t(tick) * stride;
        int head[] = {objects.count, rng.idx,        wait != 0,      ships[0].hp,
                      ships[1].hp,   ships[0].quiet, ships[1].quiet, events};
        for (int k : head)
            *dst++ = k;
        for (auto b : objects) {
            auto &o = *b;
            *dst++ = o.kind;
            *dst++ = o.side;
            *dst++ = o.born;
            *dst++ = o.p.x;
            *dst++ = o.p.y;
            *dst++ = o.v.x;
            *dst++ = o.v.y;
            *dst++ = o.heading;
            *dst++ = o.hp;
            *dst++ = o.energy;
            *dst++ = o.permanent() ? INFINITY : double(o.ttl);
            int info[] = {o.kind == Bubble ? o.counter : o.turnTimer,
                          o.credits,
                          o.progress,
                          o.spend,
                          o.regen,
                          o.ship() ? o.a1 : 0,
                          o.a2,
                          o.thrust,
                          o.entry,
                          o.kind == Rock ? o.sprite : 0,
                          o.spin,
                          o.ship() && (o.returnAt || o.trackable()),
                          o.homing() || o.kind == Lightning || o.kind == AutoLaser || o.kind == Laser};
            for (int k : info)
                *dst++ = k;
            *dst++ = o.prev.x;
            *dst++ = o.prev.y;
        }
    }
    void step(const int *controls) {
        ++tick;
        hitCount = 0;
        satelliteHarm[0] = satelliteHarm[1] = 0;
        satelliteHit[0] = satelliteHit[1] = false;
        input(0, controls[0]);
        input(1, controls[1]);
        expiredCount = 0;
        update();
        for (auto b : spawns) {
            if (ships[b->side - 1].id == b->owner) {
                b->born = tick;
                objects.add(*b);
                ++events;
            } else
                b->id = 0;
        }
        spawns.count = 0;
        collide();
        aftermath();
    }
};
