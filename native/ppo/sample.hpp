#pragma once
#include "world.hpp"

inline double worldAngle(Vec d) {
    return d.x || d.y ? mod(deg(atan2(d.x, -d.y)), 360) : 0;
}
inline double angleDiff(double a) {
    return mod(a + 180, 360) - 180;
}
inline Vec rightOf(Vec d) {
    return {-d.y, d.x};
}

struct History {
    int satellites = 0, satelliteHP = 0;
    int maxLimpets = 0, crew = 0, gap = 0, active = 0, n = 0, recent[8]{};
    bool awaiting = false, disarmed = false;
    void update(double *x) {
        int current = rounded(x[78] * 50);
        if (!current || x[662] || x[673]) {
            if (crew && !current && !x[662]) awaiting = true;
            crew = 0;
        } else if (x[107]) {
            int count = rounded(x[115] * 64);
            int orbiters = rounded(x[124] * 3), hp = 0;
            for (int i = 0; i < orbiters; ++i)
                hp += rounded(x[269 + i * 13] * 50);
            bool lost = x[type_index[Utwig]] && !x[79] && !x[116] && !x[672];
            if (crew || awaiting) {
                ++active;
                if (awaiting || current < crew || count > maxLimpets || (lost && !disarmed) ||
                    orbiters < satellites || (orbiters == satellites && hp < satelliteHP)) {
                    gap = 0;
                    recent[n++ % 8] = active;
                    awaiting = false;
                } else
                    ++gap;
            }
            satellites = orbiters;
            satelliteHP = hp;
            maxLimpets = crew ? max(count, maxLimpets) : count;
            crew = crew ? min(crew, current) : current;
            disarmed = lost;
        }
        int count = 0;
        for (int t : recent)
            count += t > 0 && active - t < 360;
        x[680] = min(1., gap / 720.);
        x[681] = count / 8.;
    }
};

inline Vec pull(Vec offset, double r) {
    return r >= 150 && r <= 1020 ? offset * (-1) / r : Vec{};
}
inline void planetFeatures(double *out, const Body &s, Vec f, Vec right) {
    Vec d = delta(s.p, centre);
    double distance = d.length();
    out[2] = max(0., 1 - distance / 1020.);
    out[3] = s.hp ? -max(1, s.hp / 4) / 10. : 0.;
    int frames = s.stats().horizon;
    if (distance - s.v.length() * frames > 1020) return;
    double reach = s.stats().planetReach;
    Vec p = {-d.dot(f), -d.dot(right)}, v = {s.v.dot(f), s.v.dot(right)};
    if (s.kind == Slylandro) v = {double(s.top()), 0};
    double closest = p.length();
    Vec a = !s.inertial() ? Vec{} : pull(p, closest);
    for (int t = 0; t < frames; t++) {
        p = p + (v + a * .5);
        double r = p.length();
        Vec next = !s.inertial() ? Vec{} : pull(p, r);
        v = v + (a + next) * .5;
        a = next;
        double speed = v.length();
        if (speed > 200) v = v * (200 / speed);
        closest = min(closest, r);
        if (!out[0] && r <= reach + 20) out[0] = 1 - double(t) / frames;
        if (r <= 150 || (r > 1020 && p.dot(v) > 0)) break;
    }
    out[1] = std::clamp(1 - (closest - reach) / 300, 0., 1.);
}

inline void shipFields(World &w, double *x, double *ready, const Body &s, const Body *other,
                       int delay = 0) {
    const Hull &h = s.stats();
    Vec f = forward[s.heading], r = rightOf(f);
    x[0] = h.hp / 50.;
    x[1] = h.energy / 50.;
    x[2] = s.hp / 50.;
    x[3] = s.energy / 50.;
    x[4] = h.thrustWait / 24.;
    x[5] = s.thrust / 24.;
    x[6] = h.turnWait / 24.;
    x[7] = s.turnTimer / 24.;
    x[8] = h.top / 200.;
    x[9] = h.acceleration / 10.;
    x[10] = h.wait1 / 24.;
    x[11] = s.a1 / 24.;
    x[12] = h.wait2 / 24.;
    x[13] = (s.kind == Utwig ? s.counter : s.a2) / 24.;
    if (s.kind == Orz) {
        x[14] = 12. / 24.;
        x[15] = s.a3 / 24.;
        x[43] = forward[s.turret].x;
        x[44] = -forward[s.turret].y;
        for (auto b : w.objects)
            if (b->kind == Marine && b->owner == s.id && b->boarded && other && b->target == other->id)
                x[46] += 1. / 8.;
    }
    x[16] = s.regen / 24.;
    x[17] = f.x;
    x[18] = -f.y;
    x[19] = s.v.length() / 200;
    x[20] = s.v.x / 200;
    x[21] = s.v.y / 200;
    x[22] = s.v.dot(f) / 200;
    x[23] = s.v.dot(r) / 200;
    if (other) {
        Vec d = delta(s.p, other->p);
        if (d.x || d.y) {
            double a = rad(mod(worldAngle(d) - s.heading * turn, 360));
            x[24] = sin(a);
            x[25] = cos(a);
        }
    }
    x[31] = s.returnAt || s.trackable();
    x[41] = s.fadeDirection != 0;
    x[42] = s.fadeDirection;
    for (int k = 0; k < 5; k++)
        x[32 + k] = bool(s.held & (1 << k));
    x[37] = s.blazing();
    x[38] = s.alt && s.kind == Mmrnmrhm;
    x[39] = s.limpets[s.alt] / 64.;
    x[40] = w.shielded(s);
    if (s.kind == Chenjesu)
        for (auto b : w.objects)
            if (b->kind == Dogi && b->owner == s.id && w.tick - b->born >= delay) x[49] += .25;
    if (s.kind == KohrAh)
        for (auto b : w.objects)
            if (b->kind == Saw && b->owner == s.id && w.tick - b->born >= delay) x[50] += 1. / 8;
    int cd = s.cooldown();
    Body next = s;
    next.adjustPeriod(cd);
    int spend = next.spend, progress = next.progress;
    next.accrue(cd);
    ready[0] = min(next.credits, next.spend / cd) / 4.;
    int needed = max(cd - spend, s.credits ? 0 : cd - progress);
    ready[1] = (max(1, (needed + 3) / 4) - 1) / 24.;
    if (s.turnTimer > 1) {
        ready[0] = 0;
        ready[1] = max(ready[1], (s.turnTimer - 1) / 24.);
    }
    ready[2] = s.credits / 4.;
    ready[3] = double(progress) / cd;
    ready[4] = double(spend) / cd;
    ready[6] = s.absorbed / 50.;
    ready[7] = s.entry / 24.;
    ready[8] = s.teleport / 24.;
}

struct Slot {
    Body *o;
    Vec d;
    double sq;
    bool before(const Slot &b) const {
        if (sq != b.sq) return sq < b.sq;
        // A fighter and its laser can occupy the same point. Name comes before position.
        if (o->kind != b.o->kind && (o->kind == FighterLaser || b.o->kind == FighterLaser))
            return o->kind == Fighter;
        if (o->kind != b.o->kind && (o->kind == Zap || b.o->kind == Zap)) return b.o->kind == Zap;
        if (o->kind != b.o->kind && (o->kind == Tractor || b.o->kind == Tractor)) return o->kind == Tractor;
        return o->p.x == b.o->p.x ? o->p.y < b.o->p.y : o->p.x < b.o->p.x;
    }
};
// Match projectile_motion.collision_ticks. These rounds expire after
// moving but before collisions on their final update.
inline int collisionTicks(const Body &o) {
    return o.ttl - int(o.kind == Nuke || o.kind == Spit || o.kind == Howitzer || o.kind == Confuse);
}
inline void omitted(World &w, double *x, const Body &s, const Slot &z) {
    // Nearest predicted contact among the omitted enemy primary shots.
    const Body &o = *z.o;
    if (o.kind == Marine && (o.boarded || o.returning)) return;
    if (o.kind == Tractor) return;
    if (o.kind == Fighter || o.kind == Satellite) {
        double delay =
            o.kind == Satellite ? (1. + o.weaponTimer) / 24 : laserDelay(o, w.ships[o.side - 1], s);
        if (delay && (!x[677] || delay < x[677])) {
            double a = rad(worldAngle(z.d) - s.heading * turn);
            x[677] = delay;
            x[678] = sin(a);
            x[679] = cos(a);
        }
        return;
    }
    Vec v = o.v - s.v;
    double reach = s.radius() + o.radius(), outside = z.sq - reach * reach, t = 0;
    if (o.kind == Spit || o.kind == Nuke) {
        if (!o.v.sq()) return;
        Vec direction = o.v / o.v.length(), d = z.d;
        for (int i = 0;; ++i) {
            if (i >= o.ttl - 1) return;
            t = i;
            outside = d.sq() - reach * reach;
            if (outside <= 0) break;
            double speed =
                o.kind == Spit ? 96 - 8 * ((10 - o.ttl + i) / 3) : min(80, 40 + 4 * (60 - o.ttl + i));
            v = direction * speed - s.v;
            double closing = -d.dot(v), disc = closing * closing - v.sq() * outside;
            if (closing > 0 && disc >= 0) {
                double dt = outside / (closing + sqrt(disc));
                if (dt <= 1) {
                    t += dt;
                    break;
                }
            }
            d = d + v;
        }
    } else if (outside > 0) {
        double closing = -z.d.dot(v), discriminant = closing * closing - v.sq() * outside;
        if (closing <= 0 || discriminant < 0) return;
        t = outside / (closing + sqrt(discriminant));
    }
    double delay = (1 + t) / 24;
    if ((!o.permanent() && t > collisionTicks(o)) || (x[677] && delay >= x[677])) return;
    double a = rad(worldAngle(z.d) - s.heading * turn);
    x[677] = delay;
    x[678] = sin(a);
    x[679] = cos(a);
}

inline void observe(World &w, int side, History &history, double *x) {
    std::fill_n(x, 682, 0.);
    auto &s = w.ships[side], &enemy = w.ships[1 - side];
    bool original = side && w.job.mode == 2;
    int delay = original ? 0 : w.job.delay[side];
    bool visible = enemy.hp && !enemy.absent && enemy.entry <= 13;
    shipFields(w, x + 25, x + 655, s, visible ? &enemy : nullptr);
    if (visible) {
        x[type_index[enemy.kind]] = 1;
        shipFields(w, x + 76, x + 666, enemy, &s, delay);
    }
    Vec f = forward[s.heading], r = rightOf(f);
    constexpr int sizes[] = {1, 1, 8, 8, 5, 5, 5, 5};
    Slot slots[8][8];
    int used[8]{};
    Group extra[2];
    for (auto b : w.objects) {
        if (b == &s || b->kind == Pulse || b->kind == Shield || (b == &enemy && !visible)) continue;
        int g = 0;
        if (b->kind == Planet)
            g = 1;
        else if (b->kind == Rock)
            g = 6;
        else if (b->kind == Crew)
            g = 7;
        else if (!b->ship()) {
            bool mine = b->side == s.side;
            if (!mine && !b->shield() && !b->boarded && w.tick - b->born < delay) continue;
            if (b->kind == Satellite && (mine || visible)) x[(mine ? 25 : 76) + 48] += 1. / 3.;
            if (b->launchedCrew() && !b->boarded && (mine || visible)) {
                if (b->kind == Fighter)
                    x[(mine ? 25 : 76) + 47] += 1. / 25.;
                else
                    x[(mine ? 25 : 76) + 45] += 1. / 8.;
                x[(mine ? 655 : 666) + (b->returning ? 10 : 9)] += 1. / 8.;
            }
            if (b->charging && (mine || visible))
                x[mine ? 660 : 671] =
                    min(1., (1. + b->level * chargePeriod + b->counter) / (1. + chargeMax * chargePeriod));
            g = (mine ? 4 : 2) + b->secondary();
            if (g <= 3) extra[g - 2].add(*b);
        }
        Vec offset = delta(s.p, b->p);
        Slot item{b, offset, offset.sq()};
        int k = used[g];
        if (k < sizes[g])
            ++used[g];
        else if (!item.before(slots[g][--k]))
            continue;
        while (k && item.before(slots[g][k - 1])) {
            slots[g][k] = slots[g][k - 1];
            --k;
        }
        slots[g][k] = item;
    }
    for (int g : {2, 3})
        if (extra[g - 2].count > 8)
            for (auto o : extra[g - 2]) {
                bool shown = false;
                for (auto &z : slots[g])
                    shown |= z.o == o;
                if (!shown) {
                    Vec d = delta(s.p, o->p);
                    omitted(w, x, s, {o, d, d.sq()});
                }
            }
    double *dst = x + 127;
    for (int g = 0; g < 8; dst += 13 * sizes[g++]) {
        for (int i = 0; i < used[g]; i++) {
            auto &z = slots[g][i];
            Body &o = *z.o;
            double *p = dst + i * 13, dist = z.d.length(),
                   angle = rad(mod(worldAngle(z.d) - s.heading * turn, 360));
            Vec rel = (o.kind == Satellite ? delta(o.prev, o.p) : o.v) - s.v;
            if (o.kind == Satellite && g == 3) x[634 + i] = (1. + o.weaponTimer) / 24;
            if (o.kind == Marine) {
                if (g == 3 && !o.returning && !o.boarded) x[634 + i] = 1. / 24.;
                x[(g == 3 ? 642 : 650) + i] = o.returning;
            }
            if (o.kind == Fighter) {
                if (g == 3) x[634 + i] = laserDelay(o, w.ships[o.side - 1], s);
                x[(g == 3 ? 642 : 650) + i] = o.returning;
            }
            p[0] = 1;
            p[1] = !o.permanent() && !o.ship() && o.kind != Planet && o.kind != Rock;
            p[2] = p[1] ? o.ttl / 24. : 5;
            p[3] = sin(angle);
            p[4] = cos(angle);
            p[5] = dist ? min(5., 100 / dist) : 5.;
            p[6] = rel.dot(f) / 200;
            p[7] = rel.dot(r) / 200;
            if (dist) {
                Vec u = z.d / dist;
                p[8] = -rel.dot(u) / 200;
                p[9] = rel.dot(rightOf(u)) / 200;
            }
            // Python negates a float, preserving -0.0 for harmless contacts.
            double damage = (p[1] || o.permanent()) && !o.shield() ? o.damage() : 0.;
            p[10] = o.kind == Crew ? .1 : -damage / 10.;
            if (o.kind == Dogi) p[11] = -1.;
            p[12] = o.hp / 50.;
        }
    }
    x[627] = double(s.confused) / confusionFrames;
    x[628] = s.forcedTurn;
    if (visible) {
        x[630] = double(enemy.confused) / confusionFrames;
        x[631] = enemy.forcedTurn;
    }
    if (s.kind == Pkunk) x[629] = std::ldexp(.7, -s.reborn);
    if (visible && enemy.kind == Pkunk) x[632] = std::ldexp(.7, -enemy.reborn);
    x[633] = s.bypass / 50.;
    x[621] = delay / 10.;
    x[622] = min(2., s.quiet / 360.);
    planetFeatures(x + 623, s, f, r);
    if (!original) history.update(x);
    if (w.job.raw) std::copy_n(x, 682, w.job.raw + (w.tick * 2 + side) * 682);
}

inline bool ramming(const Body &s, const Body &target) {
    Vec d = delta(s.p, target.p), v = (s.v - target.v) * 12;
    double t = v.sq() ? std::clamp(d.dot(v) / v.sq(), 0., 1.) : 0.;
    return (d - v * t).length() <= s.radius() + target.radius();
}

inline int attempt(World &w, const Body &shot, const Body &target) {
    Vec p = shot.p, v = shot.v;
    bool nuke = shot.kind == Nuke, spit = shot.kind == Spit;
    double speed = shot.homing() ? max(v.length(), double(shots[shot.kind - Bolt].speed)) : 0;
    int life = shot.permanent() ? int(4000 / max(v.length(), 64.)) : collisionTicks(shot);
    for (int i = 0; i < life; ++i) {
        Vec start = target.p + target.v * i, end = target.p + target.v * (i + 1);
        if ((shot.homing() && target.trackable()) || nuke || spit) {
            Vec d = delta(p, start);
            double heading = deg(atan2(v.x, -v.y));
            double diff = angleDiff(deg(atan2(d.x, -d.y)) - heading);
            double rate = shot.homing() && target.trackable() ? 4 * turn / shot.cooldown() : 0;
            if (spit) speed = 96 - 8 * ((10 - shot.ttl + i) / 3);
            double change = std::clamp(diff, -rate, rate);
            if (nuke) {
                speed = min(80, 40 + 4 * (60 - shot.ttl + i));
                change = rounded(change / turn) * turn;
            }
            double a = rad(heading + change);
            v = Vec{sin(a), -cos(a)} * speed;
        }
        Vec d = delta(start, p), step = (d + (v - (end - start))) - d;
        double t = step.sq() ? std::clamp(-d.dot(step) / step.sq(), 0., 1.) : 0.;
        if ((d + step * t).length() <= shot.radius() + target.radius()) return i + 1;
        if (target.kind == Chmmr)
            for (auto b : w.objects)
                if (b->kind == Satellite && b->owner == target.id) {
                    auto path = [&](int k) {
                        double angle = 2 * pi * (mod(b->course + k * b->spinDir, 64) / 64);
                        return target.p + target.v * k + Vec{sin(angle), -cos(angle)} * 256;
                    };
                    Vec a = path(i), r = delta(a, p), m = (r + (v - (path(i + 1) - a))) - r;
                    double u = m.sq() ? std::clamp(-r.dot(m) / m.sq(), 0., 1.) : 0.;
                    if ((r + m * u).length() <= shot.radius() + b->radius()) return i + 1;
                }
        p = p + v;
    }
    return 0;
}

// Round a finite float32 value clipped to [-10, 10] to nearest-even binary16.
inline uint16_t half(float x) {
    u32 u;
    memcpy(&u, &x, 4);
    u32 sign = (u >> 16) & 32768, exp = (u >> 23) & 255;
    if (exp < 102) return uint16_t(sign);
    if (exp <= 112) {
        u32 m = (u & 0x7fffff) | 0x800000, shift = 126 - exp;
        return uint16_t(sign | ((m + ((1u << (shift - 1)) - 1) + ((m >> shift) & 1)) >> shift));
    }
    u32 a = (u & 0x7fffffff) - (112u << 23);
    return uint16_t(sign | ((a + 4095 + ((a >> 13) & 1)) >> 13));
}
// Copy observations go directly from the Python floats to binary16.
// Rounding through float32 first can move a value onto a midpoint.
inline uint16_t rawHalf(double x) {
    u64 u;
    memcpy(&u, &x, sizeof(u));
    u64 sign = (u >> 48) & 32768, exp = (u >> 52) & 2047;
    if (exp < 998) return uint16_t(sign);
    if (exp > 1038) return uint16_t(sign | 0x7c00);
    u64 fraction = u & ((1ull << 52) - 1);
    u64 mantissa = exp < 1009 ? fraction | (1ull << 52) : fraction + ((exp - 1008) << 52);
    int shift = exp < 1009 ? 1051 - int(exp) : 42;
    return uint16_t(sign | ((mantissa + ((1ull << (shift - 1)) - 1) + ((mantissa >> shift) & 1)) >> shift));
}
inline void standardize(const Pilot &p, const double *raw, float *row) {
    for (int i = 0; i < 682; i++)
        row[i] = std::clamp((float(raw[i]) - p.weights[i]) / p.weights[682 + i], -10.f, 10.f);
}

struct Recorder {
    int n = 0, until[2]{};
    double cost = 0;
    History history[2];
    int credit[64]{};
    bool disarmed[2]{};
    int limpetCount[2]{};
    double peak = 0;
    int sinceProgress = 0;

    void recordHit(Evaluation &e, int target, int kind, int amount, bool killed, bool replaced) {
        e.damage[target] += scale_harm[kind] * .5 * amount / normalCrew[kind] / (kind == Chmmr ? 2 : 1);
        if (!killed) return;
        double share = kind == Pkunk || kind == Chmmr || kind == Utwig ? .5 : 1.;
        double paid = .5 * (1 - std::ldexp(1., -limpetCount[target]));
        e.kills[target] += baseValue[kind] * max(0., share - paid);
        if (kind == Utwig && !disarmed[target]) e.kills[target] += .5 * baseValue[kind];
        // A successful Pkunk rebirth pays harm but does not count as a replacement kill.
        if (target && replaced) ++e.credited;
    }
    void demonstrate(Job &j, const double *raw, int mask) {
        auto label = std::find(std::begin(actions), std::end(actions), mask);
        if (label == std::end(actions)) throw std::runtime_error("unknown teacher action");
        for (int i = 0; i < 682; ++i)
            j.rows[n * 682 + i] = rawHalf(raw[i]);
        j.actions[n++] = label - actions;
    }
    void save(Job &j, const float *row, int index) {
        for (int i = 0; i < 682; i++)
            j.rows[n * 682 + i] = half(row[i]);
        if (index >= 0)
            j.actions[n++] = index;
        else
            j.bootstrap = 1;
    }
    void score(World &w, const Body *before) {
        Job &j = w.job;
        auto *evaluation = j.evaluation;
        bool active = before[0].active() && before[1].active();
        bool pressed[2]{w.satelliteHit[0], w.satelliteHit[1]};
        double step[2] = {w.satelliteHarm[0], w.satelliteHarm[1]};
        int crew = before[1].hp + before[1].deployed;
        int starting = before[1].reborn ? hulls[before[1].kind].hp : j.hp[1];
        for (int k = 0; k < w.hitCount; k++) {
            auto h = w.hits[k];
            int target = h.victim - 1;
            if (h.kind == Hit::OrbiterLoss) {
                evaluation->damage[target] += h.amount / 120.;
                evaluation->kills[target] += (1. / 6) * h.destroyed;
                continue;
            }
            if (h.source == 2 - target) pressed[1 - target] = true;
            if (h.kind == Hit::LimpetHit) {
                evaluation->damage[target] +=
                    std::ldexp(.25 * baseValue[before[target].kind], -limpetCount[target]++);
                continue;
            }
            if (h.amount < 0 && !h.source) pressed[target] = true;
            int kind = before[target].kind;
            int amount = h.amount;
            if (target) {
                int old = max(0, starting - crew);
                crew -= amount;
                int lost = max(0, starting - crew);
                amount = 0;
                // Restored crew cancels only damage by this life of the trainee.
                for (int i = old; i < lost; ++i) {
                    credit[i] = h.source == 1 ? before[0].id : 0;
                    amount += h.source == 1;
                }
                for (int i = lost; i < old; ++i)
                    amount -= credit[i] == before[0].id;
            }
            step[target] += scale_harm[kind] * (kind == Chmmr ? .25 : .5) * amount / normalCrew[kind];
            bool killed = h.kill && (!target || h.source == 1);
            if (evaluation)
                recordHit(*evaluation, target, kind, amount, killed,
                          before[target].id != w.ships[target].id);
            if (killed)
                step[target] +=
                    max(0., scale_harm[kind] * (disarmed[target] || kind == Chmmr ? .5 : 1.) -
                                baseValue[kind] * .5 * (1 - std::ldexp(1., -limpetCount[target])));
        }
        for (int i = 0; i < 2; ++i) {
            auto &s = w.ships[i];
            if (s.id != before[i].id) {
                limpetCount[i] = 0;
                disarmed[i] = false;
                continue;
            }
            if (evaluation && before[i].returnAt && !s.returnAt) limpetCount[i] = 0;
            for (int k = before[i].attached; !evaluation && k < s.attached; ++k) {
                step[i] += std::ldexp(.25 * baseValue[s.kind], -limpetCount[i]++);
                pressed[1 - i] = true;
            }
            if (s.kind == Mycon && s.hp > before[i].hp) pressed[i] = true;
            if (s.kind == Utwig) {
                if (s.energy < before[i].energy) pressed[1 - i] = true;
                if (!disarmed[i] && !s.energy && !w.shielded(s) && !s.absorbed) {
                    disarmed[i] = true;
                    step[i] += .5 * scale_harm[s.kind];
                    if (evaluation) evaluation->damage[i] += .5 * scale_harm[s.kind];
                    pressed[1 - i] = true;
                }
            }
        }
        if (active)
            for (auto shot : w.objects)
                if ((shot->born == w.tick || shot->releaseTick == w.tick) && shot->shot() &&
                    !shot->charging && shot->kind != Confuse && shot->kind != Dogi) {
                    int i = shot->side - 1;
                    if (i && !j.watchOpponent) continue;
                    const Body &next = w.ships[1 - i];
                    Body target = next.id == before[1 - i].id ? next : before[1 - i];
                    int t =
                        shot->launchedCrew() ? (target.trackable() ? 72 : 0) : attempt(w, *shot, target);
                    if (t) until[i] = max(until[i], w.tick + t);
                }
        if (evaluation) {
            auto &e = *evaluation;
            e.frames = w.tick;
            e.lost = w.ships[0].id != before[0].id;
            // Only a new high in lasting harm advances deployment progress.
            double dealt = e.damage[1] + e.kills[1];
            bool advanced = dealt > peak + 1.e-9;
            if (advanced) peak = dealt;
            if (active) {
                ++e.active;
                sinceProgress = advanced ? 0 : sinceProgress + 1;
                e.stalled = max(e.stalled, sinceProgress);
            }
        }
        double penalty = 0;
        for (int i = 0; i < 2; i++) {
            auto &s = w.ships[i];
            if (active && (!i || j.watchOpponent)) {
                if (before[i].blazing() && (w.satelliteRam[i] || ramming(before[i], before[1 - i])))
                    pressed[i] = true;
                int value = pressed[i] || w.tick <= until[i] ? 0 : before[i].quiet + 1;
                if (!i && value > j.quietLimit) penalty = j.quietRate;
                s.quiet = value;
                if (!i && evaluation) {
                    evaluation->pressure += value == 0;
                    evaluation->longest = max(evaluation->longest, value);
                }
            }
            if (s.id != before[i].id) {
                history[i] = {};
                until[i] = 0;
                s.quiet = 0;
            }
        }
        if (j.ends && n && !j.ends[n - 1]) {
            cost += penalty;
            j.rewards[n - 1] += float(step[1] - step[0] - penalty);
            if (j.weighted) j.weighted[n - 1] += float(j.dealt * step[1] - j.taken * step[0] - penalty);
            if (j.loss) j.loss[n - 1] += float(step[0]);
            if (before[0].id != w.ships[0].id) j.ends[n - 1] = 1;
        }
    }
    void finish(World &w) {
        auto &j = w.job;
        j.samples = n;
        j.quietCost = cost;
        if (j.ends && n && !j.ends[n - 1]) {
            double raw[682];
            float row[682];
            observe(w, 0, history[0], raw);
            standardize(j.pilot[0], raw, row);
            save(j, row, -1);
        }
    }
};
