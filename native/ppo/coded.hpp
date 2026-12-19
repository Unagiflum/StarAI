#pragma once
#include "forecast.hpp"

namespace coded {
enum Key {
    Escape,
    Skirt,
    Keep,
    BandRun,
    BandFar,
    BandOrbit,
    BandNear,
    Recharge,
    Swing,
    Whip,
    Avoid,
    Run,
    Orbit,
    Other,
    Keys
};
enum Evade { None = -1, Coast, Heading, Shoot, Slide, Hop, Turret };
struct RangeState {
    double closing = 0, accel = 0;
    bool seen = false, running = false;
};
struct Memory {
    double tap = turn, previous = -1, crew = -1, bypass = 0;
    int held = 0, age = 0, outside = 0, phase = 0, lateral = -1;
    bool reserve = false, fired = false;
    bool confused = false, charging = false;
    int side[Keys]{};
    RangeState band, recharge, regen, torch;
    bool running = false, refill = false, escaping = false, retreat = true;
    int evade = None, value = 0;
};
struct Claim {
    int value = 0;
    bool set = false;
    bool operator()(int v) {
        if (set) return false;
        value = v;
        set = true;
        return true;
    }
    void force(int v) {
        set = true;
        value = v;
    }
    operator int() const { return value; }
};

inline int visibleFoe(const double *x) {
    for (int k = 0; k < Bolt; k++)
        if (x[type_index[k]] > .5) return k;
    return -1;
}
inline Hull observedHull(int name, const double *x) {
    Hull h = x[62] ? blazerStats : x[63] ? ywingStats : hulls[name];
    h.top = rounded(x[33] * 200);
    h.acceleration = rounded(x[34] * 10);
    h.thrustWait = rounded(x[29] * 24);
    h.turnWait = rounded(x[31] * 24);
    return h;
}
inline double root(double a, double b, double c) {
    if (abs(a) < 1e-9) return abs(b) >= 1e-9 && -c / b > 0 ? -c / b : INFINITY;
    double d = b * b - 4 * a * c;
    if (d < 0) return INFINITY;
    double one = (-b - sqrt(d)) / (2 * a), two = (-b + sqrt(d)) / (2 * a);
    return min(one > 0 ? one : INFINITY, two > 0 ? two : INFINITY);
}
inline bool fireGate(double distance, double angle, double share) {
    if (share >= 1) return true;
    // The same little-endian <qd> key and reflected CRC-32 as fire_gate_open.
    int64_t d = rounded(distance);
    unsigned char bytes[16];
    memcpy(bytes, &d, 8);
    memcpy(bytes + 8, &angle, 8);
    u32 crc = ~0u;
    for (auto b : bytes) {
        crc ^= b;
        for (int i = 0; i < 8; i++)
            crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0);
    }
    const u32 result = ~crc;
    return double(result) / 4294967296. < share;
}
struct Controller : View {
    const int name, foe;
    const Behaviour &plan;
    const Hull spec;
    const Timing timing;
    const Weapon &one, &two;
    bool inertia, probe;
    double energy, hp, charge, turret, travel;
    int quiet;
    bool held1, held2, ready1, ready2, shield, blazer, ywing;
    Memory &mem;
    int sides[Keys]{};
    int previousEvade, previousValue;
    ViewObject objects[16], friendly[5];
    int count = 0, allies = 0;
    Claim yaw, boost, a1, a2;
    double target = NAN;
    bool movement = false, assist = true, seeking = false, coast;
    Controller(const double *data, int kind, Memory &state)
        : View(data), name(kind), foe(visibleFoe(data)),
          plan(plans[kind * (Bolt + 1) + (foe < 0 ? int(Bolt) : foe)]), spec(observedHull(name, x)),
          timing(*this, spec.turnWait + 1), one(weapons[2 * (x[63] ? int(Bolt) : kind)]),
          two(weapons[2 * kind + 1]), inertia(kind != Arilou && kind != Slylandro && !x[62]),
          probe(kind == Slylandro), energy(x[28] * 50), hp(x[27] * 50),
          charge(std::nearbyint((energy + (kind == Utwig ? x[661] * 50 : 0)) * 1e5) / 1e5),
          turret(bearing({x[69], x[68]})), travel(bearing(velocity)), quiet(rounded(x[622] * 360)),
          held1(x[60]), held2(x[61]), ready1(x[36] <= 0), ready2(x[38] <= 0), shield(x[65]), blazer(x[62]),
          ywing(x[63]), mem(state), previousEvade(mem.evade), previousValue(mem.value), coast(plan.coast) {
        if (!enemy.seen) enemy.r = INFINITY;
        if (mem.previous >= 0) {
            double d = wrap(heading - mem.previous);
            if (abs(d) < 1)
                mem.confused = false;
            else if (!held || (d > 0) != (held > 0))
                mem.confused = true;
            if (held && d && held != mem.held) mem.tap = .5 * mem.tap + .5 * abs(d);
        }
        mem.previous = heading;
        mem.held = held;
        if (name == Yehat) mem.age = !shield ? 0 : rounded(x[38] * 24) == spec.wait2 ? 1 : mem.age + 1;
        mem.evade = None;
        for (int k = 0; k < 16; k++)
            if (x[153 + k * 13]) {
                auto &o = objects[count++];
                o = ViewObject(x + 153 + k * 13);
                o.slot = k;
                if (o.secondary()) {
                    o.home = x[642 + k - 8] > .5;
                    if (x[634 + k - 8] > 0) o.delay = max(0., x[634 + k - 8] - 1. / 24);
                }
            }
        for (int k = 0; k < 5 && x[361 + 13 * k]; k++)
            friendly[allies++] = ViewObject(x + 361 + 13 * k);
    }

    int frames(double a) const { return timing.frames(a); }
    bool over() const { return inertia && (!planet.seen || planet.r > 1020) && speed > spec.top + .5; }
    bool helps(double a) const { return !coast || !over() || abs(wrap(a - travel)) > 45; }
    bool point(double a) {
        if (!std::isfinite(a) || !yaw(steerTurn(wrap(a), held, steps))) return false;
        target = a;
        return true;
    }
    bool steer(double a, bool on = true, bool brake = false) {
        if (!point(a)) return false;
        if (on && !brake && !helps(a)) on = false;
        if (probe) on = on && abs(wrap(a)) > 135 && !x[57];
        boost(on);
        return true;
    }
    double side(Key key, double base, double offset, double drift = 0) {
        int sign = sides[key] ? sides[key] : mem.side[key];
        if (abs(drift) > .15 * max(1, spec.top)) sign = drift > 0 ? 1 : -1;
        if (!sign) sign = abs(wrap(base + offset)) <= abs(wrap(base - offset)) ? 1 : -1;
        sides[key] = sign;
        return wrap(base + sign * offset);
    }
    bool dropped() const { return mem.crew >= 0 && hp < mem.crew - 1e-6; }
    bool stalled() const { return plan.stalled >= 0 && quiet >= plan.stalled * 24; }
    double enemyReach() const {
        if (foe < 0) return 0;
        if (foe == Ilwrath) return 300;
        double r = 0;
        for (int i = 0; i < 2; i++) {
            auto &w = weapons[2 * (x[114] ? int(Bolt) : foe) + i];
            if (w.kind > 0 && w.kind < 4) r = max(r, w.range);
        }
        return r;
    }
    const Weapon &weapon(int slot) const { return slot == 1 ? one : two; }
    bool inRange(int slot = 1, double scale = 1) const {
        return enemy.seen && enemy.r <= weapon(slot).range * scale;
    }
    double aim(int slot = 1) const {
        if (!enemy.seen) return NAN;
        auto &gun = weapon(slot);
        if (gun.kind != 1 || gun.tracking || gun.speed <= 0) return enemy.angle;
        Vec v = enemy.v + velocity * (1 - gun.inherit);
        double dist = 0;
        int limit = gun.curve ? int(std::size(spitCurve)) - 1 : 1;
        for (int i = 0; i < limit; i++) {
            double speed = gun.curve ? spitCurve[i] : gun.speed;
            Vec p = enemy.p + v * i;
            double t = root(v.sq() - speed * speed, 2 * (p.dot(v) - dist * speed), p.sq() - dist * dist);
            if (std::isfinite(t) && (!gun.curve || t <= 1 + 1e-9)) return bearing(p + v * t);
            dist += speed;
        }
        return enemy.angle;
    }
    double error(int slot, double a) const {
        if (slot == 1 && name == Orz) return wrap(a - turret);
        double best = wrap(a - weapon(slot).offset);
        if (slot == 1 && (name == Pkunk || ywing)) {
            auto &w = aimWeapons[ywing ? int(Bolt) : name];
            for (int i = 0; i < w.count; i++) {
                double e = wrap(a - aimMounts[w.first + i].angle);
                if (abs(e) < abs(best)) best = e;
            }
        }
        return best;
    }
    double aimError(int slot = 1) const { return error(slot, aim(slot)); }
    double tolerance(int slot, double tol = -1) const {
        return tol >= 0 ? tol : max(weapon(slot).kind == 2 ? turn : turn * .5, mem.tap * .5);
    }
    bool pointing(int slot = 1, double tol = -1) const {
        return enemy.seen && (weapon(slot).automatic || abs(aimError(slot)) <= tolerance(slot, tol));
    }
    bool aimGun(int slot, double a, double tol = -1) {
        double e = error(slot, a);
        point(e);
        return abs(e) <= tolerance(slot, tol);
    }
    double interceptHeading(double fallback = NAN) const {
        if (!enemy.seen || !spec.top) return fallback;
        Vec v = enemy.v + velocity;
        double best = INFINITY, chosen = fallback;
        double s = sin(rad(heading)), c = cos(rad(heading));
        for (int dx : {-8000, 0, 8000})
            for (int dy : {-8000, 0, 8000}) {
                Vec p{enemy.p.x + dx * s - dy * c, enemy.p.y + dx * c + dy * s};
                double t = root(v.sq() - spec.top * spec.top, 2 * p.dot(v), p.sq());
                if (t < best) {
                    best = t;
                    chosen = deg(atan2(p.y + v.y * t, p.x + v.x * t));
                }
            }
        return chosen;
    }
    bool inactive(const ViewObject &o) const {
        return o.home ? !(foe == KzerZa && o.secondary() && std::isfinite(o.delay))
                      : foe == Orz && o.secondary() && !std::isfinite(o.delay);
    }
    bool imminent(const ViewObject &o, double seconds) const {
        if (o.home && foe == KzerZa) return o.delay <= seconds + 1. / 24;
        double r = name == Supox ? max(50., shotReach[name]) : shotReach[name];
        return prediction::soon(o, foe, r, velocity, seconds * 24 + 1);
    }
    const ViewObject *threat(double seconds) const {
        for (int i = 0; i < count; i++)
            if (!inactive(objects[i]) && imminent(objects[i], seconds)) return &objects[i];
        return enemy.seen && x[113] && imminent(enemy, seconds) ? &enemy : nullptr;
    }
    bool needShield(double seconds, bool loss) const {
        if (name == Yehat && shield) {
            if (mem.age < shieldLife) return false;
            seconds = 0;
            loss = false;
        }
        if (loss && dropped() && mem.crew - hp > max(0., x[633] * 50 - mem.bypass) + 1e-5) return true;
        for (int i = 0; i < count; i++) {
            auto &o = objects[i];
            if (inactive(o)) continue;
            if (o.secondary()) {
                if (foe == KzerZa) {
                    if (o.delay * 24 <= seconds * 24 + 1 + 1e-5) return true;
                    continue;
                }
                if (foe == Slylandro || foe == Syreen) continue;
                if (o.delay <= seconds + 1. / 24 &&
                    ((foe == Chmmr && o.r <= satelliteRange) || (foe == Orz && imminent(o, seconds))))
                    return true;
            }
            if (o.damage > 0 && imminent(o, seconds)) return true;
        }
        return enemy.seen && x[113] && imminent(enemy, seconds);
    }

    double clearance() const { return spec.planetReach + 20; }
    double planetPass(int limit, int offset) const {
        Vec center{};
        Flight f(spec, offset ? timing : Timing(*this, timing.period, true), planet.p * -1, planet.v * -1,
                 &center, inertia, probe);
        double closest = f.distance;
        for (int i = 0; i < limit; i++) {
            if (!offset)
                f.step(0, false, 0, false, true);
            else {
                double d = wrap(bearing(f.p * -1) + offset - f.nose);
                f.step(d, probe ? (i == 0 && abs(d) > 135) : abs(d) <= 90);
            }
            closest = min(closest, f.distance);
            if (f.distance <= 150 || (f.distance > 1020 && f.p.dot(f.v) > 0)) break;
        }
        return closest;
    }
    void avoidPlanet() {
        if (!planet.seen || (!inertia && !probe)) return;
        int limit = plan.horizon > 0 ? plan.horizon : spec.horizon;
        if (plan.horizon <= 0 && x[64]) {
            int speedup =
                inertia && spec.acceleration > 0
                    ? (int(ceil(double(spec.top) / spec.acceleration - 1e-9)) - 1) * (spec.thrustWait + 1) +
                          1
                    : 0;
            limit = std::clamp(7 * (spec.turnWait + 1) + 1 + speedup + 12, 24, 96);
        }
        if (planet.r - planet.v.length() * limit > 1020) return;
        int prev = mem.side[Escape];
        if (planetPass(limit, 0) >= clearance() + (prev ? 40 : 0)) return;
        double closest = -1, previous = -1;
        int choice = 0;
        for (int d : {90, 135, -90, -135}) {
            double r = planetPass(limit, d);
            if (d == prev) previous = r;
            if (r > closest ||
                (r == closest && abs(wrap(planet.angle + d)) < abs(wrap(planet.angle + choice)))) {
                closest = r;
                choice = d;
            }
        }
        if (prev && closest < previous + 30) choice = prev;
        sides[Escape] = choice;
        double a = wrap(planet.angle + choice);
        steer(a, probe || abs(a) <= 90);
    }
    void skirt() {
        if (inertia || probe || !planet.seen) return;
        double reach = 12 * spec.top;
        if (planet.r - reach > clearance()) return;
        int prev = mem.side[Skirt];
        if (!boost) {
            sides[Skirt] = prev;
            return;
        }
        auto blocked = [&](double a, double r) {
            Vec u = unit(a);
            double d = planet.p.dot(u);
            return d > 0 && (planet.p - u * min(d, r)).length() < min(clearance(), planet.r) - 1e-6;
        };
        double wanted = wrap(std::isnan(target) ? yaw * turn : target);
        if (blocked(wrap(rounded(wanted / turn) * turn), reach)) {
            double angle = 0, best = INFINITY;
            int first = 0, sign = 0;
            for (int k = 0; k < 64; k++) {
                double a = wrap(k * turn);
                if (blocked(a, reach)) continue;
                int side = wrap(a - planet.angle) >= 0 ? 1 : -1;
                if (!first) first = side;
                double delta = abs(wrap(a - wanted));
                if ((side == prev && sign != prev) ||
                    ((sign != prev || !prev || side == prev) &&
                     (delta < best || (delta == best && side == first && sign != first)))) {
                    angle = a;
                    best = delta;
                    sign = side;
                }
            }
            if (!sign) {
                boost.force(0);
                return;
            }
            sides[Skirt] = sign;
            yaw.force(steerTurn(angle, held, steps));
            target = angle;
        }
        double d = yaw * turn * (yaw == held ? steps : min(1, steps));
        if (blocked(0, 2 * spec.top) || blocked(d, 2 * spec.top)) boost.force(0);
    }
    void keepMoving() {
        if (!enemy.seen || boost.set || !plan.keep || (inertia && speed >= .5 * spec.top)) return;
        double a = side(Keep, enemy.angle, 90, velocity.dot(unit(enemy.angle + 90)));
        if (yaw.set) {
            if (!plan.takeAim || a1 || (inRange() && ready1 && energy >= spec.cost1)) return;
            yaw.set = false;
        }
        steer(a, abs(a) <= 45);
    }
    bool recharging() {
        if (plan.recharge < 0) return false;
        if (energy < plan.recharge)
            mem.charging = true;
        else if (energy >= (plan.resume < 0 ? plan.recharge : plan.resume))
            mem.charging = false;
        return mem.charging;
    }
    double closingReach(RangeState &r, double seconds) const {
        double old = r.seen ? r.closing : enemy.closing;
        r.seen = true;
        r.closing = enemy.closing;
        r.accel = .9 * r.accel + .1 * (r.closing - old);
        double t = seconds * 24;
        return enemy.r - (max(0., r.closing) * t + .5 * max(0., r.accel) * t * t);
    }
    void keepRange(RangeState &r, Key key, double near, double release, double offset) {
        double away = offset >= 180 ? wrap(enemy.angle + 180) : side(key, enemy.angle, offset);
        double reach = closingReach(r, frames(away) / 24. + .5);
        if (enemy.closing > 0 && reach <= near)
            r.running = true;
        else if (enemy.r > release || (enemy.closing < 0 && reach > near))
            r.running = false;
        if (r.running) steer(away);
    }
    void holdBand() {
        auto &b = (plan.satelliteBand.present && foe == Chmmr && rounded(x[124] * 3) > plan.satelliteLimit)
                      ? plan.satelliteBand
                      : plan.band;
        if (!b.present || !enemy.seen) return;
        double near = b.near, far = b.far < 0 ? INFINITY : b.far;
        if (b.margin >= 0) {
            double outside = enemyReach() + 45 + b.margin, cap = b.cap < 0 ? INFINITY : one.range * b.cap;
            if (near < outside && outside <= cap - b.width) {
                near = outside;
                far = max(far, min(cap, near + b.width));
            }
        }
        if (!b.back) {
            keepRange(mem.band, BandRun, near, (near + far) / 2, b.offset);
            if (mem.band.running) return;
        }
        if (enemy.r > far) {
            double a = b.intercept ? interceptHeading() : NAN;
            if (std::isnan(a)) a = side(BandFar, enemy.angle, 45, enemy.lateral);
            steer(a, enemy.closing < b.approach);
        } else if (b.back && enemy.r < near)
            steer(side(BandNear, enemy.angle, b.offset));
        else if (b.inside == 1) {
            point(enemy.angle);
            boost(false);
        } else if (b.inside == 2)
            steer(side(BandOrbit, enemy.angle, 90));
        else if (b.inside == 3)
            steer(b.intercept ? interceptHeading(enemy.angle) : enemy.angle);
    }
    Vec localOffset(const ViewObject &o) const {
        Vec raw = o.p - enemy.p, best = raw;
        double s = sin(rad(heading)) * 8000, c = cos(rad(heading)) * 8000;
        for (int i : {-1, 0, 1})
            for (int j : {-1, 0, 1}) {
                Vec d{raw.x + i * s - j * c, raw.y + i * c + j * s};
                if (d.length() < best.length()) best = d;
            }
        return best;
    }
    bool satellite(const ViewObject &o) const {
        return foe == Chmmr && enemy.seen && o.secondary() && !o.expires && o.hp > 0 &&
               abs(localOffset(o).length() - orbitRadius) <= 96;
    }
    Vec satelliteAt(const ViewObject &o, int ticks) const {
        Vec r = localOffset(o), v = o.v - enemy.v;
        double phase = atan2(r.y, r.x) + orbitStep * ticks * (r.x * v.y - r.y * v.x >= 0 ? 1 : -1);
        return enemy.p + enemy.v * ticks + Vec{cos(phase), sin(phase)} * r.length();
    }
    template <class Predict> double intercept(int slot, Predict predict, int &when) const {
        auto &w = weapon(slot);
        when = 0;
        if (w.kind == 2) {
            auto p = predict(0);
            return p.length() > w.range ? NAN : bearing(p);
        }
        if (w.speed <= 0) return NAN;
        int last = w.curve ? int(name == Earthling ? std::size(nukeCurve) : std::size(spitCurve)) - 1
                           : int(w.range / w.speed);
        double travel = 0;
        for (int i = 1; i <= last; i++) {
            Vec p = predict(i) + velocity * (1 - w.inherit) * i;
            travel += w.curve ? (name == Earthling ? nukeCurve[i - 1] : spitCurve[i - 1]) : w.speed;
            if (p.length() <= min(travel, w.range)) {
                when = i;
                return bearing(p);
            }
        }
        return NAN;
    }
    double satelliteShot(int slot = 1, double *distance = nullptr) const {
        double a = NAN, best = INFINITY;
        int ticks = 0;
        for (int i = 0; i < count; i++)
            if (satellite(objects[i])) {
                auto &o = objects[i];
                int t;
                double b = intercept(
                    slot, [&](int f) { return satelliteAt(o, f); }, t);
                if (std::isfinite(b) && (o.hp < best || (o.hp == best && t < ticks))) {
                    if (distance) *distance = o.r;
                    best = o.hp;
                    ticks = t;
                    a = b;
                }
            }
        return a;
    }
    void fireWeapon(int slot) {
        auto &use = slot == 1 ? plan.first : plan.second;
        if (!use.kind || !enemy.seen) return;
        auto &w = weapon(slot);
        int cost = slot == 1 ? spec.cost1 : spec.cost2;
        if (use.kind == 2) {
            if (!inRange(slot, use.fraction) || energy < cost + use.reserve ||
                velocity.dot(unit(w.offset)) > w.speed)
                return;
        } else if (use.kind == 1) {
            double a = use.satellites ? satelliteShot(slot) : NAN;
            bool on = false;
            if (std::isfinite(a))
                on = aimGun(slot, a, use.tolerance);
            else if (use.aim)
                point(aimError(slot));
            if (!on && !(pointing(slot, use.tolerance) && inRange(slot, use.fraction))) return;
            if (use.reserve > 0 && energy - cost < use.reserve) return;
        } else if (use.kind == 3) {
            bool protect = name == Yehat || name == Utwig;
            if ((protect ? charge : energy) < cost + use.reserve) return;
            bool danger = protect && slot == 2 ? needShield(use.seconds, use.onLoss)
                                               : threat(use.seconds) || (use.onLoss && dropped());
            if (!danger && name == Arilou && (foe == Orz || foe == Thraddash || foe == Melnorme) &&
                x[87] > 0)
                danger = unseenDanger();
            if (!danger) return;
        } else
            return;
        if (use.kind <= 2 && !fireGate(enemy.r, enemy.angle, use.share)) return;
        (slot == 1 ? a1 : a2)(true);
    }
    bool canShield() const { return charge >= spec.cost2 || (shield && x[38] > 0); }
    void resume();
    void rule(Rule r);
    void evadeThreats();

    int ready(int slot) const { return max(0, rounded(x[34 + slot * 2] * 24) - 1); }
    bool turnTurret(double a) {
        double d = wrap(a - turret);
        if (abs(d) <= 11.25 + 1e-6) return true;
        if (yaw || a1 || a2.set) return false;
        yaw.force(d > 0 ? 1 : -1);
        a2.force(true);
        a1.force(false);
        return false;
    }
    bool heldWeapon() const { return name == Chenjesu || name == KohrAh || name == Melnorme; }
    const ViewObject *heldShot() const {
        if (!heldWeapon() || !held1) return nullptr;
        double best = 20;
        const ViewObject *out = nullptr;
        for (int i = 0; i < allies; i++) {
            auto &o = friendly[i];
            if (name == Melnorme) {
                if (o.v.length() < 1 && (!out || o.r < out->r)) out = &o;
                continue;
            }
            double s = (o.v + velocity).length();
            if (s > best && o.damage > (name == Chenjesu ? shots[Shard - Bolt].damage : 0)) {
                out = &o;
                best = s;
            }
        }
        return out;
    }
    double heldValue(const ViewObject *o) const {
        if (!o || !enemy.seen) return 0;
        if (name == Melnorme) return max(0., o->damage) * (inRange() && pointing() ? 1 : .5);
        Vec p = o->p - enemy.p, v = o->v - enemy.v;
        if (v.sq() <= 1e-9) return 0;
        double closest = -p.dot(v) / v.sq();
        if (closest <= 0 || closest > 72) return 0;
        double r = shotReach[foe];
        return max(0., o->damage) * std::clamp((2 * r - (p + v * closest).length()) / r, 0., 1.);
    }
    bool song() const { return foe >= 0 && x[78] * 50 > 1 && !psychicImmune[foe]; }
    bool risky() const {
        return hp < 20 &&
               (foe == Ilwrath || foe == KohrAh || foe == Orz || foe == Shofixti || foe == Umgah ||
                foe == ZoqFotPik) &&
               enemy.seen && x[84] * 200 >= spec.top;
    }
    int unseen(ViewObject *shots) const {
        if (!enemy.seen || foe < 0) return 0;
        auto &w = weapons[2 * (x[114] ? int(Bolt) : foe)];
        int delay = rounded(x[621] * 10);
        if (w.kind != 1 || w.tracking || w.speed <= 0 || w.damage <= 0 || !delay || enemy.r > w.range + 45)
            return 0;
        int timer = rounded(x[87] * 24), period = hulls[foe].wait1 + 1;
        int ages[2] = {0, delay}, n = 1;
        if (timer) {
            int age = max(0, period - timer);
            if (age >= delay) return 0;
            ages[0] = age + 1;
        } else {
            if (enemy.closing <= 0 || x[79] * 50 < hulls[foe].cost1) return 0;
            if (period < delay) n = 2;
        }
        double nose = mod(deg(atan2(x[93], x[94])), 360) - heading;
        if (foe == Orz) nose += bearing({x[120], x[119]});
        Vec drift = (enemy.v + velocity) * w.inherit - velocity;
        int used = 0;
        for (int g = 0; g < (foe == Pkunk ? 3 : 1); g++) {
            Vec u = unit(nose + (foe == Pkunk ? (g == 2 ? 270 : 90 * g) : w.offset));
            for (int k = 0; k < n; k++) {
                int age = ages[k];
                if (w.life <= age) continue;
                double travel = age * w.speed, speed = w.speed;
                if (w.curve && age) {
                    travel = 0;
                    for (int i = 0; i < age; i++)
                        travel += spitCurve[i];
                    speed = spitCurve[age - 1];
                }
                ViewObject &o = shots[used++];
                o.slot = 0;
                o.seen = o.expires = true;
                o.hp = INFINITY;
                o.drain = 0;
                o.damage = w.damage;
                o.life = (w.life - age) / 24 * 24;
                o.p = enemy.p + (drift - enemy.v) * age + u * travel;
                o.v = u * speed + drift;
                o.angle = bearing(o.p);
                o.r = max(o.p.length(), 1e-6);
                o.closing = -o.p.dot(o.v) / o.r;
                o.lateral = (o.p.x * o.v.y - o.p.y * o.v.x) / o.r;
            }
        }
        return used;
    }
    bool unseenDanger() const {
        ViewObject shots[6];
        int n = unseen(shots);
        for (int i = 0; i < n; i++)
            if (prediction::soon(shots[i], foe, shotReach[name], {}, 2)) return true;
        return false;
    }
    bool mayEvade() const {
        if (yaw.set) return false;
        if (name == Syreen) return !(song() && energy >= spec.cost2 && !risky());
        if (name != Utwig || !canShield()) return true;
        return (foe == Chenjesu || foe == Melnorme || foe == Vux) && x[257] > .5;
    }

    double project(double speed, double offset = 0) const {
        Vec v = enemy.v + velocity;
        double t = root(v.sq() - speed * speed, 2 * (enemy.p.dot(v) - offset * speed),
                        enemy.p.sq() - offset * offset);
        return std::isfinite(t) ? bearing(enemy.p + v * t) : enemy.angle;
    }
    bool keepShot() const {
        auto shot = heldShot();
        if (!shot || !enemy.seen) return false;
        if ((shot->p - enemy.p).dot(shot->v - enemy.v) < 0) return true;
        for (int i = 0; i < count; i++) {
            auto &o = objects[i];
            if (shot->damage < o.hp) continue;
            if (o.expires && !o.secondary() && (foe == Earthling || foe == ZoqFotPik)) {
                if (prediction::curveHit(foe, o.p - shot->p, o.v + velocity, velocity + shot->v, 30,
                                         rounded(o.life), 72))
                    return true;
                continue;
            }
            double t = o.v.sq() > 1e-9 ? -o.p.dot(o.v) / o.v.sq() : INFINITY;
            double miss = t > 0 && std::isfinite(t) ? (o.p + o.v * t).length() : o.r;
            double limit = t >= 0 && miss <= 60 ? t : 72;
            if (std::isfinite(prediction::pass(*shot, o, 30, limit))) return true;
        }
        return false;
    }
    int satellites() const {
        int total = 0;
        for (int i = 0; i < count; i++)
            if (satellite(objects[i])) ++total;
        return total;
    }
    void chargeShot() {
        if (foe == Yehat || foe == Utwig || foe == Thraddash) {
            bool protect = foe != Thraddash, active = protect && x[116];
            bool confused = rounded(x[630] * confusionFrames) > ceil(enemy.r / one.speed);
            bool pending = x[426] > 0;
            bool setup = (active || x[79] * 50 >= hulls[foe].cost2) && !confused && !stalled();
            if (setup && !pending && energy >= spec.cost2 && ready2 && inRange()) {
                double a = project(two.speed, 92.5);
                point(a);
                a2(abs(a) <= turn / 2);
                a1(x[660] > 0 || energy >= spec.cost2 + spec.cost1);
                return;
            }
            a2(false);
            if (active || (pending && !confused)) {
                a1(true);
                return;
            }
            if (protect && setup) {
                int level = int(x[660] * 3);
                if (x[660] >= .1 && level < 2 && x[78] * 50 > (2 << level) && enemy.r >= 700) {
                    a1(true);
                    return;
                }
            }
        }
        if (held1 && inRange() && pointing()) a1(false);
        a1(true);
    }
    bool fatal() const {
        double incoming = 0;
        for (int i = 0; i < count; i++) {
            auto &o = objects[i];
            if (!inactive(o) && imminent(o, .15)) incoming += max(0., o.damage);
        }
        if (x[113] && imminent(enemy, .15)) incoming += max(0., enemy.damage);
        double facing = bearing({x[101], x[100]});
        for (int i = 0; i < 2; i++) {
            auto &w = weapons[2 * (x[114] ? int(Bolt) : foe) + i];
            if ((w.kind != 2 && w.kind != 3) ||
                (i && (foe == Shofixti || foe == Slylandro || foe == Syreen)))
                continue;
            if (enemy.r > w.range + 45) continue;
            if (!w.tracking &&
                ((!x[100] && !x[101]) || abs(wrap(facing - w.offset)) > (foe == Umgah ? 40 : 20)))
                continue;
            incoming += w.damage;
        }
        if (foe == Chmmr || foe == KzerZa) {
            for (int i = 0; i < count; i++) {
                auto &o = objects[i];
                if (o.secondary() && o.r <= (foe == Chmmr ? satelliteRange : fighterRange) + 45 &&
                    (!o.home || (foe == KzerZa && o.delay <= 1. / 24)))
                    incoming += 1;
            }
        }
        return incoming > 0 && incoming >= hp - 1e-6;
    }
    void whip() {
        if (planet.seen && planet.r > 1020) {
            double a = side(Whip, planet.angle, 45);
            if (assist && steer(a)) seeking = true;
        }
    }
    void crossing(double reach, double tol) {
        double a = bearing(enemy.p + (enemy.v + velocity) * 5);
        a1(energy >= spec.cost1 && enemy.r < reach && abs(a) < tol && velocity.x <= spec.top);
        a2(false);
        steer(a, abs(a) < 45 && !over());
    }
    void tail(const ViewObject &o, bool burn);
    void umgah(double maxDistance);
    Vec burn(double ticks) const;
    bool worth(const ViewObject &o) const;
    static double killDistance(double crew) {
        double needed = ceil(crew - 1e-6);
        if (needed <= 1) return gloryRange;
        double scale = 1 - (needed - 1) / gloryPower;
        return scale < 0 ? -INFINITY : gloryRange * scale;
    }
    double interceptSeconds(double reach) const {
        if (enemy.r <= reach) return 0;
        double closing = spec.top + (enemy.closing - velocity.dot(unit(enemy.angle)));
        return closing > 0 ? (enemy.r - reach) / (closing * 24) : INFINITY;
    }

    int decide() {
        avoidPlanet();
        if (plan.evade && mayEvade()) evadeThreats();
        if (enemy.seen) {
            resume();
            for (int i = plan.earlyBegin; i < plan.earlyEnd; i++)
                rule(rules[i]);
            if (!movement) {
                if (recharging()) {
                    double r = enemyReach() + 195;
                    keepRange(mem.recharge, Recharge, r, r + 200, plan.offset);
                } else
                    holdBand();
            }
            for (int i = plan.lateBegin; i < plan.lateEnd; i++)
                rule(rules[i]);
            if (name == Yehat) {
                fireWeapon(2);
                if (a2 && charge < spec.cost1 + spec.cost2) a1.force(false);
                fireWeapon(1);
            } else {
                fireWeapon(1);
                fireWeapon(2);
            }
            keepMoving();
            if (plan.confusion && mem.confused && boost &&
                (!std::isfinite(target) || abs(wrap(target)) > 45))
                boost.force(false);
        } else if (name == Mycon && hp < x[25] * 50 && energy >= spec.cost2) {
            a2(true);
        }
        skirt();
        if (name == Utwig) {
            if (!canShield()) {
                if (a2 && foe == Chmmr && inRange() && pointing()) a1(true);
                a2.force(false);
            } else if (shield && std::nearbyint(energy * 1e5) / 1e5 < spec.cost2)
                a2.force(true);
            if (a2) a1.force(false);
        }
        std::copy_n(sides, Keys, mem.side);
        mem.crew = hp;
        mem.bypass = x[633] * 50;
        turning = yaw;
        thrust = boost;
        fire = a1;
        special = a2;
        return mask();
    }
};
} // namespace coded
