#pragma once
#include "coded.hpp"
#include <optional>

// Short local simulations mirror training/baseline/threats. Captured paths
// can be reused unless the missile steers in response to a candidate move.
namespace coded {
struct Path {
    Vec pos[61], vel[61];
};
struct Track {
    const ViewObject *obj;
    Vec v;
    double life, touch, weight;
    const double *curve;
    int period, arrival, last;
    bool gravity, cached;
    Vec path[61];
};
inline double closest(Vec a, Vec b) {
    Vec d = b - a;
    return d.sq() <= 1e-12 ? a.length() : (a + d * std::clamp(-a.dot(d) / d.sq(), 0., 1.)).length();
}
struct Move {
    int type = Coast, key = 0;
    double angle = 0;
    int turns = 0, fire = -1, index = -1;
    double direction = 0;
    double cost = 0, damage = 0, clearance = INFINITY;
    double score() const { return damage + cost; }
};

struct Forecast {
    Controller &c;
    // A track owns 61 predicted positions. Construct only the tracks
    // we need instead of clearing every path on each decision.
    std::optional<Track> tracks[22];
    ViewObject hidden[6];
    int count = 0, span = 0;
    const Vec *planet;
    bool boosting;
    double damage;
    explicit Forecast(Controller &s)
        : c(s), planet(c.planet.seen && c.planet.r <= 1320 ? &c.planet.p : nullptr),
          boosting(c.x[57] && !c.probe), damage(c.one.damage) {}
    bool stopped(const Track &t) const {
        if (!c.heldWeapon()) return false;
        auto &o = *t.obj;
        for (int i = 0; i < c.allies; i++) {
            auto &shot = c.friendly[i];
            if (shot.damage < o.hp) continue;
            if (t.curve) {
                if (prediction::curveHit(c.foe, o.p - shot.p, t.v, c.velocity + shot.v, 30, rounded(o.life),
                                         t.arrival))
                    return true;
            } else if (std::isfinite(prediction::pass(shot, o, 30, t.arrival)))
                return true;
        }
        return false;
    }
    void add(const ViewObject &o) {
        int foe = c.foe;
        bool other = o.secondary();
        if (!prediction::tracked(o, foe) || (c.name == Utwig && c.canShield() && !other)) return;
        auto &t = tracks[count].emplace();
        t.obj = &o;
        t.v = o.v + c.velocity;
        t.life = prediction::life(o, foe);
        if (t.life <= 0) return;
        t.weight = max(0., o.damage) + .25 * max(0., o.drain);
        if (other && (foe == Vux || foe == Orz || foe == KzerZa || foe == Melnorme)) t.weight += 1;
        double radius = prediction::threatRadius(o, foe);
        double offset = other && foe == KzerZa ? fighterRange : 0;
        t.touch = max(shotReach[c.name] + radius, offset);
        auto spec = foe < 0 ? Tracking{} : tracking[2 * (c.x[114] ? int(Bolt) : foe) + int(other)];
        t.gravity = spec.inertial && planet;
        t.period = prediction::homing(o, foe, c.x[114]) ? spec.period : 0;
        t.cached = false;
        t.curve = nullptr;
        if (!other && o.expires && (foe == Earthling || foe == ZoqFotPik)) {
            int size = int(foe == Earthling ? std::size(nukeCurve) : std::size(spitCurve));
            t.curve = (foe == Earthling ? nukeCurve : spitCurve) + max(0, size - rounded(o.life));
            t.life = min(t.life, double(size - 1));
        }
        double r = shotReach[c.name] + radius + 250 + offset, time = min(60., t.life);
        if (t.curve) {
            double travel = 0;
            for (int i = 0; i < int(time); i++)
                travel += t.curve[i];
            if (o.r > r + travel + (t.v - o.v).length() * time) return;
        } else if (t.period) {
            if (o.r > r + (t.v.length() + o.v.length()) * time) return;
        } else {
            double closest = o.v.sq() <= 1e-9 ? INFINITY : -o.p.dot(o.v) / o.v.sq();
            if (closest < 0 ? o.r > r : closest > time || (o.p + o.v * closest).length() > r) return;
            time = min(time, max(0., closest));
        }
        t.arrival = max(1, int(ceil(time)));
        if (stopped(t)) return;
        span = max(span, min(60, t.arrival + 4));
        ++count;
    }
    void project(Track &t, const Path &p) const {
        if (t.cached) return;
        t.cached = !t.period;
        int last = t.last = int(min(t.life, double(span)));
        Vec pos = t.path[0] = t.obj->p, v = t.v;
        if (!t.period && !t.gravity && !t.curve) {
            for (int i = 1; i <= last; i++)
                t.path[i] = pos + v * i;
            return;
        }
        double speed = v.length(), a = bearing(v), step = 22.5, previous = NAN;
        bool steer = t.period && speed > 0;
        int period = t.period, next = 0;
        if (period && t.curve) {
            step /= period;
            period = 1;
        }
        for (int i = 0; i < last; i++) {
            if (steer && i >= next) {
                double error = angleDiff(bearing(p.pos[i] - pos) - a);
                if (abs(error) >= turn * .5) {
                    double change = min(step, abs(error));
                    if (t.curve) change = rounded(change / turn) * turn;
                    a += copysign(change, error);
                    next = i + period;
                }
            }
            if (t.curve || (steer && (t.gravity || a != previous))) {
                if (t.curve) speed = t.curve[i];
                v = unit(a) * speed;
                previous = a;
            }
            if (t.gravity) v = v + pull(pos - *planet, (pos - *planet).length());
            pos = pos + v;
            t.path[i + 1] = pos;
        }
    }
    int meets(const Track &t, const Path &p, const Move &m) const {
        int frame = m.fire;
        if (frame > t.last) return 1000;
        Vec d = unit(m.direction), origin = p.pos[frame], previous = t.path[frame] - origin;
        if (c.one.kind == 2) {
            double along = previous.dot(d);
            return along >= 0 && along <= c.one.range && abs(previous.x * d.y - previous.y * d.x) <= 14
                       ? frame
                       : 1000;
        }
        Vec v = p.vel[frame] * c.one.inherit;
        double dist = 0;
        for (int i = 1; frame + i <= t.last; i++) {
            if (i > aimWeapons[c.name].ticks) break;
            dist += c.one.curve ? spitCurve[i - 1] : c.one.speed;
            Vec delta = t.path[frame + i] - (origin + v * i + d * dist);
            if (closest(previous, delta) <= 20) return frame + i;
            previous = delta;
        }
        return 1000;
    }
    void judge(Move &m, Path &p, int delay = 0, bool coastThrust = false) {
        Flight f(c.spec, c.timing, {}, c.velocity, planet, c.inertia, c.probe);
        p.pos[0] = {};
        p.vel[0] = f.v;
        int hop = max(c.ready(2), c.timing.next), hops = 0;
        for (int i = 0; i < span; i++) {
            double error = 0, slide = 0;
            bool thrust = coastThrust, jump = false;
            if (i < delay)
                thrust = boosting;
            else if (m.type == Heading) {
                error = wrap(m.angle - f.nose);
                thrust = c.probe ? (!c.x[57] && i == 0 && abs(error) > 135) : abs(error) <= 90;
            } else if (m.type == Slide) {
                thrust = true;
                slide = m.angle;
            } else if (m.type == Hop && hops < m.key && i >= hop) {
                jump = true;
                ++hops;
                hop = i + c.spec.wait2 + 1;
            } else if (m.type == Shoot) {
                if (i < m.fire) error = wrap(m.angle - f.nose);
                if (i == m.fire && c.name == Druuge)
                    f.v = boosted(f.v, unit(f.nose + 180), recoilStep, recoilMax, f.distance <= 1020);
            }
            f.step(error, thrust, slide, jump);
            p.pos[i + 1] = f.p;
            p.vel[i + 1] = f.v;
        }
        m.damage = 0;
        m.clearance = INFINITY;
        for (int k = 0; k < count; k++) {
            auto &t = *tracks[k];
            project(t, p);
            Vec prev = t.path[0];
            double miss = prev.length();
            int hit = miss <= t.touch ? 0 : 1000;
            for (int i = 1; i <= t.last && hit == 1000; i++) {
                Vec d = t.path[i] - p.pos[i];
                miss = min(miss, closest(prev, d));
                if (miss <= t.touch) hit = i;
                prev = d;
            }
            if (k == m.index && damage >= t.obj->hp && meets(t, p, m) < hit) continue;
            if (hit != 1000)
                m.damage += t.weight;
            else
                m.clearance = min(m.clearance, miss - t.touch);
        }
    }
    double lead(const Track &t, const Path &p, int frame) const {
        auto &w = c.one;
        Vec v = p.vel[frame] * w.inherit;
        if (t.curve || w.curve) {
            double speed = t.v.length(), travel = 0;
            Vec pos = t.obj->p;
            for (int i = 0; i <= span; i++) {
                if (i >= frame) {
                    int dt = i - frame;
                    Vec d = pos - p.pos[frame] - v * dt;
                    if (w.kind == 2 || (dt && d.length() <= travel)) return bearing(d);
                    if (dt + 1 >= w.life) break;
                    travel += w.curve ? spitCurve[dt] : w.speed;
                }
                if (i >= t.life) break;
                pos = pos + t.v * (t.curve && speed ? t.curve[i] / speed : 1.);
            }
            return NAN;
        }
        Vec q = t.obj->p + t.v * frame - p.pos[frame];
        if (w.kind == 2) return bearing(q);
        Vec rel = t.v - v;
        double time = root(rel.sq() - w.speed * w.speed, 2 * q.dot(rel), q.sq());
        return std::isfinite(time) ? bearing(q + rel * time) : NAN;
    }
    Move choices[1 + 10 + 5 + 44];
    int size = 0;
    bool same(const Move &m) const {
        if (m.type != c.previousEvade) return false;
        if (m.type == Heading) return abs(wrap(m.key - c.previousValue)) < 1;
        return (m.type != Slide && m.type != Hop) || m.key == c.previousValue;
    }
    void claim(const Move &m) {
        c.mem.evade = m.type;
        c.mem.value = m.key;
        switch (m.type) {
        case Coast:
            c.yaw(0);
            c.boost(false);
            break;
        case Heading:
            c.steer(m.angle, c.probe || abs(m.angle) <= 90);
            break;
        case Slide:
            c.a2(true);
            c.yaw(m.key == 2 ? 0 : m.angle > 0 ? 1 : -1);
            c.boost(m.key >= 2);
            break;
        case Hop:
            c.yaw(0);
            c.boost(false);
            c.a2(true);
            break;
        case Shoot: {
            c.point(m.angle);
            c.boost(false);
            bool aligned = abs(m.angle) <= turn * .5 + 1e-6;
            if (c.name == Melnorme)
                c.a1(!aligned);
            else if (c.heldWeapon())
                c.a1(aligned && !c.ready(1) && !c.held1);
            else if (aligned && !c.ready(1)) {
                c.a1(true);
                if (c.name == Orz) c.a2(false);
            }
            break;
        }
        case Turret:
            c.boost(false);
            if (c.turnTurret(m.direction)) {
                c.yaw(0);
                if (!c.ready(1)) {
                    c.a1(true);
                    c.a2(false);
                }
            }
            break;
        }
    }
    void moves() {
        if (c.plan.headings) {
            double angles[10] = {-135, -90, -45, 0, 45, 90, 135, 180};
            int n = 8;
            if (c.plan.run) {
                Vec sum{};
                for (int i = 0; i < count; i++) {
                    auto &t = *tracks[i];
                    double r = t.obj->p.length();
                    if (r > 0) sum = sum - t.obj->p * (t.weight / r) / r;
                }
                if (sum.length() > 1e-9) angles[n++] = wrap(bearing(sum));
            }
            if (c.previousEvade == Heading) angles[n++] = wrap(c.previousValue - c.heading);
            std::sort(angles, angles + n);
            for (int i = 0; i < n; i++) {
                if (i && angles[i] == angles[i - 1]) continue;
                double a = angles[i];
                choices[size++] = {Heading, rounded(mod(c.heading + a, 360)), a, c.frames(a)};
            }
        }
        if (c.name == Supox) {
            int i = 0;
            for (double a : {-90., 90., 180., -135., 135.})
                choices[size++] = {Slide, i++, a};
        } else if (c.name == Umgah)
            for (int n : {1, 2})
                if (c.energy >= n * c.spec.cost2) choices[size++] = {Hop, n};
    }
    void shoots(const Path &coast, Path &p) {
        auto &w = c.one;
        if (!c.plan.shoot || w.tracking || !(w.kind == 2 || (w.kind == 1 && w.speed > 0))) return;
        auto held = c.heldShot();
        int ready = c.ready(1);
        if (c.name == Melnorme) {
            if (!held) return;
            damage = max(0., held->damage);
            ready = 0;
        } else if (c.energy < c.spec.cost1)
            return;
        else if (c.heldWeapon() && c.held1)
            ready = max(ready, 1);
        double forgone = c.heldValue(held), cost = .5 * c.spec.cost1 / max(1., c.x[26] * 50);
        for (int turret = 0; turret <= int(c.name == Orz); turret++)
            for (int i = 0; i < count; i++) {
                auto &t = *tracks[i];
                if (c.name != Druuge && damage < t.obj->hp) continue;
                double a = lead(t, coast, 0);
                if (!std::isfinite(a)) continue;
                Move m;
                if (!turret) {
                    double error = c.error(1, a);
                    double gun = c.name == Orz ? c.turret : w.offset;
                    if (c.name == Pkunk) {
                        for (double offset : {0., 270., 90.})
                            if (wrap(a - offset) == error) {
                                gun = offset;
                                break;
                            }
                    }
                    int when = max(ready, c.frames(error));
                    if (when >= span) continue;
                    double refined = lead(t, coast, when);
                    if (std::isfinite(refined)) error = wrap(refined - gun);
                    double absolute = rounded((c.heading + error) / turn) * turn;
                    double nose = wrap(absolute - c.heading);
                    when = max(when, c.frames(nose));
                    if (when >= span) continue;
                    m = {Shoot,      rounded(mod(absolute, 360)),
                         nose,       c.frames(nose),
                         when,       i,
                         nose + gun, cost + forgone};
                } else {
                    int steps = 0, when = -1;
                    for (int iter = 0; iter < 2; iter++) {
                        steps = rounded(wrap(a - c.turret) / 22.5);
                        if (!steps) break;
                        when = max(ready, c.ready(2) + (abs(steps) - 1) * (c.spec.wait2 + 1) + 1);
                        if (when >= span) break;
                        double refined = lead(t, coast, when);
                        if (!std::isfinite(refined)) break;
                        a = refined;
                    }
                    if (!steps || when < 0 || when >= span) continue;
                    double d = wrap(c.turret + steps * 22.5);
                    m = {Turret, rounded(mod(c.heading + d, 360)), 0, 0, when, i, d, cost};
                }
                judge(m, p);
                choices[size++] = m;
            }
    }
    void decide() {
        for (int i = 0; i < c.count; i++)
            add(c.objects[i]);
        if (c.plan.unseen) {
            int n = c.unseen(hidden);
            for (int i = 0; i < n; i++)
                add(hidden[i]);
        }
        if (!count) return;
        bool active = c.previousEvade != None;
        Path coast, p;
        Move base;
        judge(base, coast, 0, boosting);
        if (!active && !base.damage) return;
        if (boosting)
            judge(choices[0], coast);
        else
            choices[0] = base;
        size = 1;
        if (!base.damage && !choices[0].damage && min(base.clearance, choices[0].clearance) >= 30) return;
        if (c.previousEvade == Coast && !choices[0].damage) {
            claim(choices[0]);
            return;
        }
        moves();
        int last = size;
        if (active) {
            int start = 1;
            for (int i = 1; i < size; i++)
                if (same(choices[i])) {
                    std::rotate(choices + start, choices + i, choices + i + 1);
                    ++start;
                }
        }
        for (int i = 1; i < size; i++) {
            judge(choices[i], p);
            if (active && !choices[i].damage && same(choices[i])) {
                claim(choices[i]);
                return;
            }
        }
        shoots(coast, p);
        auto &best = *std::min_element(choices, choices + size, [](auto &a, auto &b) {
            return a.score() < b.score() || (a.score() == b.score() && a.turns < b.turns);
        });
        if (!active) {
            if (best.score() >= base.damage) return;
            if (best.type != Shoot && best.type != Turret) {
                for (int i = 1; i < last; i++) {
                    auto d = choices[i];
                    judge(d, p, 6);
                    if (d.damage <= best.score()) return;
                }
            }
        } else {
            for (int i = 0; i < size; i++)
                if (same(choices[i]) && choices[i].score() <= best.score()) {
                    claim(choices[i]);
                    return;
                }
        }
        claim(best);
    }
};

inline void Controller::evadeThreats() {
    if (count || (plan.unseen && enemy.seen)) Forecast(*this).decide();
}
} // namespace coded
