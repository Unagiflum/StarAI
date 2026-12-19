#pragma once
#include "original.hpp"

// Earthling's short local forecasts use different rules from world motion.
// In particular there is no wrapping and the selected controls may change
// every forecast frame. Timers and held turn are restored from the view.
struct Forecast {
    Body timer{};
    int held, next;
    double nose = 0;
    Vec p, v, planet;
    Forecast(const View &s, Vec start, Vec target)
        : held(s.held), next(max(0, rounded(s.x[30] * 24) - 1)), p(start), v(s.velocity), planet(target) {
        timer.kind = Earthling;
        timer.credits = rounded(s.x[657] * 4);
        timer.progress = rounded(s.x[658] * 2);
        timer.spend = rounded(s.x[659] * 2);
    }
    int rotate(double error) {
        timer.accrue();
        int available = min(timer.credits, timer.spend / 2);
        int d = steerTurn(error, held, available);
        int n = d == 0 ? 0 : d == held ? available : min(available, 1);
        held = d;
        timer.credits -= n;
        timer.spend -= 2 * n;
        return d * n;
    }
    void advance(int tick, double error, bool thrust) {
        int steps = rotate(error);
        if (steps) nose = angleDiff(nose + steps * turn);
        Vec z = p - planet;
        double r = z.length();
        if (thrust && tick >= next) {
            next = tick + 5;
            double a = rad(nose);
            Vec q = v + Vec{cos(a), sin(a)} * 3;
            double speed = q.length();
            if (speed > 72)
                q = q * (72 / speed);
            else if (speed > 24 && r > 1020)
                q = q * (24 / speed);
            Vec diff = q - v;
            double change = diff.length();
            v = v + (change > 3 ? diff * (3 / change) : diff);
        }
        Vec a = pull(z, r);
        p = p + (v + a * .5);
        z = p - planet;
        v = v + (a + pull(z, z.length())) * .5;
        double speed = v.length();
        if (speed > 200) v = v * (200 / speed);
    }
};

struct Memory {
    int escape = 0, away = 0, far = 0, evade = -2; // -2 inactive, -1 coast, otherwise heading
    bool running = false, previous = false;
    double accel = 0, closing = 0;
};
struct Coded : View {
    Memory &mem;
    bool claimed = false;
    Coded(const double *v, Memory &m) : View(v), mem(m) {}
    void steer(double a, bool boost = true) {
        if (claimed) return;
        claimed = true;
        turning = steerTurn(wrap(a), held, steps);
        thrust = boost && !(planet.r > 1020 && speed > 24.5 && near(a, bearing(velocity)));
    }
    int frames(double a) const {
        Forecast f(*this, {}, {});
        int t = 0;
        for (int i = rounded(wrap(a) / turn); i; i -= f.rotate(i * turn))
            if (++t > 64) throw std::logic_error("turn forecast");
        return t;
    }
    double closest(int offset) const {
        Forecast f(*this, planet.p * (-1), {});
        f.v = planet.v * (-1);
        double distance = f.p.length();
        for (int i = 0; i < 63; i++) {
            double e = offset ? wrap(bearing(f.p * (-1)) + offset - f.nose) : 0;
            f.advance(i, e, offset && abs(e) <= 90);
            double r = f.p.length();
            distance = min(distance, r);
            if (r <= 150 || (r > 1020 && f.p.dot(f.v) > 0)) break;
        }
        return distance;
    }
    void avoid() {
        if (planet.r - planet.v.length() * 63 > 1020 || closest(0) >= 240 + (mem.escape ? 40 : 0)) {
            mem.escape = 0;
            return;
        }
        double best = -1, prev = -1, change = 360;
        int choice = 0;
        for (int d : {90, 135, -90, -135}) {
            double r = closest(d), angle = abs(wrap(planet.angle + d));
            if (d == mem.escape) prev = r;
            if (r > best || (r == best && angle < change)) {
                best = r;
                choice = d;
                change = angle;
            }
        }
        if (prev < 0 || best >= prev + 30) mem.escape = choice;
        double a = wrap(planet.angle + mem.escape);
        steer(a, abs(a) <= 90);
    }

    // Only straight, inertial, one-damage bolts can threaten this hull.
    struct Track {
        Vec path[16];
        int end;
    };
    struct Result {
        int hits = 0;
        double pass = INFINITY;
    };
    int dodge() {
        if (claimed || !x[153]) return -2;
        bool gravity = planet.r <= 1320;
        Vec centre = gravity ? planet.p : Vec{1e8, 0};
        Track tracks[8];
        int n = 0, span = 0;
        for (int j = 0; j < 8 && x[153 + j * 13]; j++) {
            ViewObject o(x + 153 + j * 13);
            if (o.life <= 0 || o.v.sq() <= 1e-9) continue;
            double t = -o.p.dot(o.v) / o.v.sq();
            if (t < 0 ? o.r > 312 : t > o.life || (o.p + o.v * t).length() > 312) continue;
            span = max(span, max(1, int(ceil(t))) + 4);
            Track &track = tracks[n++];
            Vec p = o.p, v = o.v + velocity;
            track.end = rounded(o.life);
            if (track.end >= 12) throw std::overflow_error("threat life");
            track.path[0] = p;
            for (int i = 1; i <= track.end; i++) {
                if (gravity) {
                    Vec q = p - centre;
                    v = v + pull(q, q.length());
                    p = p + v;
                } else
                    p = o.p + v * i;
                track.path[i] = p;
            }
        }
        if (!n) return -2;
        auto judge = [&](int delay, bool heldThrust, double a = 0.) {
            Vec path[16]{};
            Forecast f(*this, {}, centre);
            for (int i = 0; i < span; i++) {
                double error = i < delay ? 0 : wrap(a - f.nose);
                f.advance(i, error, i < delay ? heldThrust : abs(error) <= 90);
                path[i + 1] = f.p;
            }
            Result r;
            for (int j = 0; j < n; j++) {
                auto &obj = tracks[j];
                Vec prev = obj.path[0];
                double closest = prev.length();
                for (int i = 1; i <= min(span, obj.end); i++) {
                    Vec pos = obj.path[i] - path[i], step = pos - prev;
                    double t = step.sq() ? std::clamp(-prev.dot(step) / step.sq(), 0., 1.) : 0;
                    closest = min(closest, (prev + step * t).length());
                    prev = pos;
                }
                if (closest <= 62)
                    r.hits++;
                else
                    r.pass = min(r.pass, closest - 62);
            }
            return r;
        };
        bool active = mem.evade != -2;
        Result base = judge(span, x[57] != 0);
        if (!active && !base.hits) return -2;
        Result coast = x[57] ? judge(span, false) : base;
        if (!base.hits && !coast.hits && min(base.pass, coast.pass) >= 30) return -2;
        double choices[9] = {-135, -90, -45, 0, 45, 90, 135, 180};
        int count = 8;
        if (mem.evade >= 0) {
            choices[count++] = wrap(mem.evade - heading);
            std::sort(choices, choices + count);
        }
        int best = coast.hits, ticks = 0, choice = -1;
        double angle = 0;
        for (int i = 0; i < count; i++) {
            double a = choices[i];
            int absolute = rounded(mod(heading + a, 360)), t = frames(a), hits = judge(0, false, a).hits;
            if (hits < best ||
                (hits == best && choice != mem.evade && (absolute == mem.evade || t < ticks))) {
                best = hits;
                ticks = t;
                choice = absolute;
                angle = a;
            }
        }
        if (!active) {
            if (best >= base.hits) return -2;
            for (int k = 0; k < count; k++)
                if (judge(6, x[57] != 0, choices[k]).hits <= best) return -2;
        }
        if (choice == -1)
            claimed = true;
        else
            steer(angle, abs(angle) <= 90);
        return choice;
    }
    double side(int &sign, int offset) const {
        if (!sign) sign = abs(wrap(enemy.angle + offset)) <= abs(wrap(enemy.angle - offset)) ? 1 : -1;
        return wrap(enemy.angle + sign * offset);
    }
    void standoff() {
        double a = side(mem.away, 135);
        double span = (frames(a) / 24. + .5) * 24;
        mem.accel = .9 * mem.accel + (mem.previous ? .1 * (enemy.closing - mem.closing) : 0);
        mem.closing = enemy.closing;
        mem.previous = true;
        double reach = enemy.r - (max(0., mem.closing) * span + .5 * max(0., mem.accel) * span * span);
        if (mem.closing > 0 && reach <= 1300)
            mem.running = true;
        else if (enemy.r > 2054 || (mem.closing < 0 && reach > 1300))
            mem.running = false;
        if (!mem.running && enemy.r > 2808) {
            double drift = x[136] * 200;
            if (abs(drift) > .15 * 24) mem.far = drift > 0 ? 1 : -1;
            steer(side(mem.far, 45), enemy.closing < 15);
        } else {
            mem.far = 0;
            if (mem.running)
                steer(a);
            else
                steer(enemy.angle, false);
        }
    }
    int decide() {
        avoid();
        mem.evade = dodge();
        if (!enemy.seen) {
            mem.away = mem.far = 0;
            return mask();
        }
        // A replacement hull is visible 13 ticks before it can be targeted.
        // Incoming bolts are still independent point-defence targets.
        special = enemy.r <= 400 && x[76 + 31] > .5;
        for (int k = 0; k < 8 && x[153 + 13 * k]; k++) {
            ViewObject o(x + 153 + 13 * k);
            special |= o.r <= 400 && (o.closing > 0 || o.r <= 200);
        }
        double cost = 9 + (special && rounded(x[38] * 24) <= 1 ? 4 : 0);
        if (x[28] * 50 >= cost && x[36] <= 0 && enemy.r >= 400 && enemy.r <= 4122 && velocity.x < 30) {
            steer(enemy.angle, false);
            fire = abs(wrap(enemy.angle)) <= 30;
        }
        if (planet.r > 1020 && speed < 24 && abs(wrap(planet.angle - enemy.angle)) >= 120) {
            double a = wrap(planet.angle + 45), b = wrap(planet.angle - 45);
            steer(abs(wrap(a - enemy.angle)) >= abs(wrap(b - enemy.angle)) ? a : b);
        }
        standoff();
        return mask();
    }
};
