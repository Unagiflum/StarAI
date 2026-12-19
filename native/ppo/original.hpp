#pragma once
#include "sample.hpp"

// Script inputs are decoded in the pilot's frame, including distance clipping.
inline double bearing(Vec p) {
    return p.x || p.y ? deg(atan2(p.y, p.x)) : 0;
}
inline double wrap(double a) {
    double t = angleDiff(a);
    return t == -180 ? 180 : t;
}
inline bool near(double a, double b, double arc = 45) {
    return abs(wrap(a - b)) <= arc;
}
inline int steerTurn(double error, int held, int steps) {
    if (abs(error) <= turn * .5) return 0;
    int d = error > 0 ? 1 : -1;
    return held == d && abs(error) < (steps - .5) * turn ? 0 : d;
}
struct ViewObject {
    bool seen;
    double r, angle, closing, life;
    Vec p, v;
    explicit ViewObject(const double *b)
        : seen(b[0] != 0), r(b[5] ? 100 / b[5] : 0), angle(deg(atan2(b[3], b[4]))), closing(b[8] * 200),
          life(b[2] * 24), p{r * b[4], r * b[3]}, v{b[6] * 200, b[7] * 200} {}
    int contact(double radius, double frames) const {
        double out = p.sq() - radius * radius, closingSpeed = -p.dot(v);
        if (frames <= 0) return 10000;
        if (out <= 0) return 1;
        double disc = closingSpeed * closingSpeed - v.sq() * out;
        if (closingSpeed <= 0 || disc < 0) return 10000;
        double t = out / (closingSpeed + sqrt(disc));
        return t <= frames ? max(1, int(ceil(t))) : 10000;
    }
    double after(int ticks, double heading) const {
        Vec d = p + v * ticks;
        if (d.sq() < 16000000) return wrap(bearing(d));
        double a = rad(heading), c = cos(a), s = sin(a);
        return wrap(bearing({mod(c * d.x - s * d.y + 4000, 8000) - 4000,
                             mod(s * d.x + c * d.y + 4000, 8000) - 4000}) -
                    heading);
    }
};
struct View {
    const double *x;
    ViewObject enemy, planet;
    double speed, heading;
    Vec velocity;
    int held, steps, turning = 0;
    bool thrust = false, fire = false, special = false;
    explicit View(const double *v)
        : x(v), enemy(x + 127), planet(x + 140), speed(x[44] * 200),
          heading(mod(deg(atan2(x[42], x[43])), 360)), velocity{x[47] * 200, x[48] * 200},
          held(int(x[59] - x[58])), steps(rounded(x[655] * 4)) {}
    int mask() const {
        return int(thrust) | (turning < 0 ? 2 : turning > 0 ? 4 : 0) | (fire ? 8 : 0) | (special ? 16 : 0);
    }

    // Original Earthling always entices this enemy. It only uses threat
    // contacts for point defence, then selects planet or ship for steering.
    int original(Random &rng) {
        int ticks = enemy.seen ? max(1, int(enemy.r / 64)) : 10000;
        bool full = speed >= 24 - 1e-5, over = speed > 24 + 1e-5;
        double travel = bearing(velocity);
        bool urgent = ticks <= 4;
        for (int j = 0; j < 8 && x[153 + 13 * j]; j++) {
            ViewObject o(x + 153 + 13 * j);
            urgent |= o.contact(222, o.life) <= 2;
        }
        special = rounded(x[38] * 24) <= 1 && urgent;
        auto steer = [&](double a, bool accelerate = true) {
            double error = wrap(a);
            if (abs(error) == 180 && steps) error *= rng.pick(2) ? 1 : -1;
            turning = steerTurn(error, held, steps);
            double rotation = turning * (turning == held ? steps : min(1, steps)) * turn;
            bool coast = full && near(a, travel, turn * .5) && !x[625];
            thrust = accelerate && !coast && near(a, rotation, over ? 90 : turn * .5);
        };
        int t = planet.contact(340, 48);
        if (t <= 48 || x[623]) {
            double toward = planet.after(min(t, 48), heading);
            if (abs(toward) > 90)
                steer(toward, false);
            else if (abs(toward) > 45)
                steer(near(0, travel, 90) ? 0 : travel);
            else if (near(toward, 0, turn * .5) && !near(toward, travel, 3))
                steer(travel, false);
            else
                steer(wrap(toward + 180), false);
        } else if (enemy.seen) {
            double toward = enemy.after(ticks, heading), away = wrap(toward + 180);
            double facing = wrap(mod(deg(atan2(x[93], x[94])), 360) - heading);
            if (ticks <= 8)
                steer(toward);
            else if (!full && enemy.contact(400, 40) <= 40)
                steer(near(toward, 0) || !near(away, facing) ? away : 0);
            else if (enemy.contact(3000, 10) <= 10) {
                if (full && (near(away, travel, 56.25) || enemy.contact(400, 30) > 30))
                    steer(toward, false);
                else {
                    steer(away);
                    thrust |= near(toward, travel, 56.25);
                }
            } else
                steer(toward);
        }
        fire = enemy.seen && rounded(x[36] * 24) <= 1 && (!turning || ticks <= 12);
        return mask();
    }
};
