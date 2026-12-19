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
    bool seen, expires, home = false;
    int slot = -1;
    double damage, drain, delay = INFINITY;
    double r, angle, closing, life, lateral, hp;
    Vec p, v;
    ViewObject() = default;
    explicit ViewObject(const double *b)
        : seen(b[0] != 0), expires(b[1] > .5), damage(-b[10] * 10), drain(-b[11] * 10),
          r(b[5] ? 100 / b[5] : 0), angle(deg(atan2(b[3], b[4]))), closing(b[8] * 200), life(b[2] * 24),
          lateral(b[9] * 200), hp(b[12] * 50), p{r * b[4], r * b[3]}, v{b[6] * 200, b[7] * 200} {}
    bool secondary() const { return slot >= 8; }
    int turns() const { return max(1, int(r / 64)); }
    static double intercept(Vec p, Vec v, double radius, double frames) {
        double out = p.sq() - radius * radius, closingSpeed = -p.dot(v);
        if (frames <= 0) return INFINITY;
        if (out <= 0) return 1;
        double disc = closingSpeed * closingSpeed - v.sq() * out;
        if (closingSpeed <= 0 || disc < 0) return INFINITY;
        double t = out / (closingSpeed + sqrt(disc));
        // Non-expiring objects can have an arbitrarily small closing
        // speed. Keep even distant intercepts out of integer conversions.
        return t <= frames ? max(1., ceil(t)) : INFINITY;
    }
    double contact(double radius, double frames) const { return intercept(p, v, radius, frames); }
    double after(double ticks, double heading) const {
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
};
