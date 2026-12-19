#pragma once
#include "intercept.hpp"

// Coded makes short, unwrapped local forecasts with its own turning and
// thrust timing. There is no access to the live combat state.
namespace coded {
inline Vec unit(double a) {
    return {cos(rad(a)), sin(rad(a))};
}
inline Vec boosted(Vec v, Vec direction, double amount, double top, bool well) {
    Vec q = v + direction * amount;
    double speed = q.length();
    if (speed > 72)
        q = q * (72 / speed);
    else if (speed > top && !well)
        q = q * (top / speed);
    Vec diff = q - v;
    double change = diff.length();
    return v + (change > amount && amount > 0 ? diff * (amount / change) : diff);
}
struct Timing {
    int credits = 4, progress = 0, spend = 0, held = 0, wait = 0, next = 0, period;
    Timing(const View &s, int cooldown, bool reset = false) : period(cooldown) {
        if (reset) {
            spend = period;
            return;
        }
        credits = rounded(s.x[657] * 4);
        progress = rounded(s.x[658] * period);
        spend = rounded(s.x[659] * period);
        held = s.held;
        wait = rounded(s.x[32] * 24);
        next = max(0, rounded(s.x[30] * 24) - 1);
    }
    int advance(double error) {
        if (wait) --wait;
        if (spend < period) spend += 4;
        progress += 4;
        credits = min(4, credits + progress / period);
        progress = credits == 4 ? 0 : progress % period;
        int available = wait ? 0 : min(credits, spend / period);
        int d = steerTurn(error, held, available);
        int n = d == 0 ? 0 : d == held ? available : min(1, available);
        held = d;
        credits -= n;
        spend -= n * period;
        return d * n;
    }
    int frames(double angle) const {
        auto t = *this;
        int count = 0;
        for (int steps = rounded(wrap(angle) / turn); steps; steps -= t.advance(steps * turn))
            ++count;
        return count;
    }
};
struct Flight {
    const Hull &spec;
    Timing timing;
    Vec p, v, planet, gravity;
    bool inertia, constant, hasPlanet;
    double nose = 0, distance;
    int frame = 0;
    Flight(const Hull &h, Timing t, Vec start, Vec velocity, const Vec *target, bool inertial, bool probe)
        : spec(h), timing(t), p(start), v(velocity), planet(target ? *target : Vec{}), inertia(inertial),
          constant(probe), hasPlanet(target != nullptr) {
        update();
    }
    void update() {
        distance = hasPlanet ? (p - planet).length() : INFINITY;
        gravity = inertia ? pull(p - planet, distance) : Vec{};
    }
    void step(double error, bool thrust, double slide = 0, bool hop = false, bool drift = false) {
        if (constant && thrust) nose = mod(nose + 360, 360) - 180;
        int steps = timing.advance(error);
        if (steps) nose = angleDiff(nose + steps * turn);
        if (hop) {
            p = p - unit(nose) * retroSpeed;
            v = {};
            update();
            ++frame;
            return;
        }
        if (constant)
            v = unit(nose) * spec.top;
        else if (thrust && frame >= timing.next) {
            timing.next = frame + spec.thrustWait + 1;
            Vec dir = unit(nose + slide);
            v = inertia ? boosted(v, dir, spec.acceleration, spec.top, distance <= 1020) : dir * spec.top;
        } else if (!inertia && !thrust && !drift)
            v = {};
        Vec before = gravity;
        p = p + (v + gravity * .5);
        update();
        v = v + (before + gravity) * .5;
        double speed = v.length();
        if (speed > 200) v = v * (200 / speed);
        ++frame;
    }
};
} // namespace coded
