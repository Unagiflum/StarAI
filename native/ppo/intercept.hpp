#pragma once
#include "view.hpp"

// Predictions in the controller's local coordinates, without access to World.
// Match training/original/geometry and training/baseline/threats.
namespace prediction {
inline Vec rotate(Vec v, double angle) {
    double c = cos(rad(angle)), s = sin(rad(angle));
    return {c * v.x - s * v.y, s * v.x + c * v.y};
}
inline double life(const ViewObject &o, int foe) {
    if (!o.expires) return INFINITY;
    if (!o.secondary() && (foe == Earthling || foe == ZoqFotPik || foe == Orz) ||
        o.secondary() && foe == Melnorme)
        return max(0, rounded(o.life) - 1);
    return o.life;
}

inline bool curveHit(int kind, Vec offset, Vec v, Vec target, double radius, int remaining, double limit) {
    double n = v.length();
    if (!n) return false;
    Vec unit = v / n;
    const auto *speeds = kind == Earthling ? nukeCurve : spitCurve;
    int count = int(kind == Earthling ? std::size(nukeCurve) : std::size(spitCurve));
    for (int i = max(0, count - remaining), frame = 0; i < count - 1 && frame < limit; ++i, ++frame) {
        Vec step = unit * speeds[i] - target;
        if (ViewObject::intercept(offset, step, radius, min(1., limit - frame)) == 1) return true;
        offset = offset + step;
    }
    return false;
}

inline bool canHit(int kind, bool ywing, double angle, Vec p, Vec v, Vec own, double radius,
                   bool second = false) {
    auto &w = aimWeapons[second ? int(Bolt) + 1 : ywing ? int(Bolt) : kind];
    p = rotate(p, -angle);
    if (w.kind == 1) return p.length() <= w.range + radius;
    if (w.kind == 3) return p.x > 0 && p.x <= w.range + radius && abs(p.y) <= .84 * p.x + radius;
    v = rotate(v + own * (1 - w.inherit), -angle);
    for (int i = 0; i < w.count; i++) {
        auto &gun = aimMounts[w.first + i];
        Vec offset = p - Vec{gun.x, gun.y};
        if (w.kind == 2) {
            if (ViewObject::intercept(offset, {-(w.range - gun.x), gun.y}, radius, 1) == 1) return true;
        } else {
            Vec shot = rotate({w.speed, 0}, gun.angle);
            if (kind == Earthling || kind == ZoqFotPik) {
                if (curveHit(kind, offset * -1, shot, v, radius + 10, int(w.ticks) + 1, w.ticks))
                    return true;
            } else if (ViewObject::intercept(offset, v - shot, radius + 10, w.ticks) <= w.ticks)
                return true;
        }
    }
    return false;
}
inline double threatRadius(const ViewObject &o, int foe, int frames = 0) {
    if (o.slot < 0) return 45;
    if (!o.secondary()) {
        switch (foe) {
        case Mycon:
            return plasmaRadii[max(0, int(std::size(plasmaRadii)) -
                                          int(ceil(max(1, rounded(o.life) - frames) / plasmaPeriod)))];
        case KohrAh:
            return 39;
        case Melnorme:
            return o.damage <= 2 ? 22 : 40;
        case Chenjesu:
        case Androsynth:
        case Orz:
        case Thraddash:
            return 15;
        }
    }
    return 10;
}
inline bool soon(const ViewObject &o, int foe, double hull, Vec velocity, double window) {
    window = min(window, life(o, foe));
    if (window <= 0) return false;
    double reach = hull + threatRadius(o, foe);
    if (!o.secondary() && o.expires && (foe == Earthling || foe == ZoqFotPik))
        return curveHit(foe, o.p, o.v + velocity, velocity, reach, rounded(o.life), window);
    if (o.r <= reach) return true;
    if (o.closing <= 0) return false;
    double t = o.v.sq() <= 1e-9 ? window : min(window, -o.p.dot(o.v) / o.v.sq());
    if (foe == Mycon && !o.secondary()) reach = max(reach, hull + threatRadius(o, foe, int(ceil(t))));
    return (o.p + o.v * t).length() <= reach;
}
inline double pass(const ViewObject &a, const ViewObject &b, double radius, double limit) {
    Vec p = a.p - b.p, v = a.v - b.v;
    if (p.length() <= radius) return 0;
    if (v.sq() <= 1e-9) return INFINITY;
    double closest = -p.dot(v) / v.sq();
    if (closest <= 0) return INFINITY;
    double d2 = (p + v * closest).sq();
    if (d2 > radius * radius) return INFINITY;
    double t = closest - sqrt(radius * radius - d2) / sqrt(v.sq());
    return t <= limit ? t : INFINITY;
}
inline bool tracked(const ViewObject &o, int foe) {
    if (o.home && !(o.secondary() && foe == KzerZa && std::isfinite(o.delay))) return false;
    if (o.secondary() && foe == Orz && !std::isfinite(o.delay)) return false;
    return o.damage > 0 || o.drain > 0 ||
           (o.secondary() && (foe == Vux || foe == Orz || foe == KzerZa || foe == Melnorme));
}
inline bool homing(const ViewObject &o, int foe, bool ywing) {
    if (o.home) return false;
    if (o.secondary()) return foe == Spathi || foe == Vux || foe == KzerZa || foe == Orz || foe == Chenjesu;
    return foe == Earthling || foe == Mycon || foe == Androsynth || foe == Arilou || foe == Slylandro ||
           ywing;
}
} // namespace prediction
