#pragma once
#include "core.hpp"

// Movement and observation share a destination. A fighter chooses a flank
// before applying its slot in the formation and its two independent jitters.
inline Vec fighterDestination(const Body &b, const Body &target) {
    auto flank = [&](int offset) {
        double a = rad(mod(target.heading * turn + offset + (b.jitterAngle ? 5 * b.formation : 0), 360));
        return (target.p + Vec{sin(a), -cos(a)} * (176 - 5 * b.jitterDistance)).wrapped();
    };
    double left = delta(b.p, flank(90)).sq(), right = delta(b.p, flank(270)).sq();
    bool first = abs(left - right) <= 1e-9 * max(left, right) ? b.spinDir > 0 : left < right;
    int i = b.index % 13;
    return flank((first ? 90 : 270) + ((i + 1) / 2) * (i % 2 ? 5 : -5) * b.formation);
}
inline double laserDelay(const Body &b, const Body &parent, const Body &target) {
    if (!target.trackable() || !b.ttl) return 0;
    Vec d = delta(b.p, target.p);
    if (b.returning || b.ttl - b.launchTimer < 125) {
        Vec p = delta(b.p, parent.p);
        double distance = p.length();
        if (!distance) return 0;
        double along = d.dot(p) / distance, lateral = (d.x * p.y - d.y * p.x) / distance;
        if (abs(lateral) > 176) return 0;
        double half = sqrt(176 * 176 - lateral * lateral);
        double wait = max(double(b.weaponTimer), ceil((along - half) / 32)), step = max(1., wait);
        if (step > b.ttl || step > ceil(distance / 32)) return 0;
        double travel = min(step * 32, distance);
        return travel >= along - half && travel <= along + half ? (1 + wait) / 24 : 0;
    }
    double station = max(double(b.weaponTimer), delta(b.p, fighterDestination(b, target)).length() / 32);
    double passing = max(double(b.weaponTimer), (d.length() - 176) / 32) + (2 - b.offStation);
    return (1 + b.launchTimer + min(station, passing)) / 24;
}
inline void flyFighter(Body &b, Vec destination) {
    Vec d = delta(b.p, destination), p = delta(centre, b.p);
    double dist = d.length();
    if (!dist) {
        b.v = {};
        b.avoiding = 0;
        return;
    }
    Vec direction = d;
    if (b.avoiding && (p + d * std::clamp(-p.dot(d) / d.sq(), 0., 1.)).length() < 159) {
        Vec tangent = p.sq() ? Vec{-p.y, p.x} / p.length() : Vec{1, 0};
        if (b.avoiding == 2) {
            double progress = tangent.dot(d);
            b.avoiding = abs(progress) <= 1e-9 ? b.spinDir : progress < 0 ? -1 : 1;
        }
        direction = b.v = tangent * (32 * b.avoiding);
    } else {
        b.avoiding = 0;
        b.v = d / dist * min(32., dist);
    }
    b.course = mod(deg(atan2(direction.x, -direction.y)), 360);
    b.heading = rounded(b.course / turn) % 64;
    b.p = (b.p + b.v).wrapped();
}
inline void launchTracking(Body &b, const Body &target, Random &rng) {
    b.accrue();
    b.heading = int(b.course / turn) % 64;
    if (!target.trackable()) return;
    Vec d = delta(b.p, target.p);
    double goal = rounded(mod(deg(atan2(d.x, -d.y)), 360) / turn) * turn;
    double diff = mod(goal - b.course + 180, 360) - 180;
    int n = min(rounded(abs(diff) / turn), min(b.credits, b.spend));
    if (n) {
        int dir = abs(abs(diff) - 180) < 1.8e-7 ? 2 * rng.pick(2) - 1 : diff > 0 ? 1 : -1;
        b.course = mod(b.course + dir * n * turn, 360);
        b.credits -= n;
        b.spend -= n;
    }
    b.heading = rounded(b.course / turn) % 64;
    b.v = Vec{sin(rad(b.course)), -cos(rad(b.course))} * 32;
}
inline bool fighterStep(Body &b, Body &parent, Body &target, Random &rng) {
    if (b.launchTimer) {
        if (b.avoiding)
            flyFighter(b, b.p + Vec{sin(rad(b.course)), -cos(rad(b.course))} * 1000);
        else
            b.p = (b.p + b.v).wrapped();
        if (!--b.launchTimer) b.returning = !target.trackable();
        --b.ttl;
        return false;
    }
    if (b.weaponTimer) --b.weaponTimer;
    if (rng.uniform() < .2) {
        if (rng.pick(2) == 0)
            b.jitterAngle = !b.jitterAngle;
        else
            b.jitterDistance = !b.jitterDistance;
    }
    b.returning = b.ttl < 125 || !target.trackable();
    Vec destination = b.returning ? parent.p : fighterDestination(b, target);
    flyFighter(b, destination);
    --b.ttl;
    if (b.weaponTimer || !target.trackable() || delta(b.p, target.p).sq() > 176 * 176 + 1e-6) {
        b.offStation = 0;
        return false;
    }
    if (!b.returning && delta(b.p, destination).length() > .5 && b.offStation < 2) {
        ++b.offStation;
        return false;
    }
    b.offStation = 0;
    b.weaponTimer = 8;
    return true;
}
