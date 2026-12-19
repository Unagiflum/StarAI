#pragma once
#include "evade.hpp"

namespace coded {
inline void Controller::resume() {
    if (!stalled()) return;
    if (name == Arilou) {
        bool torch = foe == Thraddash;
        if (quiet > (torch ? 3 : 5) * 24 && energy >= (torch ? 5 : 6) && enemy.r > (torch ? 500 : 550) &&
            enemy.closing < (torch ? 30 : 15))
            a2(true);
    }
    if (yaw.set || name == Umgah) return;
    if (name == Melnorme) {
        if (!inRange())
            movement = steer(interceptHeading());
        else if (enemy.r > 900)
            point(aimError());
        return;
    }
    if (enemy.r <= (name == Ilwrath ? 300 : one.range) || x[113]) return;
    if (name == Chmmr) {
        movement = steer(enemy.angle);
        return;
    }
    if (name == Ilwrath) {
        if (foe != Thraddash && quiet >= 168)
            movement = steer(enemy.angle);
        else if (planet.seen && planet.r > 1020 && speed <= spec.top + 2 && quiet < 240)
            movement = steer(side(Swing, planet.angle, 12));
        else
            movement = steer(bearing(enemy.p + (enemy.v + velocity) * min(30., enemy.r / spec.top)));
        return;
    }
    double a = interceptHeading(enemy.angle);
    movement = steer(a, abs(a) <= 90);
}

inline Vec Controller::burn(double ticks) const {
    Vec v = enemy.v + velocity;
    if (ticks < 2 || !x[108] || x[95] >= 1.15 * x[84]) return v;
    double a = mod(deg(atan2(x[93], x[94])), 360) - heading + 9 * (x[110] - x[109]);
    auto &h = x[113] ? blazerStats : x[114] ? ywingStats : hulls[foe];
    return boosted(v, unit(a), h.acceleration * min(3., ticks / 2 / (1 + h.thrustWait)), x[84] * 200,
                   false);
}
inline bool Controller::worth(const ViewObject &o) const {
    if (o.secondary()) {
        if (foe == Orz && !std::isfinite(o.delay) && !o.home) return false;
        if (foe == Chmmr) return true;
    }
    if (foe >= 0) {
        if (!tracking[2 * (x[114] ? int(Bolt) : foe) + int(o.secondary())].vulnerable) return false;
        if (!o.secondary() && foe == Mycon) return true;
    }
    if (o.hp <= two.damage) return true;
    double last = (ceil(o.hp / two.damage) - 1) * (spec.wait2 + 1);
    if (o.expires && last >= o.life) return false;
    if (o.closing > 0 && last * o.closing >= o.r - 45) return false;
    return (o.p + o.v * last).length() <= two.range;
}
inline void Controller::rule(Rule r) {
    const double d = enemy.r, a = enemy.angle;
    switch (r) {
    case Rule::earthling_point_defense:
        if (d <= two.range && x[107]) a2(true);
        for (int i = 0; i < count; i++) {
            auto &o = objects[i];
            if (o.r <= two.range && (o.closing > 0 || o.r <= two.range * .5) && worth(o)) {
                a2(true);
                break;
            }
        }
        break;
    case Rule::earthling_nuke:
        if (foe == Androsynth && x[113]) {
            if (d <= 400) {
                steer(side(Other, a, 110));
                break;
            }
            if (enemy.closing > 0 && (!ready1 || energy < spec.cost1)) steer(side(Other, a, 110));
        }
        if (energy >= spec.cost1 + (a2 && !ready(2) ? spec.cost2 : 0) && ready1 && d >= 400 && inRange() &&
            velocity.x < 30) {
            point(aimError());
            boost(false);
            if (pointing(1, 30)) a1(true);
        }
        break;
    case Rule::earthling_whip:
        if (planet.seen && planet.r > 1020 && speed < spec.top && abs(wrap(planet.angle - a)) >= 120 &&
            assist) {
            double b = wrap(planet.angle + 45), other = wrap(planet.angle - 45);
            if (steer(abs(wrap(b - a)) >= abs(wrap(other - a)) ? b : other)) seeking = true;
        }
        break;
    case Rule::shield_glory:
        if (!(name == Yehat && shield && mem.age < shieldLife) &&
            d <= max(gloryRange / 2, killDistance(hp) + 10) + max(0., enemy.closing))
            a2(true);
        break;
    case Rule::utwig_chmmr: {
        if (needShield(.2, true)) a2(true);
        bool high = x[79] / x[77] >= .7;
        if (!high) mem.band.running = false;
        if (high || d > 1050) {
            keepRange(mem.band, BandRun, 650, 850, 180);
            if (!mem.band.running && d > 1050)
                steer(side(BandFar, a, 45, enemy.lateral), enemy.closing < 15);
        }
        if (d <= aimWeapons[Chmmr].range + 50 &&
            ((high && mem.band.running) || rounded(x[79] * 50) >= hulls[Chmmr].cost1))
            a2(true);
        point(aimError());
        if (!a2 && inRange() && pointing()) a1(true);
        break;
    }
    case Rule::yehat_range_intercept:
        if (foe != Mycon) break;
        [[fallthrough]];
    case Rule::vux_intercept: {
        coast = true;
        double b = aim(), limit = 55;
        if (d > one.range) {
            Vec v = burn(12);
            double s = max(double(spec.top), speed), radius = .8 * one.range;
            double t = root(v.sq() - s * s, 2 * (enemy.p.dot(v) - s * radius), d * d - radius * radius);
            if (t > 70) t = 30;
            b = bearing(enemy.p + v * t - velocity * min(10., .65 * t));
            limit = 85;
        }
        movement = steer(b, abs(b) <= limit);
        break;
    }
    case Rule::chmmr_lead: {
        double b = aim(), limit = 64;
        if (d > 1.07 * one.range) {
            double t = std::clamp((d - .6 * one.range) / spec.top, 2., 32.);
            b = bearing(enemy.p + burn(t) * t - velocity * min(8., .7 * t));
            limit = 85;
        }
        movement = steer(b, abs(b) <= limit);
        break;
    }
    case Rule::chmmr_tractor:
        if (!x[107] || energy / (x[26] * 50) < .3 || foe == Arilou || foe == Slylandro || x[113]) break;
        if (d <= one.range + 100) {
            if (enemy.closing < 0 && d * d - 272 * enemy.p.x > 0) a2(true);
        } else if ((foe == Thraddash && x[79] * 50 < 5) ? d < 2000 : d <= 1500)
            a2(true);
        break;
    case Rule::spathi_escort_fire:
        if (rounded(x[124] * 3) > plan.satelliteLimit) {
            a2(false);
            if (d < 1510) {
                double b = satelliteShot();
                bool on = false;
                if (std::isfinite(b))
                    on = aimGun(1, b);
                else
                    point(aimError());
                if (on || (pointing() && inRange())) a1(true);
            }
        }
        break;
    case Rule::spathi_return_to_gun_range:
        if (inRange())
            mem.outside = 0;
        else if (++mem.outside >= 48 && !yaw.set && energy >= spec.cost1)
            steer(aim(), abs(wrap(aim())) <= 60);
        break;
    case Rule::arilou_chmmr: {
        bool found = false, blocked = false;
        for (int i = 0; i < count; i++)
            if (satellite(objects[i])) {
                found = true;
                Vec pos = satelliteAt(objects[i], 1), dir = unit(a);
                double along = pos.dot(dir);
                if (along > 0 && along <= one.range + 15 && abs(pos.dot(rightOf(dir))) <= 20)
                    blocked = true;
            }
        if (found) {
            double away = wrap(a + 180);
            if (d - max(0., enemy.closing) * (frames(away) / 24. * 24) > 700)
                steer(a);
            else
                steer(away, d < 650);
            a1(blocked && energy >= spec.cost1 + spec.cost2);
        }
        break;
    }
    case Rule::collect_crew_pods:
    case Rule::collect_near_crew_pods:
        if (hp < x[25] * 50) {
            double best = INFINITY, b = NAN;
            for (int i = 0; i < 5 && x[556 + 13 * i]; i++) {
                ViewObject pod(x + 556 + 13 * i);
                if (r == Rule::collect_near_crew_pods && pod.r >= (pod.p - enemy.p).length()) continue;
                if (pod.r < best) {
                    b = pod.angle;
                    best = pod.r;
                }
            }
            steer(b);
        }
        break;
    case Rule::kzer_za_fighters:
        if (foe == Earthling || foe == Thraddash) break;
        [[fallthrough]];
    case Rule::kzer_za_fighters_always:
        if (rounded(x[72] * 25) < 8 && !(foe == Chmmr && x[124]) && hp > 8) a2(true);
        break;
    case Rule::pkunk_insult:
        a2(true);
        break;
    case Rule::slylandro_harvest:
        a2(true);
        if (energy / (x[26] * 50) <= .1 && x[491]) steer(ViewObject(x + 491).angle);
        break;
    case Rule::syreen_song:
        if (song() && energy >= spec.cost2 && d <= 300) a2(true);
        break;
    case Rule::druuge_crew_battery:
        if (energy < spec.cost1) a2(true);
        break;
    case Rule::druuge_recoil_escape:
        if (foe != KzerZa && foe != Chenjesu && foe != Vux) break;
        [[fallthrough]];
    case Rule::druuge_recoil_escape_close:
    case Rule::druuge_recoil_escape_any: {
        bool closing = false, front = true;
        for (int i = 0; i < count; i++) {
            auto &o = objects[i];
            if (o.secondary() && o.r < 500 && !inactive(o)) {
                closing |= o.closing > 0;
                front &= abs(o.angle) <= 90;
            }
        }
        if (r == Rule::druuge_recoil_escape_close && d < 300) {
            closing |= enemy.closing > 0;
            front &= abs(a) <= 90;
        }
        if (closing && front) a1(true);
        break;
    }
    case Rule::zoq_fot_pik_tongue:
        if (energy >= spec.cost2 && d <= two.range + 45) {
            point(aimError(2));
            if (pointing(2, deg(atan2(tongueWidth * .5 + 45, max(1., d))))) a2(true);
        }
        break;
    case Rule::zoq_fot_pik_lunge:
        if (energy >= spec.cost2 && x[107] && foe != Slylandro &&
            !(x[84] * 200 > spec.top && enemy.closing < 0) && interceptSeconds(two.range + 45) <= 1)
            steer(a);
        break;
    default:
        throw std::logic_error("Unsupported Coded rule");
    }
}
} // namespace coded
