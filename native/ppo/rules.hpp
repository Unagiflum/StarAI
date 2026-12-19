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
inline void Controller::tail(const ViewObject &o, bool burn) {
    double a = wrap(o.angle + 180);
    point(a);
    if (burn && abs(a) <= 30 && energy >= spec.cost2) a2(true);
}

inline void Controller::umgah(double maxDistance) {
    double a = enemy.angle, d = enemy.r;
    if (foe == Chmmr) {
        point(a);
        boost(false);
        a1(true);
        if (d <= 120) a2(true);
        return;
    }
    bool hopIn = foe == Earthling && (hp > ceil(x[25] * 50 / 4) || x[78] * 50 <= ceil(x[76] * 50 / 4));
    if (energy <= 5)
        mem.refill = true;
    else if (energy >= x[26] * 50)
        mem.refill = false;
    if (energy >= spec.cost2)
        for (int i = 0; i <= count; i++) {
            auto &o = i == count ? enemy : objects[i];
            if (abs(abs(wrap(o.angle)) - 90) <= 45 && imminent(o, .2)) {
                a2(true);
                break;
            }
        }
    for (int i = 0; i < count; i++)
        if (objects[i].r <= 1200) boost(false);
    bool ahead = abs(a) <= 90;
    if (ahead && d <= one.range + 45) {
        if (!hopIn) mem.running = false;
        point(a);
        if (abs(a) <= 40) a1(true);
        return;
    }
    auto avoid = [&]() {
        if (enemy.closing > 0 && d < 2400) {
            double b = side(Avoid, a, 135);
            if (planet.seen && planet.r < 1530 && abs(wrap(b - planet.angle)) < 45) {
                double plus = wrap(planet.angle + 45), minus = wrap(planet.angle - 45);
                b = abs(plus) <= abs(minus) ? plus : minus;
            }
            steer(b);
        }
        point(a);
    };
    if (hopIn && mem.refill) {
        avoid();
        return;
    }
    if (ahead && d <= 400) {
        if (!hopIn) mem.running = false;
        steer(a);
        return;
    }
    if (hopIn) {
        double b = side(Other, wrap(a + 180), deg(asin(80. / max(d, 80.))));
        point(b);
        if (abs(b) <= 10) {
            boost(false);
            a2(true);
        }
        return;
    }
    if ((foe == Ilwrath || foe == Pkunk || foe == Shofixti) && (ahead || d > 1000)) {
        mem.running = false;
        point(a);
        boost(false);
        return;
    }
    double period = spec.wait2 + 1;
    auto clear = [&](double hops) {
        double duration = max(hops, 4.) * period;
        auto miss = [&](Vec p, Vec v) {
            double t = v.sq() > 1e-9 ? std::clamp(-p.dot(v) / v.sq(), 0., duration) : 0;
            return (p + v * t).length();
        };
        for (int i = 0; i < count; i++) {
            auto &o = objects[i];
            if (miss(o.p, o.v) <= 100) continue;
            if (miss(o.p, o.v + velocity + Vec{retroSpeed / period, 0}) <= 100) return false;
        }
        return true;
    };
    Vec p = enemy.p, v = enemy.v + velocity;
    double facing = bearing({x[101], x[100]});
    int sign = abs(facing) >= 60 || abs(facing) < 1 ? 0 : facing > 0 ? -1 : 1;
    if (foe == Druuge) {
        if (x[87] <= 1. / 24 && x[79] * 50 >= hulls[Druuge].cost1 && (x[100] || x[101]) &&
            abs(facing) <= 10 && d <= aimWeapons[Druuge].range)
            v = boosted(v, unit(mod(deg(atan2(x[93], x[94])), 360) - heading) * -1, recoilStep, recoilMax,
                        false);
        p = p + v * (min(ceil(d / retroSpeed), floor(energy)) * period);
        v = {};
    }
    double distance = foe == Druuge ? p.length() : d;
    auto nose = [&]() {
        double offset = deg(asin(min(90., distance) / max(distance, 1e-12)));
        double base = wrap((foe == Druuge ? bearing(p) : a) + 180);
        return !sign ? side(Run, base, offset) : wrap(base + sign * offset);
    };
    if (foe == Druuge && stalled() && !mem.refill && p.x < 0) {
        double b = nose();
        if (abs(b) <= 10 && clear(2)) {
            point(b);
            boost(false);
            a2(true);
            return;
        }
    }
    bool beyond = d > maxDistance && !mem.running;
    if (beyond && !mem.refill) {
        steer(a);
        return;
    }
    if (!beyond) {
        double entry = max(abs(p.y), 90.) / tan(rad(40.)), gain = retroSpeed + v.x * period;
        double hops = p.x >= entry || gain <= 0 ? 0 : ceil((entry - p.x) / gain);
        double b = nose(), lateral = p.y + v.y * hops * period;
        bool far = distance > 1000, aligned = far ? abs(b) <= 10 : p.x < 0 && abs(lateral) <= 160;
        bool go = hops > 0 && aligned;
        if (mem.running)
            go = go && energy >= spec.cost2;
        else
            go = go && energy >= hops * spec.cost2 + 1 &&
                 (far || (abs(lateral) >= 40 && (!sign || lateral * sign >= 0 || abs(lateral) <= 90)));
        mem.running = go && clear(hops);
        if (mem.running) {
            if (far)
                point(b);
            else
                yaw(0);
            boost(false);
            a2(true);
            return;
        }
    }
    if (mem.refill)
        avoid();
    else {
        point(nose());
        boost(false);
    }
}

// Every entry generated from the Python strategies needs a native case.
// Diagnose missing tactics at build time, before the first training job.
#pragma warning(push)
#pragma warning(1 : 4061)
#pragma warning(error : 4061)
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
        if (name == Vux && foe == Thraddash && hp <= .25 * (x[25] * 50) && !x[115]) break;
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
    case Rule::androsynth_blazer: {
        double battery = energy / (x[26] * 50);
        if (foe == Druuge) {
            if (blazer)
                steer(interceptHeading());
            else if (battery >= .8 && d < 2400) {
                a1(false);
                a2(true);
            } else {
                steer(a);
                if (allies) a1(false);
            }
        } else if (blazer) {
            if (battery > .1) steer(foe == Mmrnmrhm || foe == Supox ? a : project(spec.top));
        } else if (d < 1000 && battery >= .5)
            a2(true);
        break;
    }
    case Rule::androsynth_escort_blaze:
        if (!blazer && energy / (x[26] * 50) >= .25 && x[257] && x[262] >= 100. / 300) a2(true);
        break;
    case Rule::androsynth_return:
        if (blazer) {
            if (mem.phase == 2)
                steer(interceptHeading());
            else
                mem.phase = 1;
        } else if (mem.phase) {
            mem.phase = 2;
            if (energy >= 6 + d / 240) a2(true);
        }
        break;
    case Rule::androsynth_chmmr:
        if (!satellites()) break;
        [[fallthrough]];
    case Rule::androsynth_saved_ram:
        if (blazer)
            steer(project(spec.top));
        else {
            point(a);
            if ((r == Rule::androsynth_saved_ram || d <= 800) && energy >= .9 * (x[26] * 50)) a2(true);
        }
        point(a);
        a1(false);
        a2(false);
        break;
    case Rule::chenjesu_dogi:
        if (energy >= spec.cost2 && rounded(x[74] * 4) < 4) a2(true);
        break;
    case Rule::chenjesu_crystal:
        point(aimError());
        if (held1)
            a1(keepShot());
        else if (pointing())
            a1(true);
        break;
    case Rule::kohr_ah_pursuit:
        if (hp > .3 * (x[25] * 50) && hp <= .95 * (x[25] * 50)) {
            if (!inRange(2)) a2(false);
            if (d < 1400) {
                double angle = side(Other, a, 80);
                if (heldShot()) steer(angle, abs(angle) < 45);
            } else
                steer(aim(), abs(aim()) < 55);
        }
        break;
    case Rule::kohr_ah_gas:
        if (inRange(2)) a2(true);
        for (int i = 0; i < count; i++)
            if (!inactive(objects[i]) && objects[i].r <= two.range) a2(true);
        break;
    case Rule::kohr_ah_saw:
        point(aimError());
        if (heldShot())
            a1(keepShot());
        else if (pointing())
            a1(!held1);
        break;
    case Rule::face_opponent:
        point(a);
        break;
    case Rule::mmrnmrhm_forms:
        if (!ywing != (d <= aimWeapons[Mmrnmrhm].range)) a2(!held2);
        break;
    case Rule::mmrnmrhm_attack:
        if (ywing)
            a1(true);
        else if (d <= one.range) {
            a1(true);
            steer(a);
        }
        break;
    case Rule::melnorme_charge:
        chargeShot();
        break;
    case Rule::melnorme_aim:
        if (inRange()) point(aimError());
        break;
    case Rule::melnorme_precise_release:
        if (energy < spec.cost2) chargeShot();
        if (inRange()) point(aimError());
        if (inRange(2) && pointing(2)) a2(true);
        if (energy >= spec.cost2) {
            if (!held1 || a2)
                chargeShot();
            else {
                double offset = yaw * turn * (yaw == held ? steps : min(1, steps));
                a1(!(inRange() && abs(wrap(aim() - offset)) <= 3.5));
            }
        }
        break;
    case Rule::shofixti_glory:
        if (inRange(2) && (fatal() || (foe != Shofixti && !x[116] &&
                                       d + max(0., -enemy.closing) * 2 + 10 <= killDistance(x[78] * 50))))
            a2(!held2);
        break;
    case Rule::orz_marines:
    case Rule::orz_marines_uncounted: {
        int out = rounded((x[70] + x[71]) * 8);
        if (r == Rule::orz_marines_uncounted)
            for (int i = 0; i < 5; i++)
                if (x[426 + 13 * i] && x[650 + i]) --out;
        if (out < 2 && hp > 2 && foe != Thraddash && satellites() <= 1) {
            a1(true);
            a2(true);
        }
        break;
    }
    case Rule::orz_turret: {
        double distance = 0;
        double heading = satelliteShot(1, &distance);
        bool sat = std::isfinite(heading);
        if (!sat) heading = aim();
        double tol = sat ? max(turn * .5, deg(atan2(20., max(1., distance)))) : tolerance(1);
        bool on;
        if (!yaw.set || foe == Chenjesu || foe == KohrAh)
            on = aimGun(1, heading, tol);
        else {
            on = abs(error(1, heading)) <= max(tol, 11.25);
            if (!on) turnTurret(heading);
        }
        if (on && (sat || inRange())) a1(true);
        break;
    }
    case Rule::mycon_crossing:
        if (foe == Yehat && x[84] * 200 > spec.top && energy >= 2 * spec.cost1 && hp >= 12)
            crossing(400, 35);
        break;
    case Rule::mycon_follow_up: {
        if (foe != Yehat) break;
        if (energy >= 2 * spec.cost1) {
            mem.reserve = true;
            break;
        }
        if (!mem.reserve || x[64] || x[84] * 200 <= spec.top) break;
        bool wide = x[621] > 0 && x[78] < x[76] && (hp <= 9 || x[78] * 50 > 5);
        if (wide && !ready1) mem.fired = true;
        if (energy < spec.cost1 - 4) break;
        if (hp >= 12 && d > 1300)
            a1(false);
        else
            crossing(525, wide && mem.fired ? 90 : 35);
        break;
    }
    case Rule::mycon_regenerate:
        if (hp < x[25] * 50 - myconGain && energy >= spec.cost2) a2(true);
        break;
    case Rule::mycon_save_regenerate_out_of_reach:
    case Rule::mycon_save_regenerate_out_of_reach_below_12: {
        double deficit = x[25] * 50 - hp;
        bool hold = r == Rule::mycon_save_regenerate_out_of_reach ? deficit >= 4 : hp < 12;
        if (deficit >= myconGain && energy >= spec.cost2) {
            a1(false);
            a2(true);
        } else if (hold && !inRange())
            a1(false);
        break;
    }
    case Rule::mycon_retreat_regenerate:
    case Rule::mycon_retreat_regenerate_firing:
    case Rule::mycon_retreat_regenerate_below_8: {
        if (x[25] * 50 - hp < myconGain || (r == Rule::mycon_retreat_regenerate_below_8 && hp >= 8)) {
            mem.regen.running = false;
            break;
        }
        if (energy >= spec.cost2) {
            a1(false);
            a2(true);
        } else if (!(r == Rule::mycon_retreat_regenerate_firing && inRange()))
            a1(false);
        movement = true;
        double near = enemyReach() + 195;
        keepRange(mem.regen, Run, near, near + 200, plan.offset);
        if (!mem.regen.running) whip();
        break;
    }
    case Rule::gravity_whip_when_slow:
        if (speed < spec.top) whip();
        break;
    case Rule::mycon_plasmoid:
        point(aimError());
        if (velocity.x <= spec.top || (speed > 1e-6 && abs(travel) > 90)) a1(true);
        break;
    case Rule::ilwrath_flame_cloak:
        if (d <= 300 && (!x[56] || pointing(1, deg(atan2(60., max(1., d)))))) a1(true);
        if (x[56] && !x[67] && d > 300 + max(0., enemy.closing) * (cloakFrames + 1) &&
            energy >= spec.cost2 + 4)
            a2(!held2);
        break;
    case Rule::ilwrath_hang_back:
        if (d > 300 && enemy.closing <= 0 && x[84] * 200 > spec.top) {
            boost(false);
            point(a);
        }
        break;
    case Rule::ilwrath_follow:
        if (d <= 300) {
            if (enemy.closing < 0 && pointing(1, deg(atan2(60., max(1., d))))) steer(a);
            point(aimError());
        }
        break;
    case Rule::supox_slides: {
        double sd = 0, sat = satelliteShot(1, &sd);
        double e = aimError(), se = error(1, sat);
        if (yaw.set)
            a2(false);
        else {
            auto &b =
                plan.satelliteBand.present && foe == Chmmr && rounded(x[124] * 3) > plan.satelliteLimit
                    ? plan.satelliteBand
                    : plan.band;
            double near = b.present ? b.near : 600, far = b.present ? (b.far < 0 ? INFINITY : b.far) : 900;
            double margin = b.present ? b.margin : 150, width = b.present ? b.width : 150;
            double outside = enemyReach() + 45 + margin,
                   cap = b.present ? (b.cap < 0 ? INFINITY : one.range * b.cap) : one.range * .95;
            if (margin >= 0 && near < outside && outside <= cap - width) {
                near = outside;
                far = max(far, min(cap, near + width));
            }
            double facing = bearing({x[101], x[100]});
            bool faced = (x[101] || x[100]) && abs(facing) <= 20;
            const ViewObject *dodge = nullptr;
            for (int i = 0; i < count; i++) {
                auto &o = objects[i];
                if (!inactive(o) && imminent(o, .5) && (!dodge || o.r < dodge->r)) dodge = &o;
            }
            if (x[113] && imminent(enemy, .5) && (!dodge || d < dodge->r)) dodge = &enemy;
            if (dodge) {
                double t = dodge->v.sq() <= 1e-9 ? 0 : max(0., -dodge->p.dot(dodge->v) / dodge->v.sq());
                a2(true);
                yaw(dodge->p.y + dodge->v.y * t >= 0 ? -1 : 1);
                boost(d < near);
            } else if (std::isfinite(sat) && near <= d && d <= far && !faced) {
                a2(false);
                point(se);
                boost(false);
            } else if (abs(e) > 6 || d > far) {
                a2(false);
                point(e);
                boost(d > far && abs(e) <= 45 && helps(0));
            } else if (d < near || faced) {
                if (faced && abs(facing) >= 1) mem.lateral = facing > 0 ? -1 : 1;
                a2(true);
                yaw(faced ? mem.lateral : 0);
                boost(d < near);
            } else {
                a2(false);
                point(e);
                boost(false);
            }
        }
        if ((inRange() && abs(e) <= max(turn * .5, deg(atan2(45., max(1., d))))) ||
            (std::isfinite(se) && abs(se) <= max(turn * .5, deg(atan2(20., max(1., sd))))))
            a1(true);
        break;
    }
    case Rule::thraddash_dodge_burn:
        for (int i = 0; i < count; i++)
            if (abs(objects[i].angle) >= 45 && imminent(objects[i], .5)) {
                a2(true);
                break;
            }
        break;
    case Rule::thraddash_trail: {
        bool slow = hulls[foe].turnWait >= 3;
        double range = max(slow ? 500. : 700., min(enemyReach() + 145, 900.));
        bool closing = enemy.closing > 0;
        if (closing && (d <= range || (!slow && d <= 900 && d / (enemy.closing * 24) <= 1.5)))
            mem.escaping = true;
        else if (!closing || d > 900)
            mem.escaping = false;
        const ViewObject *chaser = nullptr;
        for (bool other : {true, false}) {
            if (!other && !weapons[2 * (x[114] ? int(Bolt) : foe)].tracking) break;
            for (int i = 0; i < count; i++) {
                auto &o = objects[i];
                if (o.secondary() == other && !o.home && o.closing > 0 && o.r <= 700 &&
                    (!chaser || o.r < chaser->r))
                    chaser = &o;
            }
        }
        if (mem.escaping && (!chaser || d < chaser->r)) chaser = &enemy;
        if (chaser) {
            tail(*chaser, chaser == &enemy || chaser->r <= 350);
            a1(false);
            movement = true;
        } else if (d > 2000 && energy >= 14) {
            double b = side(BandFar, a, 45, enemy.lateral);
            steer(b);
            if (abs(b) <= 15 && speed < 60) a2(true);
        }
        break;
    }
    case Rule::thraddash_chmmr: {
        double reach = closingReach(mem.torch, frames(wrap(a + 180)) / 24. + .5);
        if (enemy.closing > 0 && reach <= 900)
            mem.escaping = true;
        else if (d > 1300 || (enemy.closing < 0 && reach > 1000))
            mem.escaping = false;
        if (mem.escaping) {
            tail(enemy, true);
            break;
        }
        if (d > 1450)
            steer(side(Other, a, 45, enemy.lateral), enemy.closing < 15);
        else if (d < 1000)
            steer(side(Orbit, a, 110));
        double b = satelliteShot();
        bool on = false;
        if (std::isfinite(b))
            on = aimGun(1, b);
        else
            point(aimError());
        if ((on || (pointing() && inRange())) && energy - spec.cost1 >= 8) a1(true);
        break;
    }
    case Rule::vux_rules: {
        bool disabled = x[84] * 200 < spec.top && x[82] * 24 >= 3;
        double tol = deg(atan2(45., max(1., d)));
        bool reach = d <= one.range + 45;
        if (reach && abs(a) <= tol && fireGate(d, a, plan.first.kind ? plan.first.share : 1)) a1(true);
        bool screened = false, nearby = false;
        for (int i = 0; i < count; i++) {
            auto &o = objects[i];
            if (!satellite(o)) continue;
            screened = true;
            if (o.r <= satelliteRange) nearby = true;
            Vec pos = satelliteAt(o, 1);
            if (pos.x > 0 && pos.x <= one.range + 20 && abs(pos.y) <= 20) a1(true);
        }
        if (reach && abs(a) <= tol + 6 && energy >= 4) {
            point(a);
            boost(false);
        }
        if (!disabled && (!screened || nearby) && inRange(2) &&
            (energy - spec.cost2 >= 20 || d > one.range + 245))
            a2(true);
        if (disabled) {
            double facing = bearing({x[101], x[100]});
            if (d <= 300) {
                point(a);
                boost(false);
            } else if ((!x[100] && !x[101]) || abs(facing) >= 60)
                steer(a);
            else
                steer(wrap(a + (facing > 0 ? -60 : 60)));
        } else {
            double along = velocity.dot(unit(a));
            if (along <= -.8 * spec.top)
                mem.retreat = false;
            else if (along > -.8 * spec.top * .5)
                mem.retreat = true;
            if (d > two.range) {
                point(a);
                boost(along < 0 && abs(a) <= 45);
            } else if (mem.retreat)
                steer(wrap(a + 180), abs(wrap(a + 180)) <= 90);
            else {
                point(a);
                boost(false);
            }
        }
        break;
    }
    case Rule::umgah_hop_from_shots:
        if (energy >= spec.cost2)
            for (int i = 0; i < count; i++) {
                if (abs(wrap(objects[i].angle)) <= 40 && imminent(objects[i], .3)) {
                    yaw(0);
                    boost(false);
                    a2(true);
                    break;
                }
            }
        break;
    case Rule::umgah_hop_off_hull:
        if (energy >= spec.cost2 && abs(a) <= 90 && d <= 120 && enemy.closing > 0) {
            yaw(0);
            boost(false);
            a2(true);
        }
        break;
    case Rule::umgah_rules:
        umgah(INFINITY);
        break;
    case Rule::umgah_close_in_800:
        umgah(800);
        break;
    case Rule::umgah_close_in_1000:
        umgah(1000);
        break;
    default:
        throw std::logic_error("Unsupported Coded rule");
    }
}
#pragma warning(pop)
} // namespace coded
