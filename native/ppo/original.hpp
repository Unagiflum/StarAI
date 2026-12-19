#pragma once
#include "intercept.hpp"

// From training/original/cyborg.py and ships.py, the StarAI adaptation of
// UQM's Awesome pilot (Toys for Bob, GPL-2.0-or-later). Only the observation
// and its own stream of draws are available to the pilot.
struct OriginalMemory {
    int shieldAge = 0, sawTicks = 0, burst = 10000;
};
struct Original : View {
    enum Move { Pursue, Entice, Avoid };
    struct Concern {
        const ViewObject *obj = nullptr;
        Move move = Pursue;
        double ticks = INFINITY;
        double facing = 0;
        explicit operator bool() const { return obj != nullptr; }
    };
    struct Status {
        double hp, maximum, energy, capacity, top, speed, turret;
        bool tracked, blazer, ywing, instant;
        int mi;
        explicit Status(const double *s)
            : hp(s[2] * 50), maximum(s[0] * 50), energy(s[3] * 50), capacity(s[1] * 50), top(s[8] * 200),
              speed(s[19] * 200), turret(bearing({s[44], s[43]})), tracked(s[31] > .5), blazer(s[37] > .5),
              ywing(s[38] > .5), instant(abs(s[9] * 10 - top) <= 1e-5) {
            int wait = rounded(s[6] * 24 + s[4] * 24);
            mi = rounded(top * s[9] * 10) / (wait ? wait : 2);
        }
        double range(int kind) const {
            if (ywing) return 3999;
            if (kind == Mycon && hp < maximum) return aimWeapons[Mycon].speed * shots[Plasma - Bolt].life;
            return kind >= 0 ? preferred[kind] : 0;
        }
    };
    static bool seeks(int k) {
        return k == Androsynth || k == Chenjesu || k == Earthling || k == Mycon || k == Slylandro;
    }
    int name, foe = -1;
    Status me, other;
    Random &rng;
    OriginalMemory &memory;
    bool immediate, seeking, defense, fast, full, over, primaryReady, specialReady, combinedReady;
    double reach, enemyReach, travel, enemyTravel = 0, facing;
    int ticks = 10000;
    ViewObject pods, objects[16];
    int count = 0;
    Concern ship, crew, gravity, weapon;

    Original(const double *input, int kind, Random &stream, OriginalMemory &state)
        : View(input), name(kind), me(x + 25), other(x + 76), rng(stream), memory(state), pods(x + 556) {
        for (int k = 0; k < Bolt; k++)
            if (x[type_index[k]] > .5) {
                foe = k;
                break;
            }
        reach = me.range(name);
        enemyReach = other.range(foe);
        immediate = (foe == Arilou || foe == Chmmr || foe == Mmrnmrhm || foe == Umgah || foe == Vux) &&
                    !other.ywing;
        seeking = seeks(foe) || other.ywing;
        defense = foe == Earthling || foe == Chmmr || foe == Utwig;
        fast = me.instant && me.mi >= 45;
        full = speed >= me.top - 1e-5;
        over = speed > me.top + 1e-5;
        travel = bearing(velocity);
        primaryReady = rounded(x[36] * 24) <= 1;
        specialReady = rounded(x[38] * 24) <= (name == Utwig ? 0 : 1);
        combinedReady = rounded(x[40] * 24) <= 1;
        facing = wrap(mod(deg(atan2(x[93], x[94])), 360) - heading);
        if (enemy.seen) {
            ticks = enemy.turns();
            enemyTravel = bearing(enemy.v + velocity);
            bool chase = reach < 4000 && (reach <= 200 || (enemyReach >= 4000 && seeking) ||
                                          (me.top < other.top && reach < enemyReach));
            ship = {&enemy, chase ? Pursue : Entice, double(ticks), facing};
            if (immediate && prediction::canHit(foe, other.ywing, facing, enemy.p * -1, enemy.v * -1,
                                                velocity + enemy.v, shotReach[name]))
                weapon = {&enemy, Avoid, 1, facing};
        }
        for (int k = 0; k < 16; k++)
            if (x[153 + k * 13]) {
                auto &o = objects[count++];
                o = ViewObject(x + 153 + k * 13);
                o.slot = k;
                if (o.secondary()) {
                    o.home = x[642 + k - 8] > .5;
                    if (x[634 + k - 8] > 0) o.delay = max(0., x[634 + k - 8] - 1. / 24);
                }
                if (prediction::tracked(o, foe)) consider(o);
            }
        if (pods.seen && ticks > 8) crew = {&pods, Pursue, double(pods.turns()), 0};
        if (planet.seen) {
            int limit = fast ? 16 : me.mi <= 45 ? 48 : 32;
            double t = planet.contact(hulls[name].planetReach + 120, limit);
            if (t <= limit || x[623] > 0)
                gravity = {&planet, fast ? Avoid : Entice, min(t, double(limit)), planet.angle + 180};
        }
    }
    void consider(const ViewObject &o) {
        if (weapon.ticks == 1) return;
        double t;
        Move mode;
        if (prediction::homing(o, foe, other.ywing) || (!o.secondary() && seeking)) {
            t = o.turns();
            mode = Entice;
            if (t > (fast || me.mi <= 45 ? 16 : 8) || (o.closing < 0 && t > 1)) return;
        } else {
            t = o.contact(shotReach[name] + prediction::threatRadius(o, foe) + 160,
                          prediction::life(o, foe));
            if (!std::isfinite(t)) return;
            mode = Avoid;
        }
        if (t > weapon.ticks || (t == weapon.ticks && mode != Avoid)) return;
        weapon = {&o, mode, t, bearing(o.v + velocity)};
    }
    double rotation() const { return turning * (turning == held ? steps : min(1, steps)) * turn; }
    bool hit(const ViewObject *o, double margin = 0, bool second = false) const {
        if (!o) return false;
        double radius = o == &enemy ? (foe < 0 ? 60 : shotReach[foe]) : 10;
        if (o == &enemy && !other.tracked) margin += 160;
        return prediction::canHit(name, me.ywing, rotation() + me.turret, o->p, o->v, velocity,
                                  radius + margin, second);
    }
    int choice() { return rng.pick(2) ? 1 : -1; }
    void steer(double a, bool accelerate = true) {
        double error = wrap(a);
        if (abs(error) == 180 && steps) error *= choice();
        turning = steerTurn(error, held, steps);
        bool coast = full && near(a, travel, turn * .5) && !x[625] && !me.instant;
        thrust = accelerate && !coast && near(a, rotation(), over ? 90 : turn * .5);
    }
    bool exposed(double away, double tolerance) const {
        if (!other.speed || foe == Arilou || foe == Slylandro || name == Druuge) return false;
        auto arc = [&](double a) {
            return near(away, facing + a) && near(enemyTravel + 180, facing + a, tolerance);
        };
        return arc(0) || (foe == Pkunk && (arc(-90) || arc(90))) || (foe == Spathi && arc(180));
    }
    void move(const Concern &c) {
        auto &o = *c.obj;
        double toward = o.after(c.ticks, heading), away = wrap(toward + 180);
        if (c.move == Avoid) {
            double side = wrap(away - c.facing);
            if (abs(side) < turn * .5) {
                side = wrap(-c.facing);
                if (side == 0 || side == 180) side = choice();
            }
            steer(c.facing + (side > 0 ? 67.5 : -67.5));
        } else if (c.move == Pursue) {
            if (c.obj == &enemy &&
                ((me.mi >= 150 && reach > 200) ||
                 (ticks >= 24 && (me.top * 2 / 3 < other.top || other.speed > other.top)))) {
                bool following = near(enemyTravel, travel) && ((full && !over) || foe == Spathi);
                if ((me.mi >= 45 && exposed(away, 67.5)) ||
                    (other.speed && ticks >= 24 && near(toward, enemyTravel) &&
                     (following || near(away, 0))))
                    toward = away;
            }
            steer(toward, c.obj == &enemy || c.obj == &pods);
        } else if (&c == &gravity) {
            if (abs(toward) > 90)
                steer(toward, me.instant);
            else if (abs(toward) > 45 && !me.instant)
                steer(near(0, travel, 90) ? 0 : travel);
            else if (near(toward, 0, turn * .5) && !near(toward, travel, 3))
                steer(travel, false);
            else
                steer(away, me.instant);
        } else {
            double t = o.contact(.75 * reach, 10);
            if (c.obj == &enemy && exposed(away, 45) && reach < 4000 && ticks <= 32)
                steer(away);
            else if (c.obj == &enemy && ticks <= 8 && me.top <= other.top)
                steer(toward);
            else if (!full && o.contact(400, 40) <= 40)
                steer(near(toward, 0) || !near(away, c.facing) ? away : 0);
            else if (t > 10)
                steer(toward);
            else if (!me.instant && full && (near(away, travel, 56.25) || o.contact(400, 30) > 30))
                steer(toward, false);
            else if (t == 1 || !me.instant) {
                steer(away);
                thrust |= near(toward, travel, 56.25);
            } else
                steer(toward);
        }
    }
    void standard() {
        bool react =
            weapon && (me.mi >= 45 || weapon.move == Pursue || (foe == Orz && weapon.obj->secondary()));
        if (gravity)
            move(gravity);
        else if (react)
            move(weapon);
        else if (crew)
            move(crew);
        else if (ship)
            move(ship);
        if (!seeks(name) && !me.ywing && primaryReady)
            fire = (weapon.move != Avoid && hit(weapon.obj)) || hit(ship.obj);
    }
    void counter() {
        if (weapon && weapon.move == Entice)
            weapon.move = weapon.obj->expires && !weapon.obj->secondary() ? Avoid : Pursue;
    }
    bool soon(const ViewObject &o, int limit = 2) const {
        return prediction::soon(o, foe, shotReach[name], velocity, limit);
    }
    bool shieldThreat() const {
        if (planet.seen && planet.contact(hulls[name].planetReach + 4, 2) <= 2) return true;
        if (ship && other.blazer && enemy.contact(shotReach[name] + 35, 2) <= 2) return true;
        if (weapon.obj == &enemy) return true;
        for (int i = 0; i < count; i++) {
            auto &o = objects[i];
            if (o.secondary() && o.delay * 24 <= 2) {
                if (foe == Orz && !o.home && soon(o)) return true;
                if (foe == KzerZa || (foe == Chmmr && o.r <= satelliteRange)) return true;
            }
            if (o.damage > 0 && prediction::tracked(o, foe) && soon(o)) return true;
        }
        return false;
    }
    bool holdShot(bool crystal) const {
        if (!ship) return false;
        for (int i = 0; i < 5; i++) {
            ViewObject o(x + 361 + 13 * i);
            if (!o.seen || (o.v + velocity).length() < aimWeapons[name].speed * .75) continue;
            double limit = crystal ? o.life : 64 - memory.sawTicks;
            double t = prediction::pass(o, enemy, 320, limit);
            if (std::isfinite(t) && (!crystal || t > 1 ||
                                     std::isfinite(prediction::pass(o, enemy, shotReach[foe] + 15, limit))))
                return true;
        }
        return false;
    }
    int decide();
};

inline int Original::decide() {
    auto &stats = hulls[name];
    bool well = planet.seen && planet.r < 1020;
    bool held1 = x[60] > .5, held2 = x[61] > .5;
    bool reserve = me.energy >= stats.cost1 + stats.cost2;
    switch (name) {
    case Earthling:
        special = specialReady && (ticks <= 4 || weapon.ticks <= 2);
        weapon = {};
        standard();
        fire = ship && primaryReady && (!turning || ticks <= 12);
        break;
    case Spathi:
        standard();
        if (ticks <= 24 && specialReady) {
            double rear = enemy.angle + 180;
            special = near(rear, rotation(), 90) && (ticks <= 8 || near(rear, enemyTravel, 90)) &&
                      (!(over || well) || near(rear, travel, 90));
        }
        break;
    case Orz: {
        standard();
        if (!ship) break;
        if (ship.move == Entice && ticks < 24 && full && !thrust && !near(travel, enemy.angle, 67.5))
            turning = 0;
        int marines = rounded((x[70] + x[71]) * 8);
        if (!fire && combinedReady && me.hp > max(1., me.maximum / 4) && other.tracked && !defense &&
            marines < marinesLimit && (other.mi < 25 || ticks <= 12 || marines < 2)) {
            special = fire = true;
            turning = 0;
        } else if (!turning && !fire && specialReady) {
            double d = wrap(enemy.angle - me.turret);
            if (abs(d) > 11.25) {
                turning = abs(d) == 180 ? choice() : d > 0 ? 1 : -1;
                special = true;
            }
        }
        break;
    }
    case Yehat:
    case Utwig: {
        bool utwig = name == Utwig;
        bool shield = x[65] > .5;
        if (!utwig && shield)
            memory.shieldAge = rounded(x[38] * 24) == stats.wait2 ? 1 : memory.shieldAge + 1;
        else
            memory.shieldAge = 0;
        double energy = std::nearbyint((me.energy + (utwig ? x[661] * 50 : 0)) * 1e5) / 1e5;
        bool paid = shield && (utwig ? x[38] > 0 : memory.shieldAge < shieldLife);
        if (energy >= stats.cost2 || paid) {
            if (ship && !immediate) ship.move = Pursue;
            if (paid)
                special = utwig;
            else if (specialReady && shieldThreat())
                special = (rng.next() >> 30) != 0;
            if (weapon && weapon.obj->secondary() && foe == Orz)
                weapon.move = Pursue;
            else
                weapon = {};
        }
        standard();
        if (special && (utwig || energy < stats.cost1 + stats.cost2)) fire = false;
        break;
    }
    case Arilou:
        ship.move = Entice;
        standard();
        thrust = true;
        if (me.energy <= 2 * stats.cost2) fire = false;
        if (specialReady && weapon.ticks <= 6) {
            bool tracking = weapon.move == Entice && (weapon.ticks == 1 || weapon.obj->secondary());
            if ((weapon.obj == &enemy || tracking || soon(*weapon.obj, 3)) && !(rng.next() >> 30)) {
                thrust = fire = false;
                turning = 0;
                special = true;
            }
        }
        break;
    case Chmmr:
        standard();
        special = specialReady && ship && !fire && ticks > 12 && near(travel, enemyTravel, 90);
        break;
    case Druuge: {
        bool inRange = ticks <= floor(reach * 3 / 256);
        if (over)
            ship.move = Entice;
        else if (inRange)
            ship.move = Pursue;
        standard();
        if (!over) {
            if (inRange) thrust = false;
            if (ticks <= 12 || weapon.ticks <= 6) {
                fire = true;
                thrust = false;
            }
        }
        special = fire && me.energy < stats.cost1 && me.hp > 1;
        break;
    }
    case Ilwrath: {
        ship.move = Pursue;
        bool threatened = weapon.ticks <= 10;
        if (ticks <= 10) weapon = {};
        standard();
        if (ticks <= 6 || (ticks <= 10 && threatened)) {
            fire = true;
            if (!me.tracked) {
                turning = 0;
                thrust = true;
            }
        } else if (specialReady && me.tracked && !x[67] && !fire)
            special = true;
        break;
    }
    case Mycon: {
        counter();
        standard();
        if (weapon && weapon.move == Pursue) thrust = false;
        bool injured = me.hp < me.maximum;
        if (primaryReady && ship && (ticks <= 16 || !injured))
            fire =
                near(enemy.angle, rotation(), 90) && (!(over || well) || near(enemy.angle, travel + 180));
        special = injured && specialReady && me.energy >= stats.cost2 && !fire;
        break;
    }
    case Pkunk:
        if (me.energy < me.capacity) special = specialReady || (rng.next() >> 24) < 20;
        standard();
        break;
    case Shofixti:
        standard();
        if (specialReady && !held2) {
            special = ticks <= 4;
            if (!special && weapon)
                special = (weapon.obj == &enemy && me.hp == 1) ||
                          (weapon.obj->damage >= me.hp && soon(*weapon.obj) && (rng.next() >> 31));
        }
        break;
    case Slylandro: {
        ViewObject rock(x + 491);
        if (ticks <= 6) ship.move = Entice;
        standard();
        if (rock.seen && !me.energy && !gravity && specialReady) steer(rock.angle);
        thrust = false;
        fire = ticks <= 14;
        special = rock.seen && me.energy < me.capacity && rock.turns() <= 14;
        break;
    }
    case Supox:
        if (ship && specialReady && near(enemy.angle, 0, 90) && near(facing, 180) &&
            (ticks <= 12 || (ticks <= 20 && held2))) {
            special = true;
            ship.move = Pursue;
        }
        standard();
        if (special) fire = thrust = true;
        if (specialReady && weapon && weapon.move == Avoid && steps) {
            thrust = false;
            special = true;
            turning = held ? held : choice();
        }
        break;
    case Syreen:
        standard();
        special = foe != Slylandro && specialReady && other.hp > 1 && ticks <= 14;
        break;
    case KzerZa:
        ship.move = Pursue;
        if (weapon && weapon.move == Entice) {
            auto &o = *weapon.obj;
            if ((!o.secondary() || weapon.ticks <= 8) &&
                (!o.expires || (o.damage >= 4 && weapon.ticks == 2 && ticks > 16)))
                weapon.move = Pursue;
        }
        standard();
        if (ship && specialReady && me.hp > me.maximum / 4 && !defense)
            special = rounded(x[72] * 25) < 6 || (other.mi <= 25 && other.speed <= other.top) ||
                      (ticks <= 12 && turning && me.energy >= me.capacity * .5);
        break;
    case Vux:
        ship.move = Pursue;
        counter();
        standard();
        special = specialReady && ticks <= 12 && turning && me.energy >= me.capacity * .5;
        break;
    case ZoqFotPik: {
        bool tongue = specialReady && ticks <= 4;
        if (tongue) ship.move = Pursue;
        standard();
        if (tongue) {
            special = near(enemy.angle, rotation(), turn * .5);
            fire = false;
        } else if (primaryReady)
            fire = hit(ship.obj, 80) || (weapon.move != Avoid && hit(weapon.obj, 80));
        break;
    }
    case Androsynth: {
        if (me.blazer) {
            crew = {};
            counter();
            if (weapon.move == Pursue) weapon = {};
            standard();
            break;
        }
        bool charged = me.energy >= int(me.capacity) / 3;
        bool vulnerable = (enemyReach > 200 || other.hp <= 3) && (other.hp <= 9 || other.mi <= 25);
        if (ticks <= 16 && (!specialReady || !charged || !vulnerable)) ship.move = Entice;
        standard();
        if (specialReady && (weapon.ticks <= 4 ||
                             (ship && charged && (enemyReach >= 2 * reach || (ticks < 16 && vulnerable)))))
            special = true;
        else if (primaryReady && ship)
            fire = ticks <= 4 ||
                   (ship.move != Pursue && ticks <= 12 && near(bearing(enemy.v * -1), enemy.angle));
        break;
    }
    case Mmrnmrhm:
        standard();
        if (ship && !fire && specialReady && me.energy >= stats.cost2) {
            double direction = enemy.angle + 180;
            if (me.ywing) {
                double flight = bearing(enemy.v);
                special = ticks <= 8 || (ticks < 16 && near(direction, flight)) ||
                          (ticks > 32 && !near(direction, flight, 90));
            } else {
                bool retreating = other.speed > 0 && !near(direction, enemyTravel, 90);
                special = ticks > 8 && (other.mi <= 25 || retreating);
            }
        }
        if (me.ywing) fire = ship && !special;
        break;
    case Melnorme: {
        bool charged = x[660] > 0;
        if (!reserve && !charged)
            ship.move = Entice;
        else if (!immediate)
            ship.move = Pursue;
        standard();
        if (charged)
            fire = !(hit(ship.obj) || (weapon.move != Avoid && hit(weapon.obj)));
        else if (primaryReady)
            fire = fire || reserve || !specialReady;
        special = specialReady && me.energy >= stats.cost2 && hit(ship.obj, 0, true);
        break;
    }
    case Chenjesu: {
        if ((ticks <= 16 && other.mi >= 45) || (other.mi <= 25 && enemyReach >= 3000 && seeking))
            ship.move = Pursue;
        standard();
        int dogis = rounded(x[74] * 4);
        auto target = dogis == 1 && weapon.move == Entice && weapon.ticks <= 8 ? weapon.obj : ship.obj;
        if (held1)
            fire = holdShot(true);
        else if (primaryReady)
            fire = hit(target, 320);
        special = target && !fire && dogis < 4 && me.energy >= stats.cost2;
        break;
    }
    case KohrAh:
        if (weapon.move == Entice && weapon.obj->secondary() && weapon.ticks <= 8) weapon.move = Pursue;
        standard();
        memory.sawTicks = held1 ? memory.sawTicks + 1 : 0;
        if (memory.sawTicks)
            fire = memory.sawTicks < 16 && holdShot(false);
        else if (primaryReady && ship)
            fire = fire || hit(&enemy, 320);
        if (specialReady && me.energy >= stats.cost2)
            special = weapon.ticks <= 8 || (!fire && ticks <= 8 && turning);
        break;
    case Thraddash:
        ship.move = ticks > 8 || other.speed <= 16 ? Pursue : Entice;
        standard();
        if (!specialReady) break;
        if (weapon.move == Entice)
            special = thrust || (steps && !turning) || !near(weapon.facing + 180, 0);
        else if (ship)
            special = ship.move == Pursue ? reserve && steps && !turning && (!held2 || !full)
                                          : near(enemy.angle, 180, 90);
        if (special && me.energy >= stats.cost2) thrust = false;
        break;
    case Umgah: {
        if (weapon.move == Entice) {
            if (weapon.ticks > 3 || held2)
                weapon = {};
            else
                counter();
        }
        bool behind = ship && near(enemy.angle, 180, 56.25);
        bool canReach = floor(retroSpeed * me.energy / stats.cost2 / 64) > ticks;
        bool retro = specialReady && !gravity && canReach &&
                     (held2 || behind || (ticks > 6 && other.mi <= 25) || (16 <= ticks && ticks <= 24));
        reach = retro ? 32000 : 200;
        ship.move = retro ? Entice : Pursue;
        standard();
        if (retro) {
            thrust = false;
            bool aligned = steps && !held;
            if ((held2 && ticks <= memory.burst) || (!held2 && behind && (aligned || ticks < 16))) {
                special = true;
                if (ticks <= 8 && aligned) turning = choice();
            } else if (held2) {
                turning = 0;
                thrust = true;
            }
        }
        memory.burst = special ? ticks : 10000;
        if (ticks < 16 && (!behind || gravity || !specialReady)) fire = true;
        break;
    }
    default:
        throw std::logic_error("Missing Original tactic");
    }
    return mask();
}
