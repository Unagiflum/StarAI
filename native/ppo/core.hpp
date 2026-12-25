#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <atomic>
#include <new>
#include <iterator>

#define API extern "C" __declspec(dllexport)
using std::abs;
using std::max;
using std::min;
using u32 = uint32_t;
using u64 = uint64_t;
constexpr int capacity = 160, stride = 8 + 26 * capacity;
constexpr double pi = 3.141592653589793, turn = 360. / 64;
inline double rad(double a) {
    return a * (pi / 180);
}
inline double deg(double a) {
    return a * (180 / pi);
}
inline double mod(double a, double period) {
    if (a >= 0 && a < period) return a;
    double v = std::fmod(a, period);
    return v < 0 ? v + period : v;
}
inline double axis(double d) {
    return d > 4000 ? d - 8000 : d < -4000 ? d + 8000 : d;
}
inline int rounded(double v) {
    return int(std::nearbyint(v));
}
struct Vec {
    double x = 0, y = 0;
    Vec operator+(Vec o) const { return {x + o.x, y + o.y}; }
    Vec operator-(Vec o) const { return {x - o.x, y - o.y}; }
    Vec operator*(double s) const { return {x * s, y * s}; }
    Vec operator/(double s) const { return {x / s, y / s}; }
    Vec wrapped() const { return {mod(x, 8000), mod(y, 8000)}; }
    double dot(Vec o) const { return x * o.x + y * o.y; }
    double sq() const { return dot(*this); }
    double norm() const { return sqrt(sq()); }
    double length() const {
        // Compensate the squared sum and the square root for Python math.hypot.
        double a = x * x, b = y * y;
        if (a < b) std::swap(a, b);
        double h = sqrt(a + b);
        if (!h) return 0;
        double err = std::fma(x, x, -x * x) + std::fma(y, y, -y * y);
        return h + (((a - h * h) + b) + (err - std::fma(h, h, -h * h))) / (2 * h);
    }
};
inline Vec delta(Vec a, Vec b) {
    return {axis(b.x - a.x), axis(b.y - a.y)};
}
constexpr Vec centre{4000, 4000};
struct Mask {
    int w, h, stride, index;
};
// Keep the two contiguous ranges in the order used by native.py.
enum Kind {
    Yehat,
    Earthling,
    Supox,
    Spathi,
    Druuge,
    Thraddash,
    Mycon,
    Utwig,
    Shofixti,
    KohrAh,
    Ilwrath,
    ZoqFotPik,
    Pkunk,
    Umgah,
    Syreen,
    Arilou,
    Androsynth,
    Mmrnmrhm,
    Vux,
    Slylandro,
    Melnorme,
    Chenjesu,
    KzerZa,
    Orz,
    Chmmr,
    Bolt,
    Nuke,
    Seed,
    Dart,
    Butt,
    Shell,
    Cannon,
    Flame,
    Plasma,
    Volley,
    ScoutBolt,
    Saw,
    Gas,
    Fire,
    Spit,
    Burst,
    SyreenBolt,
    Bubble,
    Missile,
    Limpet,
    Charge,
    Confuse,
    Crystal,
    Shard,
    Dogi,
    Fusion,
    Fighter,
    Howitzer,
    Marine,
    Shield,
    Laser,
    Rock,
    Planet,
    UtwigShield,
    Glory,
    Tongue,
    Cone,
    Song,
    Crew,
    Pulse,
    AutoLaser,
    Warp,
    TwinLaser,
    VuxLaser,
    Lightning,
    Harvest,
    FighterLaser,
    AvatarBeam,
    Tractor,
    Satellite,
    Zap
};
struct Hull {
    int hp, energy, regen, regenWait, top, acceleration, thrustWait, turnWait;
    int cost1, wait1, cost2, wait2, mass, horizon, startEnergy;
    double planetReach;
};
struct Shot {
    int hp, damage, speed, life, turnWait, direction, gun;
    int omni, frames, frameWait, inertia, secondary, tracking, hitParent, hitSelf, guns, inherit;
    const double *gap;
};
struct Band {
    bool present;
    double near, far, margin, width, cap, approach;
    int inside;
    double offset;
    bool back, intercept;
};
struct WeaponUse {
    int kind;
    double fraction, reserve;
    bool aim, satellites;
    double tolerance, seconds;
    bool onLoss;
    double share;
};
struct Behaviour {
    bool evade, headings, shoot, run, unseen, keep, takeAim, coast, confusion;
    int horizon, earlyBegin, earlyEnd, lateBegin, lateEnd;
    double recharge, resume, offset;
    int satelliteLimit, stalled;
    Band band, satelliteBand;
    WeaponUse first, second;
};
struct Tracking {
    int period;
    bool inertial, vulnerable;
};
struct Weapon {
    int kind;
    double range, speed, inherit;
    bool tracking;
    double damage;
    bool inertial;
    double life;
    int turnWait;
    bool curve, automatic;
    double offset;
};
struct AimMount {
    double x, y, angle;
};
struct AimWeapon {
    int kind, first, count;
    double range, speed, inherit, ticks;
};
#include "tables.inc"
static_assert(std::size(hulls) == Bolt && std::size(shots) == Shield - Bolt);

// The adapter supplies initial states, never a tape of draws.
struct Random {
    u32 mt[624];
    int idx;
    void seed(const u32 *p) {
        memcpy(mt, p, sizeof(mt));
        idx = p[624];
    }
    u32 next() {
        if (idx >= 624) {
            for (int i = 0; i < 624; i++) {
                u32 y = (mt[i] & 0x80000000u) | (mt[(i + 1) % 624] & 0x7fffffffu);
                mt[i] = mt[(i + 397) % 624] ^ (y >> 1) ^ ((y & 1) ? 0x9908b0dfu : 0);
            }
            idx = 0;
        }
        u32 y = mt[idx++];
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        return y ^ (y >> 18);
    }
    double uniform() {
        auto a = next() >> 5;
        return (a * 67108864. + (next() >> 6)) / 9007199254740992.;
    }
    int pick(int n) {
        int shift = 32;
        for (int i = n; i; i >>= 1)
            --shift;
        int k;
        do {
            k = int(next() >> shift);
        } while (k >= n);
        return k;
    }
    Vec position() { return {double(pick(8001)), double(pick(8001))}; }
};

struct Pilot {
    const float *weights;
    void *rng;
    int symmetry, greedy;
};
// A check ends at replacement of the first ship. Maintain separate damage
// and kill totals in ledger order, as Python does before combining them.
struct Evaluation {
    double damage[2]{}, kills[2]{};
    int frames = 0, active = 0, pressure = 0, longest = 0, stalled = 0;
    int lost = 0, credited = 0;
};
struct Job {
    int frames, kinds[2], hp[2], delay[2], mode, watchOpponent, quietLimit;
    double quietRate, dealt, taken;
    const u32 *seeds;
    const int *deployments[2];
    Pilot pilot[2];
    // All buffers owned by the caller. Trace fields can be null.
    double *trace, *raw;
    float *logits;
    int *applied;
    uint16_t *rows;
    int64_t *actions;
    float *rewards, *ends, *weighted, *loss;
    int samples, bootstrap;
    double quietCost;
    Evaluation *evaluation;
    const uint8_t *student; // Copy jobs only, indexed by decision within the fight.
};

struct Body {
    int kind, side, born, id;
    Vec p, v, prev, impulse, drift;
    bool testing, close;
    int limpets[2], attached;
    int bypass, teleport, pressed, creditPeriod;
    Vec destination;
    int heading, hp, energy, ttl, credits, progress, spend, regen, a1, a2, thrust, entry;
    int sprite, spin, spinDelay, spinDir, held, quiet, owner, target;
    int frame, animationTimer, power, rotation, counter, absorbed;
    int fade, fadeDirection, reborn, hideAt, returnAt;
    double course;
    int index, formation, launchTimer, weaponTimer, offStation, avoiding;
    int deployed, lostBy;
    int turret, a3;
    bool boarded;
    bool returning, jitterAngle, jitterDistance, recovered;
    int turnTimer, level, releaseTick, confused, forcedTurn;
    bool charging, removalRecorded;
    bool cloaked, reversing, alt;
    bool removed, planetContact, absent;
    bool hurt(int amount) {
        if (shot() && kind != Bubble && kind != Confuse && kind != Charge && shots[kind - Bolt].frames > 1)
            animationTimer -= amount * shots[kind - Bolt].frameWait;
        hp -= amount;
        return hp <= 0;
    }
    bool blazing() const { return alt && kind == Androsynth; }
    bool inertial() const { return kind != Arilou && kind != Slylandro && !blazing(); }
    Hull stats() const {
        Hull h = alt ? (blazing() ? blazerStats : ywingStats) : hulls[kind];
        int n = limpets[alt];
        if (!n) return h;
        h.turnWait = min(255, h.turnWait + n);
        h.thrustWait = min(255, h.thrustWait + n);
        if (h.acceleration > 4) {
            int value = max(4, h.acceleration - n);
            h.top = h.top * value / h.acceleration;
            h.acceleration = value;
        } else
            h.top = 2 * h.acceleration;
        return h;
    }
    bool ship() const { return kind < Bolt; }
    bool launchedCrew() const { return kind == Marine || kind == Fighter; }
    bool permanent() const {
        return kind == Satellite || kind == Marine || kind == Saw || kind == Crystal || kind == Dogi;
    }
    bool special() const {
        return kind == Satellite || launchedCrew() || kind == Dogi || kind == Crew || kind == Limpet ||
               kind == Confuse;
    }
    bool shot() const { return kind >= Bolt && kind < Shield; }
    bool active() const { return hp > 0 && !absent && !entry && !removed; }
    bool trackable() const { return active() && !cloaked; }
    bool homing() const { return shot() && shots[kind - Bolt].tracking; }
    bool shield() const { return kind == Shield || kind == UtwigShield; }
    bool secondary() const {
        return kind == Satellite || kind == Tractor || kind == Zap || kind == FighterLaser ||
               kind == Shard || kind == Harvest || kind == Warp || kind == Song || kind == Tongue ||
               kind == Laser || kind == UtwigShield || (shot() && shots[kind - Bolt].secondary);
    }
    int damage() const {
        return kind == AvatarBeam                                       ? 2
               : (kind == Warp || kind == Satellite || kind == Tractor) ? 0
               : kind == Song                                           ? 8
               : kind == Crew                                           ? 0
               : kind == Tongue                                         ? 12
               : (kind == Plasma || kind == Charge)                     ? power
               : shot()                                                 ? shots[kind - Bolt].damage
                                                                        : 1;
    }
    int cooldown() const { return 1 + (ship() ? stats().turnWait : shots[kind - Bolt].turnWait); }
    int top() const { return hulls[kind].top; }
    int maxEnergy() const { return hulls[kind].energy; }
    double mass() const { return ship() ? stats().mass : kind == Dogi ? 4 : 3; }
    int mask() const {
        if (kind == Slylandro) return Slylandro_MASK + frame % 16;
        if (alt) return (blazing() ? BLAZER_MASK : YWING_MASK) + heading;
        if (kind == Satellite) return SATELLITE_MASK + frame;
        if (kind == Marine) return OrzA3_MASK + returning;
        if (kind == Crew) return CREW_MASK;
        if (kind == Charge) return MelnormeA1_MASK + level * shots[Charge - Bolt].frames + frame;
        if (kind == Cone) return CONE_MASK + frame * 64 + heading;
        if (kind == Tongue) return TONGUE_MASK + frame * 64 + heading;
        if (kind == Planet) return PLANET_MASK + sprite;
        if (kind == Rock) return ROCK_MASK + sprite;
        if (kind >= Shield) throw std::logic_error("object without collision mask");
        return firstMask[kind] + (shot() && shots[kind - Bolt].omni ? frame : heading);
    }
    Vec size() const {
        if (kind == Slylandro) return testing ? probeCandidates[frame % 16] : probeSizes[frame];
        if (alt) return blazing() ? blazerSize : ywingSize;
        if (kind == Laser || kind == FighterLaser || kind == Zap || kind == Tractor) return {};
        if (kind == Satellite) return {56, 56};
        if (kind == AvatarBeam) return {86, 86};
        if (kind == Crew) return {6, 6};
        if (kind == Cone) return {346, 346};
        if (kind == Spit) return spitSizes[frame];
        if (kind == Rock || kind == Tongue) {
            auto m = masks[mask()];
            return {double(m.w), double(m.h)};
        }
        if (kind == Planet) return {300, 300};
        if (kind >= Shield) throw std::logic_error("object without collision size");
        if (kind == Plasma && frame == 10) return {180, 180};
        return sizes[kind];
    }
    double radius() const {
        auto s = size();
        return max(s.x, s.y) / 2;
    }
    void accrue() { accrue(cooldown()); }
    void adjustPeriod(int c) {
        if (creditPeriod && creditPeriod != c) {
            progress = 0;
            spend = credits ? c : 0;
        }
        creditPeriod = c;
    }
    void accrue(int c) {
        adjustPeriod(c);
        if (spend < c) spend += 4;
        progress += 4;
        credits = min(4, credits + progress / c);
        progress = credits == 4 ? 0 : progress % c;
    }
};

inline Vec gravity(Vec p) {
    Vec d = delta(p, centre);
    double r = d.norm();
    return (r < 150 || r > 1020) ? Vec{} : d / r;
}
inline Vec limited(Vec v, double top) {
    double r = sqrt(std::pow(v.x, 2.) + std::pow(v.y, 2.));
    return r > top ? v * (top / r) : v;
}
inline void fly(Body &b) {
    Vec a = gravity(b.p);
    b.p = (b.p + (b.v + a * .5)).wrapped();
    b.v = limited(b.v + (a + gravity(b.p)) * .5, 200);
}
inline Vec gun(const Body &s, int k) {
    Vec d = forward[s.heading], g = guns[k];
    return Vec{s.p.x - d.y * g.x - d.x * g.y, s.p.y + d.x * g.x - d.y * g.y}.wrapped();
}

// Both bitmaps have one zero guard word per row. Iterate over just the intersection.
inline u64 window(const Mask &m, int x, int y) {
    auto p = bits + m.index + m.stride * y + (x >> 6);
    int shift = x & 63;
    return shift ? (p[0] >> shift) | (p[1] << (64 - shift)) : p[0];
}
// Extreme projection of the opaque pixel centres, matching launch_geometry.
inline double front(int index, Vec d) {
    auto &m = masks[index];
    double out = -INFINITY;
    for (int y = 0; y < m.h; ++y)
        for (int offset = 0; offset < m.w; offset += 64) {
            u64 bitsHere = window(m, offset, y);
            if (!bitsHere) continue;
            int i = d.x > 0 ? 63 : 0;
            while (!(bitsHere & (u64(1) << i)))
                i += d.x > 0 ? -1 : 1;
            out = max(out, (offset + i - (m.w - 1) * .5) * d.x + (y - (m.h - 1) * .5) * d.y);
        }
    return out;
}
inline bool pixels(int ia, int ib, int dx, int dy) {
    auto &a = masks[ia], &b = masks[ib];
    int start = max(0, dx), end = min(a.w, b.w + dx);
    if (start >= end) return false;
    for (int y = max(0, dy); y < min(a.h, b.h + dy); ++y)
        for (int x = start; x < end; x += 64)
            if (window(a, x, y) & window(b, x - dx, y - dy)) return true;
    return false;
}
inline bool overlap(const Body &a, const Body &b, Vec pa, Vec pb, bool spinning = false) {
    Vec d = delta(pb, pa);
    int i = a.mask(), j = b.mask();
    auto &m = masks[i], &n = masks[j];
    double r =
        spinning ? (max(m.w, m.h) + max(n.w, n.h)) * .5 : (a.size().length() + b.size().length()) * .5;
    if (d.sq() >= r * r) return false;
    return pixels(i, j, rounded(-d.x + m.w * .5 - n.w * .5), rounded(-d.y + m.h * .5 - n.h * .5));
}
inline bool sweep(Body &a, Body &b, bool solid, Vec *impact = nullptr) {
    if (impact) *impact = delta(b.p, a.p);
    Vec va = delta(a.prev, a.p), vb = delta(b.prev, b.p), v = va - vb;
    Vec d = delta(a.prev, b.prev);
    // Conservative toroidal bound before testing the exact discrete samples.
    double reach = (a.size().x + a.size().y + b.size().x + b.size().y) * .5;
    if (abs(d.x) > reach + abs(v.x) || abs(d.y) > reach + abs(v.y)) return false;
    double step =
        solid ? 12. : std::clamp(min({a.size().x, a.size().y, b.size().x, b.size().y}) / 3, 2., 12.);
    int n = int(ceil(v.length() / step));
    if (!n || (solid && n == 1)) return overlap(a, b, a.p, b.p);
    for (int i = 1; i <= n; i++) {
        double r = double(i) / n;
        Vec x = (a.prev + va * r).wrapped(), y = (b.prev + vb * r).wrapped();
        if (overlap(a, b, x, y)) {
            if (impact) *impact = delta(y, x);
            if (b.reversing && a.shot() && !a.special()) b.p = y;
            if (solid) {
                a.p = x;
                if (b.kind != Planet) b.p = y;
            }
            return true;
        }
    }
    return !solid && overlap(a, b, a.p, b.p);
}
// Distance to the first opaque sample along a finite laser segment.
inline double beam(Vec start, Vec d, Body &target, int width = 4) {
    double length = d.length();
    if (!length) return INFINITY;
    auto &m = masks[target.mask()];
    Vec centreOffset = delta(start, target.p);
    double reach = target.radius() + width * .5;
    double t = std::clamp(centreOffset.dot(d) / d.sq(), 0., 1.);
    if ((centreOffset - d * t).sq() > reach * reach) return INFINITY;
    Vec corner = start + centreOffset - Vec{m.w * .5, m.h * .5}, n = {d.y / length, -d.x / length};
    int steps = max(1, int(length));
    double enter = 0., leave = 1.;
    auto clip = [&](double v, double low, double high) {
        if (!v) return low <= 0 && high >= 0;
        double l = low / v, h = high / v;
        enter = max(enter, min(l, h));
        leave = min(leave, max(l, h));
        return enter <= leave;
    };
    Vec lo = corner - start, pad{abs(n.x) * width * .5, abs(n.y) * width * .5};
    if (!clip(d.x, lo.x - pad.x, lo.x + m.w + pad.x) || !clip(d.y, lo.y - pad.y, lo.y + m.h + pad.y))
        return INFINITY;
    int last = int(floor(leave * steps + 1e-12));
    for (int i = int(ceil(enter * steps - 1e-12)); i <= last; ++i) {
        Vec p = start + d * (double(i) / steps);
        for (int j = 0; j < width; ++j) {
            int idx = (j % 2) ? (width - 1 - j) / 2 : (width + j) / 2;
            double offset = width == 1 ? 0. : double(idx) / (width - 1) * width - width * .5;
            Vec q = p + n * offset - corner;
            int x = int(q.x), y = int(q.y);
            if (x >= 0 && y >= 0 && x < m.w && y < m.h && (window(m, x, y) & 1))
                return (q + corner - start).length();
        }
    }
    return INFINITY;
}
