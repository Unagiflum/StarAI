#include <memory>
#include "policy.hpp"
#include "original.hpp"
#include "rules.hpp"

// The application scheduler owns the shared CPU budget.
API int version() {
    return 9;
}
API int job_size() {
    return int(sizeof(Job));
}

struct Control {
    std::atomic<bool> stop{false};
};
API Control *control_new() {
    return new (std::nothrow) Control();
}
API void cancel(Control *c) {
    c->stop = true;
}
API void control_free(Control *c) {
    delete c;
}

static bool valid(const Job &j) {
    if (!gemm || !gemv || j.frames <= 0 || j.frames > 7200 || !j.seeds || j.kinds[0] < 0 ||
        j.kinds[0] >= Bolt || j.kinds[1] < 0 || j.kinds[1] >= Bolt || j.mode < 0 || j.mode > 2 ||
        (!j.mode && !(j.pilot[1].weights && j.pilot[1].rng)))
        return false;
    if (j.student)
        return !j.evaluation && j.rows && j.actions && j.mode == 1 && nativeCoded[j.kinds[0]] &&
               (!j.pilot[0].weights || j.pilot[0].greedy);
    if (j.evaluation) return j.pilot[0].weights ? j.pilot[0].rng != nullptr : nativeCoded[j.kinds[0]];
    return j.rows && j.actions && j.ends && j.rewards && j.pilot[0].weights && j.pilot[0].rng;
}

static bool internal(const Job &j) {
    return j.mode != 1 || nativeCoded[j.kinds[1]];
}

struct Fight {
    World w;
    Recorder rec;
    Random rng;
    coded::Memory memory[2];
    OriginalMemory original;

    explicit Fight(Job &j) : w(j) {
        rng.seed(j.seeds + 1250);
        w.snapshot();
    }

    bool done() const { return w.job.evaluation && w.job.evaluation->lost; }

    void step(int external = -1, int learner = -1) {
        Job &j = w.job;
        int picks[] = {-1, -1};
        Body before[] = {w.ships[0], w.ships[1]};
        for (int k = 0; k < 2; k++) {
            if (!before[k].active()) continue;
            if (!k && learner >= 0) {
                picks[k] = actions[learner];
            } else if (k && external >= 0) {
                picks[k] = actions[external];
            } else {
                double raw[682];
                float row[682];
                observe(w, k, rec.history[k], raw);
                if (!k && j.student) {
                    // The expert sees every decision, even on a student stretch.
                    // Label controls before guard_computer_controls is applied.
                    int label = coded::Controller(raw, j.kinds[0], memory[0]).decide();
                    bool fly = j.student[rec.n] && j.pilot[0].weights;
                    rec.demonstrate(j, raw, label);
                    picks[0] = label;
                    if (fly) {
                        standardize(j.pilot[0], raw, row);
                        picks[0] =
                            actions[neural(j.pilot[0], row, j.logits ? j.logits + 48 * w.tick : nullptr)];
                    }
                } else if (k && j.mode == 2) {
                    picks[k] = Original(raw, j.kinds[1], rng, original).decide();
                } else if (!j.pilot[k].weights) {
                    picks[k] = coded::Controller(raw, j.kinds[k], memory[k]).decide();
                } else {
                    standardize(j.pilot[k], raw, row);
                    int idx =
                        neural(j.pilot[k], row, j.logits ? j.logits + 24 * (w.tick * 2 + k) : nullptr);
                    picks[k] = actions[idx];
                    if (!k && !j.evaluation) rec.save(j, row, idx);
                }
            }
            // Guard only the controls. PPO learns from the original policy index.
            if (before[k].kind == Shofixti &&
                (!before[1 - k].active() || before[1 - k].teleport ||
                 delta(gun(before[k], gloryGun), before[1 - k].p).length() > gloryRange))
                picks[k] &= ~16;
            if (before[k].kind == Druuge && before[k].energy >= hulls[Druuge].cost1) picks[k] &= ~16;
        }
        if (j.applied) std::copy_n(picks, 2, j.applied + w.tick * 2);
        for (int i = 0; i < 2; ++i) {
            w.satelliteRam[i] = false;
            if (before[i].blazing() && before[1 - i].kind == Chmmr)
                for (auto b : w.objects)
                    if (b->kind == Satellite && ramming(before[i], *b)) w.satelliteRam[i] = true;
        }
        w.step(picks);
        rec.score(w, before);
        for (int k = 0; k < 2; ++k) {
            if (before[k].id == w.ships[k].id) continue;
            double tap = memory[k].tap;
            memory[k] = {};
            memory[k].tap = tap;
            if (k) original = {};
        }
        w.snapshot();
    }
};

API int generate(Job *job, Control *control) try {
    if (!job || !control || !valid(*job)) return -1;
    if (!internal(*job)) return -1;
    Fight fight(*job);
    for (int i = 0; i < job->frames; i++) {
        if (!(i % 16) && control->stop) return 1;
        fight.step();
        if (fight.done()) break;
    }
    fight.rec.finish(fight.w);
    return 0;
} catch (...) {
    return -1;
}

// Each side can share a policy across fights. Compact active rows and
// restore each lane before sampling. Lives, histories and RNGs stay local.
using FightGroup = std::array<std::unique_ptr<Fight>, 3>;
template <int Side, bool Mirror>
static void decisions(const FightGroup &group, int count, const float *packed, int *index) {
    const float *first = group[0]->w.job.pilot[Side].weights + 1364, *second = first + 683 * 512,
                *last = second + 513 * 512;
    alignas(64) float a[6 * 682], b[6 * 512], output[48], row[3][682];
    constexpr int width = Mirror ? 2 : 1;
    int active[3], rows = 0;
    for (int i = 0; i < count; i++) {
        auto &f = *group[i];
        if (f.done() || !f.w.ships[Side].active()) continue;
        double raw[682];
        observe(f.w, Side, f.rec.history[Side], raw);
        standardize(f.w.job.pilot[Side], raw, row[i]);
        if constexpr (Mirror)
            reflect(a + rows * 682, row[i]);
        else
            std::copy_n(row[i], 682, a + rows * 682);
        active[rows / width] = i;
        rows += width;
    }
    if (!rows) return;
    if constexpr (Mirror) {
        sharedHidden(rows, a, packed, first + 682 * 512, b, 682);
        sharedHidden(rows, b, packed + 682 * 512, second + 512 * 512, a, 512);
    } else if (rows > 1) {
        sharedVector(rows, a, first, b, 682);
        sharedVector(rows, b, second, a, 512);
    } else {
        layer(1, a, first, b, 682, 512);
        layer(1, b, second, a, 512, 512);
    }
    for (int r = 0; r < rows; r += width) {
        int i = active[r / width];
        auto &f = *group[i];
        Job &j = f.w.job;
        layer(width, a + r * 512, last, output, 512, 24);
        index[i] =
            choose(j.pilot[Side], output, j.logits ? j.logits + 24 * (2 * f.w.tick + Side) : nullptr);
        if constexpr (!Side) {
            if (!j.evaluation) f.rec.save(j, row[i], index[i]);
        }
    }
}

static bool matches(const Pilot &pilot, const Pilot &first, const float *matrix) {
    if (!pilot.weights || pilot.weights != first.weights || pilot.symmetry != first.symmetry) return false;
    // The vector kernel borrows the original weights, the reflected
    // kernel requires its own transposed tiles.
    return pilot.symmetry ? matrix != pilot.weights : matrix == pilot.weights;
}

API int generate_group(Job **jobs, int count, const float *packed, const float *opponent,
                       Control *control) try {
    if (!jobs || !packed || !control || count < 1 || count > 3) return -1;
    FightGroup group;
    for (int i = 0; i < count; i++) {
        Job *j = jobs[i];
        if (!j || !valid(*j) || !internal(*j) || j->student || j->frames != jobs[0]->frames ||
            !matches(j->pilot[0], jobs[0]->pilot[0], packed))
            return -1;
        if (opponent && (j->mode || !matches(j->pilot[1], jobs[0]->pilot[1], opponent))) return -1;
        group[i] = std::make_unique<Fight>(*j);
    }
    for (int tick = 0; tick < jobs[0]->frames; tick++) {
        if (!(tick % 16) && control->stop) return 1;
        int mine[] = {-1, -1, -1}, theirs[] = {-1, -1, -1};
        if (jobs[0]->pilot[0].symmetry)
            decisions<0, true>(group, count, packed, mine);
        else
            decisions<0, false>(group, count, packed, mine);
        if (opponent) {
            if (jobs[0]->pilot[1].symmetry)
                decisions<1, true>(group, count, opponent, theirs);
            else
                decisions<1, false>(group, count, opponent, theirs);
        }
        bool remaining = false;
        for (int i = 0; i < count; i++) {
            if (group[i]->done()) continue;
            group[i]->step(theirs[i], mine[i]);
            remaining |= !group[i]->done();
        }
        if (!remaining) break;
    }
    for (int i = 0; i < count; i++)
        group[i]->rec.finish(group[i]->w);
    return 0;
} catch (...) {
    return -1;
}

// For scripts that still live in Python, yield at opponent decisions only.
// The caller retains the Job buffers through close_fight.
API Fight *open_fight(Job *job) try {
    if (!job || !valid(*job) || job->student || job->evaluation || !job->mode) return nullptr;
    return new Fight(*job);
} catch (...) {
    return nullptr;
}
API int advance(Fight *fight, int action, double *view) try {
    if (!fight || !view || action < -1 || action >= 24) return -1;
    auto &w = fight->w;
    if (action >= 0) {
        if (!w.ships[1].active() || w.tick >= w.job.frames) return -1;
        fight->step(action);
    }
    while (w.tick < w.job.frames) {
        if (w.ships[1].active()) {
            observe(w, 1, fight->rec.history[1], view);
            return w.ships[1].id;
        }
        fight->step();
    }
    fight->rec.finish(w);
    return 0;
} catch (...) {
    return -1;
}
API void close_fight(Fight *fight) {
    delete fight;
}
