#include "policy.hpp"
#include "coded.hpp"

// One call per fight. The application scheduler owns the shared CPU budget.
API int version() {
    return 2;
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

API int generate(Job *job, Control *control) try {
    if (!job || !control || !gemm || !gemv) return -1;
    Job &j = *job;
    if (j.frames <= 0 || j.frames > 7200 || !j.seeds || !j.rows || !j.actions || !j.ends || !j.rewards ||
        j.kinds[0] < 0 || j.kinds[0] >= Bolt || j.kinds[1] < 0 || j.kinds[1] >= Bolt ||
        (j.mode && (j.kinds[0] != Yehat || j.kinds[1] != Earthling)) || j.mode < 0 || j.mode > 2 ||
        !j.pilot[0].weights || !j.pilot[0].rng || (!j.mode && (!j.pilot[1].weights || !j.pilot[1].rng)))
        return -1;
    World w(j);
    Random rng;
    rng.seed(j.seeds + 1250);
    Recorder rec;
    Memory memory;
    w.snapshot();
    for (int i = 0; i < j.frames; i++) {
        if (!(i % 16) && control->stop) return 1;
        int picks[] = {-1, -1};
        Body before[] = {w.ships[0], w.ships[1]};
        for (int k = 0; k < 2; k++)
            if (before[k].active()) {
                double raw[682];
                float row[682];
                observe(w, k, rec.history[k], raw);
                if (k && j.mode) {
                    if (j.mode == 2)
                        picks[k] = View(raw).original(rng);
                    else
                        picks[k] = Coded(raw, memory).decide();
                    continue;
                }
                standardize(j.pilot[k], raw, row);
                int idx = neural(j.pilot[k], row, j.logits ? j.logits + 24 * (i * 2 + k) : nullptr);
                picks[k] = actions[idx];
                // Guard only the controls. PPO learns from the original policy index.
                if (before[k].kind == Druuge && before[k].energy >= hulls[Druuge].cost1) picks[k] &= ~16;
                if (!k) rec.save(j, row, idx);
            }
        if (j.applied) std::copy_n(picks, 2, j.applied + i * 2);
        w.step(picks);
        rec.score(w, before);
        if (before[1].id != w.ships[1].id) memory = {};
        w.snapshot();
    }
    rec.finish(w);
    return 0;
} catch (...) {
    return -1;
}
