# Harm Reward And Chmmr Baseline Specification

## Status And Authority

The [pilot effectiveness spec](PILOT_EFFECTIVENESS_SPEC.md) revises
phase 5, D10 and D12 in stages. Harm 4 reverses recovered crew credit
and settles limpets against the kill because repaired damage and double
payment overstate lasting harm. See the [progress log](PILOT_EFFECTIVENESS_PROGRESS.md).

The [December 12 coded pilot update](CODED_PILOTS_SPEC.md) supplements
the controller rules and the progress record below. In particular, use
fine turn credits for live flight predictions because a fresh tap does
not rotate through a full nominal step. Keep the existing observation
horizon, harm and pacing definitions.

This document is the implementation source of truth and progress tracker for:

1. Satellite HP bars on Chmmr satellites.
2. Baseline behaviours for fighting a Chmmr that still has satellites.
3. A planet-avoidance lookahead scaled to each ship's agility.
   3A. Pre-emptible held weapons (Chenjesu, Kohr-Ah, Melnorme).
4. A discount half-life setting in seconds, replacing raw gamma.
   4A. Reward magnitude steps from ±0.001 to ±1.024.
   4B. Epsilon and baseline-use decay as half-lives in batches.
5. A "harm" reward scheme that rewards only lasting harm to the opponent.
   5B. Training toward deployment harm: the survivor of a kill keeps flying,
   the window's end no longer reads as a death, Pkunk are reborn as in a
   real battle, and Kzer-Za fighters leave with their carrier.
6. A gradual refactor of baseline strategies into shared, prioritised
   behaviours.
   6B. A perception delay for computer control: enemy objects are seen only
   once they are a few frames old.

Phases are implemented in the order of the tracker at the end. A later phase
starts only after the earlier phase's acceptance checks pass. Phase 6 is
implemented last, one ship at a time.

Design decisions are recorded under "Decisions". The phase sections are
written to match them.

Created 2026-11-20. Decisions recorded 2026-11-20.

## Verified Game Facts

These were checked in the source on 2026-11-20 and drive the designs below.

### Chmmr satellites

- 3 satellites, 10 HP each (30 total), orbiting 256 from the Chmmr. The orbit
  phase advances one step per frame with a period of 64 frames (2.7 s), so a
  satellite passes any given bearing about every 21 frames (0.9 s).
- Each satellite fires a 1-damage laser every 3 frames (`weapon_wait` 2) at a
  target within 256.
- Target choice (`ChmmrSatellite._select_laser_target`): the opponent ship
  first, if it is in range, visible and not cloaked; otherwise the enemy object
  with the lowest HP, then the nearest.
- Satellites collide with enemy projectiles. They do not collide with ships.
- Satellites block lasers (default `blocks_lasers`).
- Satellites do not regenerate.

### Chmmr weapons

- A1 laser: range 600, 2 damage.
- A2 tractor: an impulse of 12 ÷ target mass toward the Chmmr on each use. It
  needs a visible, inertial target, so cloaked ships and non-inertial ships
  (Arilou, Slylandro) are not pulled. Its cost of 1 and battery regeneration of
  1 per 2 frames allow a use about every other frame.

### Distance rings around the Chmmr

R is the distance from the Chmmr. Ship and satellite sizes shift these numbers
by a few tens of units.

- Out of every satellite's range: R > 512.
- Also out of the Chmmr laser: R > 600.
- A weapon with reach r can hit the near satellite when R ≤ 256 + r.

### Weapons and costs for this work

| Ship | Weapon facts |
|---|---|
| Thraddash | <ul><li>A1: 2 HP shot, reach 1,620, one shot per 13 frames.</li><li>A2 flames: 1 HP, 2 damage each.</li><li>Mass 7.</li></ul> |
| Supox | <ul><li>A1: 1 HP shot, reach 1,080, one shot per 3 frames, the same rate as one satellite's zaps.</li></ul> |
| Pkunk | <ul><li>A1: 1 HP shots, reach 432, front and both side guns per press, can fire every frame.</li><li>12 battery, refilled only by A2.</li><li>Mass 1.</li></ul> |
| Arilou | <ul><li>A1: laser, reach 400. It aims itself at the opponent ship and can't be pointed elsewhere.</li><li>2 energy per shot, 20 battery.</li><li>Not inertial.</li></ul> |
| Vux | <ul><li>A1: laser, reach 644, fixed forward.</li><li>A2 limpets: 1 HP.</li><li>Mass 6.</li></ul> |

Ship costs run from 5 (Shofixti) to 30 (Chmmr, Kohr-Ah, Kzer-Za). Vmax = 30.

### Pkunk rebirth

The chance is `0.7 × 0.3^rebirths`. The expected number of deaths per Pkunk is
about 1.86, so 0.5 kill credit per death averages about 0.93 kills per Pkunk.

Timing in a real battle, and in training since Phase 5B:

- The wreck stays in place through its explosions. It is hidden with its
  weapons at the final explosion, 9–24 frames after death depending on size
  (16 for the Pkunk).
- The Pkunk re-enters `PKUNK_REBIRTH_PAUSE_FRAMES` (48) later, away from the
  opponent, with full crew and battery and no limpets.
- It then spends the 35-frame entry trail untouchable and without control.
- The count of rebirths is kept for the ship's life (`reset_rebirth_chance`
  is off for the Pkunk), including against later opponents.

### Training returns

- Returns are discounted sums of reward, cut off where the discount weight falls
  below 0.01 (`discount_cutoff_frames`). There is no bootstrapping, except
  for returns the window's end cuts short (Phase 5B).
- The default gamma of 0.99 per frame equals a half-life of 2.9 s and a cutoff
  of 459 frames (19 s).
- The match limit is 2,400 frames (100 s). The game runs at 24 FPS.
- The `causal` reward mode already places trainee-caused positive effects on
  the frame of the action that caused them (`EVENT_REWARD_UPDATE_SPEC.md`).

## Baseline Measurement: Opponent vs Chmmr Before Changes

Measured with the baseline arena, which now reports satellite HP removed and
mean fight length:

```text
python -m src.training.baseline.arena --ships all --opponents Chmmr --seeds 20 --workers 8
```

20 fights per ship, baseline strategy on both sides (the Chmmr included),
100 s limit, before any Phase 2 change. W-L-T counts timeouts as T. Crew
dealt is the mean share of the Chmmr's crew removed (100% for a win).

| Ship | W-L-T | Chmmr crew dealt | Satellite HP dealt (of 30) | Mean fight (s) |
|---|---|---|---|---|
| Androsynth | 0-20-0 | 11% | 0.2 | 15 |
| Arilou | 0-20-0 | 2% | 0.0 | 5 |
| Chenjesu | 0-19-1 | 26% | 6.6 | 17 |
| Chmmr | 2-3-15 | 40% | 26.8 | 80 |
| Druuge | 19-1-0 | 99% | 7.3 | 20 |
| Earthling | 0-20-0 | 0% | 1.9 | 12 |
| Ilwrath | 0-20-0 | 0% | 0.0 | 12 |
| KohrAh | 2-14-4 | 47% | 16.6 | 33 |
| KzerZa | 0-6-14 | 25% | 2.1 | 80 |
| Mmrnmrhm | 0-3-17 | 8% | 0.1 | 90 |
| Melnorme | 0-20-0 | 17% | 3.7 | 19 |
| Mycon | 0-20-0 | 17% | 10.1 | 20 |
| Orz | 0-20-0 | 4% | 0.0 | 7 |
| Pkunk | 0-20-0 | 0% | 0.1 | 10 |
| Shofixti | 0-20-0 | 26% | 23.0 | 2 |
| Slylandro | 0-20-0 | 6% | 1.9 | 7 |
| Spathi | 0-19-1 | 1% | 0.0 | 20 |
| Supox | 0-17-3 | 2% | 0.2 | 46 |
| Syreen | 0-20-0 | 12% | 0.0 | 4 |
| Thraddash | 0-20-0 | 1% | 0.1 | 4 |
| Umgah | 0-20-0 | 0% | 0.0 | 4 |
| Utwig | 0-20-0 | 15% | 1.4 | 11 |
| Vux | 0-20-0 | 47% | 2.1 | 5 |
| Yehat | 0-20-0 | 4% | 0.7 | 16 |
| ZoqFotPik | 0-20-0 | 8% | 0.1 | 3 |

---

## Phase 1: Satellite HP Bars

### Requirements

- Draw a horizontal bar above each live Chmmr satellite.
- Length is proportional to current HP ÷ 10. The full length is a fixed width,
  scaled with the view like other sprites.
- Colour, by HP value:

  | HP | Colour |
  |---|---|
  | 10 (full) | white `#FFFFFF` |
  | 9 | green `#00FF00` |
  | 5 | yellow `#FFFF00` |
  | 1 | red `#FF0000` |

  - Between 1 and 9, interpolate linearly: red to yellow from 1 to 5, then
    yellow to green from 5 to 9.
  - A satellite that starts below full HP uses the same table. Colour and
    length follow its HP value, not a fraction of its own starting HP.
- Rendering only. No change to gameplay, collisions, training or headless runs.
- Shown wherever satellites are drawn: normal play and the training display.

### Tests

- A pure function maps HP to (length fraction, colour). Unit-test it at 10, 9,
  7 (yellow-green midpoint), 5, 3 (red-yellow midpoint) and 1 HP.
- A satellite draw call with a dummy surface does not raise.

### Supox shot end animation

- Play the Supox A1 end animation only when the shot hits something: a ship, a
  satellite, or another object it damages.
- No animation when the shot expires or is shot down, as in the original game.
- Other projectiles are unchanged.
- Test: the end animation plays on a hit, and not on expiry or on destruction by
  a satellite laser.

---

## Phase 2: Chmmr Matchup Behaviours

All changes apply only when the opponent is a Chmmr. Other matchups are
unchanged by construction.

### Shared helpers (engine)

- `chmmr_satellites(ctx)`: the live enemy satellites from the observation, with
  position, velocity and HP. Observed objects already carry `hit_points`.
  Verify how satellites are identified in the observation (name or kind field).
- `satellite_ring(ctx, reach)`: the distance band (R_min, R_max) around the
  Chmmr.
  - R_min = 512 + margin. Use 600 + margin when staying out of the Chmmr laser
    is possible.
  - R_max = 256 + reach − margin.
  - Returns None when R_max < R_min.
- `satellite_target(ctx)`: the satellite to shoot, by default the lowest-HP live
  satellite within reach. Returns the Chmmr when no satellites are left.
- `fire_when_intercept(ctx, target)`: fire when the predicted shot meets the
  target. Lasers fire when the target lies on the laser line within reach.

### Per-ship plans

Each ship is implemented and measured on its own, in this order. Keep a change
only if it raises satellite HP or Chmmr crew dealt without shortening the
average time alive. A win isn't required.

| # | Ship | Plan | Notes and verification |
|---|---|---|---|
| 1 | Thraddash | <ul><li>Lay the A2 flame trail between itself and the Chmmr while satellites are near.</li><li>Fire A1 at the nearest satellite, or at the Chmmr once the trail is absorbing zaps.</li></ul> | <ul><li>In the original game the bait trail beats the Chmmr. Here it is 0-20, dealing 0.6 crew and dying in 4.2 s.</li><li>Investigate first by watching fights: is the Chmmr in `THRADDASH_SLOW_TURNERS`, does our baseline Chmmr follow into the trail, and does the tractor pull the Thraddash in?</li><li>Flames (1 HP) are shot before A1 shots (2 HP), so the trail works as a decoy.</li><li>A1 survives one zap.</li></ul> |
| 2 | Arilou | <ul><li>Hold R ≈ 600–656.</li><li>Fire A1 when a satellite crosses the line from the Arilou to the Chmmr.</li></ul> | <ul><li>The laser aims itself at the Chmmr, and satellites block lasers, so the crossing satellite takes the hit.</li><li>The tractor doesn't affect the Arilou.</li><li>One battery is 10 shots, one satellite.</li></ul> |
| 3 | Supox | <ul><li>Hold the satellite ring for its reach.</li><li>Stream A1 at the target satellite.</li></ul> | <ul><li>Its fire rate equals one satellite's zap rate, so success is uncertain. Its current results leave nothing to lose.</li><li>Phase 1 HP bars make hits visible.</li></ul> |
| 4 | Pkunk | <ul><li>Fly tangentially at R ≈ 600–688.</li><li>Fire continuously, side gun toward the target, as a satellite passes.</li></ul> | <ul><li>Fires up to 3× one satellite's zap rate.</li><li>The tractor pulls it hardest (mass 1).</li><li>Builds on the existing side-gun strafing.</li></ul> |
| 5 | Vux | <ul><li>No movement goal of its own against the tractor.</li><li>While within 256 of any satellite (satellites shoot the ship first), launch limpets at the Chmmr.</li><li>Laser the target satellite or the Chmmr, whichever is lined up.</li></ul> | Limpets (1 HP) are shot down only when the satellites have no ship to shoot. |
| 6 | Orz | <ul><li>Launch marines only when ≤ 1 satellite is left.</li><li>Otherwise shoot satellites with the turret.</li></ul> | Today marines launch below 2 regardless of satellites. |
| 7 | Kzer-Za | Fighters only when 0 satellites are left. | **Already implemented** (`strategies.py`, `fighter_counter`). Confirm by measurement only. |
| 8 | Androsynth | <ul><li>Blazer form at the Chmmr.</li><li>Save battery until close, then go all out.</li></ul> | Satellites don't collide with ships. Verify whether the blazer can hit satellites at all; if not, target only the Chmmr. |
| 9 | Ilwrath | <ul><li>Stay cloaked until in A1 range of the Chmmr.</li><li>Then unload A1 until one ship dies.</li></ul> | Satellites ignore cloaked ships, and the tractor needs a visible target. |
| 10 | Utwig | <ul><li>Hold the shield while in satellite range to stay charged from their lasers.</li><li>Fire A1 at the Chmmr whenever the battery allows.</li></ul> | It can't shield and fire at once. Measure crew dealt, not just wins. |
| 11 | Earthling | <ul><li>Build lateral speed so it orbits the Chmmr instead of being pulled in.</li><li>Use the A2 lasers once close.</li></ul> | <ul><li>Verify whether the A2 point-defence picks satellites. It picks enemy objects by distance.</li><li>A1 can't get through the satellites.</li></ul> |
| 12 | Umgah | Point at the Chmmr and keep the cone on. | No real hope. Verify whether the cone damages satellites. |
| 13 | Slylandro, ZoqFotPik, Spathi, Syreen, Yehat | Try the shared helpers: ring plus satellite targeting. | Keep per ship only if it helps. |

### Follow-ups added during implementation

#### 2.8a Blazer intercept steering (all opponents but two)

- The Androsynth blazer steers toward the intercept point, as it does against
  the Chmmr: the bearing on which the blazer, at its own speed, meets the
  opponent moving as it is. It falls back to the opponent's bearing when no
  intercept exists.
- Exceptions: against the Supox and the Mmrnmrhm it keeps steering straight at
  the opponent.
- Evidence (20 seeds per opponent, intercept everywhere): 202-174 against
  177-186. Gains include the Thraddash 13-5 → 16-0, Melnorme 3-17 → 10-10 and
  Vux 6-0 → 10-0. Losses: Supox 12-8 → 8-12, Mmrnmrhm 7-12 → 4-13.
- Measure again after the change, against all opponents.
- Tests: the blazer turns toward the intercept point against a crossing
  opponent; against the Supox and the Mmrnmrhm it turns toward the bearing.

#### 2.8b Blazer damages Chmmr satellites

- Today satellites collide only with enemy projectiles, so a blazer passes
  through them unharmed. Change the game rule so a blazer touching an enemy
  satellite deals it the blazer's ramming damage (3), as a blazer already
  rams asteroids and projectiles (`_apply_ramming_damage_to_*` in
  `collision_responses.py`).
- The satellite stays on its orbit. The blazer bounces off it, as in the
  original game, the way it bounces off a planet (its velocity reflected about
  the contact normal), and takes no damage from it.
- One hit per contact: a satellite already touching the blazer isn't hit again
  until the contact ends. A blazer at speed 60 overlaps a satellite for about a
  frame, so this guards slow or glancing passes.
- Only the blazer form rams satellites; the base Androsynth hull, like other
  ships, still passes through them.
- Satellite HP bars and the arena satellite-HP metric show the hits.
- Then evaluate the Androsynth strategy against the Chmmr again. Candidates:
  - the current single ram on the Chmmr (38% crew dealt, 80 seeds);
  - ram satellites on the way in (each takes 4 hits), then the Chmmr;
  - hit-and-run passes through the ring aimed at satellites;
  - satellites approached prograde (moving with the satellite's orbit, a slow
    closing speed) and retrograde (against it, head-on).

  Keep whichever deals the most harm, counting satellite HP as the harm scheme
  does.
- Tests:
  - a blazer touching an enemy satellite takes 3 HP from it, once per contact;
  - the base form and other ships still pass through satellites;
  - the satellite's orbit is unchanged by the contact, and the blazer bounces
    away from it;
  - a satellite brought to 0 HP is destroyed.

#### 2.10a Chmmr tractor timing

- Today the Chmmr baseline holds the tractor (A2) only while the opponent is
  beyond 1000 (`LONG_RANGE`), its battery is at least 30%, the opponent isn't
  tractor-immune (Arilou, Slylandro) and isn't cloaked. Each frame held costs
  1 battery and pulls the opponent 12 ÷ its mass toward the Chmmr, at any
  range.
- Change it to use the tractor where it helps the laser (range 600):
  - **Bring a mid-range opponent closer:** the opponent is beyond laser reach
    but near enough that the pull brings it into reach soon (a mid-range band
    starting at 600; its outer edge to be measured, for example 900, 1200 or
    1500).
  - **Keep a close opponent from escaping:** the opponent is within laser reach
    (or just beyond it) and moving away (closing speed below 0).
- Keep the battery, immunity and cloak gates. Measure whether the battery
  threshold should differ between the two uses, and whether the long-range use
  beyond the mid-range band is still worth its battery.
- The tractor pulls inertial ships only, so skip it against inertialess ones,
  where it costs battery for nothing.
- Measure the Chmmr against every opponent, before and after, 20–40 seeds each.
  Then re-measure the Phase 2 ships whose plans depend on the tractor's reach:
  the Orz holds 900–1250 and the Utwig 800–1050, chosen partly to stay under
  today's 1000; re-tune their bands if the new tractor changes their results.
- Tests:
  - pulls an opponent in the mid-range band, and not one beyond it;
  - pulls a close opponent moving away, and not one closing in;
  - no pull against a tractor-immune, cloaked or inertialess opponent, or below
    the battery threshold.

### Measurement

- Measure each ship before and after, 20–40 fights against the Chmmr. Metrics:
  - satellite HP dealt;
  - Chmmr crew dealt;
  - seconds alive;
  - W-L.
- Make the measurement script reusable: extend the baseline arena tooling to
  report satellite HP dealt. It is not part of the unit test suite.

### Tests

- Ring computation: values, and None when R_max < R_min.
- Satellite target choice: lowest HP, then nearest, then the Chmmr when none are
  left.
- Arilou line test: a satellite on the line fires; one off the line doesn't.
- Per-ship gates:
  - Orz marines only at ≤ 1 satellite.
  - Vux limpets only while a satellite is in range of the Vux.
  - Ilwrath stays cloaked until in range.
- Behaviour against non-Chmmr opponents is unchanged.

---

## Phase 3: Planet Lookahead By Agility

Replace the fixed `PLANET_AVOID_HORIZON_SECONDS = 4.0` with a per-ship horizon:

```text
horizon = turn_180_frames + accel_frames + margin_frames
```

- `turn_180_frames`: from `ShipFlight` turning rules.
- `accel_frames`: frames from 0 to `max_thrust`, from `thrust_increment` and
  `thrust_wait`. It is 0 for non-inertial ships, and for the Slylandro's
  constant speed.
- Clamp to [1 s, 4 s] until measured.

Acceptance:

- Planet deaths do not rise.
- Frames claimed by the planet rule fall for agile ships (Arilou, Pkunk, Supox).

Tests: horizon values for an agile ship, a slow ship and a non-inertial ship.

---

## Phase 3A: Pre-emptible Held Weapons

### Problem

Three ships fire weapon 1 by holding it, and can't fire again until they let
go:

| Ship | While A1 is held | On release | Today's baseline |
|---|---|---|---|
| Chenjesu | The crystal flies on. | It bursts into shards. A new crystal needs a release, then a fresh press. | <ul><li>Holds while the crystal still closes on the enemy (`_hold_while_closing_on_enemy`).</li><li>The rule 1 shoot-down includes the Chenjesu, but it presses A1. While a crystal is held, pressing only keeps holding it, so the planned new shot never fires.</li></ul> |
| Kohr-Ah | The saw flies on. | It parks where it is. A new saw needs a release, then a fresh press. | <ul><li>Holds while the saw still closes on the enemy.</li><li>Excluded from the shoot-down (`SHOOT_DOWN_EXCLUDED_SHIPS`).</li></ul> |
| Melnorme | The shot charges. | It fires at the current charge, in the nose direction. | <ul><li>Held from the start, released only when in range and pointing at the enemy.</li><li>Excluded from the shoot-down.</li></ul> |

A shot in flight or charging is kept even when something matters more:
- shooting down an incoming projectile or enemy object, such as a fighter,
  marine, mine or Dogi;
- a better shot at the enemy.

This applies especially when the held shot has little chance of hitting.

### Requirements

1. **Value of the held shot.** Estimate its expected damage to the enemy:
   - Chenjesu and Kohr-Ah: from the predicted closest approach of the shot in
     flight to the enemy, whether it is still closing, and the time to reach it.
   - Melnorme: from the current charge level and whether the enemy is in range
     along the nose.

   A shot that is receding or predicted to miss is worth about 0.
2. **Pre-emption.**
   - A competing goal may take weapon 1 when its value exceeds the held shot's
     value. Competing goals include a shoot-down from the dodge rule and a new
     shot at the enemy or another enemy object.
   - When the held shot is worth about 0, any useful goal wins.
3. **Release mechanics are modelled.**
   - A new shot needs one frame with A1 released, then a fresh press once A1 is
     ready.
   - Plans that fire a new shot (shoot-down options, the dodge rule's
     simulation) start from that release frame. They must not assume holding A1
     fires.
   - The release has its own effect, and options include it:
     - the Chenjesu crystal bursts, and its shards may themselves stop a threat;
     - the Kohr-Ah saw parks as an obstacle;
     - the Melnorme shot fires at its current charge.
4. **Melnorme release as the shot.** An option releases the charging shot
   itself at the threat or enemy once the nose points at it, without waiting
   for full charge or for the enemy to be in range.
5. **Shoot-down exclusions.**
   - Remove the Kohr-Ah and Melnorme from `SHOOT_DOWN_EXCLUDED_SHIPS` once 3 and
     4 model them correctly.
   - Keep a ship excluded if measurement shows the release costs more than it
     saves.
6. **No change for other ships.**

### Measurement

For each of the three ships, before and after:
- crew lost per minute to shots that could be shot down;
- crew dealt per minute;
- W-L.

Use opponents with projectiles or launched objects: Druuge, Kzer-Za, Orz,
Spathi, Chenjesu, Mycon and Earthling. Keep the change per ship only if crew
lost falls without crew dealt falling more.

### Tests

- Chenjesu with a crystal held and an imminent threat on a shoot-down line:
  - it releases, then presses again once ready, firing a new crystal at the
    threat;
  - with no competing goal and the crystal closing, it keeps holding.
- A receding crystal or saw is released for a new shot at the enemy.
- Kohr-Ah: the same release-then-fire sequence; the parked saw remains.
- Melnorme: it releases a partial charge at an imminent threat it points at,
  and keeps charging when nothing competes.
- The dodge rule's simulation includes the release frame for held weapons.
- Strategies for other ships are unchanged.

---

## Phase 4: Discount Half-Life Setting

### Requirements

- The Regimen setting "Gamma" becomes "Discount half-life (s)", h, with a range
  of 1–30 s and a default of 5 s.
- Derived values (FPS = 24):

  ```text
  gamma = 0.5 ** (1 / (h * FPS))
  cutoff_frames = ceil(ln(0.01) / ln(gamma)) ≈ 6.644 * h * FPS
  ```

  | Half-life | Gamma | Cutoff |
  |---|---|---|
  | 1 s | 0.97153 | 160 frames (6.6 s) |
  | 2.9 s (today's 0.99) | 0.99 | 459 frames (19 s) |
  | 5 s | 0.99424 | 798 frames (33 s) |
  | 10 s | 0.99712 | 1,595 frames (66 s) |
  | 15 s | 0.99808 | 2,392 frames (100 s) |
  | 30 s | 0.99904 | 4,784 frames (199 s) |

- At the default 100 s match limit, the cutoff exceeds the match time above
  about 15 s. Most returns then end at the match end instead of the cutoff.
  Samples also wait longer in staging before reaching replay.
- Cutoff warning:
  - Show a warning next to the setting whenever `cutoff_frames` exceeds the
    match frame length currently set on the Regimen tab.
  - Recheck it when either setting changes.
  - Example text: "Credit reaches back further than a match lasts (cutoff 33 s,
    match 30 s); returns will end at the match end."
  - The warning does not block saving or starting.
- Saved configs:
  - Store the half-life.
  - When loading an old config with only gamma, derive h = ln 0.5 ÷ (ln gamma ×
    FPS) and round it to 0.1 s for display.
- A coordinated run requires equal half-lives, as it now requires equal gamma.

### Tests

- Half-life ↔ gamma round trip.
- Cutoff frames at 1, 5 and 30 s.
- The warning appears exactly when the cutoff exceeds the match frame length,
  including after either value changes.
- Old configs load with the derived half-life.
- The coordinated mismatch check uses the half-life.

---

## Phase 4A: Reward Magnitude Steps

### Requirements

- Every reward and penalty weight slider, in both the Classic and Harm schemes,
  takes one of 23 values:

  ```text
  -1.024, -0.512, -0.256, -0.128, -0.064, -0.032, -0.016, -0.008, -0.004, -0.002, -0.001,
  0.000,
  0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256, 0.512, 1.024
  ```

  That is ±0.001 × 2^k for k = 0–10, and 0. Today's values are ±0.01 × 2^k
  for k = 0–12 (up to ±40.96).
- Labels show three decimals ("0.001", "1.024").
- Classic defaults, divided by 40 so they land on the new steps with their
  ratios kept:

  | Component | Today | New |
  |---|---|---|
  | Kill enemy | 40.96 | 1.024 |
  | Reduce enemy crew | 5.12 | 0.128 |
  | Get debuffed | -1.28 | -0.032 |
  | Lose crew | -2.56 | -0.064 |
  | Die | -20.48 | -0.512 |

- Harm defaults: D_enemy and K_enemy 1.024 (1.28 is no longer a step);
  D_self and K_self 0.
- Old configs: divide each stored classic weight by 40 and snap it to the
  nearest step on the log scale, keeping its sign. 0.01 and 0.02 become 0.001
  (the smallest step); 0 stays 0. Every other old step maps exactly, so the
  ratios between components are kept.
- The reward scale falls 40-fold, and so do the value targets. A model trained
  on the old scale predicts values 40 times too large, so resuming one needs
  time to relearn magnitudes. Record a reward scale version in the model
  metadata and warn when resuming a model saved under the old scale.

### Tests

- The value list, its order and labels.
- Classic and Harm defaults.
- Old config migration: 40.96 → 1.024, 5.12 → 0.128, -1.28 → -0.032,
  0.01 → 0.001, 0 → 0.
- The warning on resuming a model saved under the old scale.

---

## Phase 4B: Decay Half-Lives In Batches

### Requirements

- The "Epsilon decay" and "Baseline use decay" Regimen sliders show a half-life
  in batches instead of a per-batch multiplier: the number of batches over
  which the value halves.
- Values: 10, 30, 100, 300, 1,000, 3,000, 10,000, 30,000 and 100,000 batches,
  plus "Off" (no decay), which keeps today's 1.000 setting available.
- Per-batch factor: d = 0.5 ^ (1 / n).

  | Half-life (batches) | Factor per batch |
  |---|---|
  | 10 | 0.93303 |
  | 30 | 0.97716 |
  | 100 | 0.99309 |
  | 300 | 0.99769 |
  | 1,000 | 0.999307 |
  | 3,000 | 0.999769 |
  | 10,000 | 0.9999307 |
  | 30,000 | 0.9999769 |
  | 100,000 | 0.9999931 |
  | Off | 1 |

- Defaults: epsilon 300 batches (today 0.998, a half-life of 346); baseline
  use 100 batches (today 0.995, 138).
- Today's range, 0.950–1.000, covers half-lives from 13.5 batches to Off, with
  most steps below 700 batches. The new list reaches much slower decay.
- Saved configs:
  - Store the half-life ("off" for no decay).
  - When loading an old config with only a factor d, derive n = ln 0.5 ÷ ln d,
    snap it to the nearest value on the log scale, and treat 1.000 as Off.
- Training uses the derived factor, so the decay code is unchanged. The
  current-batch status row shows the half-life.
- The "go to epsilon" no-decay warning uses Off.
- A coordinated run requires equal half-lives, as it now requires equal decay
  factors.
- Tooltips: "Epsilon decay half-life: batches over which epsilon halves.", and
  the same for baseline use.

### Tests

- Half-life ↔ factor round trip for every value.
- Old configs: 0.998 → 300, 0.995 → 100, 0.95 → 10, 1.000 → Off.
- The no-decay warning fires for Off.
- The coordinated mismatch check uses the half-lives.

---

## Phase 5: Harm Reward Scheme

### Concept

A new reward scheme, `harm`, rewards only lasting harm to the opponent, and
optionally penalises lasting harm to the trainee. Every other component is off
in this scheme: point, range, speed, use, battery, debuff and object kills. The
baseline strategy supplies the behavioural guidance those components used to.

The existing scheme stays available as `classic`. The scheme is separate from
the existing placement mode (`legacy`, `shadow`, `causal`). Harm rewards use
causal placement as today:

- Trainee-caused harm to the opponent goes on the causing action's frame.
- Penalties stay on the frame the harm happens.
- Self-inflicted own losses, such as the Druuge crew burn, go on the trainee
  action frame that caused them.
- Opponent crew gains produce no reward or penalty.

### Settings (Rewards tab, harm scheme)

Penalty weights are set separately from reward weights, as they are today.

| Weight | Meaning | Default |
|---|---|---|
| D_enemy | Damage to the opponent | 1.024 (Phase 4A) |
| K_enemy | Kill of the opponent | 1.024 (Phase 4A) |
| D_self | Damage taken, as a penalty | 0 |
| K_self | Own death, as a penalty | 0 |

### Formulas

Symbols:

- V: the damaged ship's cost.
- s = sqrt(V / Vmax), with Vmax = 30, the highest cost in the ship catalog.
- HP: the ship's normal starting crew.
- satHP: normal total satellite HP, 30.
- has_sats: 1 for the Chmmr, otherwise 0.
- p: 0.5 for the Pkunk, otherwise 1.

The same formulas give the reward and the penalty:

- The reward uses the opponent's V, HP, satellites and p, with D_enemy and
  K_enemy.
- The penalty uses the trainee's own values, with D_self and K_self.

```text
Damage = D * s * [(0.5 * p * hp_damage/HP + 0.5 * sat_damage/satHP) / (1 + has_sats) + L]
Kill   = K * s * (ship_kills + sat_kills/3) / (1 + has_sats)
```

The reward on a frame is the change in each value since the previous frame.

Damage definitions:

- Crew means effective crew: crew on board plus launched crew that is away
  (Kzer-Za fighters, Orz marines).
  - Launching or recovering a unit doesn't change effective crew.
  - A unit lost for good is a 1-crew loss at that moment.
  - Harm 3 (2026-12-12) settles each unit still away when the carrier
    dies against the lethal source. Recovery is then impossible. A unit
    destroyed by the same blast contributes one crew loss and no ship kill.
- Pkunk: each life is tracked separately, from that life's starting crew. A
  rebirth's crew refill is not a gain. Damage counts afresh for each life, halved
  by p.
- `hp_damage` is measured differently for the opponent and the trainee.

#### Opponent crew and disability credit in harm 4

Follow [stage 1](PILOT_EFFECTIVENESS_SPEC.md#1-lasting-harm-version-4).
As enemy crew recover, reverse the outstanding credit for the levels
they restore. For example, damaging 8 crew, restoring 6 and damaging 10
pays +8, −6 and +10 crew equivalents. Losses from other causes occupy
levels too. A newly deployed attacker never inherits an earlier
attacker's recovery charges. At death, reduce the hull kill by the
limpet series already attached to it. In the old three-limpet Chmmr
example the kill component now pays 0.5625 alongside 0.9375 in damage.
This supersedes the inconsistent worked examples and checks below.

#### Opponent `hp_damage` through harm 3, superseded by harm 4

The same rule applies to every opponent. For ships that can't gain crew it is
the same as plain damage.

```text
low = opponent's starting crew            (per life for the Pkunk)

on each opponent crew loss from c_before to c_after:
    new_low_amount = max(0, low - c_after)
    if the loss was caused by the trainee:
        hp_damage += new_low_amount        (placed on the causing action's frame)
    low = min(low, c_after)

on each opponent crew gain:
    nothing; low is unchanged
```

- Losses the trainee didn't cause still lower `low`, so the trainee is never
  paid for them later. Examples: planet hits, Druuge crew burn, own fighters
  lost.
- Opponent gains (Syreen pods, Mycon regeneration) neither penalise the trainee
  nor reset `low`. Damage that only undoes a gain earns nothing.
- Total credit can't exceed the opponent's starting crew, so this can't be
  farmed.
- A kill always pays the full starting crew less any new lows the trainee didn't
  cause.
- An opponent Syreen above its starting crew must be brought back below it
  before damage earns anything. This is intended: crew is normalised to the
  normal starting crew.

#### Trainee `hp_damage`: follows the crew level

```text
hp_damage = trainee's starting crew - current effective crew   (per life for the Pkunk)
```

- Every loss raises the penalty and every gain lowers it, from any cause and at
  any level, including above the starting crew.
- The total always equals the net change in crew, so this can't be farmed: crew
  can only be regained after a loss that was penalised by the same amount.
- Crew collected above the starting crew stays at risk, so a Syreen has reason
  to protect it.
- Mycon regeneration lowers the penalty directly, giving it a reason to
  regenerate.
- Gains pay only through D_self, so they earn nothing while D_self = 0.
- Placement:
  - Losses caused by the opponent or the environment go on the frame they
    happen.
  - Self-inflicted losses go on the trainee action frame that caused them.
  - Gains go on the frame they happen.
- For the trainee, the damage term depends only on the crew level reached, not
  the path.

- `L`, limpets:
  - The n-th limpet on a ship is worth 0.25 × 0.5^(n−1), so L stays below 0.5.
  - Limpets already on the ship at fight start set n, so a later Vux continues
    the series.
- `sat_damage`: satellite HP removed. When a Chmmr dies, its surviving
  satellites' HP at that moment is added (see the Chmmr death below).

Kill definitions:

- `ship_kills`: 1 per qualifying death, 0.5 for each Pkunk death.
- `sat_kills`: satellites destroyed, plus those still alive when the Chmmr
  dies.
- **Chmmr death** (D16): a Chmmr's surviving satellites are destroyed with it,
  so its death credits their HP to `sat_damage` and their number to
  `sat_kills`, for the opponent's death only when the trainee caused it. The
  ledger records their HP on the death event
  (`SURVIVING_SATELLITE_HP_KEY`), before the dead ship's cleanup zeroes it.
  Satellite events after the death count for nothing.
- **Utwig disarm** (D18): a Utwig regenerates no battery and refills only by
  absorbing hits with its shield, so once it can't raise the shield it never
  will again. It is disarmed when a frame leaves it with too little battery
  for the shield, the shield down and no absorbed energy still to come
  (`Utwig.shield_lost_for_good`); a shield still up at 0 can absorb a hit and
  recover. The disarm is worth half its kill, `0.5 × s` (`DISARM_SHARES`),
  counted as damage once per life from any cause: its own shield's upkeep,
  a Dogi drain. The kill pays the other half, `0.5 × s`, plus the disarm if
  it hadn't happened, credited with the death only when the trainee caused
  it. A Utwig already disarmed when first tracked pays nothing for it. A
  disarm goes on the trainee's action frame when the last drain carries the
  trainee's credit (a Dogi), else on the frame it happens: shield upkeep
  carries none.

### Checks of the formulas

- **Kill:** a full kill gives exactly K × s for every ship.
  - A Chmmr kill is (1 + 3/3) ÷ 2 = 1. Each satellite is worth 1/6 and the ship
    itself 1/2. Satellites still up when it dies count as killed with it, so
    every Chmmr kill pays 1.
  - The Pkunk's 0.5 per death averages about 0.93 kills per Pkunk.
  - A Utwig kill pays 1 by any route: 0.5 for the disarm and 0.5 for the
    death, or both with the death if it was never disarmed.
- **Damage:**
  - Killing all crew gives 0.5 × D × s. A Chmmr's crew and satellites share
    that half: (0.5 + 0.5) ÷ 2 = 0.5, whether its satellites were shot down or
    went with it.
  - Limpets aren't divided, so a limpet is worth the same on every ship of the
    same cost. With limpets at their 0.5 limit, the total is exactly D for every
    ship, the Chmmr included. Any finite number of limpets leaves it just short.
  - This is intended. Limpets, the first especially, cripple a ship, while a
    ship down to 1 crew can still fight at full strength.
- **Chmmr and Kohr-Ah** (both cost 30, s = 1): killing either is worth
  0.5 D + K by any route, so 1.5 when D = K = 1.
- **Vux vs Chmmr example** (D = K = 1.28, s = 1):
  - 3 satellites destroyed;
  - 3 limpets (L = 0.4375);
  - all crew and the kill.

  Damage is (0.5 + 0.5) ÷ 2 + 0.4375 = 0.9375 D = 1.20, plus the kill 1.28,
  total 2.48. With limpets at their limit it would be 1.0 D = 1.28, total 2.56.
- **Opponent Mycon example** (starting crew 20):

  | Step | Crew | Low-water mark | Trainee credit |
  |---|---|---|---|
  | Trainee hits for 8 | 12 | 12 | +8 |
  | Mycon regenerates 6 | 18 | 12 | 0 |
  | Trainee hits for 10 | 8 | 8 | +4 (only the part below 12) |
  | Planet hit for 3 | 5 | 5 | 0 (not trainee-caused) |
  | Trainee kills it | 0 | 0 | +5 |
  | **Total** | | | **17** |

  - Following the opponent's crew level would also total 17, but would put a
    −6 on whatever the trainee was doing when the Mycon regenerated. The
    new-low rule avoids that.
  - If the Mycon regenerated to full and survived, the trainee would keep its
    +8. The Mycon had to spend battery to regenerate, and the credit is
    bounded.
- **Trainee Syreen example** (start 12, max 42):

  | Step | Crew | Penalty change |
  |---|---|---|
  | Collects 8 | 20 | −8 (credit) |
  | Loses 5 | 15 | +5 |
  | Regains 5 | 20 | −5 (credit) |
  | Collects 2 | 22 | −2 (credit) |
  | Loses 9 | 13 | +9 |
  | **Net** | | **−1, a credit of 1 crew, equal to the net change** |

  - The most a trainee Syreen can be credited is 30 crew above its start:
    0.5 × 30/12 × D_self × s = 1.25 × D_self × s.
  - Crew the song pulls off the opponent is separately opponent damage, paid
    through D_enemy under the new-low rule.

### Attribution

Rewards (opponent harm):

- Only harm the trainee caused counts: the ledger's causal source resolves to
  the trainee. That includes:
  - satellite lasers fired by a trainee Chmmr;
  - marines and fighters launched by the trainee.
- Opponent crew losses not caused by the trainee earn nothing. Examples:
  - planet and asteroid hits;
  - Druuge crew burn;
  - Shofixti self-destruct;
  - fighters or marines lost to the environment.
- Opponent losses the trainee didn't cause still lower the opponent's
  low-water mark. Opponent gains change nothing (see "Opponent `hp_damage`").
- No kill credit for opponent deaths the trainee didn't cause. This matches
  today's factors, which are 0 for planet, Druuge A2 and Shofixti A2 deaths
  (`_enemy_death_reward_credit`).

Penalties (own harm):

- Every own loss counts, whatever the cause, and every own gain counts back
  (see "Trainee `hp_damage`"). Self-inflicted losses count too:
  - Druuge crew burn;
  - Shofixti self-destruct, as both crew damage and a death;
  - launched crew lost for good to enemy fire, asteroids or the planet.
- Notes on launched crew:
  - Kzer-Za fighters route around the planet but can die on asteroids.
  - Orz marines avoid the planet but can hit it under adversarial conditions.
- The harm scheme penalises launched crew only when it is lost for good, not at
  launch. Unlike the classic causal escrow, nothing is charged at launch and
  refunded on recovery.

### UI and storage

- A two-position slider at the top of the Rewards pane switches between Classic
  and Harm. The pane has room for it.
- The pane shows the four harm weights in Harm and the existing sliders in
  Classic.
- Harm weights are stored under new keys. The magnitudes differ from the classic
  per-crew components, so reusing those keys would misread old weights.
- Old configs load as `classic`.
- The console's reward table lists the active scheme's components, each as the
  mean weighted return per sample, as for the classic components. Raw harm
  totals per fight (damage, kill and the two penalties) are deferred.

### Tests

- Damage and kill values for:
  - a 6-crew ship and a 30-cost ship;
  - the Chmmr with satellites;
  - Pkunk damage and deaths, halved, including rebirth;
  - the opponent new-low rule, using the Mycon example: gains ignored, damage
    that only undoes a gain unpaid, losses the trainee didn't cause lowering
    the mark without credit, and a new low partly crossed by one hit;
  - the opponent new-low rule against a ship that can't gain crew, equal to
    plain damage;
  - trainee crew-level following, using the Syreen example: the penalty total
    equals the net crew change, and gains above the start are credited;
  - Pkunk per-life tracking for both the opponent and the trainee;
  - a limpet series continuing from existing limpets.
- Per-frame change rewards sum to the formula totals over a fight.
- Opponent losses the trainee didn't cause earn nothing. Own self-inflicted
  losses are penalised.
- Launched crew:
  - recovered crew costs and earns nothing;
  - trainee-destroyed enemy fighters count;
  - own fighters lost to asteroids are penalised.
- No kill credit for opponent planet, Druuge A2 or Shofixti A2 deaths.
- Causal placement: damage goes on the origin frame, penalties on the effect
  frame.
- Old configs load as classic, and the harm keys round-trip.
- The scheme slider switches the visible weights and persists.

### Expected training impact

- Rewards are sparser and noisier.
- Pair the scheme with a longer half-life (Phase 4) and slower epsilon and
  baseline-use decay.
- Future option, not in scope: a small, decaying imitation term toward baseline
  actions if learning stalls without shaping.

## Phase 5B: Training Toward Deployment Harm

Recorded 2026-11-24.

### Goal

Each ship's goal is the most lasting harm one deployed ship deals before it is
destroyed for good. Pkunk rebirths count as the same ship. This is the
screen's deployment score (D12). Training with the harm scheme should optimise
the same quantity.

With `D_self = K_self = 0`, a causal trajectory already pays the harm the
trainee causes until it dies, so a death costs it all the harm it would have
dealt later. Before this phase, training departed from the goal in four ways.
Each is fixed below.

### Changes

1. **The survivor of a kill keeps flying.**
   - Before: after the trainee killed its opponent, it flew alone for 3 s
     (`TRAINING_POST_OPPONENT_DEATH_FRAMES`). Then its reward trajectory ended.
     Coordinated sessions started a new battle with a fresh trainee; independent
     sessions kept the ship but opened a new trajectory. Crew kept through a
     kill was worth nothing.
   - Now, in causal and shadow modes, the trainee keeps its ship, condition
     and trajectory when the replacement opponent enters after the pause.
     Episode records still close at each kill. Legacy mode is unchanged.
   - A trajectory now ends only at the trainee's permanent death or the
     window's end (`reward_trajectory_ends`, `keeps_battle` in
     `coordinated_simulation.py`).
2. **The window's end is a time cut, not a death.**
   - Before: returns still open when the window ran out ended there, exactly
     like a death. The observation has no clock, so the network could not
     tell the two apart. For a ship alive at the end of a 1,200-frame window,
     the average share of its future harm left out was 14% at a 5 s
     half-life, 28% at 10 s, 39% at 15 s and 59% at 30 s.
   - Now the window's final flush completes each return cut short n frames
     before the end with `gamma ** n × V`. V is the trainee network's largest
     action value for the final state (`bootstrap_state_value`). Returns that
     end at a death stay as they are.
   - Samples record `time_truncated` and `bootstrap_return`. The reward
     component totals exclude the bootstrap.
   - V is 0 when the trainee is out of play at the end (awaiting rebirth or
     entering), as its observation would show a ship the network has never
     valued.
   - The parent computes V with the current model when the window finishes.
     A worker returns the final observation with the window's last step
     (`FrameSteppedResult.bootstrap_observation`) and applies the value it
     receives (`FinishWindowCommand.bootstrap_value`). The replay format is
     unchanged.
   - The independent loop no longer treats its last frame as terminal, so
     its returns also go through the final flush.
3. **Pkunk are reborn in training as in a real battle.**
   - Both sides roll the game's rebirth chance. On success, training runs the
     real battle's sequence with the same functions, with identical timing
     (see "Pkunk rebirth" under "Verified Game Facts"). On failure, the
     ordinary replacement follows.
   - A rebirth is not a training death. The trajectory stays open, the harm
     tracker starts the new life as before, and kill credit stays 0.5 per
     death.
   - From death to the end of entry the trainee's frames are simulated and
     rewarded, but yield no samples, and its actions do nothing.
   - While a rebirth is pending the battle is still running, although that
     ship is not alive (`training_rebirth_pending`, checked by both loops'
     terminal tests).
   - The training loops switch it on (`enable_training_rebirth`). The
     baseline arena leaves it off, so screens are unchanged.
   - The rebirth count is not added to observations, by decision (D13).
   - When the trainee comes back into play, its held action is dropped
     (`reset_exploration_span`), so its first frames back make a fresh,
     sampled decision rather than continue one made out of play. Workers
     report this as `FrameSteppedResult.trainee_reentered`.
4. **Kzer-Za fighters are removed with their carrier, in every battle.**
   - Before: fighters kept attacking after the Kzer-Za died, as in UQM
     (`urquan.c` keeps tracking when the mothership's crew is 0), from
     `a21ad27`. Their link to the dead ship was cut, so their damage was
     credited to no ship, in training and in the screen.
   - Now they follow every other weapon: they are removed when the dead ship
     is cleaned up, at its final explosion in a real battle and at once in
     training. This departs from UQM.

5. **Training reports the goal: harm per trainee life.**
   - Each window or round reports `harm_dealt`, the raw damage and kill
     credit the trainee caused (Phase 5 formulas before the reward weights),
     and `trainee_lives`. A window starts one life, and each permanent
     trainee death with time left adds one. A rebirth is the same life.
   - The units are those of the baseline screen's harm per deployment.
     Training lives start with random crew rather than the screen's
     strong/weak cells, and one still alive at the window's end supplies
     the harm so far.
   - The harm tracker runs under every scheme for this, but its amounts
     reach the reward only in the harm scheme.
   - Batch and evaluation log lines show `Harm/life` (this batch, and the
     rolling group). The grouped CSV adds "Harm per life" and "Average Harm
     per life", and the evaluation CSV adds "Harm per life". Older CSV files
     gain the columns, empty for earlier rows. Saved batch history keeps both
     totals.
   - Reported returns ("Score", the live return) leave out the bootstrap
     (`MatureTrainingSample.reward_return`), so they never include the
     network's own value estimate. Replay targets keep it.
   - Kill and death counts now mean different things: a survivor keeps
     scoring kills, and a rebirth is not a death. Histories from before
     Phase 5B are not comparable.

### Unchanged

- Starting strength is already randomised for both sides, at battle start and
  at every respawn: crew uniformly from 1 to full, and Chmmr satellite HP.
- The discount half-life is set when training is configured. Harm training
  should use a longer one than the 5 s default, such as 10–15 s.
- Pacing needs no reward term: a harm-only reward pays nothing for stalling.
- `run_coordinated_fixed_frame_window` is used only by tests and keeps the
  old lifecycle.

### Caveats

- V is the network's own estimate. Early in training it is poor, so cut
  returns are noisier until it improves. The largest action value is
  optimistic while exploration is high.
- A retained survivor lives longer, so more returns reach the window's end
  and use V.
- A trajectory's first frame is always sampled (the action-hold rule in
  `stage_decision`). A trajectory never starts while the trainee is out of
  play, since a rebirth keeps the trajectory open.

### Tests

- `tests/test_training_gameplay.py`: a training Pkunk's death, hiding,
  rebirth and entry fall on the same frames as a real battle's, with full
  crew and battery. A rebirth is not a death, keeps the opponent, and skips
  the replacement pause on the opponent side. A failed roll respawns
  normally. An opponent death during the trainee's rebirth keeps the
  trainee. With rebirth off, the ordinary respawn is unchanged. A pending
  rebirth is not a resolved battle in either loop.
- `tests/test_training_rewards.py`: a time-cut flush adds `gamma ** n × V`
  and leaves component totals alone. A flush without V, and a death, add
  nothing. A non-finite V is refused.
- `tests/test_coordinated_training.py`:
  - The worker keeps the battle and a single trajectory through a kill in
    causal mode, and still starts a new battle in legacy mode.
  - The returns differ by exactly `gamma ** n × V`, and the last step alone
    carries the final observation.
  - Out-of-play frames yield no samples and no final observation.
  - The worker-backed and in-process parents both finish with the value of
    the final state from the record's model.
  - A window adds the harm of every battle it held and counts each new
    trainee; its reported return is the same with or without V.
  - Coming back into play is reported once, and the in-process runtime then
    drops the held action.
- `tests/test_training_orchestration.py`: the independent loop keeps one
  trajectory through a kill (causal) or two (legacy). Its returns gain
  exactly `gamma ** n × V` at the round's end. Out-of-play frames yield no
  samples, and V is then 0. A trainee death adds a life only with time left.
  The reported return leaves out V. Re-entry drops the held action once.
- `tests/test_training_session.py` and `tests/test_action_frame_span.py`:
  harm per life is summed over rounds and rolling groups, survives the saved
  history (older entries read as 0 lives), appears in the batch and
  evaluation lines at the same column, and is added to older grouped and
  evaluation CSV files.
- `tests/test_ship_actions_characterization.py`: a Kzer-Za fighter is removed
  with its dead carrier.
- Real battles, baseline-guided, 2,400 frames: harm per life came out the
  same under the harm and classic schemes for the same play (Spathi vs
  Earthling 0.227 over 6 lives, Pkunk vs Orz 0.705 over 9).

---

## Phase 6: Shared Prioritised Behaviours (last, one ship at a time)

### Target structure

Control priority is decided per control (turn, thrust, A1, A2), as today. Shared
behaviours, each with per-ship parameters and gates:

1. Avoid damage:
   - dodge with a brief turn, then resume the movement goal;
   - shoot down threats;
   - run from threats, as a new option.
2. Avoid the planet, with the Phase 3 horizon.
3. Leave opponent weapon range while recharging, when battery is below the cost
   of the next useful shot.
4. Hold a distance band. This one behaviour covers both "optimal weapon range"
   and "as far as possible", with a preferred side for wrap-around.
5. Keep moving.
6. Fire: from predicted outcomes up close, by rule at long range.
7. Mode switch (Androsynth, Mmrnmrhm), plus a per-ship slot for unique specials:
   Umgah cone, Syreen song, Orz marines, Kzer-Za fighters, shields.

### Schema

The table is `SHIP_BEHAVIOURS` in `src/training/baseline/behaviours.py`. A
moved ship's strategy is `strategies.shared`, which runs the ship's entry. The
controller runs rules 0 and 1 first and keep moving last, as for every ship.
In between, `shared` runs in this order, each part claiming only the controls it
sets:

1. specials;
2. mode switch;
3. recharge, or else the band;
4. weapon 1, then weapon 2.

The schema was checked against every current strategy, so each behaviour has a
place in it:

| Part | Settings | Covers |
|---|---|---|
| Opponents | `opponents`: the fields that differ against a named opponent. | Per-opponent branches such as the `_<ship>_vs_chmmr` rules, and per-opponent sets such as `ORZ_KITE_OPPONENTS`. |
| Avoid damage (rule 1) | `evade`, `evade_headings`, `shoot_down`, `run_from_threats`. State-dependent gates stay functions (`strategies.EVADE_GATES`). | Dodging, shoot-downs, running. |
| Planet (rule 0) | `planet_horizon_frames`; None uses the Phase 3 horizon. | Rule 0. |
| Recharge | `recharge_battery`, `recharge_resume` (hysteresis), `recharge_run_offset`. | <ul><li>The flee-at-half-battery rules (Spathi, Pkunk).</li><li>Recharging from empty to full (Shofixti, Umgah).</li><li>Fleeing at 30% (Supox, ZoqFotPik) and at 10% (Androsynth).</li></ul> |
| Band | `Band`: `near`, `far` (None means as far as possible), `outside_reach_margin`, `min_width`, `approach_speed`, `inside` (free, face or orbit), `run_offset`. | <ul><li>`approach_range` and `keep_standoff` users.</li><li>`avoid_opponent`: as far as possible.</li><li>`approach_opponent`: a near edge of 0.</li><li>The Supox's band outside the opponent's reach.</li><li>Orbiting the Chmmr (Earthling, Slylandro).</li></ul> |
| Weapons | `WeaponUse` per weapon, one of: <ul><li>`aimed`: range fraction, battery reserve, whether it may turn the nose, satellite targets, aim tolerance;</li><li>`launch`: a self-aiming shot fired whenever it would outrun the ship;</li><li>`defend`: imminent hit within a time, or crew lost;</li><li>`special`.</li></ul> | <ul><li>Aimed shots and their battery reserves (ZoqFotPik tongue, Syreen song, Thraddash burn, Vux laser, Arilou teleport).</li><li>Homing launches (Spathi missile).</li><li>Satellite shots.</li><li>Shields (Utwig, Yehat), the Arilou teleport, the Thraddash afterburner dodge.</li></ul> |
| Mode switch | `form_switch` names a rule in `strategies.FORM_SWITCHES`. | Androsynth blazer, Mmrnmrhm forms. |
| Specials | `specials` names rules in `strategies.SPECIAL_RULES`, run in order. | <ul><li>Escorts: Kzer-Za fighters, Chenjesu Dogi, Orz marines.</li><li>Held weapons: Chenjesu, Kohr-Ah, Melnorme.</li><li>Resources: Mycon regeneration, Druuge crew for battery, Pkunk insults, Slylandro asteroids, Syreen crew pods.</li><li>One-off abilities: Ilwrath cloak, Chmmr tractor, Shofixti glory device, Kohr-Ah gas, Earthling point defence, Druuge recoil escape.</li><li>Unique movement: Umgah cone and hop runs, Supox slides, Pkunk passes, Vux blind-side approach and keep-away, Thraddash tail burn, gravity whips.</li></ul> |

Not yet in the schema:

- a preferred wrap-around side for "as far as possible";
- firing from predicted outcomes up close (behaviour 6).

Each will be added when the first ship that needs it moves.

### Evaluation

#### Screening by fleet ship committed (2026-11-24)

For the first screen, measure the lasting enemy harm attributable to **one
ship selected from the fleet**. Each seed and starting condition contributes
one observation. Use this objective from the first comparison, including
challengers screened out by the old method. Keep the 50-second respawn score
alongside it to show which decisions change.

**Current matchup decisions.** Keep Orz's satellite standoff against Chmmr.
Spathi waits two seconds outside gun range before returning against Utwig
(`a5073bf`), and keeps its previous rule against Yehat. Utwig uses its
usual 500–900 band against Spathi (`ad91445`). No screened Utwig setting
met the 10 s limit against the two-second return in the last reciprocal
round. Pair settling later closed this: the Utwig dropped its band against
the Spathi, +3.760 [+3.659, +3.861] on confirmation with its P90 longest
quiet spell 20.29 s to 12.21 s, within the 15 s limit (see "Pair settling
results").

- Start both sides in the existing strong/weak matrix. A survivor keeps its
  crew, equipment and condition when the next opponent of the screened type
  enters with its side's assigned starting condition. Tally Phase 5 damage
  and kill credit through the survivor's final exchange. Credit effects
  already in flight to their original ship. An ordinary replacement starts
  a different deployment.
- Use one 1,200-frame cap across the deployment. A ship still alive at the
  cap supplies the harm observed so far. Report that share, especially when
  interpreting long-lived strategies. Elapsed time earns zero harm.
- A Pkunk deployment includes its original hull and every natural rebirth.
  The successive conditional chances are 70%, 21%, 6.3%, and so on. This
  gives 1.8564 hulls on average. A successful roll restores full crew and
  battery even from a weak start. Carry the spent rebirths into the next
  opponent. A failed roll records one fleet elimination. Sum outgoing harm
  across the deployment and retain Phase 5's half weights for crew damage to
  the Pkunk and individual Pkunk hull destructions. Record the fleet
  elimination as a diagnostic. Use the game's rebirth on either side and
  pair hidden rolls by seed, cell, side, deployment and attempt number. A screen involving Pkunk
  requires battle-mode rebirth handling. The baseline arena still issues
  fresh replacements on every destruction. Training uses the battle's
  rebirth since Phase 5B (`enable_training_rebirth`), which a Pkunk screen
  can switch on for the arena too.
- Measure pace by each deployment's **longest stretch without a credible
  attack** by the evaluated ship. Include the opening and trailing gaps and
  the entire active span of a ship that never attacks. Pause the inactivity
  clock when either side is unavailable, including forced re-entry. A hit,
  a defended attack or a shot on course to hit can sustain pressure while
  kiting. A launch out of reach earns nothing. Report the 90th percentile
  of these longest gaps and the share with no credible attack.
- For this pilot, preselect a **10 active second** limit on the 90th
  percentile (nearest rank). This is a pacing target to test in play. Rank
  pace-eligible settings by mean deployment harm. A challenger needs a
  clear gain on the paired confirmation fights (95% interval excludes zero
  and difference exceeds 5% of the larger mean) to displace an eligible
  incumbent. An eligible challenger to an incumbent that misses the pace
  target must also be at least tied on deployment harm in both blocks.
  If every setting misses the pace target, or the pace-eligible settings
  clearly sacrifice harm, retain the incumbent for review. Report the harm
  leader and the measured gap even when the incumbent misses the target.

**First screen.** Fly Orz against Chmmr and Spathi against Utwig with the
current opponent rules, 64 directions, five-frame perception delay and all
four starting cells. Use seeds 0–19 for selection and fresh seeds
1000–1019 for confirmation. Rerun the alternatives on both seed blocks so
both ranking methods can be audited. This pilot uses the 20-seed paired
matchup protocol from the play notes. Broader rollout can proceed one
matchup at a time using the existing paired screening rounds.

| Evaluated ship | Settings flown against the current opponent |
|---|---|
| Orz vs Chmmr | Incumbent satellite standoff, base 907–1,296 band, former 1,550–1,800 standoff, registered 900-unit dash from the incumbent band |
| Spathi vs Utwig | Incumbent without a band, base 756–1,080 band, former 900–1,300 anti-Utwig band (from `32e76af`), earlier approach-and-recharge strategy |

All band challengers use the current weapons and shared rules. For these
two matchups, an active pressure frame is a credited hit, a shield-absorbed
shot, a hostile marine aboard, or an outgoing damaging shot on course to
touch the enemy hull or a live Chmmr satellite within the next 12 frames.
An outbound marine must threaten the enemy ship itself. Project current
relative velocity on the wrapped arena, use both collision radii and limit
the projection to the shot's remaining lifespan. Treat an intercept as an
opportunity that could force a response. The quiet clock pauses during the
forced wait for the next opponent. The game removes the Orz's and Spathi's
weapons when their owner dies, so the pilot can extract both scores from
one replay, including the fatal frame. The historic respawn total continues
to frame 1,200.

#### First fleet-deployment screen results (2026-11-24)

**Retain both incumbents for review.** Four settings per matchup flew on
20 selection seeds and 20 disjoint confirmation seeds, each in all four
cells, for 1,280 fights. Each table entry covers 80 fights per seed block.
The difference is confirmation deployment harm minus the incumbent's on
the same seed and cell, with its paired 95% interval. The final two columns
count confirmation deployments. A surviving ship could deal additional
harm beyond the cap.

| Ship and setting | Selection harm per deployment | Selection P90 gap | Confirmation harm with respawns | Confirmation harm per deployment | Paired difference [95% CI] | Confirmation P90 gap | No threat / 80 | Alive at cap / 80 |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| Orz incumbent standoff | 0.607 | 11.83 s | 0.682 | **0.635** | reference | 10.08 s | 0 | 65 |
| Orz base band | 0.174 | 4.50 s | **0.850** | 0.143 | −0.492 [−0.646, −0.338] | 3.96 s | 1 | 0 |
| Orz far band | 0.311 | 46.75 s | 0.312 | 0.296 | −0.339 [−0.459, −0.219] | 48.29 s | 5 | 73 |
| Orz dash | 0.270 | 6.58 s | 0.659 | 0.231 | −0.404 [−0.538, −0.271] | 6.96 s | 4 | 1 |
| Spathi incumbent, no band | 0.220 | 42.21 s | **0.320** | **0.208** | reference | 34.42 s | 2 | 28 |
| Spathi base band | 0.106 | 11.46 s | 0.123 | 0.050 | −0.158 [−0.252, −0.064] | 12.21 s | 0 | 12 |
| Spathi old standoff | 0.029 | 36.42 s | 0.014 | 0.014 | −0.194 [−0.286, −0.102] | 36.50 s | 1 | 79 |
| Spathi earlier approach | 0.157 | 12.58 s | 0.135 | 0.122 | −0.086 [−0.190, +0.017] | 11.12 s | 0 | 73 |

Confirmation harm per deployment by starting condition, 20 fights per
cell. The first letter describes the evaluated ship and the second its
opponent (S = strong, W = weak).

| Ship and setting | SS | SW | WS | WW |
|---|---:|---:|---:|---:|
| Orz incumbent standoff | 0.005 | 1.473 | 0.002 | 1.060 |
| Orz base band | 0.016 | 0.412 | 0.009 | 0.135 |
| Orz far band | 0.003 | 0.964 | 0.000 | 0.218 |
| Orz dash | 0.017 | 0.856 | 0.005 | 0.044 |
| Spathi incumbent, no band | 0.077 | 0.421 | 0.064 | 0.271 |
| Spathi base band | 0.055 | 0.127 | 0.009 | 0.010 |
| Spathi old standoff | 0.017 | 0.017 | 0.011 | 0.012 |
| Spathi earlier approach | 0.059 | 0.196 | 0.058 | 0.176 |

**Orz vs Chmmr.** With respawns, the base band deals 0.169 more harm
[+0.061, +0.276], which wins the old comparison. Its starting Orz lasts
7.26 s on average, and all 80 are lost before the cap. Under the deployment
score the incumbent leads it by 0.492. Against weak Chmmrs (one satellite)
the incumbent deals 1.267 vs 0.274 harm per deployment. The 40 starting
Orz destroy 84 weak opponents. Against strong Chmmrs the corresponding means are 0.003
and 0.012, with zero kills for either. The incumbent's confirmation P90
misses the pace target by two frames (242 vs 240). Both faster challengers
clearly lose deployment harm. Short gaps can also reflect an early death.

**Spathi vs Utwig.** The incumbent leads on mean harm under both scores,
but has a 34.42 s P90 quiet gap. The older approach cuts that to 11.12 s
and puts the Utwig under pressure in all 80 confirmation fights. Its harm
difference is inconclusive and it misses the pace target in both blocks.
The old standoff survives 79 of 80 fights to the cap while dealing only
0.014 harm per deployment. All four settings exceed the pace target.

Reproduce from the repository root at `190c4bc`, which includes the pilot
runner and the baseline from `7401937`. Its CSV records each setting, seed, cell, both scores,
active and pressure frames, longest gap, opponent ships destroyed and the
deployment's end frame and cap status.

```text
python -m src.training.baseline.deployment_pilot --workers 20 --csv deployment_pilot.csv
```

#### Spathi's return to firing range

Keep the Orz standoff. Against Utwig, compare the current Spathi and its
earlier approach with two ways of returning after a dodge. Both give the
existing planet and projectile avoidance first claim, and use the current
guns. One closes in at an angle when the battery has the three units needed
for a rear missile, with outer distances of 432, 648, 864 or 1,080. Also try
veering away inside 320 with the 648 outer distance. The other turns onto
the gun's lead when it has the two units for a gunshot, thrusts once facing
within 60 degrees, and releases steering within 432, 648 or 864. A fourth
aimed version approaches off the Utwig's nose outside 648.

Select on seeds 0–19 in all four cells using the deployment and pace rules
above. Take the eligible challenger with the highest mean deployment harm
to a paired confirmation against the incumbent on 100 fresh seeds
(2000–2099). If a matchup override changes, recheck the opponent's
reciprocal override against the promoted rule.

The aimed returns at 432, 648 and 864 dealt 1.549, 1.412 and 1.572 harm
per starting Spathi on selection. The flanking approach dealt 1.569.
All four stayed under the 10 s pace limit in every fight. The five
distance-band alternatives dealt 0.019–0.194. The incumbent dealt 0.220.
The 864-unit return had the highest eligible mean and went to confirmation.
The differences among the top aimed settings were small on selection.

| Spathi vs Utwig, seeds 2000–2099 | Harm per starting Spathi | P90 longest quiet spell | More than 10 s / 400 | Utwigs destroyed | Spathi alive at 50 s / 400 |
|---|---:|---:|---:|---:|---:|
| Previous rule | 0.180 | 34.46 s | 228 | 54 | 148 |
| Return on gun lead to rear-missile range | **1.609** | **4.33 s** | **0** | **590** | **336** |

**Promote the return against Utwig.** The paired gain was +1.429 harm per
deployment (95% CI +1.349 to +1.509). The starting Spathi can destroy
multiple Utwigs. Its own replacement never contributes to this score.
There were 880 selection fights and 800 confirmation fights. To reproduce
both blocks with the opponent and incumbent as tested, use commit `190c4bc`.

```text
python -m work.measurements.return_screen Spathi Utwig --first 0 --seeds 20 --csv select.csv
python -m work.measurements.return_screen Spathi Utwig --first 2000 --seeds 100 --variants default aimed_864 --csv confirm.csv
```

The next test flies Utwig against this promoted Spathi. Compare its
756–1,080 predictive band with its base band, no band, nearer and farther
predictive bands, facing the opponent inside the current band, and its
earlier strategy. Use seeds 0–19 for selection and 3000–3099 for any
confirmation. Also test whether the winning Spathi rule transfers to
Yehat, the other shield opponent it met with the same no-band strategy.
Compare that one rule directly on 0–19 and, if eligible, 4000–4099.

#### Utwig's response and the Spathi transfer to Yehat

With the promoted Spathi at `b01beea`, the Utwig selection screen gave
the following results. Each row covers the same 80 starting deployments.

| Utwig strategy against Spathi | Harm per starting Utwig | P90 longest quiet spell | More than 10 s / 80 |
|---|---:|---:|---:|
| Current 756–1,080 predictive band | 0.159 | 38.67 s | 71 |
| Earlier strategy | 0.627 | 21.58 s | 63 |
| Usual 500–900 band | **1.912** | **9.00 s** | **8** |
| No band | 5.258 | 10.79 s | 9 |
| Nearer 529–756 band | 0.573 | 26.54 s | 57 |
| Farther 983–1,404 band | 0.027 | 45.25 s | 79 |
| Face Spathi within the current band | 0.085 | 40.33 s | 70 |

Only the usual band qualified for confirmation. If it wins, test Spathi
against the new Utwig with the previous no-band strategy, the earlier
approach, the 432- and 648-unit aimed returns, the flanking pass and
the 0–1,080 band. Use the same 0–19 selection seeds, then 5000–5099 for
any confirmation.

**Promote Utwig's usual 500–900 band against Spathi.** The 100 fresh
confirmation seeds gave a paired gain of +1.906 harm per starting Utwig
(95% CI +1.771 to +2.040). Removing the Spathi-specific band makes the
Utwig use its standard movement and preserves its shield and firing rules.

| Utwig vs promoted Spathi, seeds 3000–3099 | Harm per starting Utwig | P90 longest quiet spell | More than 10 s / 400 | Spathi destroyed | Utwig alive at 50 s / 400 |
|---|---:|---:|---:|---:|---:|
| Previous 756–1,080 band | 0.094 | 38.12 s | 362 | 32 | 15 |
| Usual 500–900 band | **2.000** | **9.67 s** | **34** | **807** | **185** |

To reproduce the reciprocal selection and confirmation or the Yehat
transfer, use the following commands at `b01beea`.

```text
python -m work.measurements.return_screen Utwig Spathi --first 0 --seeds 20 --csv utwig_select.csv
python -m work.measurements.return_screen Utwig Spathi --first 3000 --seeds 100 --variants default base_band --csv utwig_confirm.csv
python -m work.measurements.return_screen Spathi Yehat --first 0 --seeds 20 --csv yehat_select.csv
```

**Keep the existing Spathi vs Yehat rule.** On the direct transfer test,
harm fell from 0.097 to 0.016 per starting Spathi (paired difference
−0.080, 95% CI −0.135 to −0.026). The P90 gap fell from 31.21 s to
3.00 s. All 80 Spathi using the new maneuver died before the cap, with
zero kills. The incumbent destroyed five Yehats and 16 Spathi survived.
The transfer failed the selection rule, so it received no confirmation.

After both sides have settled, measure each ship's current rule against
its pre-screen rule, facing the final opponent in both cases. Reserve
seeds 6000–6099 and all four starting cells for this comparison. This
reports the effect of each change with both ships' responses in play.

#### Spathi recheck against the 500–900 Utwig

With both changes in place at `ad91445`, the 864-unit return led on harm
against Utwig in the second recheck round. No challenger qualified for
confirmation. That round kept the immediate return for the independent
comparison below.

| Spathi strategy against the final Utwig | Harm per starting Spathi | P90 longest quiet spell |
|---|---:|---:|
| Return on gun lead to 864 | **0.302** | 3.79 s |
| Previous rule | 0.269 | 33.38 s |
| Earlier approach | 0.239 | 10.12 s |
| Return on gun lead to 432 | 0.189 | 3.38 s |
| Return on gun lead to 648 | 0.263 | 3.71 s |
| Flanking pass at 648 | 0.195 | 4.12 s |
| 0–1,080 band | 0.241 | 7.88 s |

On seeds 6000–6099 both ships faced their updated opponent. Each row
compares 400 paired deployments. A positive harm difference favors the
promoted rule. The quiet spell is the 90th percentile in active seconds.

| Ship | Previous harm | Promoted harm | Difference [95% CI] | Previous quiet spell | Promoted quiet spell | Previous / promoted survivors at 50 s |
|---|---:|---:|---|---:|---:|---:|
| Spathi vs updated Utwig | 0.317 | 0.246 | −0.071 [−0.130, −0.012] | 38.33 s | 3.75 s | 109 / 3 |
| Utwig vs returning Spathi | 0.124 | 1.940 | +1.816 [+1.683, +1.949] | 37.46 s | 9.54 s | 11 / 183 |

Utwig's promotion held. Spathi at 864 met pace in all 400 fights, but
the final Utwig reversed its harm advantage. Follow up with longer returns
(1,080, 1,350, 1,620, 2,160 or 2,700) and returns to gun range that turn
away from a predicted close pass (432, 648 or 864 clearance, at 120 or
160 degrees). Select on fresh seeds 7000–7019 against both the live
864-unit return and the pre-screen rule. Require eligible pace, a clear
harm gain over the live return and at least tied harm with the original.
Confirm the highest eligible mean on 8000–8099 against both controls.

No wider return qualified. The 2,700-unit return raised harm by +0.130
[+0.007, +0.253] but had a 16.54 s quiet spell. At 2,160 it dealt 0.324
vs 0.298 with a 9.83 s gap and an inconclusive harm difference. The six
predictive turns dealt 0.036–0.247. A final selection tests responses
to actual engagement: give the opponent 1, 2, 3 or 4 seconds to come back
within gun range before closing, or cross its firing arc at 90 or 135
degrees when inside 864 or 1,350 and its nose is within 45 degrees.
Use fresh seeds 8100–8119, the same two controls and promotion criteria,
and 9000–9099 for any confirmation.

Also compare both Utwig bands against the original Spathi on the same
6000–6099 seeds used against the returning Spathi. This supplies the
missing comparison if the Spathi change has to be reconsidered.
Against that original Spathi, Utwig's usual band gained +0.313 harm
[+0.210, +0.416] over its former band (1.163 vs 0.850), but both had long
quiet spells (40.88 s vs 50.00 s).

All four delays cleared both controls in selection, with means of 0.545,
0.839, 0.746 and 0.637 harm for waits of one through four seconds. The
four attempts to cross Utwig's nose dealt 0.045–0.160. The two-second
delay led, at +0.620 [+0.450, +0.790] vs the immediate return and +0.531
[+0.358, +0.704] vs the original rule. It went to confirmation. If it
wins, recheck Utwig's usual band, its former opponent-specific band and
the other five reciprocal settings on seeds 10000–10019. Use 11000–11099
for a challenger that qualifies, or a paired check of the current and
former bands if the current rule leads.

**Promote the two-second Spathi return against Utwig.** While Utwig is
within Spathi gun range (1,080 units), the counter resets. If Utwig stays
beyond reach for 48 observed frames, Spathi turns onto the gun lead and
closes when it has battery for a shot. Dodges keep first claim on steering.
On 9000–9099 the gain was +0.579 [+0.505, +0.653] vs the original Spathi
and +0.621 [+0.548, +0.695] vs its immediate return. The delayed ship
put Utwig under pressure in all 400 fights, destroyed more opponents and
more often survived the full 50 s. Five original Spathi and one immediate
return completed their deployments without a credible attack.

| Spathi vs the 500–900 Utwig, 400 deployments each | Harm per starting Spathi | P90 longest quiet spell | More than 10 s / 400 | Utwig destroyed | Spathi alive at 50 s / 400 |
|---|---:|---:|---:|---:|---:|
| Original rule | 0.298 | 32.79 s | 220 | 96 | 89 |
| Immediate return to 864 | 0.255 | 3.67 s | 0 | 79 | 1 |
| Two-second wait, then return to 1,080 | **0.877** | **5.67 s** | **1** | **311** | **164** |

Use `50bf8da` to reproduce the post-promotion audit, Spathi follow-ups
and confirmation. The first command below is the decisive selection.

```text
python -m work.measurements.return_screen Spathi Utwig --first 8100 --seeds 20 --variants default no_band delay_1 delay_2 delay_3 delay_4 cross_864_90 cross_864_135 cross_1350_90 cross_1350_135 --csv spathi_delays.csv
python -m work.measurements.return_screen Spathi Utwig --first 9000 --seeds 100 --variants default no_band delay_2 --csv spathi_confirm.csv
python -m work.measurements.return_screen Utwig Spathi --first 6000 --seeds 100 --variants default former_band --csv utwig_immediate.csv
python -m work.measurements.return_screen Utwig Spathi --original-spathi-opponent --first 6000 --seeds 100 --variants default former_band --csv utwig_original.csv
```

#### Utwig recheck against the two-second Spathi

The last reciprocal screen used the gameplay at `a5073bf`. All seven
Utwig settings exceeded the 10 s pace limit on seeds 10000–10019.
Utwig therefore retains its usual 500–900 band for review. The no-band
option missed by 14 frames and led on harm. Include it in the fresh
comparison with the two bands to quantify the tradeoff.

| Utwig setting, 80 selection fights each | Harm per starting Utwig | P90 longest quiet spell | More than 10 s / 80 |
|---|---:|---:|---:|
| Usual 500–900 band | 0.780 | 17.46 s | 40 |
| Former 756–1,080 band | 0.228 | 50.00 s | 78 |
| Earlier strategy | 0.169 | 41.29 s | 61 |
| No band | 4.661 | 10.58 s | 10 |
| Nearer 529–756 band | 0.310 | 34.58 s | 74 |
| Farther 983–1,404 band | 0.005 | 50.00 s | 79 |
| Face Spathi within the former band | 0.142 | 50.00 s | 77 |

On fresh seeds 11000–11099, the usual band retained a +0.627 harm gain
[+0.534, +0.721] over the former band. Flying without a band beat the
usual band by +3.777 [+3.643, +3.911] and shortened its quiet spells.
Its P90 still missed the limit by 26 frames, with 62 of 400 deployments
exceeding ten active seconds. It put Spathi under pressure in all 400
fights. Ten Utwig using the usual band and 131 using the former band
completed their deployments without a credible attack. No further rule
qualified for promotion.

| Utwig vs the two-second Spathi, 400 deployments each | Harm per starting Utwig | P90 longest quiet spell | More than 10 s / 400 | Spathi destroyed | Utwig alive at 50 s / 400 |
|---|---:|---:|---:|---:|---:|
| Former 756–1,080 band | 0.150 | 50.00 s | 391 | 47 | 217 |
| Committed 500–900 band | 0.778 | 20.12 s | 235 | 305 | 160 |
| No band | 4.555 | 11.08 s | 62 | 1,865 | 356 |

Reproduce this last round at `a5073bf`. The full follow-up after the
initial pilot comprised 10,960 simulated fights, plus 16 production replay
checks for each of the three successive gameplay changes.

```text
python -m work.measurements.return_screen Utwig Spathi --first 10000 --seeds 20 --variants default former_band earlier no_band near far face --csv utwig_last_select.csv
python -m work.measurements.return_screen Utwig Spathi --first 11000 --seeds 100 --variants default former_band no_band --csv utwig_last_check.csv
```

#### Deployment measurement for every matchup (2026-11-24)

Historical procedure. [Stages 2 and 3](PILOT_EFFECTIVENESS_SPEC.md)
replace the pace-first decisions, pressure tie-breaks, cycle handling
and confirmation window. Review measured losses across conditions.
A reduction in unproductive time alone cannot establish stronger play.

Most of the 25 ships' rules were chosen under the respawn score, and only
Orz vs Chmmr and Spathi vs Utwig have been screened per deployment. Before
re-evaluating every ship, the deployment measurement was generalised from
the pilot's two matchups to every ship and opponent
(`src/training/baseline/deployment.py`). The pilot and `return_screen` now
use it.

**Credible attack, by weapon kind.** Decided with the user on
2026-11-24. A launch is judged once, when it is fired. For a Melnorme this means
release, since while charging the shot has the ship’s velocity. The attempt
counts from launch until its predicted contact, whatever the opponent does
afterwards. A shot the opponent dodges, outruns, shoots down or teleports
away from still counts as an attempt. Afterwards only results count, so a
ship cannot launch and then idle. A frame of an active deployment is under
pressure when one of these holds for the starting hull.

| Kind | Ships | Pressure |
|---|---|---|
| Any weapon that connects | All | The step credits it with Phase 5 damage or kill harm. This includes satellite damage, limpets, crew pulled by the Syreen song, crew killed by marines aboard, fighter lasers and rams. |
| Defended hit | All | A hit from it reaches the opponent, and a shield (Utwig, Yehat) or the Arilou teleport takes it to nothing. |
| Aimed shots | Most A1 guns, Chenjesu crystal and shards, Kohr-Ah saws and gas, Thraddash napalm, Ilwrath flame, Druuge cannon | At launch, its straight flight would touch the hull or a live Chmmr satellite before it expires. The opponent is projected on its launch-time course, and the satellites on their orbits around it. It counts from launch to the predicted contact. Saws and crystals never expire and fly, wrapping, until released, so they are judged over one pass: the frames to cross half the arena (62 at speed 64). A wrap-around never makes them count. |
| Homing launches | Spathi rear missile, Earthling nuke, Mycon plasmoid, Androsynth bubbles, Mmrnmrhm Y-wing missiles, Vux limpets | At launch, a pursuit is flown at its speed and turn rate toward the opponent on its launch-time course: one 16-direction step every `turn_wait + 1` frames, turning before moving, as `Ability.update_heading` does. It counts if that pursuit makes contact within its life, from launch to that contact. An off-angle launch therefore needs a nearer opponent, and a slow turner nearer still. Against an untrackable (cloaked) opponent it is judged as flying straight. |
| Lasers | Chmmr, Arilou, Vux, Mmrnmrhm X-form, Slylandro, Chmmr satellites, Kzer-Za fighters | Only by connecting or being defended: a laser strikes in the frame it fires. |
| Area weapons | Syreen song, Umgah cone, Zoq-Fot-Pik tongue, Shofixti glory device | Only by connecting or being defended, for the same reason. |
| Boarding and fighters | Orz marines, Kzer-Za fighters | Each launch counts for 3 s (`LAUNCH_CREDIT_SECONDS`). After that only the harm they deal counts: a marine aboard or a fighter in range earns nothing until it kills crew. A launch at an untrackable (cloaked) opponent earns nothing, since neither can steer for it (D17). |
| Ramming | Androsynth blazer | The blazer is on course to touch the hull or a live satellite within 12 frames. The ship is steering itself, so it is judged every frame. |
| Wounding | All | It cost the opponent crew at any level, including crew a Mycon regenerated or a Syreen picked back up, which harm doesn't credit again (D17). |
| Regeneration | Mycon | Its own crew rose. |
| Crew pickup | All | It picked up crew from a Syreen pod, its own crew or the opponent's. The opponent's pickups are not its pressure (D17). |
| Draining | Opponent Utwig | The Utwig's battery fell over the frame: its shield's upkeep or a Dogi drain. A Utwig regenerates none, so the loss lasts (D17). |
| Not an attack | Chenjesu Dogi (except on a Utwig), Melnorme confusion, Chmmr tractor, Earthling point defence, Slylandro asteroid harvest | These cause no Phase 5 harm to the opponent. |

Launches while either side is out of play earn nothing. The quiet clock
pauses while either side is out of play: dead, awaiting a rebirth,
entering, or in the forced wait for the next opponent. The pilot's rules
judged a shot only within 12 frames of contact and counted every frame a
marine was aboard. Pace measured before this rule is not directly
comparable.

**Pkunk rebirth.** The measurement flies with real rebirth on both sides
(`run_match(rebirth=True)`, `BattleSimulation.enable_training_rebirth`).
Each roll comes from its own stream keyed by battle, side, deployment and
attempt (`ArenaSimulation._attempt_rebirth`), so every setting flown on a
seed and cell meets the same rolls. Before the first Pkunk death the battle
is unchanged. The respawn screens keep rebirth off. With it on, the respawn
score reported alongside differs from the earlier passes for Pkunk
matchups only.

**Checks.** On Orz vs Chmmr and Spathi vs Utwig, three seeds in all four
cells, the general measurement gave the same harm as the pilot in all 24
fights. Spathi's pressure rose by 5–50%, and its longest quiet spells
fell by one frame, as the launch frame now counts. Orz's pressure rose in
11 of 12 fights from the 3 s marine launches, and its longest quiet spell
fell sharply where the opponent started weak (284 to 51 frames in one
fight). It rose in two fights (175 to 248, 150 to 182), because marines
aboard no longer count by themselves. A smoke run of every ship against
the Chmmr, Utwig and Pkunk (75 fights) raised no errors. No weapon of a
lost hull stayed in the world (`lingering` is 0), so the death frame
still closes the deployment. A shadowed `take_damage` must keep its
`source` parameter: the battle passes the damage source only to handlers
that name it. An early version of the observer lost attribution this
way, and the neutrality test caught it.

**Measurement decisions, approved by the user on 2026-11-24.**

- **(a) Each cell separately.** The pooled mean let the cells where the
  opponent starts weak decide: Orz vs Chmmr had 1.473 harm in SW against
  0.005 in SS. Now each cell is compared on its own, paired by seed. A
  challenger is better when it is clearly ahead in at least one cell and
  clearly behind in none (95% interval excluding zero, gap over 5% of the
  larger mean). Ahead in one cell and behind in another is *mixed* and
  goes to review, not promotion. The pooled mean gives each cell the same
  weight whatever its seed count, and is reported with its interval. The
  P90 quiet spell weights each cell equally too, so extra seeds in one
  cell cannot move it.
- **(b) Near-zero harm.** In a cell where both settings deal under 0.05
  harm per deployment (`NEAR_ZERO_HARM`, about 8% of a full kill of the
  cheapest ship), pressure frames per deployment decide that cell. A
  setting that passes the pace limit only by dying early is then behind
  in that cell, so it cannot displace an incumbent that survives and
  attacks, even one that misses the pace limit.
- **(c) More seeds where deployments are short.** After the base seeds,
  each cell of a pairing flies `floor(1,200 / mean deployment frames)`
  times the base seeds, from 1 to 8 times (`seeds_for_cell`). The mean is
  taken over every setting flown in that pairing, so all settings fly the
  same seeds. The extra fights stop when the deployment ends, so they cost
  about one deployment each and carry no respawn score.

Promotion (`deployment.decide`) keeps the pilot's pace rules on top of
these. A challenger must meet the 10 s P90 limit. Against an incumbent
that meets it, the challenger must be better. Against one that misses it,
being behind in no cell is enough.

**Survey.** `src/training/baseline/deployment_survey.py` flies every
ship's current rule against every opponent, 625 pairings. Where the ship
holds a per-opponent override (148 pairings), it also flies the ship's
defaults without that override. Base seeds are 12000–12004 in all four
cells, at full length, with both scores, followed by the short-cell
seeds. It flags each pairing:

- `pace`: P90 over 10 s;
- `hard_zero`: under 0.05 harm in both cells where the opponent starts
  strong;
- `fast_death`: under 0.05 harm in a hard cell whose deployments average
  under 10 s, where the pace limit cannot bite;
- `replacements`: respawn harm at least twice the deployment harm;
- `defaults_better`: the defaults beat the override per deployment, with
  `_respawn_choice` added when the override is not behind on the respawn
  score, as with the Orz base band;
- `defaults_mixed`: the defaults are mixed against the override.

Tests: `tests/test_deployment.py`, with no builds. They cover the
classification of every weapon kind. They test the launch-time judgement:
an aimed shot counts until predicted contact against the opponent's
course, a saw or crystal counts over one pass without wrapping, and
satellites count on their orbits. A homing launch needs a nearer opponent
off-angle or with a slower turn, and flies straight at a cloaked one.
Marine and fighter launches count for 3 s, and a dodged shot still counts.
They also cover launches while the opponent is away, defended hits and
rams, the paused clock, keyed and repeatable rebirth
rolls that leave the battle stream alone, a rebirth inside one deployment,
an early stop that changes nothing, an observer that keeps the arena
result, the cell-weighted P90 and mean, the near-zero rule, mixed
outcomes, the seed plan and the survey's CSV round trip.

#### Deployment survey results (2026-11-24)

The survey flew every ship's current rule against all 25 opponents at
`2fdea41`. Each pairing used seeds 12000–12004 in all four cells, plus the
ship's defaults where it holds an override. That came to 15,460
full-length fights and 32,180 short-cell fights, stopped at the
deployment's end. It took about 70 minutes with 20 workers, at 3.7
full-length fights per second.

Of 625 pairings, 536 carry at least one flag:

| Flag | Pairings |
|---|---:|
| `pace`: P90 quiet spell over 10 s | 354 |
| `replacements`: respawn harm at least twice the deployment harm | 323 |
| `fast_death`: near-zero harm in a hard cell lasting under 10 s | 114 |
| `hard_zero`: near-zero harm in both hard cells | 72 |
| `defaults_better_respawn_choice`: the defaults beat the override per deployment | 10 |
| `defaults_mixed` | 4 |

The median pairing dealt 0.79 harm per deployment, lasted 24 s and had an
11.5 s P90 quiet spell. More than half of the current rules miss the
pace limit, as Spathi's and Utwig's did before their rounds.
`replacements` fires whenever deployments are much shorter than the 50 s
fight. It therefore marks short-lived ships more than respawn-chosen
settings, and it does not rank the plan below.

| Ship | Harm per deployment | Hard-cell harm (SS, WS) | Median P90 quiet spell | Pairings over 10 s | Near-zero hard cells | No credible attack | Median deployment |
|---|---:|---:|---:|---:|---:|---:|---:|
| Androsynth | 0.77 | 0.87, 0.31 | 14.5 s | 15 | 2 | 2% | 32.0 s |
| Arilou | 0.92 | 0.69, 0.40 | 25.5 s | 20 | 3 | 24% | 20.5 s |
| Chenjesu | 1.81 | 2.03, 0.85 | 10.6 s | 14 | 0 | 4% | 31.6 s |
| Chmmr | 1.95 | 2.68, 0.94 | 14.8 s | 19 | 2 | 17% | 32.3 s |
| Druuge | 1.12 | 0.99, 0.68 | 26.8 s | 24 | 2 | 15% | 43.6 s |
| Earthling | 0.60 | 0.33, 0.17 | 12.6 s | 14 | 6 | 12% | 18.8 s |
| Ilwrath | 0.30 | 0.31, 0.05 | 19.0 s | 18 | 10 | 40% | 15.7 s |
| KohrAh | 3.01 | 2.75, 1.72 | 7.1 s | 5 | 0 | 0% | 41.7 s |
| KzerZa | 1.95 | 2.03, 1.25 | 11.8 s | 16 | 1 | 1% | 36.5 s |
| Melnorme | 1.19 | 0.96, 0.41 | 17.7 s | 23 | 0 | 18% | 25.3 s |
| Mmrnmrhm | 0.88 | 0.59, 0.27 | 9.9 s | 12 | 1 | 5% | 25.3 s |
| Mycon | 0.88 | 0.81, 0.42 | 13.4 s | 15 | 2 | 9% | 22.6 s |
| Orz | 1.38 | 1.43, 0.47 | 7.2 s | 8 | 1 | 0% | 22.3 s |
| Pkunk | 0.93 | 0.54, 0.37 | 6.5 s | 5 | 2 | 15% | 18.7 s |
| Shofixti | 0.37 | 0.34, 0.24 | 8.3 s | 10 | 5 | 32% | 6.0 s |
| Slylandro | 0.69 | 0.49, 0.10 | 6.1 s | 7 | 3 | 18% | 11.1 s |
| Spathi | 0.73 | 0.53, 0.27 | 13.5 s | 19 | 3 | 11% | 33.4 s |
| Supox | 1.09 | 1.10, 0.38 | 6.9 s | 3 | 1 | 7% | 14.8 s |
| Syreen | 0.93 | 1.04, 0.33 | 7.8 s | 9 | 2 | 21% | 14.0 s |
| Thraddash | 0.76 | 0.54, 0.39 | 9.0 s | 11 | 8 | 15% | 33.2 s |
| Umgah | 0.19 | 0.17, 0.05 | 13.9 s | 18 | 9 | 54% | 11.4 s |
| Utwig | 1.77 | 1.73, 0.77 | 12.1 s | 20 | 0 | 11% | 33.5 s |
| Vux | 0.51 | 0.59, 0.28 | 21.4 s | 22 | 1 | 15% | 20.0 s |
| Yehat | 1.96 | 2.12, 1.12 | 17.7 s | 17 | 2 | 12% | 34.9 s |
| ZoqFotPik | 0.45 | 0.53, 0.19 | 8.5 s | 10 | 6 | 31% | 9.3 s |

Lasers and area weapons count only when they connect. The Arilou, Umgah,
Ilwrath, Shofixti and Zoq-Fot-Pik therefore show the most deployments
with no credible attack.

**Overrides against the defaults.** With five seeds per cell the
per-cell intervals are wide. Four overrides lost to the ship's defaults
on the pooled harm with an interval clear of zero:

| Ship vs opponent | Override | Defaults | Pooled gain of the defaults [95% CI] |
|---|---:|---:|---|
| Kzer-Za vs Chenjesu | 1.533 | 2.676 | +1.142 [+0.557, +1.727] |
| Orz vs Spathi | 1.264 | 1.962 | +0.699 [+0.235, +1.162] |
| Kzer-Za vs Kohr-Ah | 0.075 | 0.337 | +0.263 [+0.120, +0.405] |
| Utwig vs Androsynth | 0.156 | 0.387 | +0.230 [+0.116, +0.345] |

In none of the four was the override ahead on the respawn score.
Opponents have changed since these overrides were chosen. Androsynth
vs Chmmr and vs Kohr-Ah, and Ilwrath and Orz vs Pkunk, came out mixed.

**Lingering objects.** Ten Chmmr deployments, nine of them against the
Shofixti, left one object of the lost hull in the world. A replay showed
a satellite laser in its final frame, gone on the next, so no harm goes
unscored.

**Re-screening plan, ranked.** Each screen runs
`deployment_screen` on its own seed block. Selection is on 20 seeds in
all four cells, with the incumbent, the defaults and the generic
challengers: no band, nearer or farther band, closing in, no recharge, no
satellite band. Confirmation is on 100 fresh seeds. Every phase adds
the short-cell seeds. A promotion becomes a per-opponent override, and
the reverse pairing is then rechecked, up to three rounds.

1. The four overrides above.
2. The 31 Kzer-Za pairings that miss the pace limit, slowest first. The
   fighters' removal with their carrier changed these matchups since they
   were tuned.
3. The remaining pace failures, slowest first, and the pairings with
   near-zero harm in both hard cells.

To reproduce the survey:

```text
python -m src.training.baseline.deployment_survey --csv deployment_survey.csv --report deployment_survey_summary.csv
```

#### Deployment re-screening rounds (2026-11-24)

The screens run `deployment_screen` through
`work/measurements/deployment_batch.py`, one seed block per screen
(block K starts at seed 100000 + 1000 K). Results are in
`work/measurements/phase6/results/deployment_screens/`. A screen takes
about a minute: its fights stop at the deployment's end.

**Batch 1** (blocks 0–13) covered the four overrides the survey flagged
and the ten slowest Kzer-Za pairings. Its generic challengers were the
defaults, no band, a band 0.7 or 1.3 times as far, closing in, no
recharge and no satellite band.

| Ship vs opponent | Result | Notes |
|---|---|---|
| Orz vs Spathi | **Promoted: no band** | Confirmation, 700 deployments: +0.495 harm [+0.390, +0.600], 1.451 to 1.947, P90 6.38 s (incumbent 7.21 s). Ahead where the Spathi starts weak, tied where it starts strong. The 1.3× band also qualified on selection. |
| Kzer-Za vs Chenjesu | Kept, for review | Its defaults (no band) were ahead in three cells, +0.709 [+0.381, +1.036], at the incumbent's own 12.21 s P90. The rule needs the challenger to meet 10 s. |
| Kzer-Za vs Kohr-Ah | Kept, for review | The defaults were ahead in all four cells, +0.244 [+0.147, +0.341], but at 12.04 s against the incumbent's 9.71 s. |
| Utwig vs Androsynth | Kept, for review | The defaults were ahead in two cells, +0.192 [+0.087, +0.297]. Every setting missed the pace limit (incumbent 16.12 s, defaults 23.62 s). |
| Ilwrath, Yehat, Arilou, Mycon vs Kzer-Za | Kept | No challenger met the pace limit with a gain. Ilwrath and Yehat stay near zero in the hard cells, at P90 31–44 s. |
| Kzer-Za vs Androsynth, Druuge, Thraddash, Mmrnmrhm, Kzer-Za, Chmmr | Kept | Kzer-Za has no band or recharge, so closing in was the only generic challenger. It lost harm everywhere. |

Batch 1 showed that ships without a band had almost nothing to try. The
screen now adds, where they apply:

- a band at 50–90% of weapon 1's range;
- twice the aim tolerance;
- weapon 1 without its battery reserve;
- running from threats.

A setting that flies exactly like one already listed is dropped. The
defaults and "no band" were the same setting twice in batch 1.

**Batch 2** (blocks 14–31) rechecked the Spathi against the promoted Orz
and reran the ten batch-1 Kzer-Za pairings with the wider challengers. It
also screened eight more Kzer-Za pairings. All 18 kept their rules.

- **Spathi vs Orz:** nothing beat the current rule. Its P90 is 18.38 s
  against the band-less Orz, and every challenger was slower or dealt
  less.
- **Kzer-Za as the screened ship:** closing in and a band at weapon range
  shortened the quiet spells but lost harm everywhere. Against the Chmmr,
  harm fell from 1.738 to 0.318 and 0.026. Twice the aim tolerance and
  running from threats changed little. Against the Androsynth and Druuge
  the P90 stays at 42–45 s. These are fast ships the Kzer-Za cannot catch,
  and no setting in the schema changes that.
- **Against the Kzer-Za:** the Ilwrath and Yehat stay near zero in the
  hard cells, with P90 above 40 s under every setting. The Melnorme
  without a band gained +0.199 [+0.072, +0.326] but at a 46.6 s P90.
- **Noise:** the P90 of one setting moves by several seconds between seed
  blocks. Kzer-Za vs Utwig was 11.8 s in the survey and 7.5 s here, so a
  pace verdict near 10 s from one block is weak.

**Failure modes from play, measured.** The user saw two things in play:
ships chasing on a straight line without dodging straight shots, and
ships of similar speed chasing each other round the wrapped arena.
`chase_probe` measured both from fight geometry over every pairing, at
seeds 13000–13001 in all four cells (5,000 fights at `4892f46`).

- **Straight chase under fire.** A ship counts as chasing straight after
  a second of flying within 45° of the opponent's bearing, at half its top
  speed or more, turning no more than 22.5°. Ships spent 10.8% of active
  frames this way, but took 14.3% of their straight-shot hits then
  (4,784 of 33,520): 1.3 times their share of time. Closing on a shooter
  raises the closing speed, so some excess is geometry. Some ships stand
  out:

  | Ship | Share of time chasing straight | Share of straight-shot hits taken then | Ratio |
  |---|---:|---:|---:|
  | Zoq-Fot-Pik | 6.1% | 17.0% | 2.8 |
  | Androsynth | 4.7% | 12.1% | 2.6 |
  | Spathi | 4.2% | 9.5% | 2.3 |
  | Slylandro | 12.5% | 27.9% | 2.2 |
  | Thraddash | 8.9% | 16.8% | 1.9 |
  | Arilou, Earthling, Vux | 6.0%, 7.3%, 5.8% | 2.0%, 3.5%, 3.7% | 0.3–0.6 |

  The Androsynth's excess includes the blazer's deliberate ram. Rule 1
  runs before the strategy every frame, so a straight chaser that is hit
  either had dodging gated off or saw the shot too late. The 5-frame
  perception delay hides a fresh enemy shot, which matters most at
  close range. Which applies wasn't pursued: pair settling judged every
  setting by its harm and pace, which count these hits either way.
- **Parallel chase.** A run counts when both ships fly within about 18°
  of the same direction, at half top speed or more, with speeds within
  15%, 600 or more apart and with the gap steady to within 20%, for at
  least 5 s. Such runs took 1.7% of active frames overall, but cluster
  by matchup: Chmmr–Orz 45.7% of active frames (the Orz satellite
  standoff), Androsynth–Earthling 27.7%, Kohr-Ah–Kzer-Za 16.1%,
  Druuge–Supox 13.5%, Druuge–Thraddash 12.2%, the Spathi mirror 10.9%.

Both need new behaviour rather than per-opponent settings. Options
include dodging gates for chasers, or an intercept course on the
opponent's heading when a chase runs parallel. These are left for the
user to decide.

**Batch 3** (blocks 32–91) screened the 60 slowest remaining pairings
that miss the pace limit or deal near-zero harm in both hard cells. The
Kzer-Za pairings and reverses of pairings already in the batch were left
out.

- **Arilou vs Syreen: promoted, no band.** On 1,700 confirmation
  deployments it gained +1.388 harm [+1.273, +1.503], 0.543 to 1.931. It
  led in all four cells and cut the P90 from 17.04 s to 8.00 s. The
  Arilou also lived 24.1 s instead of 9.8 s and destroyed 2.46 Syreen
  instead of 0.62.
- **59 kept.** Most of these pairings sit at a 50 s P90: at least a tenth
  of their deployments go the whole fight without a credible attack, and
  no generic challenger changes that. Examples are the Druuge, Earthling,
  Ilwrath, Spathi and Vux against fast or long-range opponents, and the
  Chmmr against the Thraddash and Druuge. Many challengers flew exactly
  like the incumbent, so the setting never comes into play there.

**Batch 4** (blocks 92–155) had three parts:

- the reciprocal recheck of the Syreen against the promoted Arilou;
- confirmations of the three largest gains the pace rule blocked in
  batches 1–3;
- the next 60 Tier C pairings.

It promoted nothing.

- **Syreen vs Arilou: kept, for review.** On selection the 1.3× band
  was ahead, +0.958, at a 7.92 s P90. On 1,500 confirmation deployments
  it was mixed:
  - ahead where the Syreen starts weak (SW, WW);
  - behind where both start strong (SS, 1.725 to 1.503).

  Pooled it gained +1.083 [+0.992, +1.174], at a P90 of 7.75 s against
  the incumbent's 7.58 s. Under the approved rule a mixed result goes to
  review.
- **Yehat vs Shofixti: kept, for review.** The base band (100–700) was
  mixed on selection:
  - pooled +0.479 [+0.309, +0.649];
  - ahead in SS and SW, behind in WS (0.121 to 0.050);
  - P90 6.33 s against the incumbent's 21.75 s.

  It is being confirmed in batch 5.
- **59 kept.** Only 3 of these 60 incumbents meet the pace limit, so
  nearly every gain fell to the pace rule (table below). One of the three
  is the Orz against the Melnorme. There no band gained +0.241, but its
  P90 of 11.79 s missed the limit that the incumbent (9.42 s) meets.
  Keeping the incumbent there is right under any rule.

**Batch 5** (blocks 156–270) had two parts: confirmations of the
pace-blocked gains (156–164) and the last 106 Tier C pairings
(165–270). Of those 106 incumbents, 33 meet the pace limit. It promoted
seven settings. Each challenger was better on confirmation, met the pace
limit and was behind in no cell:

| Ship vs opponent | Promoted | Confirmation, deployments | Gain [95% CI] | P90, incumbent to challenger |
|---|---|---|---|---|
| Yehat vs Slylandro | Guns within 60° | 500 | +0.383 [+0.220, +0.546], 4.988 to 5.371; ahead SS and WW | 10.33 s to 9.46 s |
| Pkunk vs Slylandro | 1.3× farther band (195–455) | 1,200 | +0.191 [+0.141, +0.241], 1.272 to 1.462; all cells | 6.71 s to 5.42 s |
| Arilou vs Arilou | No band | 2,600 | +0.045 [+0.025, +0.064]; ahead SW | 20.17 s to 6.67 s |
| Pkunk vs Kohr-Ah | 1.3× farther band (195–455) | 2,000 | +0.031 [+0.021, +0.040], 0.036 to 0.067; all cells | 5.67 s to 5.25 s |
| Thraddash vs Utwig | 1.3× farther band (910–1560) | 1,300 | +0.007 [−0.002, +0.016], 0.019 to 0.026; all cells on pressure | 7.25 s to 5.75 s |
| Zoq-Fot-Pik vs Yehat | No recharging | 3,200 | +0.001 [−0.000, +0.001], 0.018 both; SS and SW on pressure | 4.54 s to 4.71 s |
| Zoq-Fot-Pik vs Shofixti | Close in to 100 | 3,200 | +0.001 [+0.000, +0.001], 0.002 to 0.003; all cells on pressure | 3.00 s to 4.88 s |

The last three pairings deal near-zero harm either way. Their cells were
decided by pressure frames per deployment (decision b). The Thraddash
against the Utwig also lives three times as long (22.2 s, was 7.3 s).
The reverses and the Arilou mirror are rechecked in batch 6.

Kept:

- **Yehat vs Shofixti: kept, for review.** The base band's confirmation,
  1,200 deployments, was mixed:
  - pooled +0.506 [+0.426, +0.587];
  - ahead in SS and SW;
  - behind in WS (0.139 to 0.052) and WW (0.631 to 0.381);
  - P90 6.33 s against the incumbent's 16.62 s.

  It trades the Yehat's harm when it starts weak for more when it
  starts strong.
- **Zoq-Fot-Pik vs Ilwrath: kept.** On selection, weapon 1 without its
  battery reserve was better within pace. On 800 confirmation
  deployments it was mixed: +0.494 [+0.366, +0.622], behind in WS, with
  a P90 of 10.21 s.
- **Utwig vs Orz: kept.** No band gained +1.232 on selection but slowed
  the P90 from 9.62 s to 22.79 s. Keeping the incumbent, which meets the
  pace limit, is right under any rule.
- **Syreen vs Orz (farther) and Chmmr vs Utwig (60° aim): kept.** Both
  were better on selection; on confirmation one was worse and the other
  mixed.
- **Four "review" results that are not worth a decision:**
  - Chmmr vs Zoq-Fot-Pik;
  - Yehat vs Ilwrath;
  - Shofixti vs Kohr-Ah;
  - Zoq-Fot-Pik vs Kohr-Ah.

  Each was mixed on selection, with a pooled loss or a gain under 0.03.
- **The other 91 Tier C pairings: kept.**

**Gains blocked by the pace rule.** In these, selection found a
challenger clearly ahead on harm. The approved rule kept the incumbent
because the challenger still misses 10 s. Whether to promote a challenger
that is no slower than an incumbent missing the limit is the user's
decision.

Confirmations fly 100 fresh seeds per cell and promote nothing. Eight of
nine held. The Utwig against the Arilou did not: its no-band
confirmation was mixed, +0.026 [−0.157, +0.210], and slower.

| Ship vs opponent | Challenger | Selection gain [95% CI] | Selection P90, incumbent to challenger | Confirmation |
|---|---|---|---|---|
| Utwig vs Spathi | No band | +3.902 [+3.712, +4.091] | 19.17 s to 11.38 s | +3.760 [+3.659, +3.861], all four cells ahead; 20.29 s to 12.21 s |
| Kzer-Za vs Chenjesu | Defaults (no band) | +0.709 [+0.381, +1.036] | 12.21 s to 12.21 s | +0.563 [+0.408, +0.718], all four cells ahead; 12.17 s to 12.62 s |
| Melnorme vs Zoq-Fot-Pik | No band | +0.489 [+0.172, +0.805] | 28.83 s to 21.33 s | +0.362 [+0.231, +0.493], ahead SS and WS; 35.38 s to 21.04 s |
| Utwig vs Arilou | No band | +0.398 [+0.019, +0.777] | 22.58 s to 18.25 s | Did not hold: mixed, +0.026 [−0.157, +0.210]; 18.04 s to 21.21 s |
| Spathi vs Spathi | No band | +0.279 [+0.114, +0.443] | 22.83 s to 17.08 s | +0.299 [+0.228, +0.371], all four cells ahead; 22.92 s to 21.38 s |
| Druuge vs Chenjesu | Defaults | +0.243 [+0.116, +0.370] | 24.50 s to 23.58 s | +0.243 [+0.169, +0.318], all four cells ahead; 26.92 s to 22.67 s |
| Thraddash vs Vux | No band | +0.210 [+0.117, +0.303] | 26.50 s to 22.00 s | +0.127 [+0.090, +0.164], all four cells ahead; 23.46 s to 19.38 s |
| Zoq-Fot-Pik vs Vux | No recharge | +0.189 [+0.103, +0.275] | 28.50 s to 25.62 s | +0.129 [+0.095, +0.163], all four cells ahead; 33.33 s to 35.21 s |
| Thraddash vs Syreen | No band | +0.111 [+0.059, +0.164] | 24.38 s to 16.21 s | +0.125 [+0.098, +0.152], all four cells ahead; 23.04 s to 16.12 s |
| Thraddash vs Androsynth | No band | +0.049 [+0.010, +0.089] | 50.00 s to 50.00 s | not flown |
| Supox vs Mmrnmrhm | 0.7× nearer band | +0.439 [+0.027, +0.851] | 18.04 s to 10.29 s | batch 7 |
| Spathi vs Slylandro | 1.3× farther band | +0.255 [+0.049, +0.462] | 13.71 s to 12.67 s | batch 7 |
| Androsynth vs Shofixti | 1.3× farther band | +0.176 [+0.050, +0.303] | 14.38 s to 12.75 s | batch 7 |

These larger gains came with a slower P90, so even the relaxed rule
above would not admit them. The two largest were confirmed so the user
can weigh them:

| Ship vs opponent | Challenger | Selection gain [95% CI] | Selection P90, incumbent to challenger | Confirmation |
|---|---|---|---|---|
| Mycon vs Spathi | Band at 50–90% of reach | +1.236 [+1.009, +1.464] | 17.42 s to 20.58 s | +1.091 [+0.953, +1.228], all four cells ahead; 18.83 s to 20.92 s |
| Thraddash vs Syreen | 1.3× farther band | +1.172 [+1.046, +1.297] | 24.38 s to 27.00 s | +1.150 [+1.062, +1.237], all four cells ahead; 25.38 s to 26.75 s |
| Spathi vs Thraddash | No band | +0.915 [+0.712, +1.119] | 12.67 s to 26.04 s | not flown |
| Shofixti vs Thraddash | No band | +0.546 [+0.464, +0.627] | 14.58 s to 39.21 s | not flown |

`deployment_screen --confirm NAME` (and `SHIP:OPPONENT:NAME` in a
batch) flies only that confirmation.

**Batch 6** (blocks 271–411) had two parts:
- rechecks of batch 5's reverses and of the Arilou mirror (271–277);
- 134 pairings the survey flagged (on pace or with near-zero harm) that
  no earlier round had screened (278–411).

It promoted six settings and reverted one:

| Ship vs opponent | Promoted | Confirmation gain [95% CI] | P90, incumbent to challenger |
|---|---|---|---|
| Spathi vs Yehat | Band at 50–90% of the rear missile's reach (540–972) | +0.617 [+0.566, +0.668], 0.090 to 0.707; all cells | 29.21 s to 7.83 s |
| Thraddash vs Umgah | Band at 50–90% of the gun's reach (810–1458) | +0.480 [+0.396, +0.564], 1.182 to 1.662; ahead SS, WS, WW | 9.88 s to 7.79 s |
| Spathi vs Umgah | Close in to 756, base pace | +0.468 [+0.400, +0.535], 0.728 to 1.196; all cells | 12.08 s to 8.75 s |
| Earthling vs Yehat | 1.3× farther band (1300–2808) | +0.008 [−0.003, +0.019], 0.046 to 0.054; ahead WS, WW | 8.54 s to 9.08 s |
| Shofixti vs Chenjesu | No recharging | +0.006 [−0.001, +0.013], 0.245 to 0.251; ahead SS, WS | 9.46 s to 7.46 s |
| Zoq-Fot-Pik vs Chmmr | 1.3× farther band (130–1123) | +0.004 [+0.001, +0.008], 0.034 to 0.039; ahead SW | 8.42 s to 8.04 s |

**The Arilou mirror goes back to the base band.** Batch 5 dropped the
band (block 221), but that screen flew the challenger against an Arilou
still holding the band. A mirror rule changes both sides. Flown both
ways, two band-less Arilou dealt 0.006 harm per deployment at a 50 s
P90. The recheck (block 277) found the base band ahead in all four
cells, +1.144 [+1.134, +1.154], at a 6.79 s P90. Every later mirror
screen flies the challenger on both sides (pair settling, below).

The five other reverses (Slylandro vs Pkunk and vs Yehat, Utwig vs
Thraddash, Kohr-Ah vs Pkunk, Yehat and Shofixti vs Zoq-Fot-Pik) kept
their incumbents. The Slylandro's nearer band against the Pkunk was
tied on confirmation.

For review (mixed):
- **Orz vs Syreen:** the reach band, −0.562 [−0.824, −0.300] pooled,
  ahead SS, behind WW; P90 4.33 s against 14.08 s.
- **Mycon vs Utwig:** the reach band, −0.096 [−0.336, +0.143], ahead WW,
  behind SS; P90 8.38 s against 11.33 s.
- **Thraddash vs Melnorme:** closing in (+0.062) and the reach band
  (+0.097), each behind in at least one weak-Thraddash cell; both within
  pace.
- **Syreen vs Kzer-Za:** farther was better on selection; its
  confirmation was mixed, −0.011 [−0.019, −0.003].

Kept, with a challenger that did not win:
- **Slylandro vs Ilwrath (farther):** better in all four cells on
  confirmation, +0.117 [+0.076, +0.158], P90 11.50 s to 10.75 s. Only
  the 10 s pace limit blocked it.
- **Druuge vs Utwig and Androsynth vs Yehat (close in):** much quicker
  (P90 25.25 s to 9.17 s and 18.12 s to 7.67 s), but worse on harm.
- **Androsynth vs Kzer-Za (no recharge), Mmrnmrhm vs Mycon (farther):**
  tied on confirmation.

The other 119 new pairings kept their incumbents.

**Pace rule relaxed, and pair settling (user decisions, 2026-11-25).**

- **Pace limit 15 s** (was 10 s), still the P90 of each deployment's
  longest quiet spell. The screen's column is now `over_pace`.
- **"No slower" allowance.** A challenger that misses the limit can
  still be judged on harm, but only if the incumbent misses it too and
  the challenger's P90 is no more than 1 s slower. Otherwise it is
  kept. "Tied" promotes only a challenger that meets the limit an
  incumbent misses.
- **No limpet-start screen.** Vux limpets are the only debuff that
  outlives the ship that applied it. They count as harm dealt for that
  reason. Orz marines die with their Orz. Strong and weak starts cover
  the rest.
- **Rules per pairing, settled one pairing at a time.** A ship's rule
  against one opponent touches only the fights between the two, so each
  of the 300 pairings and 25 mirrors can be settled on its own
  (`pair_settle`):
  - The two sides take turns: a `deployment_screen` of one side, flown
    against the other side's current setting (`ArenaMatch.opponent_entry`).
  - A promoted challenger becomes that side's setting for the rest of
    the pairing, and the next screen starts from it.
  - The pairing is settled when both sides keep in a row.
  - **Mirrors** fly every challenger on both sides. A mirror rule
    changes both, which is what went wrong with the Arilou above.
  - **Cap.** Each side gets at most 4 screens. If a pair of settings
    recurs (a cycle), or a side reaches the cap, every pair visited (in
    the cycle, or all of them) is flown on the same 100 fresh seeds per
    cell. The quickest pace wins, taken as the slower side's P90; ties
    go to the most harm dealt by both sides.
  - Each pairing gets a report (`*_pair.json`) listing its settings as
    fields that differ from the table. Promotion into `behaviours.py` is
    by hand.
- **New challengers for a band:** chase inside the near edge, and the
  other approach style. A back-off band gets the predictive one (60
  px/s, run 180°); any other band gets back-off (full speed, run 110°,
  back off). A screen started from a setting other than the table's also
  offers the table's own rule as "defaults".

Flying both sides' table rules as explicit entries is neutral. It
matches the default flight on all 625 ordered pairings (SS and WW,
480 frames), and `test_baseline_arena` checks one.

Pair settling runs in this order:
1. pairings with known gains or open review items;
2. the 25 mirrors, slowest survey P90 first;
3. the other pairings, by the slower side's survey P90.

A first run settled two pairings before it was stopped for the changes
below:
- **Utwig vs Spathi:** the Utwig dropped its band; the Spathi kept.
- **Kzer-Za vs Chenjesu:** both kept.

It restarts from scratch under the changes.

**User decisions on the open items (2026-11-25).**

1. **Large gains that cost pace: promoted.** The Mycon's reach band
   against the Spathi (+1.091, P90 18.8 s to 20.9 s) and the Thraddash's
   farther band against the Syreen (+1.150, 25.4 s to 26.8 s). Pair
   settling starts from them.
2. **Mixed results: the higher pooled harm wins.** The Syreen's farther
   band against the Arilou (+1.083 pooled), and the Yehat's base band
   against the Shofixti (+0.506 pooled, P90 16.6 s to 6.3 s).
3. **Chasers dodge, and intercept courses are tried in pair settling.**

**Why straight chasers are hit.** A probe of the five ships hit most
while chasing straight (all opponents, 4 cells, seeds 13100–13101)
classified each hit by what rule 1 was doing in the half-second before
it, and by the shot's age. Rule 1 was never gated off. Most hits came
from shots no more than 5 frames old: fired at point-blank range and
still hidden by the 5-frame perception delay when they landed. A Yehat
shot covers 400 px in those frames.

| Ship | Straight-chase hits | Shot unseen (≤5 frames old) | While dodging | Mean shot age |
|---|---:|---:|---:|---:|
| Slylandro | 624 | 584 | 25 | 3.4 frames |
| Zoq-Fot-Pik | 281 | 222 | 9 | 4.0 |
| Androsynth | 115 | 47 | 60 (mostly the blazer ram) | 9.0 |
| Spathi | 91 | 69 | 12 | 4.1 |
| Thraddash | 57 | 14 | 17 | 18.1 |

**Dodging unseen shots** (`ShipBehaviour.dodge_unseen`). Reacting cannot
help, so a chaser weighs the shots it cannot see yet. While it closes on
the opponent within the opponent's weapon 1 reach (a straight
projectile), rule 1 adds two shots along the opponent's nose: one just
fired, one fired as long ago as the perception delay. Rule 1 judges them
as it judges seen shots, so they matter only when the nose is on the
chaser's path. On the same probe, with every entry dodging:

| Ship | Straight-chase hits | Dealt per fight | Taken per fight |
|---|---|---|---|
| Slylandro | 624 to 170 | 0.55 to 0.51 | 1.38 to 1.13 |
| Zoq-Fot-Pik | 281 to 163 | 0.40 to 0.36 | 0.77 to 0.75 |
| Androsynth | 115 to 74 | 0.37 to 0.28 | 0.37 to 0.36 |
| Spathi | 91 to 51 | 0.28 to 0.23 | 0.37 to 0.31 |
| Thraddash | 57 to 50 | 0.29 to 0.27 | 0.35 to 0.31 |

Dodging costs aim, so it is a screen challenger ("dodge_unseen") for
every ship, not a default.

**Intercept courses** (`Band.intercept`). Closing in from beyond the far
edge, or the chase posture, steers for where the opponent will be met at
top speed. This replaces the bearing, or the 45° drift-cancelling
approach. The course is solved over the opponent's images across the
arena's wrap and takes the soonest meeting. An opponent fleeing as fast
as the chaser is met head-on through the wrap, rather than chased round
it. On the pairings with the most parallel chasing (both sides'
bands intercepting, 6 seeds × 4 cells each way):

| Ship vs opponent | Parallel share of active frames | Dealt | Taken |
|---|---|---|---|
| Androsynth vs Earthling | 0.215 to 0.000 | 0.02 to 0.02 | 0.01 to 0.01 |
| Earthling vs Androsynth | 0.191 to 0.006 | 0.02 to 0.02 | 0.06 to 0.05 |
| Chmmr vs Orz | 0.417 to 0.164 | 0.12 to 0.10 | 0.13 to 0.11 |
| Orz vs Chmmr | 0.475 to 0.179 | 0.10 to 0.10 | 0.13 to 0.08 |
| Kohr-Ah vs Kzer-Za | 0.065 to 0.000 | 0.66 to 0.62 | 0.09 to 0.18 |
| Kzer-Za vs Kohr-Ah | 0.101 to 0.000 | 0.16 to 0.26 | 0.77 to 0.70 |
| Druuge vs Thraddash | 0.206 to 0.125 | 0.40 to 0.32 | 0.07 to 0.04 |
| Spathi mirror | 0.069 to 0.037 | 0.13 to 0.09 | 0.14 to 0.09 |
| Druuge vs Supox | 0.181, unchanged | | |

The Druuge has no band, and the Supox's band only runs, so nothing
intercepts there. Every band gets an "intercept" challenger in pair
settling. Both new fields default to off, so the table flies as before.

Pair settling restarts with these challengers on the same queue, from
block 5000, into `pair_settle2/`.

It settled 12 pairings before it was stopped for the Mycon (below). The
Mycon vs Spathi pairing it had started was moved to
`pair_settle2/superseded_mycon/`.

**Mycon regeneration (2026-11-25).** In play, a Mycon with a full
battery and crew below full never regenerated, even after its opponent
was destroyed. There were three causes:

- The controller runs no strategy with no opponent in view, so
  regeneration never ran then.
- The rule regenerated only with more than a full regeneration's worth
  (4) of crew lost.
- The plasmoid fires whenever it can. When it fires in the same frame as
  regeneration, the game takes it first, leaving 20 of the 40 battery
  that regeneration costs. A probe of 200 fights (seeds 0–1, 4 cells,
  every opponent) found 0.0–0.2 regenerations a fight and a mean battery
  of about 10.

Changes:

- **Idle rule.** With no opponent in view, any lost crew is regenerated,
  battery allowing (`strategies.IDLE_RULES`, run by the controller).
- **Saving rules** (screen challengers). These hold fire while the
  battery fills, then regenerate and hold that frame's plasmoid:
  - `save_regenerate`: holds fire once 4 crew are lost;
  - `save_regenerate_8`: holds fire once 8 crew are lost;
  - `save_regenerate_out_of_reach`: holds fire once 4 crew are lost, but
    still fires within the plasmoid's reach.

  On the same probe, `save_regenerate` regenerated 2–6 times a fight but
  fired a third as often.
- **Retreat rules** (screen challengers, at the user's suggestion). The
  Mycon is a long-strategy ship: it can regenerate slowly while holding
  off attacks with the gravity whip, so the opponent must press the
  attack and track it down. While a full regeneration fits, the Mycon:
  - keeps out of the opponent's reach as the recharge retreat does;
  - otherwise makes for the planet to whip round it;
  - holds fire (`retreat_regenerate`) or fires only within reach
    (`retreat_regenerate_firing`);
  - regenerates once the battery is full.
- **A long window for the Mycon.** Deployment harm counts only harm dealt
  before the cap, so regeneration pays only if it buys time to deal
  more. Before this change, the Mycon was still alive at the 1,200-frame
  cap in up to 80% of deployments against weaker opponents, and its P90
  missed 15 s against many. Its window is now:
  - deployments capped at 2,400 frames (`deployment.DEPLOYMENT_FRAMES`);
  - a 30 s pace limit (`deployment.PACE_LIMITS`);
  - its regenerations count as pressure (`REGENERATING_SHIPS`), since
    they make the opponent press the attack.

  Other ships' measurements, including theirs against the Mycon, are
  unchanged.

The Mycon screens these five challengers against every opponent (blocks
9000–9024, `deployment_screens/mycon_regen/`) before pair settling
resumes. The regeneration challengers stay in every Mycon pairing's
challenger set (`deployment_screen.SPECIAL_CHALLENGERS`).

**Mycon regeneration screen results.** Change in deployment harm from the
current rule (selection seeds, 20 per cell), with each challenger's
outcome over 25 opponents:

| Challenger | Better | Tied | Mixed | Worse |
|---|---:|---:|---:|---:|
| `save_regenerate` | 0 | 4 | 0 | 21 |
| `save_regenerate_8` | 0 | 4 | 1 | 20 |
| `save_regenerate_out_of_reach` | 7 | 11 | 0 | 7 |
| `retreat_regenerate` | 4 | 3 | 0 | 18 |
| `retreat_regenerate_firing` | 6 | 3 | 2 | 14 |

Holding fire costs most when the Mycon starts weak: with 15 crew to win
back, it holds fire nearly throughout and deals almost nothing in the
weak-Mycon cells. No challenger is worth a base change, so the base keeps
`mycon_regenerate` (with the idle rule).

Promoted on the confirmation seeds:

| Opponent | Setting | Pooled [95%] | Cells ahead | P90 |
|---|---|---|---|---|
| Thraddash | `retreat_regenerate` | +0.701 [+0.602, +0.801] | all four | 20.8 s to 20.8 s |
| Yehat | `retreat_regenerate_firing` | +0.745 [+0.617, +0.873] | all four | 7.4 s to 8.3 s |
| Druuge | `retreat_regenerate_firing` | +0.280 [+0.204, +0.355] | all four | 38.2 s to 34.4 s |
| Kohr-Ah | `retreat_regenerate_firing` | +0.013 [+0.005, +0.021] | all four | 15.5 s to 21.0 s |
| Ilwrath | `save_regenerate_out_of_reach` | +0.155 [+0.089, +0.220] | WS, WW | 57.2 s to 57.2 s |
| Mycon mirror | `save_regenerate_out_of_reach` | +0.078 [+0.013, +0.142] | WS, WW | 26.4 s to 26.5 s |

Not promoted:
- **Spathi:** `retreat_regenerate_firing` was tied on confirmation
  (+0.268 [+0.055, +0.482], ahead in no single cell); kept.
- **Utwig:** `save_regenerate_out_of_reach` was tied (+0.016); kept.
- **Mmrnmrhm:** `retreat_regenerate_firing` was mixed (ahead in WW,
  behind in SS); review.
- **Syreen:** `retreat_regenerate_firing` was mixed on selection; review.

Pair settling offers these challengers again in every Mycon pairing.
Holding fire to win back crew from a weak start looks too greedy. A
trigger on a crew level rather than on crew lost may serve the weak
cells better.

**Mycon crew-level screen (2026-11-25, at the user's request).** These
rules break off or save for regeneration only while crew is below a
level, and fight again once a regeneration lifts crew to it. From a weak
start of 5 crew, a level of 8 means one regeneration and then the fight.
The challengers:

- `retreat_regenerate_below_8`: retreats holding fire;
- `retreat_regenerate_firing_below_8` and `_below_12`: retreat, firing
  within reach;
- `save_regenerate_out_of_reach_below_8` and `_below_12`: hold fire beyond
  reach below the level, and regenerate whenever the battery is full and
  a full regeneration fits.

They are offered against the base rule and against each crew-lost rule,
so also where one of those is promoted
(`deployment_screen.MYCON_LEVEL_CHALLENGERS`). The screen ran in blocks
9100–9124 (`deployment_screens/mycon_level/`) against each opponent's
current setting. Selection outcomes over 25 opponents, with the mean
change in each cell's harm:

| Challenger | Better | Tied | Mixed | Worse | SS | SW | WS | WW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `retreat_regenerate_below_8` | 2 | 7 | 0 | 16 | −0.079 | −0.279 | −0.157 | −0.216 |
| `retreat_regenerate_firing_below_8` | 1 | 6 | 0 | 18 | −0.027 | −0.107 | −0.133 | −0.143 |
| `retreat_regenerate_firing_below_12` | 0 | 4 | 1 | 20 | −0.066 | −0.226 | −0.239 | −0.164 |
| `save_regenerate_out_of_reach_below_8` | 1 | 12 | 0 | 12 | −0.008 | −0.046 | −0.076 | −0.056 |
| `save_regenerate_out_of_reach_below_12` | 1 | 13 | 0 | 11 | −0.007 | −0.035 | −0.065 | −0.016 |

The level trigger does not rescue the weak cells: on average every
challenger loses harm in both weak-Mycon cells (WS, WW). From a weak start the Mycon does best to
fight, not to win back crew first. Per opponent:

- **Spathi:** `save_regenerate_out_of_reach_below_8` was promoted,
  +0.145 [−0.023, +0.312] on confirmation, ahead in WS (P90 21.7 s to
  23.0 s). Not written in: pair settling had already promoted `save_regenerate_out_of_reach` for
  the Mycon and a back-off band for the Spathi in this pairing, and the
  screen measured against the setting before that.
- **Thraddash** (`retreat_regenerate_below_8`) and the **mirror**
  (`retreat_regenerate_below_8`): selected, but not ahead on
  confirmation (−0.049 and +0.001); kept.
- **Syreen:** `retreat_regenerate_firing_below_12` was mixed (ahead in SW,
  behind in WS); review, as in the crew-lost screen.

The level rules stay in every Mycon pairing's challenger set. The two
Mycon pairings pair settling had finished without them, Mycon:Spathi and
Mycon:Utwig, are moved to `pair_settle2/superseded_level/` and settled
again.

**Pair settling results (2026-11-27).** Every pairing settled, and the
run finished with no errors: 300 pairs and 25 mirrors, seed blocks
5000–8249, in `pair_settle2/`. The console is in
`pair_settle2.console*.txt`. The figures below are final: they include the
41 pairings re-settled under the two rules decided after the first
complete run (see "Decisions and rerun" below).

- **Status:** 307 settled, 17 reached the cap and 1 cycled
  (Thraddash:Melnorme).
- **Screens:** 1,160 in all: 418 promotions, 688 keeps and 54 reviews.
  The reviews count as keeps (see the end of this section).
- **Promotions:** median +0.176 pooled harm per deployment, mean +0.289,
  largest +3.683. A few were promoted on pace with slightly less harm
  (the lowest is −0.091). The median P90 of a promoted setting is 8.92 s,
  against 8.88 s for the setting it replaced. 36 promotions came from
  mixed confirmations.
- **Changes:** 198 pairings changed one side or both, and 127 kept both
  sides' rules. In all, 248 ship entries changed 285 fields:

| Field | Changes |
|---|---:|
| `band` | 213 |
| `weapons` | 28 |
| `dodge_unseen` (turned on) | 23 |
| `recharge_battery` (turned off) | 12 |
| `specials` | 7 |
| `recharge_resume` (turned off) | 2 |

The seven `specials` changes:
- **Mycon:**
  - against the Earthling, `mycon_retreat_regenerate_below_8`;
  - against the Mmrnmrhm and the Yehat,
    `mycon_save_regenerate_out_of_reach_below_12`;
  - against the Spathi and the Vux, `mycon_save_regenerate_out_of_reach`.
- **Druuge:** drops its Dogi-target rule against the Chenjesu.
- **Umgah:** drops its 1,000 cap against the Earthling.

**Decisions and rerun.** The first complete run left two questions open,
and the user decided both (2026-11-27, commit 479c77c):
1. **Capped and cycled pairings pick by harm.** Among the pairs of
   settings in which each side meets its own pace limit (15 s; 30 s for
   the Mycon), the most harm dealt by both sides wins. Only if none meets
   it does the quickest pace win. Before, the quickest pace always won,
   so fractions of a second outweighed clear differences in harm.
2. **A mixed result goes to the higher pooled harm.** A confirmation
   ahead in one cell and behind in another is promoted when the pooled
   difference's 95% interval lies above zero, and kept otherwise. Before,
   it was left for review and not promoted.

Each finished report was replayed under the new rules to find the first
step whose result changed:
- **41 pairings were affected.** 6 differed only in the capped pick; 35
  diverged at a screen.
- **The rest stand.** The other 284 pairings come out the same under the
  new rules, and their entries are unchanged.
- **Rerun:** the 41 were re-settled on the same queue and seed blocks.
  Rows already flown before the divergence were reused. The superseded
  reports, and the screens after each divergence, are in
  `pair_settle2/superseded_rules/`.
- **Outcome:** 38 of the 41 now change a side, against 25 before, with
  68 fields against 42. Five came out with the same changes as before.
  15 gained changes where they had none. Two lost theirs:
  Androsynth:Shofixti and Yehat:Slylandro. More of them reached the cap
  (16 against 8).

**Written in** as `behaviours.PAIR_SETTLED`, one entry per ship and
opponent:
- **Content:** the fields that pairing's report (`*_pair.json`) changed,
  as the report gives them. Capped entries are commented with how the
  pick was made; every capped pick in this run had a profile within both
  limits.
- **Rounding:** floats are rounded to 6 decimals, so 1179.3600000000001
  becomes 1179.36.
- **Merging:** `_with_pair_settled` merges each entry over the ship's
  overrides against that opponent, so other fields stay as they were. The
  Arilou keeps its 140–280 band against the Utwig, for example, and now
  dodges unseen shots there too.
- **Why a separate table:** it keeps each pairing traceable to its
  report.
- **Checked:** on all 625 ordered pairings, each entry equals the table
  without `PAIR_SETTLED`, with its report's changes applied. The 284
  pairings not rerun match the first complete run's entries.

**Tests:**
- 24 tests asserted table values that pair settling changed, or used a
  pairing whose rules it changed. Each now checks the new value, or uses
  an opponent whose rule did not change. After the rerun:
  - the Yehat holds 130–910 against the Shofixti;
  - the Zoq-Fot-Pik keeps its 605–864 Orz band;
  - the Zoq-Fot-Pik's gun no longer keeps a reserve against the
    Slylandro.
- The Druuge's Dogi-target rule is still tested, flown as an entry.
- New:
  - `test_pair_settled_fields_merge_over_the_opponents_overrides`;
  - for the decided rules, `test_the_most_harm_within_the_pace_limit_wins`
    and `test_each_side_is_held_to_its_own_pace_limit`
    (`tests/test_pair_settle.py`), and the mixed cases in
    `test_each_cell_counts_and_mixed_results_go_to_the_higher_pooled_harm`
    (`tests/test_deployment.py`).
- Full suite: 1,904 tests OK.

**Capped and cycled pairings.** Every pair of settings visited was flown
on fresh seeds. "Harm" here is the harm both sides dealt, and pace is the
slower side's P90. "Within" counts the profiles in which both sides meet
their pace limits.

| Pairing | Profiles | Within | Chosen: P90, harm | Quickest: P90, harm |
|---|---:|---:|---|---|
| Androsynth:Shofixti | 6 | 6 | #0: 12.38 s, 1.21 | #3: 11.29 s, 0.99 |
| Arilou:Earthling | 5 | 1 | #4: 11.88 s, 1.77 | the same |
| Earthling:Syreen | 8 | 8 | #1: 6.79 s, 2.11 | the same |
| Ilwrath:KzerZa | 5 | 2 | #3: 12.46 s, 2.72 | #4: 12.29 s, 2.63 |
| Pkunk:Arilou | 9 | 9 | #3: 3.83 s, 2.19 | #1: 3.71 s, 2.04 |
| Pkunk:Supox | 8 | 8 | #1: 4.62 s, 2.89 | #0: 4.62 s, 2.81 |
| Pkunk:Utwig | 5 | 5 | #1: 5.96 s, 3.17 | #0: 5.83 s, 2.84 |
| Shofixti:Syreen | 7 | 7 | #1: 3.29 s, 0.87 | the same |
| Syreen:ZoqFotPik | 5 | 1 | #4: 6.71 s, 1.73 | the same |
| Thraddash:Melnorme (cycle) | 5 | 2 | #0: 13.79 s, 3.16 | #1: 13.33 s, 2.87 |
| Utwig:Shofixti | 5 | 3 | #2: 6.88 s, 2.17 | the same |
| Yehat:Arilou | 7 | 5 | #4: 5.62 s, 5.33 | #1: 5.38 s, 4.05 |
| Yehat:Slylandro | 6 | 6 | #0: 10.29 s, 5.60 | #4: 7.33 s, 2.77 |
| Yehat:Syreen | 7 | 4 | #1: 6.71 s, 4.01 | #0: 5.21 s, 3.43 |
| ZoqFotPik:Orz | 5 | 5 | #2: 11.42 s, 2.82 | #0: 8.42 s, 2.18 |
| ZoqFotPik:Pkunk | 8 | 8 | #4: 7.00 s, 2.13 | #5: 4.38 s, 1.84 |
| ZoqFotPik:Slylandro | 6 | 6 | #5: 12.75 s, 2.59 | #0: 6.12 s, 1.68 |
| ZoqFotPik:Supox | 8 | 8 | #4: 5.50 s, 2.44 | #1: 3.12 s, 1.70 |

All but Pkunk:Supox were rerun. In 13 of the 18, the most harm and the
quickest pace pick different profiles.

The 54 reviews are all in pairings that were not rerun. 43 were mixed at
selection and 11 at confirmation. None has a pooled interval above zero,
so under the mixed rule each is a keep, and none changes its pairing.

#### Respawn scoring used for the earlier passes

Baselines are training opponents and the trainee's teacher in baseline phases,
so they should engage. Judging by wins and losses rewards stalling: a timeout
counts as a non-loss. The first Spathi move showed this. Timeouts rose from 116
to 190 of 500 fights while crew dealt per minute stayed flat, and against the
Utwig the Spathi sat beyond its bolts for 0-0-20. Ships are therefore compared
by harm, with the same formulas as the Phase 5 reward scheme.

**Fights.**

- Each fight runs a fixed 1,200 frames (50 s), the training default.
- Either ship respawns when destroyed, as in training rounds, and every new
  ship is tracked from scratch.
- A fight ends only at the time limit, so a quick kill is followed by more
  fighting rather than ending the fight.

**Starting conditions.** Each seed is flown in a 2 × 2 matrix: each side starts
strong or weak.

- **Strong:** its normal starting crew and, for the Chmmr, all 3 satellites.
- **Weak:** a quarter of its normal starting crew, rounded up, and, for the
  Chmmr, 1 satellite.
- A side respawns in the same condition throughout the fight.
- Battery and everything else start as normal.
- Positions and headings come from the seed. The conditions come from the cell,
  not from the battle's random stream, so every variant meets the same
  conditions in the same order.

**Harm.**

- The arena runs the harm tracker (`src/training/harm.py`) on the battle's
  events, as training does.
- **Harm dealt:** the evaluated ship's damage and kill credit against the
  opponent, by the new-low rule.
- **Harm taken:** its own damage taken and deaths.
- Both are in harm units, so a ship's own cost already weighs its losses.

**Ranking.** Causing harm to the opponent comes first. A weighted score can't
guarantee that, because less harm dealt can win if it also costs less. With
λ = 0.25:

| Setting | Harm dealt | Harm taken | Dealt − λ × taken |
|---|---|---|---|
| A | 1.0 | 0 | 1.0 |
| B | 1.5 | 2.5 | 0.875 |

A scores higher despite dealing less harm. So settings are ranked by harm dealt
first, and a λ score only breaks near-ties:

- **Harm dealt:** the mean per fight.
- **λ score per fight:** 0 when harm dealt is 0; otherwise harm dealt − λ × harm
  taken. Its mean per fight is the setting's λ score.
- **Clearly ahead:** setting X is clearly ahead of Y on a measure when the
  paired 95% interval of the mean difference excludes zero and the gap is more
  than 5% of the larger mean.
- **Comparing two settings:**
  - whichever is clearly ahead on harm dealt ranks higher;
  - when neither is, they're tied on harm dealt, and whichever is clearly ahead
    on the λ score ranks higher;
  - otherwise they're equal.
- A setting that deals no harm ranks below any that does. A fight that deals no
  harm adds nothing to either measure.

**λ.** Each ship has its own explicit λ (`harm_taken_weight` in its table entry,
with per-opponent overrides). It is set when the ship moves, and its rationale
is recorded. λ decides only how much survival matters among settings that deal
about the same harm; it never buys survival at the cost of harm dealt.

- **A ship that can escape** can stall by running, so it gets a low λ and
  barely weighs harm taken. Example: the Spathi.
- **A ship that can't escape** can't stall, so a high λ only makes it pick the
  safer of two equally harmful plans. Example: the Chenjesu, which is costly
  and outruns nothing.
- Where escape depends on the opponent, the per-opponent overrides set it.

**Harm taken still matters.** With respawns, dying costs little in harm dealt,
since a fresh ship keeps fighting, so ranking by harm dealt could favour
suicide dives. For now, a dive that really does deal more harm is accepted, and
harm taken is reported so one would show up. If dives appear, a per-ship cap
can be added, for example accepting more harm dealt only when the extra harm
taken is at most 3 times the extra harm dealt.

**Reports.**

- Per setting, per opponent and per matrix cell:
  - total harm dealt;
  - total harm taken;
  - total and mean λ score;
  - mean harm dealt per fight.
- Diagnostics: kills and deaths, the share of fights with no harm dealt, and
  still frames.
- Wins, losses and timeouts no longer apply, as fights always run to the time
  limit.

**Comparisons.**

- Variants fly the same seeds and cells, so each comparison is paired, fight
  by fight. The arena reports the mean differences in harm dealt and in the λ
  score, with 95% intervals, and the ranking result.
- When screening settings, settings are dropped as they fall behind:
  - each starts on 10 seeds;
  - settings whose fights all came out identical so far fly the same way,
    so they are merged into the one listed first, and the merge is logged;
  - the settings are ordered. The lead group comes first: those within 5% of
    the highest harm dealt, ordered by λ score. The rest follow by harm dealt;
  - settings clearly behind the leader (the comparison above) are dropped;
  - at most the better half is kept;
  - once one setting is left the screen stops, without flying it further.
    Otherwise the seeds for the rest are doubled, and this repeats up to 100
    seeds;
  - the winner is confirmed on 100 seeds not used for tuning.
- "About as good or better" means the moved ship ranks equal to or higher than
  its earlier rules.
- "Marginally worse" means tied on harm dealt and behind on the λ score by less
  than 10%. A ship clearly behind on harm dealt is not accepted.

**Speed.**

- **Where the time goes** (profiled on first-kill fights):
  - about 35% encoding the observations;
  - about 34% baseline decisions, mostly rule 1's flight simulations;
  - about 29% the battle simulation.
- **Savings made:**
  - the arena builds each frame's observation context once for both ships;
  - it skips the float32 validation of observations, which never reach a
    network here;
  - visual-only effects are off.
  - One 1,200-frame fight took 1.48 s instead of 1.73 s (14% less). The
    observations are identical (`test_shared_observation_context_changes_nothing`).
- **Rule 1:** straight threats already reuse one predicted path across the
  moves rule 1 compares (`ThreatTrack.fixed_path`). Homing threats can't,
  because their path depends on the move.
- **2026-12-12, PPO D17.** When no dodge is active, a held path with zero
  damage cannot be improved. During a dodge, check the existing release
  margin first. Try the previous movement first because it wins ties,
  and keep it immediately if it costs zero. Keep the original order for
  all other moves, and count the full cost when comparing shots. The
  paired verification is recorded in `PPO_TRAINING_SPEC.md` under D17.
- **Profiled 2026-11-21** (the Spathi against every opponent, one
  1,200-frame fight each, timed by part):
  - Nothing builds up over a fight: objects in the world stay at 10–33, and
    the ledger and harm tracker cost almost nothing.
  - Later frames cost no more than early ones. Equal-work batches of 600-
    and 1,200-frame fights took the same time (99 and 109 s, then 99 and
    92 s). An earlier gap of 2× between two runs came from the machine: the
    i9-12900K's 24 threads mix 8 performance and 8 efficiency cores, and
    throughput varies by up to 2× between runs.
  - Time per fight: battle step 39%, baseline decisions 34%, encoding 19%,
    observation context 8%. Decisions are 52–62% of the fight against the
    Kzer-Za, Orz, Chenjesu and Androsynth, nearly all in rule 1 predicting
    homing fighters, Dogi and marines (`threat_path`, `first_contact`).
  - `threat_path` and `first_contact` now bind names locally and inline
    `bearing_of` and `_segment_closest` with the same arithmetic. Without
    gravity, a homing threat's velocity is recomputed only after it turns.
    Every ship against every opponent, one seed (625 fights), gave identical
    results before and after. Time fell 5.5% over all opponents (46.3 to
    43.7 s), and by 18% against the Kzer-Za, 12% against the Chenjesu and 8%
    against the Orz.
- **Workers:** one per logical CPU by default. Fixed-length fights are equal in
  length, so more workers keep paying off. 384 fights of 1,200 frames ran at:

  | Workers | Frames per second |
  |---|---|
  | 24 | 6,430 |
  | 20 | 6,069 |
  | 16 | 5,718 |
  | 12 | 5,126 |

  An earlier measurement favoured 16 over 22 workers, but on first-kill fights
  of uneven length, which left workers idle at the end.
- The arena uses the game's battle simulation. Both share the swept
  collision grid and the same Slylandro hull sizes at all display rates.
  Pkunk audio draws are independent of combat. See D18 in
  `PPO_TRAINING_SPEC.md` for the paired checks on 2026-12-12.

### Process

1. Extract shared behaviours as engine helpers.
2. Add a per-ship parameter table: distance band, recharge threshold, gates and
   planet horizon.
3. Move one ship at a time. Compare it before and after by the harm ranking
   (see "Evaluation"). Harm dealt and taken, kills and deaths, the share of fights
   with no harm dealt, and still frames are diagnostics.
4. A moved ship uses the shared behaviours and its table entry throughout,
   against every opponent. It doesn't keep its own movement rules or fall back
   to its earlier rules for some opponents. Find settings within the schema
   that work: per-opponent settings where needed, and new parameters or
   behaviours when the schema can't express what a ship needs.
5. The moved ship should rank about as well as before, or better. Where no
   setting gets there, marginally worse is acceptable.
6. Commit each ship separately. Revert any ship that regresses by more than
   that.
7. Survival-focused tunings from Phase 2 are rechecked by the harm ranking when their
   ship moves. Examples: the Orz at 1,550–1,800 from the Chmmr, the Spathi at
   1,000–1,300, and the Arilou hold.

### Passes

Every retuned ship changes the opponents every other ship was tuned against,
so ships are tuned in passes of growing effort, like tightening wheel nuts in
turn, rather than each ship finished before the next starts. A ship's
defaults weigh all 25 opponents, so one opponent changing moves them little.
A per-opponent setting rests wholly on that opponent's behaviour, so it is
tuned only once that opponent has moved.

1. **Pass 1, every ship, light effort.** Move the ship to `shared` and screen
   only its defaults (band, recharge, weapon use) at the default perception
   delay; λ is set, not screened. Add a per-opponent override only where the defaults plainly fail
   against that opponent: no harm dealt, or harm taken far above harm dealt.
   Earlier overrides are kept only where the data still clearly need them.
   Steps 3–7 of "Process" apply to each ship as it moves.
2. **Pass 2, per-opponent settings.** With every ship moved, screen the
   per-opponent overrides, now against opponents that have settled.
3. **Pass 3, changed pairs.** When ship B's settings change, recheck the
   overrides other ships hold against B; other pairs aren't rerun.
4. **Settling.** After each pass, fly every ship against every opponent on
   the same seeds (5 seeds × 4 cells). Passes stop when no ship's harm dealt or
   λ score moves by more than its 95% interval. Settings are screened on fixed
   seeds and confirmed on unused ones; fights are deterministic per seed, so a
   setting that flips back and forth between passes shows as a cycle. Matchups
   can beat each other in a loop, so passes may cycle rather than settle; a
   cycle is resolved by keeping the setting that ranks better over both
   passes. Baselines are sparring partners, so stable and sensible is enough.
   Fights are deterministic, so a settling run moves only if the table
   changed: in practice the passes stop when a recheck round confirms no
   replacement. Two guards keep them finite:
   - **Cycles.** When a pair's override would return to a setting it held
     in an earlier round, the settings it has cycled through are flown
     against each other on the confirmation seeds and the best by the harm
     ranking is kept; that pair is then not rechecked again.
   - **Round cap.** At most three recheck rounds follow pass 2. Pairs still
     changing after the third are listed as unsettled and left as they
     are.

### Irregular fire against shields

A shield that is held drains battery whether or not shots arrive: the Utwig's
costs `a2_cost` every 6 frames, and absorbed hits refill it. A ship that fires
whenever it can lets a shielding opponent time its shield to the fire, and,
against the Utwig, feeds the battery that keeps it up. Firing at irregular
moments might make the shield cost more battery than it earns, and catch it
down. Lasers, which arrive the frame they are fired, and ships that fire fast
from close are the candidates. Whether this works is not known, so it is
checked rather than assumed.

- **Deterministic gate.** Fights must stay repeatable and the battle's random
  stream untouched, so the gate draws no random numbers. While in range, a
  shot that would otherwise fire goes ahead only when a hash of the quantised
  distance and the exact bearing to the target falls under the fire share.
  Both change every frame the ships move, so the pattern is irregular without
  being random. A new `aimed` setting, `fire_share` (1.0, the default, is
  always-on firing), holds the share.
- **Check.** For each candidate shooter (at least the Arilou, Chmmr, Vux and
  Slylandro, plus any close-range fast firer that the shot outcomes show is
  mostly absorbed) against the Utwig and Yehat, screen `fire_share` 1.0, 0.75,
  0.5 and 0.33 by the harm ranking. Report the shot outcomes (absorbed and hit
  shares) and the shielding ship's mean battery.
- **Keep it** as a per-opponent override only where a share below 1.0 is
  clearly ahead. Today's Utwig and Yehat rules shield on an imminent shot or a
  crew loss (and against the Chmmr, wherever its lasers reach), so the result
  depends on those rules and is rechecked when the shield ships move.

**Result** (after pass 1, delay 5). `WeaponUse.fire_share` gates aimed and
launched shots through `engine.fire_gate_open` (a CRC of the distance to the
nearest unit and the exact bearing). The Arilou, Chmmr, Slylandro and Spathi
weapon 1 were screened at shares 1.0, 0.75, 0.5 and 0.33 against the moved
Utwig and Yehat, then shot outcomes and the shielding ship's mean battery
were counted on seeds 0–19 × 4 cells. No share below 1.0 was clearly ahead
anywhere, so no override is kept:

- **Utwig:** the Arilou laser hits 98% and the Slylandro lightning 67% at
  every share, none absorbed, so there is no shield to beat; lower shares
  only cost harm (clearly behind for the Slylandro). The Chmmr laser is 87%
  absorbed (its Utwig rule shields wherever the laser reaches), and lower
  shares make that worse (98% at 0.33) while dealing clearly less. The
  Utwig's mean battery doesn't fall at any share (7.5 against the Arilou,
  about 14 against the Chmmr). The Spathi is level at 0.75.
- **Yehat:** lower shares do catch the shield down more often: the Arilou
  hit share rises from 25% to 34% at 0.33 and the Slylandro's from 53% to
  61%, with absorbed falling. But fewer shots fire, so harm dealt is level
  (Chmmr, Slylandro) or clearly lower (Arilou at every lower share). The
  Spathi deals next to nothing at any share.
- **Vux** (checked as a deferred item; it stays a whole-rule special): its
  rule's laser at the opponent goes through the gate when its entry's
  weapon 1 is a `special` use carrying a share. Lower shares do catch the
  shield down more often (hit share against the Utwig 64% → 84% at 0.33,
  absorbed 25% → 2%; against the Yehat 33% → 50%, absorbed 52% → 30%), but
  fewer shots fire, so fewer land: harm dealt at 0.75 was level with 1.0
  against both (1.12 against 1.20 and 1.15 against 1.33 per fight over 20
  seeds) and clearly lower at 0.5 and 0.33. The shielding ship's mean
  battery fell only against the Utwig (3.30 → 2.68). No share is kept.

Script and results: `work/measurements/phase6/fire_share.*`.

### Ship checks

Questions to settle when the ship comes up in a pass, beyond its screen:

- **Androsynth against the Chmmr.** Today it saves its battery and blazes in
  once, from close in, on a full battery; the bubbles (A1) aren't fired.
  Check whether the bubbles get through the satellites, which shoot shots
  down, with 3, 2, 1 and 0 satellites up (the strong and weak cells cover 3
  and 1; respawns and kills give the others). Report the bubbles' shot
  outcomes (`shot_outcomes.ShotTracker`: hit and shot-down shares) and harm
  dealt and taken per satellite count. If bubbles land, compare the current
  ram with firing bubbles from outside the satellites' reach and keeping the
  blazer (A2) to escape the tractor and a closing Chmmr: A2 for escape, A1
  for damage. Keep whichever ranks higher, per satellite count if that
  differs (the special can read `ctx.chmmr_satellites()`).

  **Result** (pass 1, delay 5; 20 seeds per count, the Chmmr at full crew
  with 0, 1, 2 or 3 satellites). The bubbles don't get through: they hit
  8–13% of the time with no satellites up, 4–6% with one, 2–4% with two and
  0–1% with three; the satellites shoot down 31–37%, 41–55% and 53–65%,
  and with none up about 90% expire or are outrun. Bubbles from 900–1,500
  deal 0.04–0.09 harm per fight; the ram deals 1.21 (no satellites), 2.33,
  1.84 and 1.72 while taking 2.3–7.2. Bubbles with the blazer kept to escape
  cut harm taken to about 0.1 but deal 0.01–0.04, a stall the ranking
  rejects. The ram stays at every satellite count. Script and results:
  `androsynth_chmmr.*`, in the Linux machine's measurements folder, now gone.

### Notes from play (2026-11-24)

The user watched the baselines and noted matchups that looked weak. Each is
screened against the named opponent with `pair_screen.py` (every candidate
on seeds 0–19 × 4 cells against the entry; the leader by the harm ranking
confirmed on seeds 100–119 and kept only if clearly ahead there too), in
this order:

1. **Androsynth against the Kohr-Ah.** From far off its bubbles were picked
   off by the saws, and both sides dealt little (0.12 dealt, 0.36 taken).
   **Kept:** no bubbles and no band; blaze in whenever the battery is 90%
   full, from any range (`androsynth_saved_ram`). It deals 4.97 a fight to
   the entry's 0.09 and takes 7.63 to 0.36, clearly ahead on harm dealt and
   on the λ score on seeds 100–119; the extra harm taken is 1.5 times the
   extra dealt. Blazing in only within 600, 800, 1,000, 1,200, 1,500 or
   2,000 dealt less, the more so the nearer; the battery needed (70–100%)
   made no difference within 800. Results: `androsynth_kohrah*`.
2. **Kzer-Za fighters against their listed counters.** The Thraddash and
   Earthling had been in `KZER_ZA_FIGHTER_COUNTERS` since the first
   baseline, unmeasured; against the Thraddash the Kzer-Za waited, and both
   sides dealt little. **Kept** against the Thraddash: fighters
   (`kzer_za_fighters_always`), 0.85 harm dealt a fight to 0.43 and 0.41
   taken to 0.35, clearly ahead on both measures on seeds 100–119; adding
   the back-off band dealt clearly less. Against the Earthling, whose point
   defence shoots them down, fighters dealt clearly less, so it stays a
   counter. Results: `kzerza_fighters_*`.
3. **Spathi rear missile against the Vux.** It launched the rear missile,
   which had to turn round, while facing the Vux. A launch tolerance (the
   tail within 45, 90 or 135 degrees of the opponent) was tied with the
   entry; no missile dealt clearly less. Running tail-on from a closer
   (run offset 180) with the 90-degree tolerance led on the tuning seeds
   (+0.20 harm dealt) but was tied on seeds 100–119 (+0.11, interval
   −0.03 to +0.25); tail-on alone and nearer or farther tail-on bands were
   tied or behind. **No change**; the tolerance code was not kept.
   Results: `spathi_missile_*`, `spathi_vux2_*`.
4. **Zoq-Fot-Pik against the Arilou.** It dealt nothing and died about
   eight times a fight. **Kept:** no lunge (`zoq_fot_pik_lunge` dropped
   against the Arilou): 0.37 harm dealt a fight to 0.03 and 0.60 taken to
   4.81, clearly ahead on both measures on seeds 100–119. Holding just
   outside the laser's 400 as well (back-off bands from 300, 450 or 500 to
   the gun's 864) was level with no lunge alone (450–864: 0.34 dealt on
   seeds 100–119); with the lunge kept, such a band changed nothing, and
   with neither lunge nor tongue it dealt less. Results: `zoq_arilou*`.
5. **Yehat bursts at the Chmmr's satellites.** The Yehat fires two shots a
   frame for 1 battery, against about one satellite zap a frame, so a
   full-battery burst might outrun the shoot-downs. Candidates aimed at
   the satellites, held a ring at 620–850 while they were up, and saved
   the battery for bursts (from full or 80%), with and without the shield.
   Every one dealt clearly less than the entry (1.35 a fight): aiming at
   satellites 0.44–0.58, holding the ring 0.06–0.12. Even in bursts 8% of
   its shots reached a satellite; 44% were lasered down and about 30%
   missed (they live 10 frames against fast-orbiting targets), and about
   1.9 satellites stayed up on average. The entry's harm comes from
   closing in on the Chmmr itself (0.96 a fight in kills). **No change**;
   the burst rule was not kept. Results: `yehat_chmmr_*`,
   `yehat_chmmr_probe.py`.
6. **Umgah hop runs from too far off.** A run started from as far as the
   battery allowed (up to 29 hops), seldom landed, and left it empty.
   `umgah` now takes a run cap (`run_max_distance`) and, beyond it,
   either waits tail lined up or flies in nose first (`close_in`).
   Against every opponent together (`all_screen.py`, seeds 0–9, confirmed
   on 100–119), a cap of 800 closing in was tied on harm dealt and clearly
   ahead on the λ score, but split by opponent (Slylandro +1.8, Supox
   −1.2), and waiting caps dealt clearly less. So it was screened per
   opponent (entry, close-in caps of 800 and 1,000). **Kept** as
   overrides: 800 against the Pkunk, Slylandro, Umgah and Vux; 1,000
   against the Earthling, Melnorme, Mycon, Spathi, Syreen, Thraddash and
   Utwig. Harm dealt rose clearly against the Slylandro (2.27 a fight to
   0.46), Vux (1.58 to 0.77), Thraddash (0.84 to 0.39) and Syreen; against
   the rest harm dealt was tied and the λ score clearly ahead. Results:
   `umgah_runs_*`, `umgah_runs_per_*`.
7. **Orz marines heading home.** Returning marines counted toward the two
   kept out, delaying the next launch. The observation has no marine mode,
   so `_orz_returning_marines` infers one: flying nearly straight at the
   Orz (within about 25 degrees), more toward it than toward the
   opponent, and clear of the opponent (81% of its detections were true,
   and it found 73% of returning marines). Over every opponent, launching
   without counting them (`orz_marines_uncounted`) ranked higher: harm
   dealt +0.05 a fight (tied) and the λ score clearly ahead on seeds
   100–119. Flying to meet them (`orz_collect`, within 700 or 1,200 of the
   marine, while the opponent was over 400 or 700 off) ranked lower, alone
   or combined, and was not kept. **Kept:** the uncounted launch as the
   default; against the Arilou and Ilwrath, where it dealt clearly less,
   per-opponent screens confirmed the counting rule (+0.47 and +0.40 harm
   dealt). Results: `orz_collect_all_*`, `orz_counted_*`. Since
   observation schema 13 (2026-12-12, PPO_TRAINING_SPEC D15) the
   observation marks each marine heading home, and `_orz_returning_marines`
   reads that in place of the inference; not yet re-measured.
8. **Running from escorts.** Against the Kzer-Za's fighters and the Orz's
   marines, the Syreen, Yehat and Shofixti were flown with rule 1 also
   weighing running from threats (`run_from_threats`), with and without
   shoot-downs, without shoot-downs alone, and running with the planet
   whip when slow. None was clearly ahead in any of the six pairs. The
   Syreen flew identically with or without running and shoot-downs: its
   rule 1 doesn't act on these escorts. Running cost the Shofixti
   clearly against the Kzer-Za (−0.61 harm dealt). **No change.**
   Results: `run_threats_*`.
9. **Utwig into the planet; shield on impact.** The Utwig's shield defends
   against enemy objects due to hit within 0.2 s or after crew loss, so
   against a planet impact it came up only after the hit. Planet damage is
   shieldable, and an impact costs a quarter of the current crew. The
   arena now counts `planet_hits` (impacts that cost the evaluated ship
   crew). Over every opponent (seeds 0–1 × 4 cells) the Utwig hit the
   planet 0.07 times a fight and the Yehat 0.06, about a third of a crew a
   fight, too little for a shield rule to show in the harm ranking. **No
   rule change.**
10. **Confused by the Melnorme.** A confused ship spins one way every
    frame whatever its turn keys say; thrust and weapon 1 still work and
    weapon 2 doesn't. Against the Slylandro, Chmmr, Mmrnmrhm, Mycon,
    Spathi, Utwig, Yehat and Chenjesu the Melnorme kept its opponent
    confused about a third of the fight. The observation has no
    confusion field, so `BaselineMemory` infers it: the heading changed
    with no turn key held, or against the key held, and it ends when the
    heading holds still (against the Yehat it matched 539 of 542 confused
    decisions with 2 false alarms; it can't tell a spin the way the held
    key turns). With the new table field `confusion_aware`, a confused
    ship thrusts only while the nose points within 45 degrees of the
    bearing its steering wants (`ControlPlan.bearing`), and not at all
    with no bearing; aimed weapons already fire as the nose sweeps past.
    Screened per ship against the Melnorme, it was clearly ahead only for
    the Pkunk (2.61 harm dealt a fight to 2.32 on seeds 100–119), clearly
    behind for the Slylandro (its constant speed makes thrust a reverse)
    and tied for the rest. **Kept** for the Pkunk against the Melnorme
    only. Results: `confusion_aware_*`.
11. **Orz decoys against the Chmmr.** Satellites shoot the enemy object
    with the least HP first; a round has 2 HP and a marine 3, so rounds in
    flight draw the zaps. Marines launched with 2 or 3 satellites still up
    (the entry waits for 1), only while 1 or 2 rounds were in flight, or
    regardless, from the standoff band or nearer, changed harm dealt by at
    most +0.02 a fight (0.65) while harm taken rose up to 0.38 from 0.23;
    none ranked higher. Lowest-HP targeting was already the turret's
    rule, and the dash-in bursts were screened earlier. **No change**; the
    rule lives only in `orz_decoy.py`.

**Recheck round 1** (`pass3_recheck.py 0ad77f1`): of the 13 overrides
held against ships these notes changed, five were replaced, each
clearly ahead on seeds 100–119. They are the Arilou against the
Zoq-Fot-Pik (a back-off band at 280–400, +1.59 harm dealt); the Melnorme
and Utwig against the Umgah (their base bands, +1.19 and +1.28); the Orz
mirror (its base band, +1.24); and the Thraddash against the Orz (no band,
the same weapons, +0.43). **Round 2** (`pass3_recheck.py f5f8ac5`): the
three overrides held against ships round 1 changed all kept, so the
passes stop.

**Settling run** (`results/settle_user_notes.json`, against
`settle_tolerance.json`): the pairs that moved all involve a ship changed
here, or the Orz's Chmmr standoff chosen just before (the Chmmr against
the Orz, 6.75 → 0.19 harm dealt a fight). Harm dealt rose clearly for the
Androsynth (+0.19 a fight over all opponents), Orz (+0.18), Umgah (+0.24)
and Zoq-Fot-Pik (+0.12), and for the Kohr-Ah (+0.24), which the
Androsynth's rams now reach; it fell for the ships that met the Umgah's
and Zoq-Fot-Pik's former dives (the Vux −0.07, Mycon −0.07, Spathi −0.06,
Utwig −0.05) and for the Chmmr (−0.26).

### Notes from play (2026-11-28)

After pair settling, the user watched the baselines again. Most ships
looked strong; the notes named the Arilou, Syreen, Druuge, Androsynth and
Umgah. They are taken in this order: the Arilou's planet collisions (a
fault); how pace is enforced when no setting meets the limit (the user's
decision); crew pickups as pressure, then the Syreen's pods; the
Androsynth's comet escape, the Druuge's recoil and the Umgah's hop.

**1. The Arilou flew into the planet.** "Normally scary good, but it found
itself next to the planet while trying to close and flew face-first into
it."
- **Cause:** rule 0 (`avoid_planet`) follows the ship's coasting path. The
  Arilou stops whenever it does not thrust, so its coasting path is its
  current motion. While it thrust at the planet that path hit, and rule 0
  stopped it and turned it away; at rest the next frame, the path missed,
  rule 0 let go and the strategy thrust it in again. It crept in at half
  speed until it touched, and near the surface rule 0's own escape thrust,
  allowed within 90 degrees of the escape heading, could push it in.
- **Fix:** rule 0 now leaves a ship that stops dead (`stops_dead`: no
  inertia and not constant speed, so the Arilou alone) to a new check,
  `skirt_planet`, run after every other rule on the plan they made.
  Thrust moves such a ship straight along its nose at top speed, so its
  path is known:
  - **Heading:** when the heading the plan steers toward, taken to the
    nearest heading the nose can point, would bring the hull within the
    clearance in `PLANET_SKIRT_SECONDS` (0.5 s, 480 units), the plan steers
    instead to the nearest one that does not
    (`heading_meets_planet`).
  - **Side:** the side of the planet first chosen is kept until the
    heading wanted clears it, through frames without thrust too. The
    band's approach swings 45 degrees either side of the opponent's
    bearing, and with a side chosen afresh each frame the ship spun in
    place.
  - **Thrust** waits only while the next `PLANET_SKIRT_THRUST_FRAMES` (2)
    along the nose, before or after this frame's turn, would come within
    the clearance. The ship can stop on any frame, so a nose swinging past
    the planet at a distance need not stop it.
- **Measured** on the Arilou against all 25 opponents, seeds 0–4 × 4 cells
  (500 fights, `results/playtest/arilou_planet_*.json`): planet hits that
  cost crew fell from 7 to 0. Harm dealt a fight was 2.436 before and
  2.489 after (+0.053 ± 0.052, 95%), and harm taken 3.386 and 3.418
  (+0.032 ± 0.091): a small gain in harm dealt, at the edge of the
  interval. 293 of the 500 fights came out the same. No other ship's
  rules changed, so no pairing was re-settled.
- **Tests** (`PlanetSkirtTests` in `tests/test_baseline_strategy.py`): a
  ship that stops dead is left to the skirt; a clear heading is left
  alone; a heading into the planet turns to skirt it; thrust waits while
  the next steps would meet the planet, or while the turn passes through
  it; the nearest skirting heading is flown at once when the nose already
  points along it; the side is kept until the heading wanted clears the
  planet, and through a frame without thrust; inertial and
  constant-speed ships are left to the coasting check. In the battle
  simulation, an Arilou closing on an opponent beyond the planet now
  reaches it without touching the planet; before the change it struck the
  planet over and over and lost all 6 crew.
  Full suite: 1,914 tests OK.

**2. Pace when the incumbent misses the limit.** Some settled entries
are slow: no setting screened met the pace limit, and the rule then let a
quicker challenger in only if it dealt no less harm in any cell. Quicker
settings that dealt a little less in one cell were kept out, however much
quicker.
- **Decided** (user, 2026-11-28, option a): against an incumbent that
  misses the limit, a meaningful pace gain wins unless the challenger is
  clearly behind on harm.
  - **Meaningful:** a P90 quicker by at least a third of the ship's limit
    (`PACE_GAIN_SHARE`): 5 s, or 10 s for the Mycon. The challenger need
    not meet the limit itself.
  - **Clearly behind:** the pooled harm interval lies wholly below zero,
    or the challenger is behind on pressure in a cell where both deal
    near-zero harm. Without the second clause a setting that dies fast,
    and so has short quiet spells, would replace one that survives and
    attacks.
  - **Order:** the rule is tried last in `deployment.decide`, so it only
    adds promotions; every challenger the earlier rules promoted is still
    promoted.
  - **Not moved:** Druuge against the Mmrnmrhm keeps its 50 s P90. Its
    quicker settings deal far less (close_in 0.163 against 0.374, P90
    27 s), which is clearly behind.
- **Test:** `test_a_meaningful_pace_gain_wins_unless_clearly_behind_on_harm`
  (`tests/test_deployment.py`); the fast-death case in
  `test_near_zero_cells_are_decided_by_pressure` now passes through the
  pressure clause. Full suite: 1,918 tests OK.
- **Replay** of every finished pairing in `pair_settle2/`
  (`pace_gain_replay.py`, `results/playtest/pace_gain_affected.json` and
  `pace_gain_replay.console.txt`). Each screen's selection and confirmation
  were rebuilt from its own rows and judged by `deployment.decide`, rather
  than from the rounded figures in its report:
  - **Check:** with the new rule off, the 1,132 screens reproduce every
    recorded decision but one. Pkunk against the Androsynth (block 7490)
    has a mixed `intercept` whose pooled interval's low is +0.00005. Its
    report prints it as +0.000, so the 27 November replay, which read that
    text, kept it; under that day's rule it should have been promoted. It
    joins the re-settle.
  - **Affected:** 28 pairings reach a step whose result changes under the
    new rule: 26 at a selection, where a quicker challenger now goes on
    to confirmation, and 2 at a confirmation (Thraddash:Druuge,
    ZoqFotPik:Vux). How the 26 come out is known only once flown.
  - **The pairings:** Androsynth against the Arilou, Mmrnmrhm and Orz;
    Arilou against the Chenjesu, Druuge, Kohr-Ah, Kzer-Za, Orz and Mycon;
    Chmmr:Mmrnmrhm; Druuge against the Androsynth, Kzer-Za and Umgah;
    Earthling against the Chenjesu, Mmrnmrhm, Mycon and Vux;
    Ilwrath against the Druuge and Kzer-Za; Melnorme:Melnorme;
    Melnorme:Slylandro; Mycon:Kzer-Za; Spathi:Mmrnmrhm;
    Syreen:ZoqFotPik; Thraddash:Druuge; Yehat:Spathi; and ZoqFotPik
    against the Thraddash and Vux.
  - **Re-settle** (`pair_settle_pace/`, blocks 13000–13379, console
    `pair_settle_pace.console.txt`): the 29 pairings with the 9 of item 4,
    each starting with the side whose step changed. Not resumed from the
    divergence as on 27 November: rows flown before it predate the
    Arilou's planet skirt, crew pickups as pressure and item 4, so each
    pairing was settled afresh from the current table on new seeds, which
    is pair settling continued under the new rule.
  - **Outcome:** all 38 settled, none capped or cycling, in 2 to 8
    screens; 24 promotions. 15 pairings changed 18 fields on 16 sides
    (`band` 13, `dodge_unseen` 4, `weapons` 1); 23 kept both sides' rules.
    Four promotions came from the new rule itself, a quicker challenger
    not clearly behind: the Arilou's `intercept` against the Kohr-Ah
    (−0.035 [−0.075, +0.004], P90 27.2 → 19.7 s) and the Mycon (−0.078
    [−0.271, +0.116], 22.0 → 12.8 s), the Kzer-Za's `dodge_unseen`
    against the Druuge (−0.000, 42.3 → 35.5 s) and the Orz's `back_off`
    against the Arilou (mixed, +0.035 [−0.165, +0.236], 16.3 → 7.0 s).
    The rest were clearly ahead, often quicker as well: the Arilou
    against the Druuge 50.0 → 22.3 s (+0.039), the Ilwrath against the
    Druuge 46.0 → 19.8 s (+0.010), the Spathi against the Mmrnmrhm
    26.4 → 16.0 s (+0.107).
  - **Pkunk:Androsynth**, the pairing the 27 November replay missed, kept
    both sides on fresh seeds.
  - **Written in** to `behaviours.PAIR_SETTLED`, each entry the report's
    changes merged over the pairing's earlier entry and commented as
    re-settled. Checked on all 625 ordered pairings: the 16 sides equal
    their reports' settings, and no other side moved. Two tests asserted
    values the re-settle changed and now check the new ones: the Thraddash
    holds no band against the Druuge (its predictive band is shown against
    the Yehat), and the Orz holds 490–770 against the Arilou. Full suite:
    1,921 tests OK.

**3. Crew pickups count as pressure.** "Ships that lost crew didn't try
hard [to collect the crew] either. Does the current harm accounting
reward system give any incentive for either ship to collect crew? ... I
think regaining crew for any ship can count as a credible attack for the
pacing counter."
- **Incentive before:** none directly. Harm dealt counts only new lows of
  the opponent's crew, so a victim's pickup takes nothing from the
  Syreen's score, and the deployment score is harm dealt only: collecting
  crew helps either ship only by keeping it alive longer. Nor did a pickup
  count toward pace.
- **Change:** a frame on which either ship picks up crew from a Syreen
  pod (`CREW_PICKUP_OBJECTS`, the evaluated ship's own pods or the
  opponent's) is under pressure, credited on the frame its crew rises
  (`crew_picked_up` in `deployment.py`). Pods are finite, a few per song,
  so this cannot be farmed. Mycon regeneration already counted the same
  way.
- **Measured** on every Syreen pairing side, the Syreen against all 25
  ships and the 24 others against it, seeds 0–4 × 4 cells, on the current
  table (`results/playtest/pickup_pace.json`): the P90 of 8 of the 49
  sides fell, by 0.04 to 2.0 s (the Vux against the Syreen 13.83 →
  11.83 s, the Mmrnmrhm 7.12 → 5.25 s, the Umgah 6.17 → 4.33 s). None
  crossed its pace limit, and the 2 sides over it stayed over, so no
  settled pairing changes.
- **Test:** `test_a_crew_pickup_by_either_ship_is_pressure`
  (`tests/test_deployment.py`). Full suite: 1,915 tests OK.
- **Pod screens** (`pod_screens.py`, blocks 12000–12047, results and
  console in `results/playtest/pods*`). Two new specials, each flying to
  the nearest pod while the ship is short of crew: `collect_crew_pods`
  any pod, and `collect_near_crew_pods` only a pod nearer it than the
  opponent (pods home on their Syreen). Each pairing was one deployment
  screen (selection on 20 seeds, the leader confirmed on 100), with both
  specials as challengers, placed first among the ship's specials:
  - **The Syreen** against all 25 ships. Promoted against the Utwig
    (`collect_crew_pods`, +0.022 [+0.012, +0.032] on confirmation) and in
    the mirror (`collect_near_crew_pods`, +0.030 [−0.029, +0.088], ahead
    in a cell and behind in none). Elsewhere collecting dealt no more,
    and often clearly less with a slower pace (against the Chenjesu
    −0.155 and −0.150, P90 7.2 → 12.5 and 11.9 s): the Syreen chased pods
    rather than the opponent. Pass 1's `syreen_pods`, never gated on its
    crew, had also dealt less.
  - **The 23 other ships the song can rob** (24 can: all but the
    Slylandro; the Syreen's own pods were screened in the mirror above,
    where both sides fly the same setting) against the Syreen, which flew
    any rule promoted against them (the Utwig's). Promoted: the Mycon (`collect_near_crew_pods`,
    +0.241 [+0.201, +0.281]); the Melnorme (`collect_crew_pods`, +0.016
    [−0.085, +0.117], ahead in a cell and behind in none); and the Ilwrath
    (`collect_crew_pods`), whose harm is near zero either way, so pressure
    decided it. The Chenjesu's was selected but clearly behind on
    confirmation (−0.209 [−0.336, −0.081]).
  - **Reciprocal recheck** (`pod_recheck.py`, blocks 12048–12050): the
    Syreen against the Ilwrath, Melnorme and Mycon flying their new rules.
    All three kept: collecting dealt less (against the Mycon −0.207
    [−0.337, −0.078]).
  - **Written in** as per-opponent `specials` overrides; pair settling set
    no specials in these pairings, so nothing else changes. Checked
    against the reports, and by
    `test_crew_pods_are_collected_where_the_pod_screen_promoted_it`.

**4. The Androsynth's comet escape and the Druuge's recoil.** The
Androsynth blazed only to attack, never to get clear of escorts such as
the Kzer-Za's fighters; the Druuge recoiled away only from the escorts of
three ships (Kzer-Za, Chenjesu, Vux).
- **New specials** (`strategies.py`), challengers only until screened:
  - `androsynth_escort_blaze`: blaze once an escort (fighter, marine, Dogi
    or limpet) comes within `ANDROSYNTH_ESCORT_RANGE` (300: the fighters'
    176 laser reach and a margin) on at least `ANDROSYNTH_ESCORT_BATTERY`
    (a quarter) of the battery; the blazer's mode switch then rams the
    opponent. `androsynth_escort_sweep` also steers the blazer through the
    nearest escort within 600, since an escort dies on touching a ship.
  - `druuge_recoil_escape_any`: the recoil escape against every opponent's
    close objects. `druuge_recoil_escape_close`: that, and the opponent's
    hull closing within `DRUUGE_ESCAPE_HULL_RANGE` (300) ahead counts as a
    danger too.
- **Screens** (`escape_screens.py`, blocks 12100–12149, results and console
  in `results/playtest/escapes*`): each ship against all 25, both variants
  as challengers, judged by the rules of item 2. The Androsynth's are put
  first among its specials; the Druuge's replace `druuge_recoil_escape`.
  9 of the 50 promoted, all clearly ahead on confirmation:

| Ship | Opponent | Special | Pooled harm (confirmation) | P90 |
|---|---|---|---|---|
| Androsynth | Chmmr | `androsynth_escort_blaze` | +0.014 [+0.008, +0.021] | 7.2 → 6.8 s |
| Androsynth | Melnorme | `androsynth_escort_blaze` | +0.853 [+0.750, +0.957] | 10.0 → 11.4 s |
| Androsynth | Vux | `androsynth_escort_blaze` | +0.188 [+0.143, +0.232] | 7.9 → 10.9 s |
| Druuge | Chmmr | `druuge_recoil_escape_any` | +0.145 [+0.075, +0.216] | 9.4 → 9.0 s |
| Druuge | Orz | `druuge_recoil_escape_close` | +0.130 [+0.018, +0.243] | 8.9 → 9.8 s |
| Druuge | Pkunk | `druuge_recoil_escape_close` | +0.130 [+0.075, +0.185] | 32.0 → 31.9 s |
| Druuge | Slylandro | `druuge_recoil_escape_close` | +0.404 [+0.297, +0.511] | 7.7 → 7.2 s |
| Druuge | Spathi | `druuge_recoil_escape_close` | +0.156 [+0.057, +0.254] | 9.7 → 8.0 s |
| Druuge | Zoq-Fot-Pik | `druuge_recoil_escape_close` | +0.319 [+0.197, +0.441] | 19.2 → 13.6 s |

  - **Kept on pace:** the escort blaze against the Kzer-Za, which prompted
    it, more than doubles harm on selection (0.139 → 0.318, +0.178
    [+0.079, +0.278]) but its P90 rises from 14.7 s to 33.9 s, over the
    limit the incumbent meets. Against the Orz, +0.344 [+0.104, +0.584]
    with P90 15.3 → 23.7 s.
  - **The Kzer-Za's quiet spells** (`androsynth_kzerza_gaps.py`,
    `androsynth_kzerza_deaths.py`, `results/playtest/androsynth_kzerza_*`).
    The incumbent is quick partly because it dies early: deployments of
    23 s in the strong cells against 42 s with the blaze, 15% against 70%
    reaching the cap. The long spells are of two kinds. Blazing clear of
    the fighters, the Androsynth outruns them and they die when their life
    runs out: in one fight the Kzer-Za lost 19 crew so, each loss booked
    to the fighter itself, so neither harm nor pressure credits the
    Androsynth (harm 0.012 in that fight). Between blazes, on a full
    battery, it drifts 3,000–7,000 away and attacks nothing for 20 s or
    more: pair settling dropped its band there.
  - **Confirmation** (`androsynth_kzerza_confirm.py`, block 12108's
    confirmation seeds): +0.116 [+0.068, +0.164] (0.154 → 0.270), ahead
    in both strong-Androsynth cells and behind in none; P90 15.1 → 29.7 s,
    49% of deployments over the limit against 10%. The user judged a gain
    this large acceptable over pace (2026-11-28): written in as an
    exception, commented as such. Androsynth:Kzer-Za was then re-settled
    with the blaze (blocks 13380–13381, `pair_settle_pace/`), the Kzer-Za
    first, so the Androsynth's band challengers could address the drift.
    Both sides kept. The Kzer-Za's challengers dealt no more. Of the
    Androsynth's, restoring its base band was selected but clearly behind
    on confirmation (−0.116 [−0.165, −0.067]); the quicker ones (the
    defaults, P90 11.1 s; no launch reserve, 16.0 s) dealt clearly less,
    so the pace-gain rule kept them out too. The drift stays: on these
    seeds the blaze deals 0.275 at a P90 of 31.8 s.
  - **Outrun fighters stay uncredited** (user, 2026-11-28): a fighter's
    death from its life running out cannot be pinned on the opponent,
    since a poor launch by the Kzer-Za loses fighters the same way.
  - **The Orz** (`androsynth_kzerza_confirm.py Orz`, block 12112's
    confirmation seeds): +0.179 [+0.078, +0.279] (0.822 → 1.001), ahead
    in the strong-opponent cells and behind in none; P90 12.0 → 24.8 s, 42%
    of deployments over the limit against 4%. Accepted by the user over
    pace as for the Kzer-Za (2026-11-28) and written in. Orz:Androsynth
    re-settled with the blaze, the Orz first (blocks 13390–13391): both
    sides kept.
  - **Kept otherwise:** the sweep was never selected, and against the
    Chmmr and Vux it dealt clearly less than the incumbent. Against the
    Syreen the Druuge's close recoil was selected and tied on confirmation
    (−0.004). Against the Kzer-Za and Mmrnmrhm the Druuge's variants tied
    the incumbent.
- **Written in** as per-opponent `specials` overrides; pair settling set
  no specials in these pairings. Tests:
  `test_escapes_are_flown_where_the_escape_screen_promoted_them`
  (`tests/test_baseline_specials.py`), and the specials themselves in
  `test_androsynth_blazes_from_close_escorts_and_may_sweep_through_them` and
  `test_wider_druuge_recoil_escapes_from_any_opponent_and_a_closing_hull`
  (`tests/test_baseline_strategy.py`). The base recoil test now uses the
  Earthling, whose entry keeps the base rule. Full suite: 1,921 tests OK.
- **Re-settle:** the 9 pairings joined item 2's re-settle, each with the
  opponent screened first, so that its first screen rechecked the
  opponent's rule against the new behaviour. Seven kept both sides. The
  Chmmr moved its band against the Androsynth out three times, to
  0–1,318 (+0.182, +0.476 and +0.182), and the Spathi now dodges unseen
  shots from the Druuge (+0.079 [+0.052, +0.105]). Every new Androsynth
  and Druuge special stood.


**The Umgah's reverse.** "Maybe use its reverse to escape and position
itself better?" The backward hop (weapon 2: 160 units every other frame,
1 battery each) served its runs past the opponent, the side dodge and the
Chmmr rule, but never to back away from what is ahead. Most shots fly
96–120 units a frame against the hop's 80, so a hop delays them more
than it escapes them; the slow ones (the Earthling's nukes, the Mycon's
plasma, the Androsynth's bubbles) it outruns. The cone reaches only 180.
- **New specials** (`strategies.py`), put before the Umgah's rules:
  `umgah_hop_from_shots` hops straight back, nose kept, from an enemy shot
  within the cone's 40-degree half angle due within `UMGAH_ESCAPE_SECONDS`
  (0.3 s); `umgah_hop_off_hull` hops back off the opponent's hull closing
  ahead within `UMGAH_HULL_HOP_DISTANCE` (120, the Chmmr rule's), so it
  stays in front of the cone rather than bumping off.
- **Screens** (`umgah_hop_screens.py`, blocks 12150–12174,
  `results/playtest/umgah_hops*`): against all 25, each special alone and
  both as challengers. 5 promoted, all clearly ahead on confirmation:

| Opponent | Specials | Pooled harm (confirmation) | P90 |
|---|---|---|---|
| Androsynth | hop off hull | +0.071 [+0.043, +0.100] | 27.1 → 26.8 s |
| Ilwrath | both | +0.079 [+0.046, +0.113] | 28.2 → 24.7 s |
| Slylandro | both | +0.042 [+0.033, +0.051] | 5.1 → 4.8 s |
| Supox | hop off hull | +0.010 [+0.006, +0.013] | 5.1 → 5.1 s |
| Utwig | hop off hull | +0.023 [+0.013, +0.033] | 15.0 → 13.5 s |

  Against the Androsynth both together dealt the most on selection
  (+0.136 [+0.064, +0.208]) but were 1.6 s slower than an incumbent that
  misses the limit, past the 1 s allowance, so the hull hop alone went
  on. Elsewhere neither changed the harm clearly.
- **Written in** as per-opponent `specials` overrides, each before the run
  rule the Umgah already flew there. Tests:
  `test_umgah_hop_escapes_from_shots_ahead_and_off_a_closing_hull`
  (`tests/test_baseline_strategy.py`) and
  `test_umgah_hops_are_flown_where_the_hop_screen_promoted_them`
  (`tests/test_baseline_specials.py`); the run-cap test now checks the
  last special. Full suite: 1,923 tests OK.
- **Re-settle:** the 5 pairings, the opponent first (blocks 13400–13449,
  `pair_settle_pace.umgah.console.txt`). All settled in 2 or 3 screens,
  and the Umgah kept its hops in each. Two opponents answered them: the
  Androsynth launches without its reserve against the Umgah, and the
  Ilwrath's band intercepts. Written into `PAIR_SETTLED` and checked on
  all 625 ordered pairings; full suite 1,923 tests OK.

---

## Phase 6B: Perception Delay For Computer Control

### Problem

Computer controllers react to an enemy shot on the frame it appears. Measured
2026-11-21 (5 seeds × 4 cells per pairing, every shot followed to its end):

- **Arilou:** of more than 1,000 Spathi shots, 2 hit. About 60% of forward
  shots were within 400 of the Arilou when it teleported; it outflew the
  rest. The baseline teleports whenever any threat is due within 0.1 s, and
  its battery (3 per teleport, about 3.4 regained per second) never runs
  short.
- **Yehat:** its shield absorbed 62–69% of Spathi forward shots and 58% of
  missiles; 1–6 of about 450 forward shots hit. With 2 battery back every 7
  frames against a 3-battery, 10-frame shield, it can shield almost
  continuously.
- **Utwig:** its shield absorbed 70–79% of forward shots, and its bolts shot
  down most of the rest. Absorbed hits recharge it.
- **Lasers, which give no warning, do land** (3 seeds × 4 cells):
  - **Arilou:** 302 Slylandro hits in 12 fights, during which it teleported
    once.
  - **Yehat:** 52–77% of Arilou, Slylandro and Vux laser attempts landed.
  - **Utwig:** all 424 Arilou laser attempts landed.
  - **Exceptions:** shields block most laser attempts where a rule keeps them
    up in advance (the Phase 2 rules against the Chmmr), or where a burst's
    first hit triggers the crew-loss shield (Mmrnmrhm).

The advantage is the warning, not the abilities. A human needs about 0.2 s to
react, and can't respond to a shot fired from close by. UQM's Arilou AI
(`arilou_intelligence`) is imperfect by design: it teleports on a random 1
frame in 4 while a shot is due within 3 frames, and below its top difficulty
it ignores non-homing shots. A rule like that would bind only the baseline,
and a trained network could still learn perfect reflexes, so the limit goes
in the observation both share.

### Requirements

1. **Setting.**
   - "Perception delay (frames)" on the Game Play settings page, an integer
     from 0 to 24. The default is 5 (0.21 s at 24 FPS).
   - Stored with the other game-play settings (`DEFAULT_GAMEPLAY`,
     `GameSettings`). A settings file without it loads the default.
   - Applied at runtime with the other game settings (`apply_game_settings`).
2. **What is delayed.**
   - In a computer controller's observation, an object owned by the enemy
     ship (its root owner, followed up the parents) is left out until it has
     been in the world for the delay. That covers projectiles, fighters,
     marines, limpets in flight, mines, Dogi, saws, shards, and any object a
     release or a parent object spawns.
   - The age counts frames since the object entered the world. A respawned
     ship's objects, Chmmr satellites included, are new objects and wait like
     any other.
   - A delay of 0 gives observations identical to today's.
3. **What is not delayed.**
   - The ships themselves, including a respawned enemy ship.
   - My own objects, which I know I fired.
   - Neutral objects: the planet, asteroids, and Syreen crew pods.
   - My own state, including limpets already attached to my ship and crew
     lost.
4. **Left out means left out everywhere.** An object under the delay is
   absent from every observation feature built from objects: the slots, and
   any counts or nearest-object values drawn from them. It must not leak
   through a count before it appears in a slot.
5. **Per viewer.** The arena and training build one observation context per
   frame for both ships (`build_observation_context`). The delay filters per
   viewer, as each ship's enemy objects differ. Visibility depends only on the
   viewer, so the shared context still saves the work.
6. **Game rules are unchanged.**
   - Targeting inside the game rules reads the live world as today. The Chmmr
     satellites (`ChmmrSatellite._select_laser_target`) and the Earthling
     point defence choose their targets as now: with Earthling A2 held, it
     shoots down a 1 HP projectile younger than the delay.
   - Homing weapons, fighters and marines steer as now.
   - What the delay changes is the controller's decisions. A baseline or
     network deciding whether to hold Earthling A2 doesn't know of an enemy
     shot younger than the delay.
7. **Who is affected.**
   - Every controller that decides from the encoded observation: baseline
     strategies (trainee phases, training opponents, battle opponents, the
     arena) and trained networks.
   - Human players don't use the encoder, so human play is unchanged.
   - Verify that no baseline path reads the live world for enemy objects
     instead of the observation.
8. **Models.**
   - The training metadata records the delay (`perception_delay_frames`),
     as it records `ship_directions` (`model_registry`).
   - A model saved without it was trained with a delay of 0.
   - Resuming or loading a model with a different delay is handled as a
     ship-direction mismatch is handled today.
9. **Arena.** `--perception-delay` sets the delay, default 5, independent of
   the settings file so runs repeat. The report states the delay used.

### Measurement

- **Shot outcomes:** the Spathi against the Arilou, Yehat and Utwig, and
  laser ships against them, at delays 0 and 5. Hit, absorbed, teleported and
  shot-down shares for each.
- **Every ship:** every ship against every opponent, 5 seeds × 4 cells, at
  delays 0 and 5. Harm dealt and taken per ship, to show which ships lose most
  of their defence. Expect the Arilou, Yehat and Utwig to lose most, and rule
  1 dodges and shoot-downs of close shots to weaken for every ship.
- **Tuned rules:** recheck the Phase 2 and Phase 6 rules that rest on
  reactive defence. Examples: the Utwig and Yehat against the Chmmr, the
  Phase 3A shoot-downs, and the Spathi settings.
- **Other delays:** 3 and 8 frames, to show how sensitive the results are to
  the default.

### Tests

- An enemy object is absent from the observation for the delay, and present
  from the frame it reaches it.
- Own objects, ships, the planet, asteroids and crew pods are present at
  once.
- A delay of 0 gives observations identical to today's.
- An object under the delay leaks into no count or slot.
- Per-viewer filtering with one shared context: each ship sees its own
  objects at once and the other's after the delay.
- A respawned enemy's new objects wait for the delay.
- Chmmr satellites still shoot a projectile younger than the delay, and a
  held Earthling A2 still shoots one down.
- Settings: default 5, range 0–24, saved and loaded; an old settings file
  loads 5.
- Model metadata records the delay; a model without it reads as 0.

### Order

Phase 6B is implemented before the Spathi's settings are confirmed. It changes
how every opponent defends against the Spathi's shots, and how the Spathi
defends. Screening already flown at delay 0 shortlists settings, and the
shortlist is screened again at the default delay before confirmation.

---

## Decisions

Recorded 2026-11-20.

| # | Topic | Decision |
|---|---|---|
| D1 | Damage normalisation | Keep the 0.5 weight on crew damage. A full crew kill gives 0.5 D, and limpets make up the rest. |
| D2 | Penalty weights | The same formulas as the rewards, with their own weights set separately, as today. Default 0. |
| D3 | Pkunk | Halve both damage and kills: damage given to a Pkunk and damage a Pkunk trainee takes. |
| D4 | Self-inflicted own losses | Penalised. |
| D5 | Opponent deaths the trainee didn't cause | No kill credit, as today. |
| D6 | Half-life range | 1–30 s, default 5 s, with a warning whenever the cutoff exceeds the match frame length set on the Regimen tab. |
| D7 | Satellite HP bar colours | Full white. Then 9 `#00FF00`, 5 `#FFFF00`, 1 `#FF0000`, interpolated between 1 and 9. |
| D8 | Supox and Orz end animation | Only on a hit: ships (shielded too), satellites, asteroids and other shots. Lasers, area blasts and planets destroy the shot without it, and a shot that runs out of range vanishes. The Orz howitzer round was added after play testing, 2026-11-26 (`OrzA1` `end_anim_on_hit_only`; `tests/test_orz_end_animation.py`). Other projectiles unchanged. |
| D9 | Reward schemes | Classic and Harm both kept, switched by a slider at the top of the Rewards pane. |
| D10 | Crew gains and losses | Opponent: for every opponent, the trainee is credited only for new lows it causes; gains and losses it didn't cause just move the low-water mark. Trainee: the penalty follows the crew level, so every loss is penalised and every gain credited, netting to the real change in crew. |
| D11 | Perception delay | Recorded 2026-11-21. Computer controllers see enemy objects only once they are N frames old: a Game Play setting, 0–24, default 5. Ships, own objects, neutral objects and own state are not delayed. Game-rule targeting (Chmmr satellites, Earthling point defence, homing) still sees the live world. Chosen over a delay on everything, which would mistime every aim and dodge, and over UQM's random gate, which would bind only the baseline and not trained networks. |
| D12 | Baseline screening | Recorded 2026-11-24. Score lasting harm per fleet ship, including its natural Pkunk rebirths, and check the longest gap between credible attacks. The first paired screen retained the Orz and Spathi incumbents for pace review. See “First fleet-deployment screen results”. |
| D13 | Training toward deployment harm | Recorded 2026-11-24. Training optimises the deployment score of D12. A trainee that outlives its opponent keeps its ship, condition and reward trajectory against the replacement (causal and shadow modes). Returns the window's end cuts short add the discounted greedy value of the final state. Pkunk on both sides are reborn as in a real battle, in training only; the baseline arena keeps ordinary respawns. Kzer-Za fighters are removed with their carrier in every battle, departing from UQM, so no harm goes uncredited. The rebirth count is not added to observations. |
| D14 | Keys held through a new ship | Recorded 2026-11-26, from play testing. A new ship, a Pkunk rebirth and the resume countdown mark every key released and drop pending key events, so a key held through them was ignored until pressed again. Each frame the battle loop now presses any key a human player is holding that the battle shows released (`battle.held_key_changes`). AI players are untouched, and taps within one frame are kept. `tests/test_held_keys.py`. |
| D15 | Collision sounds | Recorded 2026-11-26, from play testing. Bands unchanged (1: `boom1`, 2–3: `boom2`, 4–5: `boom4`, 6+: `boom6`). Between two shot-like objects (shots, marines, fighters, satellites): if both can damage the other, the sound follows the larger HP lost, a destroyed object losing all it had (a Kzer-Za blast destroying a 1 HP Shofixti shot sounds 1); if only one can, its full damage (a Kzer-Za blast into a marine sounds 6); if neither can, or neither loses HP, no sound. A shot into a ship (shielded or nearly dead too), asteroid or planet sounds its full damage; a laser its own damage on whatever stops it; 0 damage, no sound. A destroyed ship also plays `shipdies.wav`. Ramming, planet and area-blast sounds unchanged, and a ship ramming a shot that hits it keeps both sounds. Sound only: the same seeded fights give identical results (`contact_sound_damage` in `collision_responses.py`; `tests/test_collision_sounds.py`). |
| D16 | Chmmr harm parity | Recorded 2026-11-29. Killing a Chmmr is worth what killing a Kohr-Ah is (both cost 30), by any route. Crew and satellite damage are divided by 2 (was 1.5), so the two share the half crew is worth on other ships; limpets are no longer divided. When a Chmmr dies, its surviving satellites' HP and kills are credited with the death (for the opponent only when the trainee caused it), and on the penalty side for a Chmmr trainee. `harm.py`; `tests/test_harm_reward.py`. Earlier harm measurements against or by the Chmmr used the old split. |
| D17 | Pressure fixes | Recorded 2026-12-08. A marine or fighter launch at an untrackable (cloaked) opponent earns no launch credit. Only the evaluated ship's own Syreen pod pickups are its pressure, not the opponent's (replacing item 3 of the 2026-11-28 notes from play). Any crew loss it causes the opponent is pressure, even above the opponent's low, while harm still counts new lows only. An opponent Utwig's battery falling over a frame is pressure. A hit a Utwig shield absorbs still counts as defended: the shield's upkeep already makes every shielded frame pressure. `deployment.py`; tests in `tests/test_deployment.py`. |
| D18 | Utwig disarm | Recorded 2026-12-08. A Utwig that can never raise its shield again (no battery, shield down, no absorbed energy to come) is disarmed, worth 0.5 × s of its kill, from any cause: a competent Utwig loses battery only under weapon pressure or to avoid a planet. The kill keeps the other half, and pays the disarm too if it never happened, so a Utwig is still worth 1.5 × s in all. Both sides: a disarmed Utwig trainee takes it as harm. Fight harm is versioned (`HARM_VERSION` 2): a playable pilot scored under another version is checked again, at the ship's next check, before a new pilot is compared with it, and margins scored under another version show blank until then. `harm.py`, `Utwig.py`, `trainer.py`; tests in `tests/test_harm_reward.py`, `tests/test_utwig.py`, `tests/test_ppo_league.py`, `tests/test_release_pilots.py`. |

---

## Progress Tracker

| Phase | Item | Status | Evidence |
|---|---|---|---|
| 1 | Satellite HP bars | Implemented | `hp_bar_appearance` and `ChmmrSatellite._draw_hp_bar`; `SatelliteHpBarTests` in `tests/test_chmmr.py`; render checked at 10, 9, 7, 5, 3 and 1 HP. Full suite 1,502 tests OK. |
| 1 | Supox end animation on hit only | Implemented | `end_anim_on_hit_only` ability field, set for `SupoxA1`; `destroy_projectile(dealt_damage=...)` is false for laser, area and planet deaths and for pair contacts that dealt no damage; `tests/test_supox_end_animation.py`. |
| 2 | Shared satellite helpers | Implemented | Engine: `chmmr_satellites` (handles the arena wrap), `satellite_offset` (orbit prediction, exact against the game at 6 and 12 frames), `intercept`, `satellite_shot`, `satellite_ring`, `satellite_on_beam`, `satellites_in_reach_of_me`, `gun_error`/`aim_gun`, `closing_reach` and `keep_standoff` (run early from a fast closer allowing for turn time and smoothed acceleration; approach below a speed cap). Arena reports satellite HP removed and fight length. Tests: `ChmmrSatelliteHelperTests`, `ChmmrMatchupMoreTests`. |
| 2.1 | Thraddash | Implemented | It never fired before and dashed through satellite range. Now: no dash; hold 1,000–1,450; run tail-first (laying flames) early from a fast closer; shoot satellites with orbit-predicted aim, or the Chmmr when lined up. 40 seeds: 0-3-37, crew dealt 9%, satellite HP 13.8, fight 96 s (before: 0-20-0, 1%, 0.1, 4 s). |
| 2.2 | Arilou | Implemented | Nose away from the Chmmr, thrust only inside 650; close in only while able to turn away in time; fire when a satellite will lie on the beam. 40 seeds: 0-24-16, crew dealt 2%, satellite HP 9.9, fight 58 s (before: 0-20-0, 2%, 0.0, 5 s). A 670 hold was worse (3.3 HP). |
| 2.3 | Supox | Implemented | Aims at the weakest satellite only while settled in its band and not faced; keeps its Chmmr-facing slides otherwise (aiming at satellites everywhere cut its life from 34 s to 9 s). Fires when on a satellite or the Chmmr. 40 seeds: 0-33-7, crew dealt 3%, satellite HP 0.8, fight 36 s (same seeds without it: 0-36-4, 2%, 0.1, 34 s). |
| 2.4 | Pkunk | Dropped | Tried circling at 620–680 and shooting passing satellites: 40 seeds 0-40-0, satellite HP 0.2, fight 11 s, no better than before. The tractor flings it to about 184 units/frame (mass 1), so it can't hold any band. Removed. |
| 2.5 | Vux | Implemented | Lasers a satellite predicted on the forward beam; limpets only while a satellite has the Vux in range (so satellites shoot the ship, not the limpets). 40 seeds: 0-40-0, crew dealt 47%, satellite HP 2.4, fight 4 s (before, 20 seeds: 47%, 2.1, 5 s). Little time alive to act. |
| 2.6 | Orz | Implemented | Marines only with ≤ 1 satellite left; standoff 900–1,250 with `keep_standoff`; turret at satellites. 40 seeds: 0-23-17, crew dealt 1%, satellite HP 0.0, fight 73 s (before, 20 seeds: 0-20-0, 4%, 0.0, 7 s). With marines ungated it dealt 4% but survived only 9 of 40. It spends most of the fight running, as the Chmmr matches its top speed; firing the turret backward while running is a possible next step. **Re-tuned for the 2.10a tractor:** the standoff moved to 1550–1800, beyond the 1500 pull band. 40 seeds against the new tractor: 0-27-13, 0% crew dealt, 78% taken with the old band; 0-14-26, 1%, 48%, 0.3 satellite HP, 82 s with the new one (1300–1550: 0-21-19; 1450–1700: 0-13-27; 700–1000: 0-40). From there the turret barely reaches a satellite, so the Orz mostly survives rather than deals harm. |
| 2.6a | Orz turret (all opponents) | Implemented | Fixed the observed turret angle: the encoder subtracted the hull rotation in degrees from the turret heading in ship directions, so `orz_turret_relative_sine/cosine` was wrong at any nonzero heading. This affected trained networks as well as the baseline. Baseline: `turn_turret` turns the turret (A2 + turn) only while the hull holds its heading and nothing fires. Strategy aims with the hull when steering is free (twice as quick) and with the turret while a rule holds the heading (approach, back-off, running). The Kohr-Ah and Chenjesu keep hull-only aiming, as their 10-HP shots must be dodged and the turret cost about 12 wins there. Kites (standoff 700–1,100, turret firing back) Arilou, Druuge, Kzer-Za, Orz, Pkunk, Shofixti, Spathi, Syreen and Yehat, chosen from a 40-seed kite-versus-default comparison. The evade rule can shoot a threat down with the turret, keeping course; the arena shows almost no effect from this. 20 seeds against all opponents: 341-109-1D-49T (before: 219-249-7D-25T); bug fix alone with hull aiming: 273-200. Chmmr: 0-10-10, crew dealt 4%, satellite HP 0.8. Shells (2 HP) are shot down by satellite lasers (one every 3 frames each) and the Chmmr laser before they land. A laser-survival filter was tried and dropped, as the shells still died. |
| 2.7 | Kzer-Za (confirm only) | Confirmed | Already launches fighters only with 0 satellites left. 20 seeds before: 0-6-14, crew dealt 25%, satellite HP 2.1. |
| 2.8 | Androsynth | Implemented | The blazer can't hit satellites: they collide only with projectiles, and in a simulated pass a blazer within 72 of one left it at 10 HP. Inside their ring the lasers take about 1 crew a frame, so the crew buys one ram. With satellites up: no bubbles, the nose kept on the Chmmr, blaze from 800 on a battery at least 90% full, then ram at the intercept point for the blazer's speed. 80 seeds: 0-80-0, crew dealt 38%, fight 3 s (old rules on the same seeds: 0-78-2T, 15%, satellite HP 0.4, 18 s). Blaze ranges 600–1,300 gave 33–39% with leading; steering straight at the Chmmr gave 26–28%. |
| 2.8a | Blazer intercept steering, all opponents but the Supox and Mmrnmrhm | Implemented | `ANDROSYNTH_STRAIGHT_RAM_OPPONENTS` keeps the Supox and Mmrnmrhm on a straight ram; every other blazer steers at `_blazer_intercept_bearing`. 20 seeds against all opponents: 209-169-3D-119T (before: 177-186-6D-131T). Thraddash 13-5 → 16-0, Melnorme 3-17 → 10-10, Vux 6-0 → 10-0, Syreen 12-8 → 15-5; Supox and Mmrnmrhm unchanged; Slylandro 16-2 → 15-4. Tests: `AndrosynthBlazerSteeringTests`. |
| 2.8b | Blazer damages satellites, then re-evaluate the Androsynth against the Chmmr | Implemented | Rule: `ChmmrSatellite.should_collide_with_ship` accepts only an enemy blazer; `ram_contact_allowed` allows one ram (3 HP) per contact, checked in `_apply_ramming_damage_to_projectile_like`; the blazer bounces off the satellite as off a planet (`bounce_off_static_body`, velocity kept in `collision_velocity`) and takes no damage; the satellite keeps its orbit. Other hulls and the base Androsynth pass through. Tests: `BlazerRamsSatelliteTests` in `tests/test_chmmr.py`. Re-evaluation with the bounce, 80 seeds, scored as 0.5 × crew dealt + 0.5 × satellite HP ÷ 30: ram the Chmmr 39% crew, 0.9 satellite HP (0.21); ram the satellite met soonest 8%, 5.5 (0.13); prograde 10%, 2.5 (0.09); retrograde 6%, 3.4 (0.09). Prograde and retrograde steer at a point 200 ahead of or behind the satellite on its orbit (relative to the Chmmr), then straight at it within 300; measured at contact, prograde rams met the satellite's orbital motion at a median 50° and retrograde at 150°. The blazer lands only one or two rams before the lasers kill it, so the Chmmr ram is kept. |
| 2.9 | Ilwrath | Investigated, no change | 40 seeds against the Chmmr: today 0% crew dealt, 0 satellite HP, 12 s alive. Every flame (1 HP) dies on its first frame: the satellites shoot enemy objects with the lowest HP first, and three of them, each firing every 3 frames, match the Ilwrath's one flame a frame; head-on, the Chmmr laser hits the flame in its line before the hull. The Chmmr baseline also sees the cloaked Ilwrath (observations carry a cloaked ship's position) and lasers it from 500–600, so the cloak doesn't protect it. Variants tried: nose on the Chmmr while closing, no holding back (1% crew, 0.2 satellite HP, 5 s alive); the same without recloaking once in reach (0%, 0.2, 5 s). Even against a Chmmr that holds fire on a cloaked target the best variant deals 9% (6 s alive), and against one fully blind to it 4% (0.5 satellite HP). Point blank, 40 seeds each: stay cloaked until the next decision would be within 150, 200 or 250; uncloak by the first flame (which snaps the nose to the 4-frame look-ahead) or by A2; then flame every frame without recloaking, with or without thrusting back in after the bounce off the Chmmr. All twelve deal 0–2% crew and 0–0.2 satellite HP, and the Ilwrath dies in 5 s: it arrives with about half its crew after the Chmmr laser, the bounce (about 45 outward, against 5 thrust a frame) carries it out of reach, and it fires only 2–7 flames before dying, most shot down by the satellites. No variant raises harm without shortening the time alive, so the default strategy is kept. |
| 2.10 | Utwig | Implemented | `_utwig_vs_chmmr` in `strategies.py`, used against the Chmmr with or without satellites. It holds the Chmmr between 800 and 1050 (`keep_standoff`): beyond its 600 laser, under the 1000 at which the Chmmr tractors, and within the bolts' 1080. From the band it fires at the Chmmr. While running from it within 650 (the Chmmr laser plus 50, which also covers the satellites: orbit 256 plus laser 256) it holds the shield, so the lasers charge its battery instead of taking crew; the Chmmr drains its own battery on the shield and is then open to the bolts. Other shield triggers (imminent hit, crew lost) are kept. Other opponents keep `_shield_rules`. 80 seeds: 80-0, 100% crew dealt, 0% taken, 7.1 satellite HP, 27 s, against 0-80, 15%, 1.4 and 11 s before. Measured on the way (80 seeds): the band alone, shielding only on imminent hits or lost crew, 36-44 and 50% crew dealt (700–1000: 31-49; 850–1080: 32-48; 900–1080: 28-52; 1000–1250, beyond the bolts: 0-38); the band without any shield 20-60; firing at satellites instead of the Chmmr 14-66 with 9.9 satellite HP; waiting without thrust beyond the band (40 seeds) 5-35, as a still Utwig can't build speed to run. Tests: `UtwigChmmrTests` in `tests/test_baseline_strategy.py`. **Re-tuned for the 2.10a tractor:** the 800–1050 band now lies inside the pull band, so the tractor held the Utwig on the run, never firing (0-77-3 over 80 seeds). It now holds 650–1050, runs from the Chmmr only while the Chmmr's battery is at least 70% (`UTWIG_CHMMR_RUN_BATTERY`), and within 650 shields while running or while the Chmmr has the 2 battery a laser shot costs, firing otherwise. 80 seeds: 51-29, 88% crew dealt, 53% taken, 6.1 satellite HP, 22 s. Run thresholds of 50, 60, 80, 90% and never running gave 39–45 wins; 5–20% gave 0–1; the old 800 inner edge did worse at every threshold tried. |
| 2.10a | Chmmr tractor: pull mid-range opponents in, keep close ones from escaping | Implemented | `_chmmr_tractor_helps` in `strategies.py`: with at least 30% battery (`CHMMR_TRACTOR_BATTERY`), the Chmmr holds the tractor on a visible, inertial opponent (`ship_spec(...).inertial`, which also covers the Arilou, Slylandro and blazer and replaces `TRACTOR_IMMUNE_SHIPS`) that is either between laser reach plus 100 and 1500 (`CHMMR_TRACTOR_FAR`), or within laser reach plus 100 (`CHMMR_TRACTOR_ESCAPE_MARGIN`) and moving away. No pull beyond 1500. Tuning, 20 seeds against every opponent, as the evaluated ship (W-L-T) and as the opponent (wins of the ships facing it, their mean crew dealt): today's rule (beyond 1000 only) 355-42-102, 41, 21.2%; band to 1200 plus escape 405-25-69, 21, 19.2%; the same plus pulling beyond 1200 385-18-97; band to 900 396-25-79; band to 1500 412-21-67, 23, 18.2%; band to 1800 413-23-63; band to 2200 390-23-87; escape only 378-32-90; band only 375-24-101; escape at 10% battery, or both uses at 20% or 40%, within noise of 30%. Re-tuned against it: the Utwig (row 2.10) fell from 20-0 to 0-19, held on the run by the tractor and never firing, and the Orz (row 2.6) from 0-10-10 to 0-12-8 with 0% crew dealt; see those rows. Final, 20 seeds: the Chmmr 392-32-76 as the evaluated ship; facing it, ships win 34 and deal a mean 21.7% crew. Tests: `ChmmrTractorTests` in `tests/test_baseline_strategy.py`. |
| 2.11 | Earthling | Implemented, small gain | Two changes in `earthling()` (`strategies.py`). (1) Nukes launch at 40 without the ship's speed and may hit their own ship (`hit_parent`), so it holds them while flying forward at `EARTHLING_NUKE_OVERRUN_SPEED` (30) or faster, against every opponent. Before, the tractor dragged it toward the Chmmr at about 73 and its first nuke hit itself for 4 in 20 of 20 fights; now 0 of 20. Against all opponents (20 seeds) 154-284 against 151-288. (2) Against the Chmmr, between nukes it steers 90° off the Chmmr's bearing (`EARTHLING_CHMMR_ORBIT_OFFSET`) instead of holding its standoff band, which kept it inside the tractor's reach and let it be dragged through the satellites at twice its top speed. 80 seeds: 0-40 with 40 timeouts, 2% crew dealt, 70% taken, 2.1 satellite HP, 58 s, against 0-80, 1%, 100%, 1.8 and 11 s before. Offsets of 70° and 110° (40 seeds) were about the same. Damage stays small: it orbits at 1500–1900, and the satellites shoot down every nuke (1 HP) about 250 from a satellite, before it gets within 300 of the Chmmr. The point-defense lasers (A2) do hit satellites and the Chmmr, but reach only 400, inside the Chmmr laser's 600. Against the 2.10a tractor (20 seeds): 0-14-6, 5% crew dealt, 76% taken, 2.1 satellite HP, 58 s, so the orbit is kept. Tests: `EarthlingNukeAndChmmrTests` in `tests/test_baseline_strategy.py`. |
| 2.12 | Umgah | Implemented, small gain | `_umgah_vs_chmmr` in `strategies.py`: face the Chmmr without thrust, keep the cone (A1, free) on throughout, and hop backward (A2) within 120 (`UMGAH_CHMMR_HOP_DISTANCE`) to stay in cone reach instead of bouncing off the hull. The cone does damage satellites: one held in it went from 10 HP to destroyed within 12 frames. The tractor pulls 12 ÷ mass, and the Umgah's mass is 1, so it is dragged in at about 100 a frame, faster than any hop could keep it away; it loses about half its crew to the lasers on the way in and has a few frames in cone reach. 80 seeds: 0-80, 17% crew dealt, 0.7 satellite HP, 7 s, against 0-80, 0%, 0.0 and 4 s before. Cone only while the Chmmr was seen in reach: 3% (hover at 120) or 1% (no hop); holding the cone from 400: 10%, 700: 13%, 1000 or more: 17%, as at about 100 a frame the Chmmr crosses the cone's reach between two decisions. With the cone gated on reach, hopping back at 200 instead of 120 gave 3%, and hopping to brake whenever closing faster than 30 within 700 gave 1%, though alive 18 s. Tests: `UmgahChmmrTests` in `tests/test_baseline_strategy.py`. |
| 2.13 | Slylandro, ZoqFotPik, Spathi, Syreen, Yehat | Implemented for four; ZoqFotPik unchanged | Each applies only against the Chmmr (`_<ship>_vs_chmmr` in `strategies.py`). 80 seeds each, all still 0 wins; before → after as crew dealt, satellite HP, time alive. **Slylandro** 6%, 1.6, 6 s → 8%, 3.4, 31 s: the tractor can't pull it and it outpaces the Chmmr, so it holds 700–850 (`SLYLANDRO_CHMMR_NEAR`/`FAR`) with `keep_standoff`, circles inside the band, and fires lightning within 1,000 (`SLYLANDRO_CHMMR_FIRE`); the bolt seeks the Chmmr by itself and strikes satellites in its path. It harvests asteroids only below 10% battery. Bands of 620–720 (4%, 9 s) and 800–1,000 (6%, 1.8 HP) were worse. **Spathi** 1%, 0.1, 12 s → 3%, 2.2, 90 s (64 of 80 reach the time limit): holds 1,000–1,300 (`SPATHI_CHMMR_NEAR`/`FAR`), shooting the satellite `satellite_shot` picks, or the Chmmr when lined up. No rear missiles: the satellites shoot them all down, and at 3 battery each they kept the battery near empty (with them, at 1,000–1,300: 2%, 1.2 HP). Nearer bands died sooner (650–1,200: 22 s; 800–1,300: 49 s). **Syreen** 9%, 0.0, 3 s → 14%, 0.0, 8 s: the tractor pulls the mass-2 Syreen in from 1,500 faster than it can thrust away, so no band holds (a 650–780 ring with songs from 800 dealt 6%). It faces the Chmmr without thrust and sings within 200 (`SYREEN_CHMMR_SONG_DISTANCE`), where a song takes the most crew. Singing within 150, 250 or 300 dealt 10–12%; charging in and singing within 200 dealt 12% but lived 3 s. **Yehat** 6%, 1.1, 14 s → 9%, 1.5, 21 s: lasers give no warning, so within the Chmmr laser's 600 (which covers the satellites' reach) it refreshes the shield as soon as it drops (`damage_shield_active`), and fires between with at least 1 battery left after the shot (`YEHAT_CHMMR_FIRE_RESERVE`). It still approaches to gun range. Charging in dealt 3–6%; waiting shielded survived longest (77 s) but dealt 5%; a band of 650–950 dealt 0%. **ZoqFotPik** unchanged at 5%, 0.1, 3 s: its 10 crew die to the Chmmr laser on the way in before the tongue lands, and its 1-HP shots are shot down. Bands (650–1,300) lived 14–48 s but dealt 1% and at most 0.3 satellite HP; waiting nose-on for the tongue dealt 4%. Tests: `SlylandroChmmrTests`, `SpathiChmmrTests`, `SyreenChmmrTests`, `YehatChmmrTests` in `tests/test_baseline_strategy.py`. |
| 3 | Planet lookahead by agility | Implemented | `planet_horizon_frames` in `engine.py` replaces `PLANET_AVOID_HORIZON_SECONDS`: `turn_about_frames` (8 heading steps, the first at once, then one every `turn_wait + 1`) plus `top_speed_frames` (pushes from rest to `max_thrust`, the first at once, then one every `thrust_wait + 1`; 0 for the Arilou and Slylandro) plus `PLANET_HORIZON_MARGIN_FRAMES` (12), clamped to 1–4 s. Horizons: Arilou, Slylandro and Pkunk 1 s (the floor); Supox 1.33 s; Orz, Spathi 1.4 s; Chenjesu 4 s (the cap). Measured over 6 seeds of every ship against the Spathi, Earthling, Kzer-Za and Pkunk (1,152 ship-fights), counting each ship's new planet contacts and the frames rule 0 claims: fixed 4 s, 71 hits, 2 planet deaths, rule 0 on 2.6% of frames; margin 0, 73, 0, 1.4%; margin 12, 70, 0, 1.5%; margin 24, 67, 1, 1.7%. Rule 0 frames for the Arilou 5.6% → 0.8%, Pkunk 3.0% → 1.1%, Supox 2.1% → 0.6% (margin 12). Hit counts per ship are small and move by 1–2 either way; the Pkunk's 21 hits are the same under every horizon, so they don't come from rule 0. Tests: four horizon tests in `PlanetRuleTests` (`tests/test_baseline_strategy.py`). |
| 3A | Pre-emptible held weapons (Chenjesu, Kohr-Ah, Melnorme) | Implemented | `HELD_WEAPON_SHIPS` in `engine.py`. <ul><li>**Value of the held shot** (`held_shot_value`): a crystal or saw in flight is worth its damage when its straight-line closest pass of the enemy comes within the enemy's hull reach, falling to 0 at twice that, and 0 when receding or more than 72 frames away (`held_pass_share`). The Melnorme charge is worth its current damage when the enemy is in range along the nose, else half of it (`MELNORME_UNAIMED_CHARGE_WEIGHT`).</li><li>**Pre-emption:** a rule 1 shoot-down adds the held shot's value to its cost.</li><li>**Release mechanics:** with A1 held, the shoot-down plan releases on frame 0 and fires from frame 1, and keeps A1 released until the nose is on, so the strategy can't fire early. The Melnorme shoot-down turns with the charge held and lets it fly, at its current damage, once on the threat.</li><li>**Release effects and shots already out** (`stopped_threats`): for these ships, rule 1 drops a threat that one of my shots (a crystal, shard, flying or parked saw, or the Melnorme charge at the nose) is due to meet, and can destroy, before the threat arrives. A crystal or saw is kept held while it is due to meet such a threat (`held_shot_meets_threat`). Shards a release would make are not predicted.</li><li>**Shoot-down exclusions:** the Melnorme is removed. The Kohr-Ah stays excluded: over 30 seeds, its shoot-downs cut crew lost by 0.9/min but crew dealt by 1.3/min.</li><li>**Dropped:** letting go of a crystal or saw that was closing but due to miss, once a new shot was lined up. Over 30 seeds it took the Chenjesu from 135-74 to 130-78 and the Kohr-Ah's crew dealt from 47.1 to 42.6/min (7 timeouts against the Druuge).</li></ul>Measured over 60 seeds against the Druuge, Kzer-Za, Orz, Spathi, Chenjesu, Mycon and Earthling (420 fights per ship), before → after:<ul><li>Chenjesu: W-L 269-148 → 265-152; crew lost to shootable objects 33.5 → 33.2/min; crew dealt 33.5 → 33.7/min. Flat overall: the Chenjesu mirror improved (lost 32.9 → 30.3/min) and the Orz matchup got worse (9-51 → 4-56).</li><li>Kohr-Ah: W-L 363-56 → 358-61; lost 23.4 → 23.5/min; dealt 45.7 → 45.7/min. Unchanged except against the changed Chenjesu.</li><li>Melnorme: W-L 251-165 → 259-157; lost 26.6 → 25.8/min; dealt 41.8 → 42.6/min.</li></ul>Tests: `HeldWeaponTests` in `tests/test_baseline_strategy.py`. |
| 4 | Discount half-life setting | Implemented | <ul><li>**Conversions** in `rewards.py`: `gamma_for_half_life`, `half_life_for_gamma` and `half_life_cutoff_frames`, with `DISCOUNT_HALF_LIFE_MIN_SECONDS` (1), `DISCOUNT_HALF_LIFE_MAX_SECONDS` (30) and `DEFAULT_DISCOUNT_HALF_LIFE_SECONDS` (5). The training pipeline still takes gamma, which the setting derives.</li><li>**Setting:** the Regimen slider "Discount half-life (s)" replaces "Gamma" in `train_ai.py`. It runs 1.0–30.0 s in 0.1 s steps, and its value shows the cutoff, e.g. "5.0 (cutoff 33 s)". `TrainingUIState.discount_half_life` replaces the `gamma` field, and `TrainingUIState.gamma` is now derived from it. The console's "Gamma" row shows "Half-life" instead.</li><li>**Cutoff warning:** `_regimen_control_warnings` adds `DISCOUNT_CUTOFF_WARNING` when the cutoff exceeds the match frame length. It shows like the other Regimen warnings: a warning-coloured value, with the text in the tooltip. It is recomputed from both settings every frame and doesn't block saving or starting.</li><li>**Saved configs:** the regimen metadata stores `discount_half_life`, plus the derived `gamma` for older readers. `_with_discount_half_life_key` turns an old gamma-only config into the half-life it implies, rounded to 0.1 s and kept within the range (0.99 → 2.9 s; 0.95 → 1.0 s). It is applied to saved UI state, to model conditions loaded into the state or the sliders, and to the loaded-settings comparison. Where a half-life is stored, the gamma beside it is ignored.</li><li>**Coordinated runs:** the UI compares `discount_half_life` among the Regimen fields, and `_coordinated_regimen_signature` compares the half-life derived from each config's gamma.</li></ul>Tests: `DiscountHalfLifeTests` in `tests/test_training_rewards.py`; the cutoff warning, cutoff suffix, old-config loading and settings-match tests in `tests/test_train_ai_ui.py`; and `test_coordinated_run_requires_equal_discount_half_lives` in `tests/test_coordinated_training.py`. |
| 4A | Reward magnitude steps ±0.001–1.024 | Implemented | <ul><li>**Steps:** `REWARD_WEIGHT_STEPS` in `rewards.py` holds the 23 values; `REWARD_VALUES` in `train_ai.py` is now that tuple. Labels show three decimals (`_format_reward`).</li><li>**Classic defaults:** Kill enemy 1.024, Reduce enemy crew 0.128, Get debuffed -0.032, Lose crew -0.064, Die -0.512. The Harm scheme doesn't exist yet, so its defaults (D_enemy and K_enemy 1.024, D_self and K_self 0) are set in Phase 5.</li><li>**Scale version:** `REWARD_SCALE_VERSION` (2) is saved as `reward_scale_version` in the model's training metadata and in the saved UI state. Settings without it are version 1.</li><li>**Old configs:** `with_current_reward_scale` rescales version 1 rewards through `legacy_reward_weight_to_step` (divide by 40, nearest step on the log scale, sign kept; 0.01 and 0.02 become 0.001). It is applied to saved UI state, to model conditions loaded into the state or the sliders, and to the loaded-settings comparison, so an old model whose rewards map onto today's sliders counts as matching. `changed_training_groups` now compares whole normalised settings, so the version travels with the rewards.</li><li>**Resume warning:** `legacy_reward_scale_resume` is true for a model with completed batches saved under version 1. Starting one asks first ("…was trained with rewards 40 times today's scale, so its value estimates will take time to relearn. Continue?") and, on confirm, saves its settings under version 2. Start all and Start synced add a sentence counting such models to their prompt, or prompt for it alone. Models being reset aren't counted.</li><li>**Learner:** the value loss is MSE and the optimiser Adam, so nothing else depends on the reward scale; gradient-norm clipping will trigger less often.</li></ul>Tests: `RewardWeightStepTests` in `tests/test_training_rewards.py`; `RewardScaleMigrationTests`, the updated `RewardSliderTests` and defaults test, and `test_individual_start_warns_before_resuming_an_old_reward_scale_model` in `tests/test_train_ai_ui.py`. Full suite 1,597 tests OK. |
| 4B | Decay half-lives in batches | Implemented | <ul><li>**Conversions** in the new `src/training/decay.py`: `decay_factor_for_half_life` (0.5 ^ (1 ÷ n); Off gives 1), `half_life_for_decay_factor` (infinite at 1), `nearest_decay_half_life` (nearest setting on the log scale; 1 is Off) and `normalize_decay_half_life`. `DECAY_HALF_LIFE_VALUES` holds 10–100,000 batches and `"off"`; defaults are `DEFAULT_EPSILON_DECAY_HALF_LIFE` (300) and `DEFAULT_BASELINE_DECAY_HALF_LIFE` (100).</li><li>**Settings:** the Regimen sliders "Epsilon decay half-life" and "Baseline decay half-life" show "300 batches" or "Off". `TrainingUIState.epsilon_decay_half_life` and `baseline_decay_half_life` replace the factor fields; `epsilon_decay` and `baseline_decay` are now properties derived from them, so training and the decay code are unchanged. The baseline label drops "use" so the longest value fits without shrinking the Regimen font; the tooltips follow the spec.</li><li>**Saved configs:** the regimen stores both half-lives, plus the derived factors for older readers (the sessions keep writing the factors). `_with_decay_half_life_keys` turns an old factor-only config into the nearest half-life (0.998 → 300, 0.995 → 100, 0.99 → 100, 0.95 → 10, 1.000 → Off). It is applied with the discount conversion (`_with_half_life_keys`) to saved UI state, to model conditions loaded into the state or the sliders, and to the loaded-settings comparison. Where a half-life is stored, the factor beside it is ignored.</li><li>**Console:** the "Eps decay" row shows the half-life the session's factor implies, e.g. "100 batches".</li><li>**Go to epsilon:** the no-decay warning fires when epsilon decay is Off, and reads "Epsilon decay is Off…".</li><li>**Coordinated runs:** the UI compares the half-life fields among the Regimen fields, and `_coordinated_regimen_signature` compares the half-lives derived from each config's factors.</li></ul>Tests: `tests/test_decay_half_life.py` (values, the factor table, round trip for every value, old factors, normalising); the decay label, old-config loading and settings-match tests and the updated defaults, warning, console and config tests in `tests/test_train_ai_ui.py`; `test_coordinated_run_requires_equal_decay_half_lives` in `tests/test_coordinated_training.py`; the updated baseline settings test in `tests/test_baseline_strategy.py`. Full suite 1,606 tests OK. |
| 5 | Harm reward scheme | Implemented | <ul><li>**Formulas** in the new `src/training/harm.py`: `HarmProfile` (s, HP, satHP, satellite count, p from the catalog; Vmax is the highest catalog cost, 30) and `HarmTracker`, which turns each frame's ledger events into the four components `Damage to enemy`, `Enemy kill`, `Damage taken` and `Own death`. The kill divides satellite kills by the ship's satellite count (3 for the Chmmr).</li><li>**Crew:** effective crew is tracked from crew events. Launches and recoveries emit none (escrow debits and refunds are skipped), and a unit lost for good is a 1-crew loss. Opponent damage counts new lows the trainee causes; the trainee's damage follows its crew level. "Starting crew" is the crew a ship spawns with (training spawns are randomised); HP stays the normal starting crew.</li><li>**Attribution:** harm counts as the trainee's when the event's source, followed up its parents, is the trainee ship. Units left by an earlier trainee life have no parent once it dies, so they earn the current life nothing; in a 2,400-frame Kzer-Za vs Mycon round the game credited such a fighter with a kill that harm didn't.</li><li>**Lives:** the tracker lives on the round's `BattleEventLedger` (`harm_tracker`), keyed by ship object, so opponent low-water marks outlast trainee-life trajectories. Respawns are new objects and start fresh; a Pkunk rebirth restarts tracking. The pre-step crew and limpet counts come from new `RewardDecisionFrame` fields.</li><li>**Placement:** `StagedTrajectoryPipeline._add_harm_components` puts each amount on the effect frame. In causal (and shadow) placement, trainee-caused opponent harm and self-inflicted own losses move to the origin frames of the event's causal credit when it is open; other penalties and all gains stay. In legacy placement everything stays on the effect frame.</li><li>**Schemes:** `REWARD_COMPONENTS` is now the classic components plus the four harm ones. The UI passes training only the active scheme's weights (`effective_reward_weights`), so the training config is unchanged and the tracker runs only when a harm weight is nonzero.</li><li>**UI and storage:** a "Reward scheme" slider (Classic/Harm) heads the Rewards pane, which shows the active scheme's sliders. Harm weights are stored in the rewards under their own keys, defaulting to 1.024, 1.024, 0 and 0; the scheme is stored as `reward_scheme` (default and old configs: classic) and propagates to other instances like other settings. Settings saved before the scheme compare as classic with default harm weights. The console's reward table lists the active scheme's components.</li><li>**Deferred:** the console shows each harm component's mean weighted return per sample, as it does for classic components, so a zero-weight penalty shows 0. Raw per-fight totals (`HarmTracker.totals`) aren't carried to the session status.</li></ul>Real rounds (`run_training_round`, random trainee actions, baseline opponents, 2,400 frames) for the Earthling, Kzer-Za, Chmmr and Vux against the Spathi, Mycon and Chmmr ran without errors in legacy and causal placement, with equal totals in both; e.g. six Earthling deaths gave Own death 3.633 = 6 × √(11/30). Tests: `tests/test_harm_reward.py` (formulas for a 6-crew and a 30-cost ship, the Chmmr, the Vux example, limpet series, Pkunk per life for both sides, the Mycon and no-gain new-low cases, unattributed and self-harm losses, launched crew, the Syreen example, per-frame sums, causal placement, tracking across trajectories); `RewardSchemeTests` and the Rewards pane screen test in `tests/test_train_ai_ui.py`. Full suite 1,631 tests OK. |
| 5B | Training toward deployment harm | Implemented | <ul><li>**Survivor kept:** `keeps_battle` and `reward_trajectory_ends` in `coordinated_simulation.py` keep the battle and trajectory open through `post_death_complete` in causal and shadow modes; `finalize_coordinated_post_death_episode` closes only the episode record. `run_training_round` in `orchestration.py` follows the same rules.</li><li>**Window end:** `StagedTrajectoryPipeline.flush_pending(bootstrap_value=...)` adds `gamma ** n × V` to returns shorter than the cutoff and marks them `time_truncated`; `bootstrap_state_value` in `value_network.py` gives V. `window_bootstrap_observation` supplies the final state, sent by workers in `FrameSteppedResult.bootstrap_observation`; the parent returns V in `FinishWindowCommand.bootstrap_value`. The independent loop's timeout is no longer terminal.</li><li>**Pkunk rebirth:** `BattleSimulation.enable_training_rebirth`, `_start_training_rebirths` and `_advance_training_rebirths` in `battle.py` reuse the real battle's explosion schedule, `hide_dead_ship`, `complete_rebirth` and `_reenter_reborn_ships`; `training_ship_absent` marks out-of-play frames, which yield no samples.</li><li>**Kzer-Za fighters:** `survives_parent_cleanup` removed from `KzerZaA2`.</li><li>**Harm per life:** `harm_dealt_by_trainee` in `rewards.py` reads the ledger's harm tracker, which now runs under every scheme; `harm_dealt` and `trainee_lives` on `CoordinatedFixedFrameWindowResult` and `TrainingRoundResult`; `BatchMetrics` and `EvaluationMetrics` sum them and show `harm_per_life` in log lines, metadata and CSVs (`_upgrade_metrics_csv_header` extends older files). Reported returns use `MatureTrainingSample.reward_return`, without the bootstrap.</li><li>**Re-entry:** `trainee_reentered` on the runtime and in `FrameSteppedResult` drops the held action when the trainee comes back into play.</li><li>**Tests:** see Phase 5B. Full suite 1,808 tests OK. End-to-end runs with real battles (Pkunk mirror, 1,200-frame windows) kept one trajectory through natural rebirths.</li></ul> |
| 6 | Shared behaviours, per ship | Done: shared helpers, schema and harm evaluation (6A) done; pass 1 (see "Passes") done: all 25 ships moved (the Thraddash, Umgah and Vux as whole-rule specials, split up in pass 2); irregular fire against shields checked, no share below 1.0 kept (the Vux too, checked with the deferred items); pass 2 done: per-opponent bands, 117 overrides; settled (15 ships moved); pass 2 and three recheck rounds done and settled (six cycles frozen; the Shofixti mirror unsettled at the round cap); deferred ship items done (the Pkunk, the Supox cap, the Syreen, the Vux fire check, the Zoq-Fot-Pik against the Spathi and the Spathi against the Mycon); rechecked and settled; aim tolerance checked (five ships fire wider); every pairing settled (6C); notes from play done (6D) | <ul><li>**Measuring:** the arena now reports crew dealt and lost per minute (`dealt_per_minute`, `lost_per_minute`) and still frames (`still_share`: frames alive below `STILL_SPEED_FRACTION`, 10%, of top speed). Fights are deterministic per seed, so a pure refactor is checked by identical results: every ship against every opponent, one seed (625 fights), matched exactly before and after the table and the helpers.</li><li>**Table:** the new `src/training/baseline/behaviours.py` holds `ShipBehaviour` per ship (`SHIP_BEHAVIOURS`, `ship_behaviour`), read through `BaselineContext.behaviour`. It replaces `SHOOT_DOWN_EXCLUDED_SHIPS`, `EVADE_NO_HEADING_SHIPS`, `KEEP_MOVING_EXCLUDED_SHIPS`, `KEEP_MOVING_AIM_SHIPS` and `COAST_ABOVE_TOP_SPEED_SHIPS`, and adds `evade`, `run_from_threats`, `planet_horizon_frames` (None: the Phase 3 horizon), `recharge_battery` and `band`. Opponent-dependent gates (`EVADE_GATES`) stay functions in `strategies.py`; weapon mechanics such as `HELD_WEAPON_SHIPS` stay facts in the engine.</li><li>**Helpers** in `engine.py`: `run_bearing` and the rule 1 run option (with `run_from_threats`, rule 1 also weighs flying straight away from the threats, each weighted by its crew cost over its distance); `recharging` and `recharge_retreat` (below `recharge_battery`, run once the opponent would come within its reach plus a hull and `RECHARGE_REACH_MARGIN`, 150, before the nose could turn away; release 200 farther; never close in); `hold_band` (`keep_standoff` on the given band or the table's); `enemy_reach`, moved from `strategies.py`. </li><li>**Schema:** extended after reading every strategy (see "Schema" under Phase 6): per-opponent overrides (`opponents`, applied by `ship_behaviour(ship, opponent)`), `Band` (as far as possible, outside the opponent's reach, approach speed, posture inside, run angle), recharge hysteresis and run angle, `WeaponUse` per weapon (`aimed`, `launch`, `defend`, `special`) run by `fire_weapon`, and the `specials` and `form_switch` slots (`strategies.SPECIAL_RULES`, `FORM_SWITCHES`). `strategies.shared` runs a ship wholly from its entry.</li><li>**Candidate entries:** an `ArenaMatch` can carry a table entry (`entry`), which the ship then flies through `strategies.shared` (`BaselineController(..., entry=)`, `BaselineContext(entry=)`, `ship_behaviour(..., entry)`); λ still comes from the ship's own entry. `screen(entries=)` screens named entries, so settings are compared without adding strategy variants.</li><li>**Spathi, pass 1** (at perception delay 5): the earlier settings were chosen by wins and losses at delay 0. Band screen, seeds 0–9 × 4 cells × 25 opponents: 756–1,080 closing in at up to 60, with no overrides, led (harm dealt 1.122 per fight against 0.988 for the earlier entry); every other band and approach speed (500–900, 300–756, 900–1,300; 15 or 60) was clearly behind. Per opponent, the earlier entry was clearly ahead only against the Vux (its override) and the Mycon (left for pass 2); the Chmmr and Utwig overrides had stalled (harm dealt 0.01 and 0.02 per fight, against 0.31 and 0.21). Recharge screen with the Vux override kept: no recharging led (1.329) over recharging below 2, 3 (to 6), 5, 5 (to 8) and 7, all clearly behind. Confirmed on seeds 100–119 (2,000 paired fights): harm dealt +0.349 per fight [+0.314, +0.385], λ score +0.263 [+0.225, +0.300]; harm taken 0.488 → 0.890 per fight, an extra 0.40 for 0.35 more dealt. Without the Vux override, harm dealt against the Vux fell by 0.198 [−0.337, −0.059], so it stays: 300–756 at full approach speed, running 110° off its bearing. Entry now: band 756–1,080 at approach 60, no recharging, gun aimed, rear missile launched, λ 0.25, Vux override. The earlier Chmmr rule stays in the `approach` variant.</li><li>**Specials:** every ship's unique rules are named specials (`strategies.SPECIAL_RULES`, `FORM_SWITCHES`), and a `late_specials` slot runs after recharge or the band, before the weapons, for rules that depend on whether movement claimed the steering (the Orz turret; the Melnorme, Mycon, Pkunk, Syreen and Zoq-Fot-Pik guns). The Thraddash, Umgah and Vux run their whole strategies as one special for now (fight for fight as before); their own movement is split up in pass 2. Tests: `tests/test_baseline_specials.py`.</li><li>**Androsynth, pass 1:** the blazer is the mode switch (`androsynth_blazer`: blaze within 1,000 on half a battery, ram while it lasts), bubbles launch keeping 9 battery back, and the Chmmr rule is a special. Screen, 11 settings × 25 opponents, dropping as they fell behind (to 80 seeds): far bands of 600, 1,000, 1,500 and 2,400 (running 135° or 180° off the bearing) × recharging below 2.4 or 12. Every setting recharging only below 2.4 was clearly behind, as were the earlier rules; 1,000 at 135° led over 180° (1.060 against 1.051 harm dealt per fight, within noise). Confirmed on seeds 100–119 (2,000 paired fights): harm dealt +0.061 per fight [+0.022, +0.101], λ score +0.172 [+0.129, +0.214]; harm taken 1.33 → 1.02 per fight. Clearly behind the earlier rules against the Chenjesu, Druuge, Melnorme, Mmrnmrhm and Mycon (pass 2). Entry: band at least 1,000 off, running 135°, recharging below 12 of 24, λ 0.5 (slow in its normal form, it escapes only by blazing, which spends the bubbles' battery). The earlier rules stay as the `earlier` variant.</li><li>**Chenjesu, pass 1:** Dogi and the held crystal are specials. In the first screen every far band flew identically: the crystal special aims the nose every decision and specials run before the band, so no band steered. That (aiming first, no band) dealt 2.481 harm per fight against 1.161 for the earlier rules, which fled at 135° and then aimed. A second screen aimed the crystal after far bands (2,400, 1,000 or 1,000–2,000 off, 600–1,200, 300–800) instead: all clearly behind both, at 0.21–0.88, as moving away leaves the crystal pointing away. Confirmed on seeds 100–119 (2,000 paired fights): harm dealt +1.289 per fight [+1.233, +1.344], λ score +1.574; harm taken 1.65 → 1.00; clearly behind against no opponent. Entry: specials only, no band, λ 1.0 (costly and outrunning nothing, it can't stall). The earlier rules stay as the `earlier` variant.</li><li>**Arilou, pass 1:** the laser launches keeping a teleport's 3 battery, the teleport defends (0.1 s), and the Chmmr beam rule is a special. Two screens of ordinary bands (280–400, 200–380, 150–300, 300–500 at approach 15 or 60; then full speed, running 110° or 180°, orbiting) were all clearly behind the earlier rules (best 2.094 harm dealt per fight against 2.473). Bands that never run did nearly as well as the best, so the earlier rule's back-off was what paid: inside 280 it steered 110° off the bearing whether or not the opponent closed, which `keep_standoff`, running only from a predicted approach, can't express. Hence `Band.back_off` (`BaselineContext._back_off_band`): beyond the far edge close in at an angle, inside the near edge steer `run_offset` off the bearing, no prediction or release. A 280–400 back-off band at 110° flew the earlier rules fight for fight. Third screen of back-off bands: 200–400 at 110° led (2.511 over 40 seeds) and 280–400 at 135° was level; 150–300 and 200–300 at 90° were clearly behind. Confirmed on seeds 100–119 (2,000 paired fights): equal, harm dealt −0.005 [−0.041, +0.032], λ score −0.007. Entry: back-off band 200–400 at full speed, 110°; λ 0.5 (it escapes only by teleporting from a hit about to land). The earlier rules stay as the `earlier` variant.</li><li>**Druuge, pass 1:** the recoil escape and crew for battery are specials (against the Chenjesu also shooting the nearest Dogi), and the cannon is aimed; the earlier rules had no movement rule. With no band the entry flew every screening fight exactly as the earlier rules (merged, 1,000 fights). Every band was clearly behind: 600–1,500, 1,000–2,000 and 1,500–2,160 at approach 15 or 60 dealt 0.13–0.55 harm per fight against 1.41 and took 2.7–3.3 against 0.48. Entry: no band, λ 1.0 (slow, it can't outrun anything). Tested fight for fight against the earlier rules (`MovedShipTests`).</li><li>**Chmmr, pass 1:** the tractor is a special and the laser is aimed; the earlier rules flew straight at the opponent throughout. First screen (ordinary bands with near edge 0 and far 0, 300, 450 or 600, facing or free): 600 facing led (2.052 harm dealt per fight over 40 seeds against 1.933) but on seeds 100–119 was only +0.080 [+0.005, +0.154], under 5%, and behind on the λ score, so not accepted. A predictive band runs from an opponent closing fast enough even with a near edge of 0, turning the Chmmr from rammers. Second screen with back-off bands and a new `chase` posture (`BAND_INSIDE_CHASE`: fly straight at the opponent), which with no edges flew the earlier rules fight for fight: closing in at full speed to 600 and facing inside it led (2.457 against 1.875; chasing with a back-off inside 200 or 300 was clearly behind, as was chasing from 450). Confirmed on seeds 100–119 (2,000 paired fights): harm dealt +0.498 per fight [+0.423, +0.574], λ score +0.286 [+0.209, +0.364]; harm taken 0.90 → 1.29. Clearly behind the earlier rules against the Androsynth, Ilwrath, Melnorme, Orz, Pkunk, Shofixti, Spathi, Thraddash and Zoq-Fot-Pik (pass 2). Entry: back-off band 0–600 at full speed, facing inside; λ 1.0 (the costliest ship, it never runs). The earlier rules stay as the `earlier` variant.</li><li>**Earthling, pass 1:** point defence, the nuke (from a standstill turn, clear of its minimum distance) and the planet whip away from the opponent are specials; coasting above top speed moves from the strategy to the table. The earlier band was 1,200–2,000. Screen (bands 1,200–2,000 facing or free, 800–1,600, 1,500–2,160 and 1,000–2,160 facing, all veering 135°): 1,000–2,160 facing led (1.342 harm dealt per fight over 40 seeds) and the earlier rules fell out in round 1. Confirmed on seeds 100–119 (2,000 paired fights): harm dealt +0.084 per fight [+0.049, +0.120], λ score +0.047 [+0.005, +0.090]; harm taken 1.26 → 1.35. Against the Chmmr it still circles across the bearing (an orbit band with no edges) with point defence and nukes. λ 0.5 (slow, it keeps its distance only by turning early). The earlier rules stay as the `earlier` variant.</li><li>**Ilwrath, pass 1:** flame and cloak, waiting for a faster opponent that isn't coming, and following one pulling out of reach are specials. Screen: ordinary bands closing to 200, 250 or 300 (at approach 60 or full speed) were all clearly behind (0.48 harm dealt per fight against 0.85), as was dropping the hang-back; back-off bands to the flame's 300 reach (no near edge, as `approach_range` with no inner edge; and 210–300, which flies the same) were level with the earlier rules. Confirmed on seeds 100–119 (2,000 paired fights): equal, harm dealt +0.001 [−0.011, +0.013]. Entry: back-off band 0–300 at full speed; λ 0.5. The earlier rules stay as the `earlier` variant.</li><li>**Kohr-Ah, pass 1:** gas and the held saw are specials. As for the Chenjesu, the saw aims every decision, so it is compared both as an early special with no band and after far bands (2,400, 1,500, 1,000 and 600 off, 1,000–2,000, 600–1,200) in place of avoid_opponent. Aiming first led (3.281 harm dealt per fight against 1.931 for the earlier rules); every band was clearly behind (0.92–2.07). Confirmed on seeds 100–119 (2,000 paired fights): harm dealt +1.310 per fight [+1.248, +1.372], λ score +1.504; harm taken 0.95 → 0.54; clearly behind against no opponent. Entry: specials only, no band, no shoot-downs, λ 1.0 (costly and slow). The earlier rules stay as the `earlier` variant.</li><li>**Kzer-Za, pass 1:** fighters (kept at 8 out, except against their counters and a Chmmr with satellites) are a special and the gun is aimed; the earlier rules flew straight at the opponent. Screen: ordinary bands (0, 0–600 and 0–1,000 facing, 500–1,200 and 0–1,000 free) and back-off bands (chasing from 0 or 300, 0–600 and 0–1,000 facing). A back-off chase with no edges flew the earlier rules fight for fight (merged); closing in at full speed to 1,000 and facing inside it led (2.078 harm dealt per fight over 40 seeds against 1.950). Confirmed on seeds 100–119 (2,000 paired fights): equal, harm dealt +0.064 [+0.009, +0.119] (3%, under 5%), λ score +0.026 [−0.075, +0.128]; harm taken 2.48 → 2.42. Lower against the Ilwrath (2.68 → 1.62 per fight), Slylandro, Umgah, Thraddash, Earthling, Chmmr and Supox (pass 2). Entry: back-off band 0–1,000 at full speed, facing inside; λ 1.0 (the slowest ship, with the most crew, it can't stall). The earlier rules stay as the `earlier` variant.</li><li>**Thraddash, Umgah and Vux, pass 1:** moved to the table unchanged, each running its whole earlier rules as one special (`thraddash_rules`, `umgah_rules`, `vux_rules`); every opponent on seed 0 in all four cells (300 paired fights) flew fight for fight as the `earlier` variant. Their movement is split into the schema in pass 2. λ 0.25 for the Thraddash (its afterburner outruns most ships), 0.5 for the Umgah (it escapes only by hopping backwards), 1.0 for the Vux (slow, it can't run).</li><li>**Melnorme, pass 1:** the charged shot is a special (keep charging, release on target in range) aimed late, and confusion fires when aimed without turning the nose. Screen: ordinary bands 1,134–1,620, 800–1,400, 1,300–1,800 and 600–1,134 at approach 15 or 60 were all clearly behind the earlier rules (0.48–1.29 harm dealt per fight against 1.61), the nearer the better; a back-off band at the earlier 1,134–1,620 (`approach_range` to the gun's reach) flew the earlier rules fight for fight (merged), and one at 800–1,400 led (2.137). Confirmed on seeds 100–119 (2,000 paired fights): harm dealt +0.542 per fight [+0.489, +0.595], λ score +0.602 [+0.541, +0.663]; harm taken 1.84 → 1.64; lower only against the Vux (−0.04). Entry: back-off band 800–1,400 at full speed, 110°; λ 0.5 (it keeps its range but can't outrun the fast ships). The earlier rules stay as the `earlier` variant.</li><li>**Mycon, pass 1:** regeneration is a special, and the planet whip when slow and the plasmoid run late. Far bands (2,400, 1,500, 1,000 and 600 off; 1,000–2,000, 600–1,200) were all clearly behind the earlier rules (1.76–1.93 harm dealt per fight against 1.96): a band runs from anything inside its near edge, while the earlier rules fled only a closing opponent within 2,000 (`avoid_opponent`). Second screen: fleeing that way flew the earlier rules fight for fight (merged); fleeing within `avoid_opponent`'s own 2,400, or with a 1,000–2,000 band besides, did no better; no movement rule at all (keep moving does the rest) led (1.994 over 20 seeds against 1.977). Confirmed on seeds 100–119 (2,000 paired fights): tied on harm dealt, +0.019 [−0.028, +0.066], ahead on the λ score, +0.150 [+0.087, +0.213]; harm taken 2.38 → 2.07. Lower against the Pkunk (3.20 → 2.54 per fight) and Utwig (pass 2). Entry: specials only, no band, no shoot-downs, λ 1.0 (slow, it can't run). The earlier rules stay as the `earlier` variant.</li><li>**Mmrnmrhm, pass 1:** the forms are the mode switch (the X-form within its laser's reach, the Y-wing beyond), the X-form lasers flying at the opponent and the Y-wing missiles are a special, and it faces the opponent late. Far bands (2,400, 1,500, 1,000 and 600 off; 1,000–2,000, 600–1,200) were all clearly behind the earlier rules (0.41–0.67 harm dealt per fight against 0.93). Second screen: fleeing a closing opponent as the earlier Y-wing did (`avoid_opponent`), alone or with a band at least 600 off, was behind too; no movement rule at all led (1.639 against 0.926). Confirmed on seeds 100–119 (2,000 paired fights): harm dealt +0.728 per fight [+0.687, +0.769], λ score +0.223 [+0.165, +0.281] (at λ 0.5); harm taken 0.49 → 1.51, as the earlier Y-wing kept away and dealt little. Ahead against every opponent. Entry: no band, λ 0.25 (the Y-wing outruns most ships, so running away mustn't pay). The earlier rules stay as the `earlier` variant.</li><li>**Orz, pass 1:** marines are a special and the turret runs late; kiting opponents are held at 700–1,100 and a Chmmr at 1,550–1,800, as per-opponent bands. Screen: ordinary bands 907–1,296, 700–1,100 and 500–900, each with or without the kiting overrides, were all clearly behind the earlier rules (1.89–2.15 harm dealt per fight against 2.45); a back-off band at 907–1,296 (`approach_range` to the gun's reach) was level (2.442 against 2.442 over 20 seeds). Confirmed on seeds 100–119 (2,000 paired fights): equal, harm dealt −0.000 [−0.002, +0.001], the same fight for fight except against the Chmmr, whose band now holds with or without satellites (0.317 → 0.309). Entry: back-off band 907–1,296 at full speed, 110°; λ 0.5 (it can't outrun the fast ships). The earlier rules stay as the `earlier` variant.</li><li>**Pkunk, pass 1:** insults (its only battery source) and passing beside the opponent while charged are specials, and the nearest gun is aimed late; below the battery threshold it recharges outside the opponent's reach (`recharge_retreat`) in place of the earlier station-keeping. Screen: recharging below 4 or 6 of 12, resuming at 9, or running 135° off the bearing were all level with the earlier rules (0.540–0.548 harm dealt per fight over up to 40 seeds); bands at 302–432 and 200–350 closing at full speed were clearly behind (0.13 and 0.23). Confirmed recharging below 4 on seeds 100–119 (2,000 paired fights): equal, harm dealt +0.003 [−0.002, +0.008], λ score +0.001; no opponent moved by more than 0.04 per fight. It deals little (0.57 per fight) and takes much (2.88): left for pass 2. Entry: recharge below 4, no band; λ 0.25 (among the fastest ships, it can always run). The earlier rules stay as the `earlier` variant.</li><li>**Shofixti, pass 1:** the glory device is a special and the gun is aimed; from an empty battery it recharges outside the opponent's reach until full (4), where the earlier rules fled a closing opponent (`avoid_opponent`). Screen: ordinary bands 605–864, 400–700 and 700–1,000 at approach 15 or 60, and 605–864 recharging only to 1, were all clearly behind the earlier rules (1.59–3.34 harm dealt per fight against 7.22); a back-off band at 605–864 (`approach_range` to the gun's reach) was level, and one at 400–700 led (7.486). Confirmed on seeds 100–119 (2,000 paired fights): equal, harm dealt +0.257 [+0.116, +0.398] (4%, under 5%), λ score +0.164 [+0.037, +0.291]; harm taken 6.27 → 6.44. Higher against the Umgah (+2.33 per fight) and Vux, slightly lower against the Thraddash, Kzer-Za, Utwig and Yehat. Entry: back-off band 400–700 at full speed, 110°; λ 0.25 (fast, and its glory blast spends its own crew on purpose). The earlier rules stay as the `earlier` variant.</li><li>**Supox, pass 1:** the slides are its movement and fire, as one special. Screen of table bands, which `supox` reads in place of its own: 600–900 with no reach margin was level with the earlier rules (3.116 harm dealt per fight over 20 seeds against 3.102, slightly behind on the λ score); 600–900, 500–800 and 700–1,000 with a margin of 150, and 600–900 with 50, were all clearly behind (1.53–1.73). The earlier band moves outside a shorter-reaching opponent only while its own gun still reaches (0.95 of it, less the band's width), and otherwise holds 600–900; `band_limits` has no such cap, so against long reaches it held the Supox out of range. Entry: no table band, so the special holds the earlier band; every opponent on seed 0 in all four cells (100 paired fights) flew fight for fight as the `earlier` variant. λ 0.5 (it slides out of the way but can't outrun the fast ships). Capping `band_limits` at a ship's own reach is for pass 2.</li><li>**Slylandro, pass 1:** harvesting asteroids is a special (flying at the nearest below 10% battery), and the lightning, which seeks its target, launches within its 1,152 reach; against the Chmmr the earlier rule is an override from the schema (the low-battery harvest, a 700–850 band orbiting inside, lightning within 1,000). A back-off band at 806–1,152 (`approach_range` to the lightning's reach) flew the earlier rules fight for fight (seed 0 against every opponent, 100 paired fights). Screens on Windows (`work/measurements/phase6/`, git-ignored; the Linux scripts are gone). First: back-off bands 600–1,000 and 400–800, the earlier band orbiting inside, and predictive bands at 806–1,152 and 600–1,000 orbiting; the nearer the better (400–800: 2.369 harm dealt per fight against 1.208), the predictive bands, which run from any closer, worst (0.13–0.14). Second, nearer back-off bands: 150–300 led (3.394 over 40 seeds), tied with 0–300 (3.357); 200–400 was level at 20 seeds; 200–500, 300–600 and 400–800 were clearly behind. Third, on 150–300: firing only within 0.6 or 0.35 of the reach was clearly behind (3.18, 2.69), and running 90° or 135° off the bearing was tied with 110°. With the lightning off, harm dealt fell to 0.003 per fight: the harvest deals none, and the band pays because the lightning lands far more often from close in. Confirmed on seeds 100–119 (2,000 paired fights): harm dealt +2.183 per fight [+2.119, +2.247], λ score +1.914 [+1.833, +1.996]; harm taken 3.12 → 4.16. Ahead against every opponent but the Chmmr, where it flies as before. Entry: back-off band 150–300 at full speed, 110°; λ 0.25 (among the fastest, and the tractor can't hold it). The earlier rules stay as the `earlier` variant.</li><li>**Syreen, pass 1:** singing within 300 when the song can take crew, collecting crew pods, and closing in to sing with the song ready unless that is too risky while the crew is small are specials, and the gun is aimed late, keeping the song's 5 battery spare; rule 1's gate (`_syreen_may_evade`) is kept. Below the song's cost it keeps out of reach (`recharge_retreat`), where the earlier rules fled a closing opponent (`avoid_opponent`). Against the Chmmr the earlier rule is a whole-rule special (`syreen_chmmr`), fight for fight as before. First screen: the planned entry (back-off band 756–1,080, `approach_range` to the gun's reach), with no recharging, recharging to 10, or running 135° off while recharging, were all clearly behind the earlier rules (0.970–0.975 harm dealt per fight against 1.011); a back-off band at 500–900 led (1.080) and 300–600 was behind. Second screen: 500–900 led over 40 seeds (1.075), tied with the same without recharging (1.073); 600–1,000 was level at 20 seeds, and 400–750, facing inside 500–900, and a predictive 500–900 band were clearly behind. The band steers only while the song isn't the goal (not viable, or too risky), so the settings differ little. Confirmed on seeds 100–119 (2,000 paired fights): harm dealt +0.117 per fight [+0.082, +0.152], λ score +0.155 [+0.102, +0.208]; harm taken 4.21 → 4.14. Ahead against the Arilou, Slylandro, Mycon, Umgah, Zoq-Fot-Pik and Spathi and level against the rest. It still deals little (1.10 per fight) and takes much: the song and close-in rules are for pass 2. Entry: recharge below 5, back-off band 500–900 at full speed, 110°; λ 0.5 (it can't outrun the fast ships). The earlier rules stay as the `earlier` variant.</li><li>**Utwig, pass 1:** the shield defends (a hit due within 0.2 s, or crew lost), against the Shofixti also wherever its blast would kill (`shield_glory`, an override), and the bolts are aimed; rule 1's gate (`_utwig_may_evade`) is kept, and the Chmmr rule is a whole-rule special. The earlier rules pressed the shield even without the battery for it, which the defend rule checks; that alone made 6 of 100 fights on seed 0 differ (with the check off, none), and the two screened level (merged). First screen: back-off bands at 500–900 led (2.171 harm dealt per fight against 1.603 for the earlier rules); 300–700, the entry at 756–1,080 (`approach_range` to the bolts' reach), the shield at 0.1 or 0.4 s, a predictive 756–1,080 band and 900–1,080 were all clearly behind. Second screen: 500–900 led over 40 seeds (2.185), tied with 600–1,000 (2.127); running 135° off was level at 20 seeds; 400–800 and 550–800 were behind, and facing (1.29) or orbiting (0.15) inside the band, which leaves the forward bolts off the opponent, far behind. Confirmed on seeds 100–119 (2,000 paired fights): harm dealt +0.539 per fight [+0.488, +0.589]; harm taken 2.01 → 2.03. Ahead against 20 opponents, level against the Androsynth, Chmmr, Druuge and Shofixti, but behind against the Spathi (1.04 against 2.45 harm dealt, taking 0.93 against 0.26), which holds 756–1,080 itself: against it the earlier band is kept as an override, fight for fight as before (80 of 80 on the confirmation seeds, on which the override was chosen). Entry: back-off band 500–900 at full speed, 110°; λ 0.5 (heavy and no faster than most, it can't run). The earlier rules stay as the `earlier` variant.</li><li>**Yehat, pass 1:** as the Utwig, the shield defends (a hit due within 0.2 s, or crew lost) and the guns are aimed, with `shield_glory` against the Shofixti and the Chmmr rule a whole-rule special. Checking the battery before shielding changed 14 of 100 fights on seed 0 and screened level with the earlier rules. Four band screens, each clearly ahead of the last: 350–650 (1.167 harm dealt per fight against 0.706 for the earlier rules; nearer 250–500 and 150–400, the entry at 504–720, `approach_range` to the guns' reach, the shield at 0.1 or 0.4 s and a predictive band were all behind), then 300–650 (1.297), 250–700 (1.500 over 20 seeds), and 100–700 (1.632 over 40 seeds), tied with 200–720 (1.595); wider bands reaching to the guns did better each time. Confirmed on seeds 100–119 (2,000 paired fights): harm dealt +0.902 per fight [+0.853, +0.951], 1.66 against 0.76; harm taken 1.69 → 1.52. Ahead against 20 opponents and level against the Chmmr, Kzer-Za, Orz and Spathi, but behind against the Shofixti (0.49 harm dealt against 0.65, taking 2.98 against 2.51): closer in, its glory blast costs more. Against it the earlier band is kept as an override, chosen on the confirmation seeds (78 of 80 confirmation fights identical, the rest level). Entry: back-off band 100–700 at full speed, 110°; λ 0.5 (slow, it can't run). The earlier rules stay as the `earlier` variant.</li><li>**Zoq-Fot-Pik, pass 1:** the tongue (lick when aimed within its reach) and the lunge at an opponent it can reach within a second are specials, and the gun is aimed late, keeping the tongue's 7 battery spare while the tongue can land. Below 30% battery it keeps out of reach (`recharge_retreat`), where the earlier rules fled a closing opponent (`avoid_opponent`). No Chmmr rule (row 2.13). First screen: the planned entry (back-off band 605–864, `approach_range` to the gun's reach) was level with the earlier rules (1.936 harm dealt per fight against 1.921), as were recharging to 7 and not recharging; a back-off band at 100–864 led (2.328), with 300–864, 200–500 and 400–700 clearly behind. Second screen: every variant was within 3% (100–800, 100–700, 0–864, 200–800, no recharging, 135°); 100–864 led over 40 seeds (2.333), tied with 100–800 (2.344). Confirmed on seeds 100–119 (2,000 paired fights): harm dealt +0.402 per fight [+0.338, +0.467], 2.33 against 1.93; harm taken 3.76 → 3.70. Ahead against 9 opponents and level against 14, but behind against the Orz (1.04 harm dealt against 1.33, both taking far more than they deal) and on the λ score against the Spathi, against which both deal next to nothing (0.06–0.08 per fight; pass 2). Against the Orz the earlier band is kept as an override, chosen on the confirmation seeds: 1.323 against 1.326 for the earlier rules, tied. Entry: recharge below 3, back-off band 100–864 at full speed, 110°; λ 0.5 (it outruns only the slow ships). The earlier rules stay as the `earlier` variant.</li><li>**Settling after pass 1** (every ship against every opponent, seeds 0–4 × 4 cells, 12,500 fights; 34 minutes on Windows; results in `settle_pass1.json` beside the screens). Harm dealt / taken per fight, each ship's own fights: Androsynth 1.26 / 1.09, Arilou 2.47 / 3.10, Chenjesu 2.54 / 1.21, Chmmr 2.48 / 1.35, Druuge 1.47 / 0.60, Earthling 1.44 / 1.81, Ilwrath 0.98 / 2.20, Kohr-Ah 3.47 / 0.70, Kzer-Za 2.13 / 2.78, Mmrnmrhm 1.69 / 1.75, Melnorme 2.16 / 1.84, Mycon 2.02 / 2.23, Orz 2.48 / 2.23, Pkunk 0.51 / 3.20, Shofixti 7.74 / 6.58, Slylandro 3.44 / 4.66, Spathi 1.34 / 1.16, Supox 3.27 / 3.30, Syreen 1.09 / 4.44, Thraddash 1.01 / 3.77, Umgah 0.54 / 3.41 (still 43% of frames), Utwig 2.22 / 2.13, Vux 1.18 / 1.92, Yehat 1.60 / 1.55, Zoq-Fot-Pik 2.29 / 3.66. Pass 2's settling run is compared with this one.</li><li>**Thraddash, pass 2 split:** its whole earlier rules are split into the schema: burning forward from side or rear shots (`thraddash_dodge_burn`), leading a closing opponent or homing escorts through the trail tail first while holding fire, else dashing in from far off (`thraddash_trail`), a back-off band at 900–1,400 (`approach_range` to the standoff), and the gun aimed within 1,400 keeping 8 battery for the afterburner; the Chmmr rule is a special (`thraddash_chmmr`). While the trail rule leads a chaser it sets `BaselineContext.movement_taken`, so `shared` skips recharge and the band: the earlier rules returned there, and the band's back-off would otherwise still note a side that steered it later. It flies the earlier rules fight for fight (seed 0 × 4 cells × 25 opponents, 100 of 100). **Screened:** first, the reserve at 4 or 12, firing at the gun's full 1,620, and back-off bands at 600–1,100, 400–900 and 1,100–1,620 were level with or behind the earlier rules, but a predictive band at 900–1,400 (`keep_standoff`, running from a closer before it arrives, closing in below 60) dealt as much (0.979 harm dealt per fight against 0.976) while taking 1.22 against 3.81. Second, predictive 700–1,200 led (1.066); approaching at 15, running at 135°, 1,100–1,620 and facing inside were behind. Third, 700–1,200 firing at the full 1,620 led over 40 seeds (1.081), tied with the rest of the 700–1,200 settings; 500–1,000 and 600–1,100 took more and were behind. On seeds 100–119 it dealt +0.109 per fight [+0.071, +0.148] over the earlier rules, but was clearly behind against ten opponents, so those were screened on their own on seeds 0–9: the earlier band (firing within 1,400) was clearly ahead against the Spathi (+0.84), the Thraddash (+0.78), the Orz (+0.54), the Zoq-Fot-Pik (+0.35), the Mmrnmrhm (+0.18) and the Vux (+0.10), and is kept against them as overrides; against the Mycon, Chenjesu, Androsynth and Druuge the two were tied. Confirmed on seeds 100–119 (2,000 paired fights): harm dealt +0.235 per fight [+0.203, +0.267], 1.20 against 0.96; harm taken 3.83 → 1.75. Still slightly behind against the Androsynth, Chenjesu, Druuge and Mycon (−0.08 to −0.25), tied there on the tuning seeds: rechecked at settling. Entry: predictive band 700–1,200 approaching below 60, gun aimed within 1,620 keeping 8 battery; λ 0.25.</li><li>**Umgah and Vux, pass 2:** kept as whole-rule specials. Their movement is the schema's "unique movement" (Umgah hop runs, the cone up close and the ambush of short-reach ships; Vux keep-away and blind-side approach, holding the beam on target), with the weapons woven into it, so splitting them adds no setting the schema screens: a band, recharge or weapon use would never steer or fire. Their constants stay in `strategies.py`.</li><li>**Per-opponent sweep, pass 2** (`per_opponent_sweep.py`): for every ship but the Umgah and Vux, the current entry and band variants (near and far edges × 0.7 and × 1.3, the band flipped between back-off and predictive, no band; for a ship without a band, back-off and predictive bands at 0.7–1.0 of weapon 1's reach) fly against every opponent on seeds 0–9 × 4 cells. A variant clearly ahead of the current entry against an opponent is flown again against that opponent on seeds 100–119, and is kept as an override only if clearly ahead there too.</li><li>**Per-opponent sweep, pass 2, result** (5.5 h, `results/per_opponent_20261123-051931.txt`): 155 variants were clearly ahead on the tuning seeds; 117 were confirmed on seeds 100–119 and added as band overrides (38 dropped). 28 of the 117 tie on harm dealt and win on the λ score. By kind: no band 55, farther 17, a band at weapon 1's reach for a ship without one 20 (back-off 16, predictive 4), predictive 12, nearer 9, back-off 4. No variant was confirmed for the Chenjesu, Kohr-Ah or Slylandro. The Kzer-Za dealt clearly more with no band against 16 of the 25 opponents (or as much, taking less), so its base is now no band, with the earlier band kept against the other nine. Against the Chmmr (Arilou) and Shofixti (Utwig), the band override joins the existing special. The largest gains in harm dealt per fight: the Thraddash nearer against the Arilou (+3.23), the Utwig with no band against the Supox (+2.38) and Slylandro (+2.32), the Kzer-Za with no band against the Thraddash (+2.28) and Spathi (+2.03), and the Shofixti predictive in the mirror (+2.27). Each variant was measured against the opponent's entry before pass 2. So the nine mirrors (Chmmr, Kzer-Za, Mmrnmrhm, Melnorme, Shofixti, Spathi, Supox, Utwig, Zoq-Fot-Pik) and the seven pairs where both sides changed (Arilou–Thraddash, Chmmr–Melnorme, Druuge–Earthling, Kzer-Za–Thraddash, Pkunk–Spathi, Syreen–Yehat, Utwig–Yehat) are for the settling run and pass 3 to recheck. A check of all 625 pairs found every override equal to the sweep's band, and every other pair's entry unchanged.</li><li>**Settling after pass 2** (seeds 0–4 × 4 cells, 12,500 fights, 33 minutes; `settle_pass2.json`, compared with `settle_pass1.json` by `settle_compare.py`). The 7,740 fights of pairs in which neither side changed since pass 1 came out identical. Fifteen ships moved beyond their 95% interval, so the passes go on. Rose on harm dealt per fight: Kzer-Za 2.13 → 2.44 (harm taken 2.78 → 1.42), Thraddash 1.00 → 1.34 (3.77 → 2.05), Utwig 2.22 → 2.40 (2.13 → 1.54), Yehat 1.60 → 1.77. Rose on the λ score only: Earthling, Syreen. Fell, mostly as the opponents of those four: Shofixti 7.74 → 6.19 (against the Kzer-Za 22.8 → 3.8, the Thraddash 14.1 → 0.7), Slylandro 3.44 → 2.80, Supox 3.27 → 2.79, Zoq-Fot-Pik 2.29 → 2.05, Chmmr 2.48 → 2.33, Ilwrath 0.98 → 0.84, Pkunk 0.51 → 0.46; on the λ score only, Druuge and Vux (each taking more). A fall that comes from an opponent dealing more or taking less is what the pass aimed at; the overrides of the ships that fell are rechecked in pass 3 where their opponent changed.</li><li>**Pass 3, recheck round 1** (`pass3_pairs.py`, `pass3_recheck.py`; 25 minutes; `results/pass3_20261123-112748.txt`). The pairs are each override a ship holds against an opponent whose behaviour against it changed in pass 2: 29 overrides. Against each opponent, the current entry flew beside the entry without that override and variants of the resolved band (nearer, farther, back-off and predictive switched, no band; with no band, the ship's base band and bands at its reach). It tuned on seeds 0–9 and confirmed on seeds 100–119. 13 were replaced and 16 kept. The replacements, with harm dealt per fight: Arilou no band against the Thraddash (tied, λ +0.64); Chmmr farther again in the mirror (0–1,014; tied, λ +0.39); Kzer-Za without its band against the Utwig (+0.58), so the band is kept against eight opponents; Melnorme in the mirror a back-off band at 1,134–1,620 (+1.05); Orz backing off from the Druuge at 700–1,100 (+0.66); Shofixti farther in the mirror (520–910 predictive, +1.08); Thraddash against the Spathi, its earlier band made predictive (+0.26); Utwig against the Spathi, likewise (+0.46); Yehat no band against the Shofixti (+0.31) and farther again against the Syreen (169–1,183, +0.72). Against a Chmmr the Yehat drops its earlier Chmmr rule for the table defaults (+0.53, λ level); `yehat_chmmr` stays registered and the earlier variant still uses it. Two were cycles: the Spathi mirror (no band +0.42 in pass 2, the base band +0.76 back in pass 3) and the Supox mirror (the reach band, tied +0.08 in pass 2; no band +0.47 back in pass 3). The setting held before pass 2 ranks better over both rounds, so it is kept, and those two pairs are not rechecked again. A check of all 625 pairs found each replacement equal to the setting flown, and every other pair's entry unchanged.</li><li>**Settling after recheck round 1** (`settle_pass3a.json`, against `settle_pass2.json`). Thirteen ships came out fight for fight as before. By the harm ranking (interval clear of zero and a gap over 5%), three moved: the Kzer-Za (λ +0.09) and Yehat (+0.05 harm dealt per fight) rose, the Spathi fell (−0.08). Six more moved by less than 0.1 with the interval clear of zero: the Melnorme, Supox, Shofixti, Thraddash and Utwig on harm dealt, and the Arilou on λ only. The largest shifts per pair are opponents adjusting to round 1's replacements (Shofixti against the Yehat 3.38 → 1.04, after the Yehat dropped its band).</li><li>**Pass 3, recheck round 2** (`results/pass3_20261123-122841.txt`): 11 overrides held against opponents changed in round 1; 6 replaced, 5 kept. New settings: the Druuge nearer against the Orz (1,058–1,512, +1.16), the Shofixti farther again in the mirror (676–1,183 predictive, +0.31), the Utwig a predictive band at 0.7–1 of its bolts' reach against the Kzer-Za (+1.21). Three were cycles, each back to its setting before pass 2. The Shofixti against the Yehat (predictive, then the base band again: +1.04 in round 2's confirmation) and the Spathi against the Thraddash (no band, then the base band again: +0.75) each cycled through two settings. Round 2's confirmation flew those two together, so the base band is kept. The Melnorme mirror cycled through three (the base band, no band, a band at the gun's reach). Flown together on seeds 100–119 by `cycle_resolve.py`, the base band ranked first: harm dealt 2.12 against 1.92 (no band, tied, λ +0.27) and 1.75 (+0.36). All five cycled pairs are frozen (`pass3_pairs.FROZEN`). Round 3, the last under the cap, rechecks 4 overrides.</li><li>**Settling after recheck round 2** (`settle_pass3b.json`, against `settle_pass3a.json`). No ship moved by the harm ranking, and 16 came out fight for fight as before. Six moved by 0.05 or less per fight with the interval clear of zero: the Druuge, Kzer-Za, Spathi and Utwig on harm dealt, and the Shofixti and Thraddash on λ only.</li><li>**Pass 3, recheck round 3** (`results/pass3_20261123-131401.txt`): 4 overrides rechecked, 2 kept. The Thraddash against the Spathi returns to its back-off band at 900–1,400, a cycle: round 3's confirmation flew it against round 1's predictive version (+1.09). With the Spathi back on its base band against the Thraddash (round 2), that pair is where it was before pass 2 on both sides. The Shofixti mirror drops its band (+0.11). In the mirror the band had gone predictive (pass 2), then farther in rounds 1 and 2, so it is the one pair still changing at the round cap and is left unsettled. A fourth round would recheck only that pair.</li><li>**Final settling run, the passes end** (`settle_pass3c.json`, against `settle_pass3b.json`). 22 ships came out fight for fight as before. The Shofixti, Spathi and Thraddash moved by 0.045 or less per fight, from round 3's two changes, and none by the harm ranking. The passes stop here: settled by the harm ranking, with the Shofixti mirror left unsettled at the round cap. Against pass 1's settling run, by the harm ranking: the Kzer-Za (2.13 → 2.52 harm dealt per fight, harm taken 2.78 → 1.37), Thraddash (1.00 → 1.32; 3.77 → 2.01), Yehat (1.60 → 1.83), Utwig (2.22 → 2.40), Druuge (1.47 → 1.59) and Melnorme (2.16 → 2.28) rose, and the Arilou, Earthling and Syreen rose on λ. The Shofixti (7.74 → 6.14), Slylandro (3.44 → 2.80), Supox (3.27 → 2.83), Zoq-Fot-Pik (2.29 → 2.05), Chmmr (2.48 → 2.33), Ilwrath (0.98 → 0.84) and Pkunk (0.51 → 0.46) fell, and the Vux fell on λ: mostly their opponents now take less harm from them. Harm dealt per fight over all fights went from 2.11 to 2.05, and harmless fights from 9.2% to 9.8%. Each override ranks harm dealt first against its own opponent, but the harm it saves the ship also counts as harm the opponent no longer deals. The Kzer-Za without its band against the Shofixti accounts for the largest share of the drop.</li><li>**Pkunk, deferred item** (`pkunk_probe.py`, `pkunk_engage*.py`). Probe, seeds 0–4 × 4 cells: the pass 1 entry held 11.9 of its 12 battery on average all fight, had the opponent within its gun's 432 reach on about 20% of frames, and fired about 10 presses a fight; 25% of its shots hit and nearly all the rest expired. The pass rule crossed the reach at full speed, and the gun fired only within half a turn step of the target. Pass 1's band screens had kept the pass special, which claims the steering first, so those bands barely steered. Five screens on seeds 0–9 (the last to 40): keeping the pass and firing at the full reach dealt 0.646 harm per fight against 0.484; firing whenever the nearest of its three guns (90° apart) is within 45° of the target, 2.212 (22.5°: 1.933; 90°, which also fires the side guns rearward: 2.065); then a back-off band in place of the pass, 2.377 at 150–300; with no recharging, 2.580; 150–350 led at 2.637 over 40 seeds, tied with 150–300 at 60° (2.599). Facing inside the band, predictive bands, firing beyond the reach and recharging below 2, 4 or 8 were all clearly behind. Confirmed on seeds 100–119 against the entry (2,000 paired fights): harm dealt +2.145 per fight [+2.084, +2.206], 0.51 → 2.65, λ score +2.058; harm taken 3.44 → 3.77. Ahead against 24 opponents; level against the Shofixti, against which both deal nothing. Entry: insults, back-off band 150–350 at full speed, 110°, the gun aimed within 45°, no recharging; the Spathi override (a band for the pass rule) dropped. The pass and gun specials stay registered.</li><li>**Pkunk, per opponent and the overrides against it** (`per_opponent_sweep.py Pkunk`, then `pass3_recheck.py aa45ac8`). The sweep confirmed three bands on seeds 100–119: farther (195–455) against the Androsynth (+0.213 harm dealt per fight) and the Spathi (+0.417), nearer (105–245) against the Syreen (+0.546). Of the seven overrides other ships held against the Pkunk, three were replaced: the Orz flies no band (+0.576), the Ilwrath a predictive band at 0.7–1 of its 180 reach (+0.263), and the Arilou drops its override (tied on harm dealt, λ +0.285); the Melnorme, Spathi, Supox and Utwig keep theirs. These pairs are rechecked again with the other deferred items' changes before the settling run.</li><li>**Supox, band cap (deferred item)** (`supox_cap*.py`). `Band.reach_cap` caps the rise of a band with an `outside_reach_margin`: the near edge moves outside a shorter-reaching opponent only while that leaves `min_width` within the cap of my weapon 1's reach, and the far edge rises no farther than the cap. Unset, bands are unchanged. At 0.95 with a margin of 150 it is the Supox's own band rule: a 600–900 table band flew fight for fight as the entry. Screens on seeds 0–9 (the leaders to 40): nearer bands dealt more, 200–500 to 400–700 within 5% of each other (3.04–3.14 harm dealt per fight against 2.84), the nearer taking more; 400–700 led on the λ score (3.043 over 40 seeds), tied with a margin of 100. 700–1,000, 300–700, margins 50 and 300 and a cap of 1.0 were behind or level with the entry. Confirmed on seeds 100–119 (2,000 paired fights): harm dealt +0.173 per fight [+0.130, +0.216], 2.90 → 3.07, λ score +0.101; harm taken 3.61 → 3.76. Ahead against 11 opponents, level against 13, behind on λ only against the Kohr-Ah. Entry: table band 400–700, margin 150, capped at 0.95 of the gun;</li><li>**Supox, per opponent** (`per_opponent_sweep.py Supox`; `confirm_pairs.py` for its pass 2 overrides). Confirmed on seeds 100–119: nearer (280–490) against the Melnorme (+0.541 harm dealt per fight) and the Utwig (+0.326), farther (520–910) against the Kohr-Ah (tied on harm dealt, λ +0.908), and no table band in the mirror, so its own 600–900 rule (tied, λ +0.302). Of its pass 2 back-off overrides at 756–1,080, the one against the Zoq-Fot-Pik is dropped (the base band +0.220); against the Ilwrath the two tied and it stays, as do those against the Pkunk (ahead on the tuning seeds) and the Shofixti (tied).</li><li>**Syreen, song and close-in rules (deferred item)** (`ship_probe.py Syreen`, `syreen_fire*.py`). Probe, seeds 0–4: like the Pkunk it held 15.9 of its 16 battery all fight, fired 4–27 shots a fight and sang about 4 times. Five screens on seeds 0–9 (the leaders to 40): dropping the close-in special dealt 1.572 harm per fight against the entry's 1.095, and took less (4.17 against 4.55); then a 22.5° fire tolerance, 1.715; dropping the crew-pod special, 2.056; 15° in place of 22.5°, 2.185 (11.25°, the half step, 2.069; 30°, 1.549); a back-off band at 200–600, 2.328, which led at 2.299 over 40 seeds, tied with running at 135°. Without the song it dealt clearly less (1.620 against 1.738). Keeping the song's battery made no difference once the close-in rule was gone. Confirmed on seeds 100–119 against the entry (2,000 paired fights): harm dealt +1.178 per fight [+1.123, +1.232], 1.10 → 2.28, λ score +1.200; harm taken 4.50 → 4.05. Ahead against 24 opponents; behind on λ only against the Spathi. Entry: the song special, the gun aimed within 15° with no reserve, back-off band 200–600 at full speed, 110°, recharging below 5; against a Chmmr the earlier rule. The close-in, pods and gun specials stay registered.</li><li>**Syreen, per opponent** (`per_opponent_sweep.py Syreen`; `confirm_pairs.py` for its pass 2 overrides). Confirmed on seeds 100–119: no band against the Spathi (+2.668 harm dealt per fight) and the Thraddash (+2.188), farther (260–780) against the Ilwrath (+0.404), Pkunk (+0.290) and Shofixti (+0.279). Of its pass 2 overrides, the predictive band against the Yehat is dropped (the base band +1.112); no band against the Slylandro and Zoq-Fot-Pik and the farther band against the Supox stay (ahead on the tuning seeds, or tied there and ahead on λ).</li><li>**Zoq-Fot-Pik against the Spathi (deferred item)** (`zoq_spathi*.py`). In the final settling run it dealt nothing against the Spathi and took 3.5 harm per fight. On seeds 0–9 a wider aim, no lunge, no recharging, keeping far off and a 300–864 band were no better; chasing (a back-off band 0–600 with the chase posture) dealt 0.693 against 0.116, and with no recharging 0.694 over 40 seeds, ahead of the chase alone (0.542); chasing within 400, 864 or 1,200 and a wider aim were behind. Confirmed on seeds 100–119: harm dealt +0.561 per fight [+0.383, +0.739], λ level. Override: chase within 600, no recharging.</li><li>**Spathi against the Mycon (deferred item)** (`spathi_mycon.py`). On seeds 0–9 the entry led (1.672 harm dealt per fight) over every variant: the earlier entry's recharging below 7 (0.905), recharging below 4, predictive bands at 500–900 and 1,080–1,500, a back-off band at 756–1,080, a wider aim and no band were all clearly behind. No override; pass 1's gap closed with the Spathi's later settings.</li><li>**Recheck round 1 after the deferred items** (`pass3_recheck.py d34233c`; `pass3_pairs.py` now ignores the new `reach_cap` field at its default, which changed every band's repr). Ten overrides held against the Pkunk, Supox, Syreen and Zoq-Fot-Pik as they changed: two replaced, both tied on harm dealt and ahead on λ: the Orz flies no band against the Syreen (λ +0.629), and the Syreen's band against the Supox goes farther again, 845–1,521 (λ +0.494). The other eight are kept.</li><li>**Settling after the deferred items** (`settle_deferred.json`, against `settle_pass3c.json`). Recheck round 2 had nothing to recheck: no ship holds an override against the two behaviours round 1 changed. By the harm ranking the Pkunk (0.46 → 2.60 harm dealt per fight), Syreen (1.09 → 2.60) and Supox (2.83 → 3.06) rose, and the Spathi (1.32 → 1.23) and Thraddash (1.32 → 1.20) fell, mostly against the Syreen (3.50 → 1.36 and 3.46 → 0.47), which now takes far less from them; neither holds an override against it. Most other ships moved on λ only, taking more from the retuned three. Harm dealt per fight over all fights went from 2.05 to 2.21, and fights with no harm dealt from 9.8% to 9.3%.</li><li>**Aim tolerance check** (`tolerance_check.py`, 3.4 h; `results/tolerance_*.txt`). The Pkunk and Syreen dealt far more once their gun fired within a wider angle than half a turn step (11.25 degrees; 22.5 for lasers), so every other ship whose weapon 1 is an aimed table weapon screened 15, 22.5 and 30 degrees (lasers 30 and 45) against its entry on seeds 0–9 (up to 40), with a leader confirmed on seeds 100–119. The Zoq-Fot-Pik's late gun special was tried as a table weapon keeping the tongue's 7 battery. Confirmed, harm dealt per fight: the Yehat at 30 (1.86 → 2.82, taken 1.62 → 1.33), the Utwig at 15 (2.43 → 2.73), the Kzer-Za at 15 (2.52 → 2.63, λ +0.214), the Chmmr's laser at 45 (2.30 → 2.38, taken 1.44 → 1.27) and the Zoq-Fot-Pik's table gun at 30 (2.11 → 2.19, taken 4.11 → 3.61; it no longer fires freely where the tongue can't land). The Shofixti at 15 was tied (+0.122, 2%, under the 5% gap) and kept; the Druuge, Spathi and Thraddash entries led, each wider setting dealing less. In the confirmation the wider aim fell behind against the Yehat (Chmmr, Kzer-Za, Zoq-Fot-Pik), the Mmrnmrhm and Mycon (Chmmr) and the Chmmr (Zoq-Fot-Pik, on λ).</li><li>**Aim tolerance, follow-up** (`tolerance_wider.py`; `results/tolerance_wider_*.txt`, `results/tolerance_pairs_*.txt`). Wider still, against the entries on seeds 0–19: the Yehat at 45 and 60, the Chmmr at 60 and 90 and the Zoq-Fot-Pik at 45 and 60 dealt no more, so the entries stand. Where the wider aim fell behind, a narrower aim against that opponent alone was screened on seeds 0–19 and confirmed on seeds 100–119: the Chmmr's laser keeps half a turn step against the Yehat (3.54 → 3.83 harm dealt per fight) and fires within 30 degrees against the Mmrnmrhm (2.96 → 3.30, the interval's lower end +0.002). Against the Mycon (Chmmr), the Yehat (Kzer-Za, Zoq-Fot-Pik) and the Chmmr (Zoq-Fot-Pik) the entry led on the tuning seeds.</li><li>**Recheck round 1 after the tolerance check** (`pass3_recheck.py fced68e`; `results/pass3_20261124-012906.txt`, 1.3 h). 36 overrides were held against the five retuned ships; 16 replaced, 20 kept. Dropped outright: the Earthling's Chmmr rule (ahead on harm dealt and λ), and the Slylandro's and Syreen's Chmmr rules and the Orz's 1,550–1,800 band against the Chmmr, which deal clearly more harm but take far more (λ score −2.06, −1.91 and −4.37), the Kzer-Za's band against the Yehat and the Yehat's no-band override against the Utwig. New bands: the Arilou farther against the Yehat (182–364) and none against the Zoq-Fot-Pik; the Chmmr farther against the Yehat (to 1,014) and nearer in the mirror (to 709.8); the Orz nearer against the Yehat (490–770); no band for the Spathi against the Yehat or the Utwig against the Zoq-Fot-Pik; the Thraddash predictive against the Zoq-Fot-Pik and farther against the Kzer-Za (1,183–2,028); the Yehat farther against the Zoq-Fot-Pik (169–1,183). The dropped Chmmr specials stay registered for the earlier variants.</li><li>**Settling after the tolerance check** (`settle_tolerance.json`, against `settle_deferred.json`). Recheck round 2 (`results/pass3_20261124-020512.txt`) kept both overrides it rechecked (the Chmmr mirror, the Utwig against the Yehat), so the recheck settled. By the harm ranking the Yehat (1.88 → 2.79 harm dealt per fight), Chmmr (2.31 → 3.13) and Utwig (2.41 → 2.73) rose and the Kzer-Za rose on λ (taken 1.54 → 1.36). The Zoq-Fot-Pik (2.11 → 1.98), Arilou (2.41 → 2.28) and Pkunk (2.60 → 2.46) fell. The Zoq-Fot-Pik fell against opponents that retuned against it, none of which it holds an override against: the Thraddash now predictive (2.32 → 0.01), the Utwig and Arilou with no band (2.47 → 0.46, 1.11 → 0.00). The Arilou and Pkunk fell against the wider-aimed Utwig and Yehat. The Chmmr's largest rises are against the ships that dropped their Chmmr rules: the Slylandro (1.26 → 8.56), Orz (0.07 → 6.75) and Syreen (2.60 → 6.06), which in turn take 9–15 harm per fight from it, up from 0.1–4.9. Harm dealt per fight over all fights went from 2.21 to 2.27; fights with no harm dealt stayed at 9.3%.</li><li>**Orz against the Chmmr: satellites first** (`orz_chmmr.py`; `results/orz_chmmr_*.txt`). With its Chmmr band dropped, the Orz deals 0.86 harm per fight to the Chmmr but takes 9.93 (seeds 100–119); with the 1,550–1,800 band it dealt 0.32 and took 0.12. The plan tried: hold off beyond the Chmmr's laser and satellites while satellites remain, shooting them (the turret already aims at the weakest satellite in reach first), then close in. `ShipBehaviour.satellite_band` holds a band in place of `band` against a Chmmr with more than `satellite_band_above` satellites left (the observed count). It doesn't work: from 1,085–1,550 only 1% of the rounds reach a satellite (71–85% are lasered down, 2 HP against 1-damage satellite lasers), against 13% from close in, so the satellites are never cleared (1.94 left on average) and the switch never comes. The standoffs at 1,085–1,260 and 1,250–1,450 deal 0.60–0.66 and take about 0.2, tied with the entry on harm dealt on the tuning seeds (λ score +4.4), but on seeds 100–119 the best (1,250–1,450, then 1,085–1,260) dealt clearly less (0.66 against 0.86, −0.202 [−0.289, −0.115]), so by the harm ranking the entry stays. Switching once at most one satellite is left closes in too early (taken 3.31). The field stays for later use; no ship sets it.</li><li>**Orz against the Chmmr: dash-in bursts** (`orz_dash.py`; `results/orz_dash_*.txt`). Holding 1,250–1,450 off while satellites remain, the Orz saves its battery (3 rounds of 6 from 20, refilled in about 140 frames) and, with a burst ready, dashes in to 800–1,000 from the Chmmr, fires at a satellite from close and runs back out (`orz_chmmr_dash`; the turret holds fire while it says so). Close up its rounds reach a satellite as often as the entry's (11–14%), but a burst every 140 frames never clears them (1.94 left on average), and the dashes get it caught: 7–9% of its time within the Chmmr's laser reach, taking 6.3–7.7 harm per fight against the standoff's 0.2. Every dash dealt less than the entry (0.58–0.66 against 0.73 on seeds 0–19); the best, dashing to 800, was confirmed lower on seeds 100–119 (0.69 against 0.86, −0.177 [−0.264, −0.090]). The entry stays; the special stays registered, unused.</li><li>**Orz against the Chmmr: the user's choice over the harm ranking.** The Orz holds 1,250–1,450 off a Chmmr with satellites left (`satellite_band`), then 1,085–1,260, both predictive: 0.66 harm dealt a fight against the base band's 0.86, but 0.2 taken against 9.9. The harm ranking keeps the base band; the user chose the standoff, the first override set against the ranking. The Slylandro and Syreen keep their entries against the Chmmr (no Chmmr rules: more harm dealt, far more taken), also by the user's choice. Only the Orz–Chmmr pair changed and the Chmmr holds no override against the Orz, so nothing needed rechecking.</li></ul>Tests: `SharedBehaviourTests`, `BehaviourSchemaTests` and `SpathiBandTests` in `tests/test_baseline_strategy.py`; the per-minute and still-frame tests in `tests/test_baseline_arena.py`. |
| 6A | Harm evaluation in the arena | Implemented | <ul><li>**Fights:** `src/training/baseline/arena.py` now runs fixed 1,200-frame fights (`DEFAULT_FRAMES`) in the battle's training mode, which respawns a destroyed ship. An `ArenaSimulation` subclass sets each spawn's crew and satellites from its side's condition. The conditions are `STRONG` (normal crew, all satellites) and `WEAK` (a quarter of the crew rounded up, `WEAK_SATELLITES` = 1). They are drawn from a key per match, side and life, not the battle's random stream, so every variant meets the same starts. A respawned ship's controller is reset. Spawned ships get training's starting velocities, so they don't start at rest.</li><li>**Matrix:** `build_matches` flies each seed in the 4 cells (`CELLS`: SS, SW, WS, WW, mine then theirs).</li><li>**Harm:** a `HarmTracker` runs on each frame's ledger events. `ArenaResult` records damage and kill harm dealt and taken, kills, deaths, still frames and the λ in force; `score` is 0 without harm dealt.</li><li>**λ:** `ShipBehaviour.harm_taken_weight`, 0.5 until a ship moves; the Spathi has 0.25.</li><li>**Reports:** `tally` groups by ship and variant, then by all, opponent and cell. The report shows total and per-fight harm dealt, harm taken and λ score, plus kills, deaths, the share of fights with no harm, and still frames.</li><li>**Ranking:** `paired_difference` (95% interval, Student's t), `compare` (harm dealt first, then the λ score) and `rank_order` (lead group by λ score, then by harm dealt). The CLI compares each variant with the default.</li><li>**Screening:** `screen` and `--screen` drop settings as they fall behind, flying only the new seeds each round. After each round they merge settings whose fights all came out identical (`_merge_identical`), drop settings clearly behind the leader, keep at most the better half, and stop once one is left without flying it further. Against the Chenjesu, for example, the leader was 1.076 against the next setting's 0.765 at 20 seeds, yet the old screen flew on to 100 seeds (1,240 fights).</li><li>**CLI:** `--first-seed`, `--frames`, `--cells` and `--by-cell`.</li><li>**Speed:** see "Speed" under Phase 6 for the savings made and the worker measurements.</li></ul>Tests: `tests/test_baseline_arena.py` (conditions and respawns, repeatability, shared observations, scoring, paired intervals, ranking, screening, CLI). |
| 6B | Perception delay for computer control | Implemented and measured; default 5 kept | <ul><li>**Ages:** `World` keeps `frame_id`, which `BattleSimulation` sets each step, and stamps `world_entry_frame` on every object `add` or `add_all` takes in. Objects with no stamp are never held back.</li><li>**Encoder:** `encode_observation` filters the shared `ObservationFrameContext` per viewer (`_context_for_viewer` in `observation.py`). An object on the enemy side (`_enemy_side`: owned by the enemy ship, an earlier life of it, or an unowned ability of the other player) younger than `const.PERCEPTION_DELAY_FRAMES` is left out of the slots and of the enemy's satellite, fighter, Dogi, saw and floating-marine counts. Ships, own objects, the planet, asteroids, Syreen crew pods, marines aboard the viewer and shields (ship state, which the ship block's shield flag already shows) are never held back. At 0 the shared context is used unchanged.</li><li>**Game rules:** satellites, point defence and homing read the ships' tracking lists, which the delay doesn't touch. Baseline strategies decide from the observation alone; `guard_computer_controls` reads only the two ships.</li><li>**Setting:** `perception_delay_frames` in `DEFAULT_GAMEPLAY` and `GameSettings` (0–24, default 5; out-of-range stored values fall back to 5), applied by `apply_game_settings`, and the Game Play slider "Perception delay (frames)".</li><li>**Processes:** spawned processes import `const` afresh and so started from the default game-play settings: coordinated workers flew 16 directions whatever the setting while the model metadata recorded the setting. `const.runtime_game_settings()` (asteroids, directions, repeat-key delay, perception delay) now goes to coordinated workers in `StartRunCommand.game_settings` and to `independent_training_process_main` as `game_settings`; each applies it with `const.apply_runtime_game_settings` before building a battle. Checked with a real spawned worker: a parent at 32 directions gave 22.5° heading steps before, 11.25° after, with display frames drawn.</li><li>**Models:** `current_game_settings_metadata` records `perception_delay_frames`; `validate_model_metadata` reads a model without it as 0 and warns on a difference, as for ship directions.</li><li>**Arena:** `--perception-delay` (default 5, `DEFAULT_PERCEPTION_DELAY`), stated at the start and end of the report.</li><li>**Shot outcomes** (`src/training/baseline/shot_outcomes.py`: `ShotTracker` follows each damaging projectile or laser to hit, absorbed, teleported, shot down or missed; `arena.run_match` takes `on_step`). Spathi, Arilou, Slylandro and Vux against the Arilou, Yehat and Utwig, 5 seeds × 4 cells, delays 0 / 3 / 5 / 8. Spathi A1 at the Arilou: hit 0.0 / 0.3 / 18.2 / 60.6%, teleported 59.7 / 45.5 / 33.1 / 0.2%. At the Yehat: hit 1.4 / 0.2 / 3.1 / 28.2%, absorbed 61.6 / 58.1 / 54.7 / 30.6%. At the Utwig: hit 1.7 / 1.0 / 8.7 / 57.5%, absorbed 73.3 / 77.3 / 63.0 / 6.9%, shot down 18.3 / 16.5 / 26.1 / 28.7%. Lasers arrive the frame they are fired, so the delay leaves them unchanged: Arilou A1 hits the Utwig 97–100% and the Yehat 49–53% (44–48% absorbed) at every delay.</li><li>**Every ship** against every opponent, 5 seeds × 4 cells (12,500 fights per delay; results and `analyse.py` kept outside the repository). Harm taken per fight, the ship's fights as evaluated ship and as opponent pooled, delay 0 → 5 (3, 8): Supox 1.63 → 2.57 (2.28, 2.72), Arilou 1.29 → 2.21 (1.83, 2.57), Thraddash 2.04 → 2.78, Utwig 1.02 → 1.55 (1.27, 1.81), Slylandro 2.10 → 2.62, Zoq-Fot-Pik 2.65 → 3.07, Yehat 0.85 → 1.21 (1.04, 1.61). Every other ship moved by 0.15 or less; harm taken rose for 23 of 25 ships (Druuge flat, Syreen 3.21 → 3.15). As expected, the Arilou, Utwig and Yehat lost much of their defence, and so did the ships whose rule 1 dodges close shots (Supox, Thraddash, Slylandro, Zoq-Fot-Pik). The Chmmr, Kohr-Ah, Spathi and Mmrnmrhm barely changed.</li><li>**Tuned rules**, harm dealt / taken per fight, delay 0 → 5 (8): Utwig vs Chmmr 1.62/0.91 → 1.90/1.07 (2.01/1.09) and Yehat vs Chmmr 0.53/2.69 → 0.63/2.66 (0.70/2.74), so both Chmmr rules still hold. Arilou vs Spathi 0.02/0.00 → 0.06/1.10 (0.06/4.75; 0 → 22 → 101 deaths), Yehat vs Spathi 0.00/0.01 → 0.00/0.07 (0.00/0.79), Utwig vs Spathi 0.11/0.01 → 0.07/0.02 (0.12/0.19). The Spathi's settings were chosen at delay 0 and are retuned at 5 next. The Phase 3A shoot-downs were checked only through the Utwig's share of Spathi shots, which rose.</li><li>**Sensitivity:** at 3 the Spathi still can't hit the Arilou (0.3%) and nothing changes much. At 8 the shields and teleport fail against slow shots (the Utwig absorbs 6.9% of Spathi A1 bolts). Five frames is the point where escapes and shields start to be beatable without being broken, so the default stays 5.</li><li>**Memory:** each arena worker cached the assets of every ship type it met, up to about 3 GB at 64 directions, and an all-pairs sweep on 24 workers exhausted 61 GB. `ARENA_CACHED_SHIP_TYPES` (6) now bounds the cache: past it the worker drops its asset manager and, on Linux, returns the freed memory with `malloc_trim`. Fight results are unchanged. The four sweeps peaked at 10 GB in total, about 25 minutes each.</li></li></ul> Spathi screening at delay 0 shortlists settings; the shortlist is rescreened at the default delay before the Spathi is confirmed. Tests: `tests/test_perception_delay.py`. |
| 6C | Pair settling of every pairing | Implemented | All 325 pairings settled (`pair_settle2/`, blocks 5000–8249): 307 settled, 17 capped, 1 cycle. Decided 2026-11-27: capped pairings pick the most harm within both sides' pace limits, and a mixed result is promoted when its pooled interval lies above zero; the 41 pairings this changed were re-settled. 198 pairings changed 285 fields, written in as `behaviours.PAIR_SETTLED` and merged over the per-opponent overrides; all 625 ordered pairings checked against their reports (see "Pair settling results"). Tests: `test_pair_settled_fields_merge_over_the_opponents_overrides` in `tests/test_baseline_specials.py`; the pick and mixed rules in `tests/test_pair_settle.py` and `tests/test_deployment.py`. |
| 6D | Notes from play (2026-11-28) | Done | 1. Arilou planet collisions: rule 0 leaves a ship that stops dead to `skirt_planet` (engine.py), which turns a heading meeting the planet within 0.5 s to the nearest clear one, keeps its side, and holds thrust only while the next 2 frames would meet it. Planet hits 7 → 0 in 500 fights; harm dealt +0.053 ± 0.052. 2. Against an incumbent that misses the pace limit, a challenger quicker by a third of the limit wins unless clearly behind on harm (decided 2026-11-28, `PACE_GAIN_SHARE`). Replay of `pair_settle2/`: 28 pairings affected, plus Pkunk:Androsynth missed by the 27 November replay. Re-settled with item 4's 9 pairings (`pair_settle_pace/`): all 38 settled; 15 changed 18 fields on 16 sides, written into `PAIR_SETTLED`. 3. A Syreen pod pickup by either ship is pressure (`crew_picked_up`, deployment.py); 8 of 49 Syreen pairing sides quicker, none across its limit. Pod screens: crew-pod collection promoted for the Syreen against the Utwig and in the mirror, and for the Ilwrath, Melnorme and Mycon against the Syreen; the reciprocal recheck kept the rest. 4. Escape screens: the Androsynth's escort blaze promoted against the Chmmr, Melnorme and Vux, the Druuge's wider recoil against the Chmmr, Orz, Pkunk, Slylandro, Spathi and Zoq-Fot-Pik; against the Kzer-Za and Orz the blaze gains harm over the pace limit and is written in as the user's exception, both pairings re-settled; outrun fighters stay uncredited. Umgah: hop escapes promoted against the Androsynth, Ilwrath, Slylandro, Supox and Utwig; re-settled, the Androsynth and Ilwrath answering them. |
