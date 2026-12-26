# Optional HD campaign and Original pilots

**Status — 2026-12-15.** Standalone Original pilots and phases 6 and 7
are playable in source. The local HD installation supports the PC
introduction, the optional Pluto encounter, the defence of Earth and
the opening starbase services. Phase 8 now includes the galaxy map,
HyperSpace travel and entry into other systems. Surveys remain within Sol.
The standalone flagship and full comparison panel remain deferred.
The [campaign UI playtest revision](#campaign-ui-playtest-revision)
is implemented and checked in source at both HD scales.
See [Progress](#progress) for implemented features.

## Player experience

Start StarAI as usual. Choose **Campaign** to play the full story of
The Ur-Quan Masters (UQM) in HD, including the original dialogue, voice
performances, exploration, quests and endings. Keep the current menus,
settings and battle engine. Enter an encounter and return to the adventure
in the same application.

The player can command the fleet without flying every ship. For example,
choose an Earthling Cruiser to defend the starbase, let a User-Trained
pilot fly it against an Original Ilwrath, and take the helm personally if
the flagship enters battle. The player still controls navigation, diplomacy,
spending and the decision to retreat.

## Scope and authority

**Propose new campaign features to the user first.** Think through how
they fit the existing controls, gameplay and presentation. Wait for the
user to request them before implementing them.

- Keep work within the scope of this spec. This includes integrating the
  UQM campaign into StarAI, optional visual enhancements and mouse support.
  Keep unrelated changes separate.
- Start every UI design from the corresponding UQM design. Adapt its
  layout, appearance and interactions as needed for mouse input, window
  size and the user's specifications. Apply this rule to new screens
  and changes to existing screens alike.
- Ask the user before adding quest messages or pauses. Keep original
  dialogue and reports. Offer [Game before a potential fight](#saving-before-an-encounter).
  If dialogue leads to combat, flow directly into battle and its
  aftermath, stopping for manual ship selection. Fade Hayes to black,
  show “Two weeks later” briefly and fade him back in automatically.
  There is no player decision during this transition.
- Review any bugs found in the original UQM game and discuss them with the
  user before fixing them in StarAI. This requirement applies only to bugs
  present in the original game.
- Use UQM's campaign logic as the reference for story, events, economy and
  encounter consequences. Use StarAI's simulator for combat in every mode.
  Prefer a progressive native port. The internal division between translated
  code and reused campaign logic remains open.
- Keep Super Melee, ordinary fleet training and existing saves usable without
  campaign content. Load HD resources on demand. Keep campaign data separate
  from saved battle fleets, pilot files and training schedules.
- The [PPO training spec](PPO_TRAINING_SPEC.md), [coded pilot spec](CODED_PILOTS_SPEC.md),
  [pilot effectiveness spec](PILOT_EFFECTIVENESS_SPEC.md) and
  [battle and training review](BATTLE_AND_TRAINING_REVIEW_SPEC.md) retain
  authority. Reconcile any changes to those requirements in the phase that
  implements them. PPO D2, D8 and D12 cover integration of Original.

## Proposed phases

The numbers identify deliverables. Phase 8 is underway. Phases 2 through 5
are independent of the introduction. The first Sol encounters can use
Human and Original flagship control while flagship training remains deferred.

| Phase | Deliverable | Evidence for completion |
| --- | --- | --- |
| 1 | Original pilots for the 25 regular ships | Both sides can select and fly them under StarAI rules. |
| 2 | Original comparison panel | Repeatable comparisons against Coded and available trained pilots identify who actually flew. |
| 3 | Configurable flagship in standalone battles | Human and Original can fly legal early and late configurations. |
| 4 | Dedicated flagship training screen | A saved pilot can fly equipment combinations withheld from training. |
| 5 | Optional practice against the flagship | Regular pilots can face varied flagships and still play existing matchups. |
| 6 | HD campaign support | Load the chosen content, play a voiced conversation and resume a saved campaign. |
| 7 | Opening Sol sequence | Complete the starbase encounter and resume play with the correct consequences. |
| 8 | Full campaign | Verify story branches, timed events, losses and a complete run through the finale. |

## Next milestone

Phase 6 began with a playable HD introduction and the foundations for a
saved campaign. The implementation order and verification criteria follow.

1. **Inventory the resources first.** Use the [local installation](#local-hd-installation)
   to trace the base and add-on mappings. Compare loose files with archive
   entries and existing StarAI assets. Record duplicates, overrides, missing
   dependencies, attribution and unresolved licence questions. Trace the
   introduction end to end, including fonts, artwork, timing and music.
   Check the commander's dialogue, portraits, speech and timing as the next
   example. Record the findings here before choosing how to resolve resources.
2. **Load content on demand.** Read the existing archives directly and use
   loose files where the supplied mappings require them. Avoid copying or
   extracting the entire installation. Test lookup and precedence with small
   fixtures so the source suite works without the local installation.
3. **Add Campaign to the main menu.** Put Campaign first with initial
   focus and Super Melee next. Offer New Game, Load Game, Settings
   and Back with keyboard and mouse controls. Explain missing content or
   unavailable saves and keep the existing menus usable.
4. **Play the HD introduction on New Game.** Start with the UQM title,
   omitting the Interstellar Frungy League splash and its delay. Keep the
   PC script's creator credits, music synchronization, subtitles, fades
   and transitions.
   Preserve the artwork's aspect ratio. Support skipping by keyboard and
   mouse. Finishing and skipping must both stop the introduction audio and
   reach the same initial campaign state exactly once.
5. **Save and resume.** Establish versioned campaign saves with the initial
   Sol state, clock, pending events and campaign settings. Verify a round
   trip and confirm that Load Game resumes without replaying the introduction.
   Expand the state as each [campaign system](#campaign-state-and-encounters)
   is implemented.

Verify the introduction against the supplied content in a source playthrough.
Check natural completion, skipping, menu navigation and missing content.
Record what was tested, what remains and the next step in [Progress](#progress).
The voiced starbase commander conversation completes phase 6. Then work
toward [the opening Sol sequence](#first-playable-sequence) through navigation,
Moon exploration, lander and resource collection, flagship configuration
and combat integration, and the starbase quest.

### Working alongside live training

The current run uses `dist/StarAI_Train/StarAI_Train.exe` and its bundled
`_internal` files. Leave the running processes and distribution untouched.
For source playthroughs and tests, set `STARAI_DATA_DIR` in the development
process to a fresh temporary directory. Source and packaged runs otherwise
share `%LOCALAPPDATA%/StarAI` by default. Keep development writes away from
live pilots, opponent pools, schedules, logs and settings.

Use focused source tests while the trainer is busy. Defer heavy simulation
sweeps and training experiments. Follow [repository verification rules](../AGENTS.md)
for packaging. The first milestone needs no changes to combat, the 25-ship
catalogue, observation schema or training schedule.

## Original pilots

Translate UQM's tactical algorithms into Python. Start with the shared
threat assessment and steering in `uqm_src/sc2/src/uqm/cyborg.c` and the
individual tactics in the adjacent `ships/` directory. Preserve how each
pilot chooses to pursue, evade, fire and use special abilities. Use
**Original** to distinguish this adaptation from StarAI's **Coded** teachers.
Matching the original frame sequences or win rates is unnecessary.

- Run at 24 simulation frames per second. Use 64 hull headings, turn credits,
  current cooldowns, firing geometry, wrapped distances and collision rules.
  Retain the simulator's exceptions for individual abilities.
- Account for StarAI's Orz marine pursuit and boarding behaviour, shield
  protection against planetary impacts and incoming marines, and Arilou
  teleport destinations that avoid fatal placement inside the planet.
- Use UQM Awesome only. Original sees enemy objects immediately, independent
  of both the slider and training delays. Keep the usual computer controls and
  [warp-in timing](PILOT_EFFECTIVENESS_SPEC.md#warp-in-gate).
  An Original pilot cannot read a hidden arrival point or future
  campaign events. Use private seeded random draws for UQM decisions. No neural
  pilot needs to reproduce them. Keep the simulator and pilot schemas unchanged.
- Test representative decisions under the changed rules, both player slots
  and all 25 ships. Check that identical visible situations give equivalent
  decisions in live play and headless evaluation with the same random seed.

For the comparison panel, hold starts, opponent, delays and time limit fixed
when comparing controllers. Include strong and weak starts. Report results
by matchup, with harm dealt, crew losses, wins, early losses, stalls and
uncertainty. Identify missing pilots and fallbacks. Keep this diagnostic
separate from teacher selection, PPO rewards, promotion and release checks.

## Who flies

Extend the existing controller picker with Original for either side of Play
Game. Preserve existing fleet choices and the fallback order in PPO D12.
Original is an explicit choice and works without a neural inference runtime.
Show O on the selector and battle robot and remember the choice in saved
fleets. Keep existing standalone fleet selection rules.

Use Original as an additional opponent for main PPO training. After
playtesting, [PPO D8](PPO_TRAINING_SPEC.md) raises Original's share of
scripted opponents to 30% to give pilots more practice against its distinct
tactics. Coded gets the other 70%. When pool entries exist the expected
mix is 35% Coded, 15% Original and 50% neural. Record opponent scores
separately. Leave copying, exploiters, promotion, release and fixed checks
unchanged.

In **Campaign Settings**, choose independently who deploys a ship and who
flies it. Save the choices with the campaign. The following defaults are
proposed for a first playthrough.

| Setting | Choices | Proposed default |
| --- | --- | --- |
| Escort pilot | Human, Original, Coded, Default, User-Trained | Human |
| Flagship pilot | Human, Original, then Coded, Default and User-Trained as supported | Human |
| Enemy pilot | Original, Coded, Default, User-Trained | Original |
| Player ship selection | Manual or automatic | Manual |

Manual selection stays available with AI flight in the campaign. Keep the
existing standalone ship picker rules. Automatic selection must respect
scripted deployments and warn before risking the flagship when escorts
remain. Let the player order a retreat whenever the encounter permits one,
including during AI flight. Enemy composition, reinforcements and special
objectives come from the encounter even when the enemy controller changes.

Show the actual pilot on the battle HUD. Resolve missing regular pilots
per ship from User-Trained to Default to Coded. Explain unavailable choices.
If a flagship or special encounter lacks a compatible pilot, offer a
supported controller or manual flight before the player is put at risk.
Keep the saved preference for later encounters.

## Flagship and training

Use one equipment model for outfitting, battles and training. Derive flight,
crew capacity, firing arcs, battery costs, recharge, tracking and point
defence from installed equipment and placement. Track actual crew separately
from capacity. Use `ships/sis_ship/sis_ship.c` in the UQM source as the
reference for configuration and Original flagship tactics.

Offer **Fleet Pilots** and **Flagship Pilot** under Train AI where training
is available. Keep flagship progress, checkpoints and evaluation results
separate from the regular fleet schedule.

1. Select possible opponents and equipment ranges. Allow fixed values and
   ranges for thrusters, turning jets, crew pods, trackers, dynamos, Shiva
   furnaces and point defence. Allow weapon types and mounting positions
   to vary independently where legal.
2. Offer starting, early, mid-game, late, fully upgraded, mixed and custom
   presets. Allow a read-only copy of the current campaign flagship.
   Training consumes no campaign time, resources, crew or ships.
3. Sample legal builds within the selected constraints, respecting shared
   slots, equipment limits and crew capacity. Explain impossible combinations
   before starting. Record the seed and sampled equipment for reproduction.
4. Start with one pilot that observes its own configuration and capabilities.
   Include front, side and rear weapons, low power, partial crew and builds
   with little fighting ability. Move the same weapon from bow to stern and
   verify that the pilot sees the change in firing arc.
5. Evaluate on unseen builds and seeds against fixed opponents. Report
   survival, victories, crew retained, harm dealt and time without progress
   by equipment group. Report unarmed starts separately. Prioritize keeping
   the flagship alive and winning the encounter. A pilot that survives by
   avoiding every fight cannot qualify on survival alone. Decide reward
   weights and promotion thresholds from trials.

### Regular pilots facing the flagship

The current [training contract](../src/training/contracts.py) reserves 25
opponent identifiers at the start of the observation. Inserting a new type
there would shift later inputs for saved pilots. Version any extension,
preserve the existing input order and verify that old checkpoints produce
the same actions on unchanged regular battles. Give opponents only information
observable in combat. Test both the flagship pilot and its opponent on each
side of the arena.

Make flagship practice opt-in. Keep the ordinary 25-ship schedule, comparison
panels and release measurements reproducible. Evaluate transfer to the
flagship separately and check for regressions against regular ships.

## HD adventure

Cover the original conversations and response branches, synchronized
voices, subtitles, animated portraits, music and effects. Match the HD
presentation across the starmap, navigation, planets, lander, starbase,
shipyard and outfitting. Check for missing art, speech references and
timing data. Explain missing or incompatible content from Campaign and
leave the rest of StarAI available.

Support mouse and keyboard throughout. Click dialogue responses, fleet
slots, landing sites and destinations. Pan and zoom the starmap, inspect
stars on hover, move equipment between valid slots and scroll through
saves. Make travel costs visible before committing fuel. Verify hit areas
at supported display scales and preserve keyboard navigation.

### Opening campaign controls and presentation

Prioritize UQM's HD layout and keyboard conventions alongside clickable
controls. In Sol, use the original projected orbit spacing and automatic
zoom with smooth orbit lines. Match battle's 64 flagship headings. Derive
travel speed and turning from the installed drives and jets. A local
course uses the same steering, inertia and thrust limits as manual flight
and must stay in the current system until contact or manual override.

Include the nine planets and eight natural moons of MegaMod 0.8.2
Extended Sol. Enter Pluto's local view before choosing Pluto or Charon.
Use the Selenic artwork and Charon's survey data and mineral deposits.
Keep Fwiffo's energy contact on Pluto alone.

Keep discoveries in the save. Show the selected scan channel on the map,
or all three for Auto scan. Use UQM's red mineral, white energy and green
biological sweeps.

### Campaign UI playtest revision

**Implemented in source.** The first Phase 8 playtest identified
readability, layout and playback issues. These requirements supersede
the earlier progress notes on control hints, manual caption stepping
and screen layout.

#### Visual references and shared layout

Review the relevant user-supplied screenshots, kept outside the
repository, before implementing the views. They show
UQM 0.8.2 MegaMod. Use them for composition, proportions and style.
Keep the [HD BETA installation](#local-hd-installation) as the asset
source and the checkout's UQM code as the gameplay reference. For
Charon use [MegaMod 0.8.2's Sol data](https://github.com/JHGuitarFreak/UQM-MegaMod/blob/0.8.2/src/uqm/planets/generate/gensol.c).
Use `UQM Battle picker.png`, `UQM Cargo.png` and `UQM Roster.png`
for deployment and inventory. `UQM Outfitting.png` and `UQM Shipyard.png`
also show the shared ship grid and escort placement.

- **Shared frame.** Follow the 4:3 game area inside the window. Keep
  the large scene on the left, blue location headers, grey dividers
  and a narrow right column. Preserve proportions at both HD scales.
  Stack compact clickable Pause (F1) and Exit (F10) controls at the
  upper left throughout play, in the same positions as in battle.
  Reserve the upper right for the training indicator. During combat,
  show the shared [fight and match timers](BATTLE_AND_TRAINING_REVIEW_SPEC.md#fight-and-match-timers-2026-12-17)
  beside Pause. Keep the rest of the side margins black.
  Cinematics omit both buttons and the training indicator, including
  during a pause.
- **Ship status.** Keep the same upper-right panel visible in navigation,
  scans and conversations. Show captain and flagship names, fuel, crew,
  installed equipment, escorts, date, mineral capacity and current load.
  Fit the blue grid to the panel without StarAI's extra black padding
  on either side. Place escorts, including the starting Cruiser, inside
  the grid, with room for 12 escorts, six per side. Keep the grid clear
  of the crew label. Show one fill gauge per installed storage bay under
  the crew count. Use only the gauges for minerals on the HUD. Keep
  numeric totals in Cargo and centre the visible date lettering in its
  frame. Keep the blue grid dark and sparse. Outline the ship silhouettes
  in black at 1.5 screen pixels.
  Share one row between the green date and right-aligned RU balance
  in gold on dark amber (#352400). Fit six digits plus RU. Use the
  whole row below for flight status. Fade Navigating or Autopilot
  at about two cycles per second while flight
  time advances, including at rest and while turning. Use Autopilot
  for an active local or interstellar course. Show a steady Choose Target
  during destination selection. In a system, show “↓ for Autopilot”
  at bottom right only while flight time advances.
  Give lower-right menus equal-sized, raised bevel titles at
  least as prominent as the options. Stack actions directly underneath,
  followed by readings and any unused space.
- **Readability and interaction.** Retain UQM's palette and visual
  hierarchy. Brighten dark blue text and adjust any other hard-to-read
  colours, including selected and unselected states. Keep font sizes
  consistent within a menu or dialogue. Prefer single-line buttons.
  Keep a control's position, size and hit area fixed when its label
  changes. Size the group for all its labels, including names, prices
  and shortcuts that appear as choices cycle. If one entry needs to
  shrink, shrink the whole group together, including every visible
  autopilot choice. Keep each speaker's caption scale
  constant across lines and recordings. Separate titles from menu items.
  Give Back a distinct colour throughout Campaign. On buttons with a
  shortcut, left-align the action and right-align the key in a different
  colour. Give buttons a visible border except for dialogue replies.
  Adjacent buttons can share edges to preserve
  UQM's compact menus. Keep keyboard focus visible. Design changes are
  welcome when they serve a clear purpose and fit the other screens.
- **Remove control hints throughout the campaign.** Repeated instructions
  crowd the interface during ordinary play. Remove persistent key guides,
  mouse instructions, shortcut reminders and quest prompts. Add tips and
  instructions only by explicit request. The player requested the F1 and
  F10 margin buttons. Keep action labels, costs, gameplay information,
  warnings, errors and original story dialogue.

#### Views

- **`UQM Navigation.png`.** Keep the starfield and orbital view clear.
  Put the compact command menu in the lower right. Preserve local and
  interstellar course selection, manual flight and visible travel costs.
  Advance travel, fuel use and the calendar only in active navigation,
  including autopilot. Freeze the scene during selection and in all
  travel menus, including the chart and Cargo. Keep music playing.
  Apply the same rule to QuasiSpace when it becomes available.
  In local flight and HyperSpace, Down pauses on the current selection. While paused,
  arrows move spatially in the zoomed-out destination grid. Skip empty
  cells and retain the column across full-width rows. Action 1 (A1)
  confirms. Action 2 (A2) leaves selection without changing the current
  course. A1 during free local
  flight never sets a destination. Unassigned Enter and
  Esc are secondary keys for A1 and A2. Click a navigation button to
  pause and focus it. Keep direct clicks on bodies in flight.
  Include a teal cancel cell in the local destination grid, marked only
  by a 26 px muted red circle with a soft white ×. It returns control to the player,
  retaining velocity and clearing any course or braking. Order the rows
  Brake, Leave where applicable, then Back. Only show the target ring in
  Navigation for an active course, a selection preview or a hovered body.
  Manual flight and braking have no persistent target. Fit the ring
  around the full target, including the starbase, and
  end the course line at its edge. Draw course lines over planets,
  moons and stars. When selection pauses a local or
  interstellar course, offer Resume autopilot in systems and HyperSpace.
  Always reserve its row so pausing never moves Brake, Stop, Leave,
  Back or the radar. Use the existing local flight hint in this space
  while flying. Skip unavailable controls in hit testing and navigation.
  Preserve the current course and motion until a choice is made.
  For interstellar routes choose the fastest system exit by flight time,
  accounting for turning, acceleration, drift and changes in zoom.
  Use distinct destination colours and equal cells, leaving unused
  cells black. Use more columns for numbered planets outside Sol.
  In HyperSpace show Stop and Back above radar and course information.
  During system departure show the interstellar destination and fuel
  estimate in the navigation panel. Confirming a matching star search
  plots the pending course. Navigate still starts travel.
  Retain the development notices for unavailable surveys beyond Sol
  and missing fuel rescues. Remove each when its feature becomes available.
  Give Brake the same colour as Leave. Keep Stop burgundy.
  Back pauses flight and opens Commands.
  Commands contains Star Map, Devices, Cargo, Roster, Navigate and
  Game, with Scan first in orbit. Navigate resumes flight. Omit the
  redundant Back row at this level. Use one Cargo page, also available
  with unassigned C in flight. Back on the Star Map cancels pending
  edits and returns to paused Commands. Navigate applies the plotted
  course or removal and enters active navigation immediately. Clear (F7)
  removes both the preview and active interstellar course in one action.
  Keep the map open and paused. Back does not restore a cleared course.
  Use the navigation grid instead of a separate local chart. Preserve
  keyboard access to every control. Display Star Map shortcuts on their
  buttons so they work from the map cursor.
  Keep Game and Settings in the lower-right corner. Game offers Save Game,
  Load Game, Settings, Exit Campaign and Back. Offer five reusable slots in the
  corner. Show the campaign date and editable description, require an
  explicit save or replacement and keep older timestamped saves loadable.
  Use a black field for the description so it stands apart from the
  Save and Back buttons. Highlight the suggested text on entry.
  Align slot numbers, descriptions and campaign dates in three columns
  on the full screen. In the corner, left-align numbers and descriptions
  on the first line and dates under descriptions. Keep the number blank
  on older saves and retain the timestamp.
  Both Load Game menus allow loading and deleting individual saves.
  Reserve fixed rows for More saves and Back across all pages.
  Activating a save keeps only its row in place. Replace More saves
  with Load and Delete side by side above Back. Focus Load. Activating
  Load commits immediately in both menus, including during a campaign.
  Leave the session intact if loading fails. Confirm deletion with No
  selected. Back from the actions restores the page and focused save.
  Back restores the calling menu and selection. Exit Campaign uses the
  F10 confirmation.
  In the in-game Settings menu, place Escort, Flagship, Enemy and
  Selection on the left of four single-line buttons. Align the current
  values on the right in mint. Left and Right cycle choices. A1 or
  clicking a focused row advances its value. Keep Back separate.
- **Earth Starbase.** Follow `UQM Starbase.png` and group Starbase
  Commander, Outfit Starship, Shipyard, Depart Starbase and Game in
  that order on the station view.
  Follow `UQM Outfit.png` and `UQM Shipyard.png` for the two workshops.
  Retain the shared ship panel, location bars and lower-right controls.
  Use the two flagship views and live mount and performance readings
  in Outfit. Show a crew blueprint above two rows of six bays in Shipyard.
  Provide matching keyboard and mouse access to the diagrams and actions.
  Use UQM's two presses for purchases so the player can inspect the
  picture and price before spending RU, even with only one choice.
  On an empty lander, thruster, turning jet, module or escort slot,
  A1 opens a large lower-right preview. A second A1 installs the
  displayed item or builds the escort. A2 cancels to the same slot.
  Keep the preview open if the player cannot afford the purchase.
  On occupied equipment, show the refund and sell with one A1,
  subject to capacity checks. Require explicit confirmation to scrap
  an escort. Show the cost or refund on the action at the bottom of
  the picture. Left-clicking an empty slot opens its priced preview.
  Click the same slot again or click the priced action to buy or build
  the displayed choice. Clicking another slot changes the selection
  without trading. Left-clicking an already highlighted occupied
  equipment slot sells the part just like A1, including immediately
  after installation. Use the same capacity checks and refunds as the
  Sell button. Never apply a click on a price to a different selection
  before it has been displayed. Focus an occupied ship before editing crew.
  Diagram clicks never scrap a ship. Right-click backs out one level
  like A2.
  In Outfit, start with Fuel, Modules and Back. Leave the picture area
  empty on Back, as in Shipyard. Crop the HD menu and equipment images
  to the illustration inside the frame. Omit the baked lettering and
  plaque. Fill the available width or height, preserving aspect ratio
  with black bands. Keep the full green Modules outline visible with
  a little black space between its lower edge and the buttons.
  Centre the red atomic symbol on solid black at the same size and
  position on the Fuel entry and trading menu. Space the three continuous
  orbits 120° apart. Leave a visible gap around the smaller red nucleus
  so none of the lines crosses it.
  For the Ion Bolt Gun, use the restored illustration in both previews.
  Keep the entire lower housing visible and centre it on solid black.
  Put the equipment name and right-aligned price on the purchase
  button (e.g. `Crew Pod 2,000RU`). Keep Buy and Sell on the same row
  directly above Back. Keep the illustration at the same position and
  scale before and after installation. Reserve the List and arrow row
  on installed modules with multiple choices. Use the full picture area
  for single-choice parts. Put Sell, the item name and the
  refund on one line. Use the largest common font size that fits all
  purchase and refund labels and prices throughout the equipment menu,
  including the list, preview controls and Back. Keep normal letter
  proportions. For landers, thrusters and turning jets, put
  spare vertical space above the image so its bottom meets the action.
  In Modules, highlight the selected location in both views where
  applicable. Up and Down switch groups. Left and Right wrap across
  slots. During a preview
  use the arrows to cycle through compatible choices. Offer
  a temporary priced list for multiple choices with five visible rows.
  Keep rows stationary under the pointer when a click changes focus.
  Keep the selection in view through the full list. Centre the arrow
  symbols vertically. If L is unassigned, show `[L]` on List and Preview
  and use L to toggle between them. Choosing a row returns to the picture
  without buying. Back cancels the list to the original preview.
  Only in Outfit, show the status panel's fuel reading as a raised
  button with red text and a visible hover border. Selecting Fuel or
  activating the focused reading highlights the button while trading.
  Show the fuel level in the installed tanks. Up and Down change one
  unit. Right and Page Up buy up to ten units. Left and Page Down
  sell up to ten. Use `Fuel: 20 RU` as the title. Put Buy 1 and Sell 1
  above Buy 10 and Sell 10 in two columns above Back. Align each label
  on the left and its arrow on the right. A2 returns to Outfit.
  Open Shipyard on Crew & Ships and Back. Crew & Ships focuses the
  flagship schematic. Each escort keeps its bay across visits, battles
  and saves. Removing an escort leaves that bay empty. Use the same bay
  index in the battle picker and the corresponding centre-out position
  in the flagship grid, Roster and battle HUD. Assign older rosters to
  consecutive bays in their saved order. Keep deployment order separate.
  Navigate vertically through the flagship and the two rows of bays,
  wrapping and retaining the column. Wrap horizontally within each row.
  A1 or clicking the focused ship edits crew. Highlight the active crew
  reading on the status panel or in the bay. Keep names, ship images
  and duplicate counts out of the corner except for build previews.
  In the editor show the current hire rate between Dismiss 10 and Back
  in the former Build or Edit crew row. Keep this row non-interactive
  so a repeated click cannot dismiss crew. Up and Down
  hire and dismiss one. Right and Left change up to ten,
  respecting berths, funds and each individual crew price.
  At zero escort crew, show red SCRAP in the bay without a warning
  sentence. Only A1 or the priced scrap action completes the sale.
  Keep the scrap action clear of the crew buttons so repeated
  dismissals cannot confirm it. Keep crew buttons clear of Build and Edit crew.
  The wheel may reach zero and show SCRAP. Stop there even with multiple
  notches or continued downward scrolling. Scrolling up restores the
  pending crew member. Never refund the hull until explicit confirmation.
  Back or hiring restores the last crew member. Never scrap the flagship.
  Selecting an empty bay previews the available ships and their prices.
  Cycle choices with directions or clickable arrows when
  multiple ships are available. Build with one crew and immediately
  open crew editing. A2 steps back through fleet navigation and the
  Shipyard menu to Starbase. Animate the hangar power lines and slide
  the bay doors on building or scrapping
  a ship without delaying input. Keep Game in flight and on the main
  Starbase screen. Omit it from both workshops. Remove redundant
  RU, routine transaction messages, the extra Done button and any
  separate outfitting summary.
  Preserve warnings, prices and the pilot fallback explanation in Settings.
  Opening Outfit must preserve every hundredth of fuel. Show both decimal
  places for balances, capacity and landing costs. Travel estimates use
  tenths. Trade whole units except when filling to capacity or selling
  the remaining fuel. Round the actual cost or refund to the nearest RU.
- **`UQM ScanView.png`.** Centre the named globe between aligned columns
  of planetary readings. Use distinct, readable colours for labels and
  values. Put the surface map below, with the mineral value key and scan
  commands in the lower right. Prefer the reference's legible text
  controls over StarAI's indistinct added scan icons. Revisit icons only
  if they clearly distinguish actions and fit the shared design. Preserve
  the scan results and contact symbols on the surface map. Keep landing
  fuel visible during site selection without a touchdown tip.
  Order the scan commands Autoscan, Minerals, Energy, Biological,
  Dispatch and Back. Omit scan counts and summaries. A keypress or
  left click completes just the current sweep and reveals its contacts.
  Keep completed layers visible and leave focus on the chosen scan
  even after the final sweep. Dispatch offers only Launch and Cancel.
  Animate the lander and its shadow. Play each sound once at the start
  of departure from the flagship or surface. A1 fires the lander's stun
  bolt without a Fire button. Outline minerals in thin black instead of
  circling them. Show pickups at 1.5× size in white with a black outline.
  Use keyboard controls for surface movement. Clicks still pick landing
  sites before launch. Keep the hold gauge, pickup label and warnings.
  Omit site coordinates, duplicate pickup text, the surface cargo list,
  return narration and the routine cargo and crew return summary.
  Restore Dispatch on cancel and successful return.
  One stun bolt removes a lunar construction vehicle or a mineral deposit
  without adding cargo. Preserve the loss on scans, revisits and reloads.
  Use MegaMod's explosion and sound for destroyed lunar vehicles.
  Follow the checkout's UQM hazard generation, timing and crew damage,
  testing ground contact against animated sprite pixels. Play the injury
  sound and flash the lander for casualties without floating loss text.
  Show the destruction sequence when the last crew member dies.
  Keep story contacts intact. Present the original crew reports across
  the flight viewport with the lander font and a progressive scan.
  Play the report text blips at 16% volume. The first advance during
  the scan reveals the rest of the text.
- **Cargo, Devices and Roster.** Leave the space or planetary view in
  place. Show Cargo and Devices in the upper-right status area. In
  Cargo, A1 or clicking the focused row jettisons the entire selected
  mineral category with sound. Focus Back when Devices or Roster is
  empty and retain that focus during navigation. In Roster, navigate
  and highlight escorts on the ship grid. Select an escort to transfer
  crew. Up or **To escort**
  adds one from the flagship. Down or **To flagship** returns one.
  Keep the recipient visible during transfers. Held Up and Down
  repeat transfers at Shipyard's rate. Respect both capacities and
  keep at least one crew member on the escort.
- **`UQM Convo.png`.** Use the portrait and captions above the playback
  strip, the blue response area below and the lower-right speech display.
  Keep replies on a uniform blue background with the same selection
  and hover outlines as other menus. Use white text and a white bullet
  for the selected reply. Increase Fwiffo's captions
  to 1.25× their previous size and retain Hayes's size.
  Align bullets with each reply's first line and the playback buttons
  with the width of the speech display. Ignore the image corruption
  across the portrait in this capture.
- **Rotation.** Earth and the Moon appeared to spin backwards in StarAI.
  Compare surface feature movement with UQM in navigation and survey,
  check the other rotating bodies and correct confirmed StarAI reversals.
  Surface features on both Earth and the Moon should move left to right,
  as observed by the player in HD scan mode. Apply that same direction
  of rotation about each body's own axis to all campaign planets, moons
  and stars, including outside Sol. Keep their individual tilts. Discuss
  any suspected original UQM bug before changing its behaviour.
  Interpolate planetary rotation every flight tick. Freeze it with the
  campaign clock, including during orbital surveys.
- **Rings.** Project Saturn's banded rings in its equatorial plane,
  with foreshortening, shadows and correct foreground and background
  occlusion. Show them across navigation and survey. Keep the other
  Sol giants visually unringed. Outside Sol, retain rings on red gas
  giants and vary them across a repeatable selection of other giants
  independent of colour. Preserve orbits and contact distances.
- **Exploration timing.** Render at the configured video frame rate and
  interpolate between simulation updates. Keep local flight at 30 Hz,
  HyperSpace at 24 Hz and surface play at 35 Hz. Rendering must not
  change time, movement, hazard rolls or combat physics.

#### New Game and playback

- Offer editable captain and flagship names when starting a new campaign,
  following UQM's naming flow. Carry both through status displays, roster,
  dialogue text, responses and saves. Older checkpoints should retain
  Zelnick and Vindicator without prompting on load.
- Show a blinking caret in both names, the save description and star
  search. Start with the caret visible on focus and after each edit.
  When the whole value is selected, place the caret at its end.
- In cinematics, keep F1 and F10 available by keyboard. Right Arrow
  advances one text cue or slide, including successive text on the
  same image. Keep automatic playback and the existing whole-sequence
  skip. Finishing or skipping the introduction must reach the same
  New Game flow exactly once.
- During speech, Left Arrow seeks to the previous caption and Right
  Arrow to the next. Match the voice to the selected caption. Support
  taps and holding either direction. On release, continue synchronized
  audio and captions from that position. Keep mouse caption advance
  synchronized too.
- Space still skips to the next response menu or transmission end.
  Label the buttons Previous ←, Next → and Skip [spc].
  At responses, open the transcript only by activating History. Preserve
  reply selection and replay, including after skipping speech.
  History keeps Previous, Next and Back in fixed rows even on the first
  and last pages. Scrolling stops at the ends without leaving History.
  Seeking and replay must never select a reply, reopen a committed
  choice or repeat quest effects.
  Require a reply at every choice. Esc cannot abandon a conversation.
  Exiting the campaign or application during dialogue leaves manual
  saves untouched. Load a manual save and replay to the conversation
  if needed. Start the conversation from the beginning when reached.

#### System controls and campaign exit

Reserve Esc, F1 and F10 in Input Keys. Keep Enter assignable. In menus
it confirms only when unassigned, with normal text entry in edit fields.
Keep player A1 and A2 as Select and Back. Esc backs out of menus.
Campaign and shared single-focus menus always show the selection with
a thick yellow outline. Show a thin white hover outline without moving
focus. Left-click focuses a different button or object. On the focused
target it performs A1 immediately, without a double-click timer. Empty
slots show their price on selection. The matching action and diagram
slot represent the same choice. Keep scrapping on its explicit control.
Right-click performs A2 even with a hidden pointer. Keep Pause and
Exit as direct margin shortcuts with press and release on the same
button. Fight keeps independent player selections and Training keeps
its window controls as described in `BATTLE_AND_TRAINING_REVIEW_SPEC.md`.

Keyboard navigation hides the pointer. Deliberate movement reveals it
at the selected control, or its last location without a selection.
While hidden by keyboard use, a left click only reveals the pointer.
Once revealed by movement, the next click works normally. Never move it during
a drag or outside the active window. Keep slider drags, text editing
and direct gameplay controls distinct from menu selection.

Wheel up and down cycle the previous and next choices without activating
them. Hide the pointer when the wheel selects an item. After the new
focus is displayed, the next stationary left click activates it like A1.
Deliberate motion restores pointing. Clear this behavior on a menu change,
keyboard navigation or loss of window focus. Keep paging, zooming and
unit adjustments separate. In flight the wheel pauses and cycles
navigation. Support menus, scan commands, inventory, workshop slots and
previews, dialogue replies and available deployment ships. Scroll pages
in History and multi-page Load Game lists. Preserve text editing, active
scans, speech, surface movement and combat.

Opening Fuel or crew editing by mouse or keyboard highlights only the
active gauge and anchors the hidden pointer there. Highlight Back only
when selected. Enable one unit per wheel notch as soon as the editor
appears, including after building an escort. Ignore wheel events left
in the batch that opened an editor or entered a Roster transfer.
Scroll up to buy or hire and down to sell or dismiss, even on a ten-unit
control. In active Roster transfers, scroll up to send one crew member
to the escort and down to return one, keeping at least one aboard.
Preserve all price and capacity checks. Never trade
while the window is unfocused or outside an active editor or transfer.
Hover alone never enables adjustments.

Ignore clicks against a previous screen's controls until the new layout
is drawn. Continue processing releases. Only chart actions may receive
Star Map focus. On the Star Map the wheel only zooms. Left-click plots
a tentative destination and left-drag pans a zoomed chart without plotting.
Right-click backs out. Opening search or losing focus cancels a drag.
While editing a search, right-click closes the search. Preserve direct
flight, lander and combat input and mandatory dialogue and ship choices.

- Either player's bindings operate human-controlled campaign ships in
  navigation and combat and operate the lander. Keep AI assignments
  and standalone player bindings independent.
- F1 pauses and resumes play. Show Paused on a contrasting grey bevel
  with one black border. Freeze the simulation, music and speech
  together. Retain the separate Game menu for saves and settings.
- F10 requests confirmation with No selected. It exits the active
  campaign to the Campaign menu, ends a standalone match or requests
  application exit in the outer menus. No restores the prior state.
- As in UQM, aborting a campaign battle ends the session. Never restore
  the pre-fight fleet and return to deployment. Manual selection always
  requires a ship choice or a confirmed campaign exit, even if only
  the flagship remains after losses or withdrawals. Use UQM's central
  flagship, flanking escort slots, captain, crew and ship name. Omit
  briefings, warnings and enemy details. Leave checkpoints intact.
- In campaign battles show only the miniature flagship, grid and
  escorts at lower left. Omit the status panel text, date and gauges.
  Retain the enemy fleet grid. Fill it for infinite fleets with
  infinity symbols for both ships and points.
- In active campaign combat Esc orders emergency warp for the ship in
  play, including under AI control, when the encounter permits retreat.
  A surviving escort withdraws from this encounter. Flagship withdrawal
  ends it and costs up to five fuel. Esc has no effect in active melee.

#### Verification

Compare rendered navigation, scan and conversation frames with all
three references at 800×500 with 2× and 1536×960 with 4×. Check text
contrast, button focus and hit areas, escort placement and rotation.
Exercise automatic and stepped cinematics, voiced caption taps, holds
and releases across recording boundaries, custom names, legacy saves
and mid-flight reloads. Record source test results and remaining visual
or audio differences here, including what still needs human verification.

### Local HD installation

The user supplied **UQM 0.7.0 + HD Mod BETA**. The executable version and
startup log identify the mod, and the log reports a September 22, 2013 build.
Use this version's mappings. The later [HD MegaMod](https://uqm-mods.sourceforge.net/Readme)
has compatibility differences. Keep UQM campaign logic as the gameplay
reference and use the HD installation for presentation.

The install root is `work/hd_assets/uqm-hd/Content/` relative to the checkout.
The nested `content/` is the resource root. Keep the installation read-only
and Git-ignored. The [CPU and GPU builds](../PACKAGING.md#campaign-assets)
include the available campaign resources at the same paths under
`_internal` so players can use Campaign without the development checkout.
Keep the plain build lightweight and allow AI builds without local HD
content to continue with a warning.

| Location relative to the install root | What to inspect |
| --- | --- |
| `doc/devel/`, `AUTHORS`, `COPYING`, `license.txt` | Resource formats, dialogue, timing, credits and licence information |
| `content/uqm.rmp`, `content/base/`, `content/base.uqm` | Resource identifiers, loose base files and the base archive |
| `content/addons/hires2x.zip`, `content/addons/hires4x.zip` | Resolution-specific maps, fonts, portraits and cutscene artwork |
| `content/addons/3dovoice.zip`, `content/addons/3domusic.zip` | Speech including the starbase commander, and music |
| `content/addons/3dovideo.zip` | Resource map and metadata only |

Use `uqm_src/sc2/` in the checkout for the original source and base content.
See `src/uqm/fmv.c` and `src/uqm/intro.c` there for presentation playback.
Check attribution and redistribution terms for each add-on separately.
Record the version, mappings and applicable terms alongside the
[project notices](../NOTICE.md) for any content selected for distribution.

### Cutscenes

Use the HD PC sequences. Under the resource root, `base/cutscene/intro/intro.txt`
selects artwork by resolution and synchronizes the slides with `introx.mod`.
The 4× pack includes 1280×800 slides. The script at
`base/cutscene/ending/ending.txt` calls `victory1.txt`, `victory2.txt` and
`final.txt`. Both HD packs contain artwork for the introduction, ending,
credits and ship previews. The optional 3DO map references `intro.duk` and
`victory.duk`. Neither local copy contains those movies. The PC sequences
work independently of that add-on. Verify playback during implementation.

### Campaign state and encounters

Keep one campaign clock and a persistent record of location, explored
systems, planetary resources, fuel, cargo, crew, equipment, escorts, alien
relations, quest flags and scheduled events. Cover HyperSpace, QuasiSpace,
system exploration, landers, trade, alliances, moving fleets and deadlines.
Version saves and verify that loading restores future events as well as
visible state.

The campaign supplies the participating ships, current crew, flagship
configuration, pilot preferences, reinforcement rules, objectives and
escape permissions. StarAI resolves combat. Apply the outcome once,
including destroyed ships, surviving crew, retreat fuel, salvage and quest
transitions. A cancelled encounter or reload must never duplicate a reward
or loss. Losing the flagship in ordinary combat ends the campaign.

Test finite and infinite enemy fleets, forced encounters, damaged opponents,
restricted escape and encounters with no salvage. UQM's `comm.c` skips the
Sa-Matra battle with Cyborg enabled. Keep the finale playable under AI
settings. Verify the shield generators and the flagship's final objective
separately. Offer manual control when a pilot cannot handle the objective.

#### Saving before an encounter

For future encounters in space and at planets or moons, pause at contact
and offer **Game** before the player commits to any encounter that can
lead to combat. This applies even with automatic ship selection. Open
the existing Game menu with **Save Game** selected. Saving is optional
and manual. Saving or backing out of Game returns to the pending encounter.

- When UQM offers a choice, use **Converse**, **Attack!**, **Game** in
  that order, with Converse selected. Let the player save before choosing
  either path.
- When a script can lead to combat but UQM goes straight into dialogue
  or forces battle, still offer Game immediately before the script or
  fight begins. Preserve the script's available actions. Do not add an
  Attack option, a way to evade contact or another pause after a reply.
- Go straight into peaceful visits where combat is impossible. Ordinary
  arrival in orbit needs no extra menu.

Reload at the same decision with the same opposing fleet, location,
clock and quest state. No reply or attack has been chosen. Verify this
for a HyperSpace interception, an in-system fleet and a guarded homeworld.
Check that the player must still answer each required question in a
scripted encounter and that a peaceful visit opens directly.

### First playable sequence

1. Begin in Sol, approach Earth and speak to the starbase commander using
   the HD portraits, original voices and selectable responses.
2. Obtain and deliver radioactives, explore the Moon and report back.
   Check the commander's responses before and after each discovery.
3. Deploy the starting Cruiser against the weakened Original Ilwrath. Fly
   manually, then repeat with a trained pilot. Confirm that victory skips
   the usual salvage tally. In separate runs, lose the Cruiser and continue
   with the flagship, then verify the consequence of losing the flagship.
4. After victory, establish the starbase, recruit crew and change equipment.
   Save and reload before and after battle. Verify the roster, supplies,
   conversation state, clock and next available actions.
5. As an optional route, visit Pluto before meeting Hayes. Find the
   energy signal, survive the ambush and recruit Fwiffo through his
   voiced conversation. Save, reload and deploy his one-crew Eluder
   against the Avenger. Preserve the route that skips Pluto.

Before calling the campaign complete, compare representative quest branches,
timed events and failure conditions against the chosen UQM reference. Check
that a save just before a deadline produces the same event once after reload.
Play through the ending with manual flight and with AI delegation, recording
any required handover. Use source-level tests and playthroughs for routine
verification.

## Open choices

- Redistribution review for third-party HD content and compatibility with external UQM saves.
- Individual escort overrides, mid-battle takeover and accelerated AI combat.
- Optional mouse steering within the normal turn and thrust limits.
- Flagship teaching strategy, automated retreat and a dedicated finale pilot.

## Progress

2026-12-13 — Recorded the proposed scope and verification goals. All phases
remain deferred. No game, content, pilot or training changes were made.

### 2026-12-14. Shared tactics and first five ships

Started the standalone game integration under the name Original. The user
chose Awesome with immediate perception to preserve the UQM reactions.
The new controller draws from its own seeded stream and uses the existing
observation with a viewer-local delay override. Ported the priority of
concerns, pursuit, enticement, avoidance and firing checks. Swept circles
and current gun coordinates approximate UQM's speculative sprite collisions.
Earthling, Orz, Spathi, Utwig and Yehat flew 250 ticks each in source trials.
Original, perception, observation, warp and turn suites passed (69 tests).

### 2026-12-14. Full roster and arena

Ported the remaining 20 callbacks. The arena selects immediate perception
only for an Original controller. A generic method lookup also matched a
test double, so selection now checks the controller type explicitly.
All 423 targeted tests passed on rerun, including real held-shot releases,
transformations, unit and shield decisions, seeded arena play and warp-in.

A source sweep flew Original against Original in all 625 ordered pairings,
240 ticks each, seeds 93000–93624 in catalog order. Player one alternated
full and weak starts by opposing ship, player two started full. All fights
completed. Every pilot requested both abilities somewhere in this sweep.
These short checks exercise the code and do not rank pilot strength.

### 2026-12-14. Battle integration

Both fleet selectors and saved fleets support Original, including when
neural inference is unavailable. The picker explains Awesome's zero delay
and shows a violet availability dot. The battle HUD shows the O robot
until a failure hands control to Coded. Automatic ship selection keeps
the existing scripted matchup table. No Original ranking table was fitted.
Verified the rendered picker and legend, keyboard navigation, saved choices,
fallback and matched live/arena actions on both sides over 100 frames.
Battle, picker, configuration and Original suites passed (244 tests).

### 2026-12-14. Main PPO opponents

The league draws Coded, Original and existing neural pool entries. Each
Original opponent uses the match key and player number for its private
draws. A new life clears ship memory while continuing the random stream.
Original scores use `Ship:original` and the Coded keys are unchanged.
All 65 league tests passed, including sampling with and without pool
entries and identical training trajectories when only Original's delay
varies. Tested a temporary CPU learner with two real simulation workers,
25 temporary neural opponents and 300 short fights of 64 ticks. The draw
gave 114 Coded, 26 Original and 160 neural opponents. The policy updated
on 19,054 decisions. Learning gains remain unmeasured.
Full source suite passed (2,012 tests).

### 2026-12-14. Cooldown and movement verification

StarAI decrements action timers before trying the pilot's controls. Original
now treats one remaining tick as ready for this frame. Utwig's shield field
measures a paid cycle and keeps its separate check. Added regression tests
for an Earthling launch, a Syreen call and an Orz marine launch. Predicted
rotations matched the simulator for all 25 ships over six right turns and
six left turns each, including taps, held turns and changes of direction.

Flew each saved User-Trained pilot and each Coded pilot against Original
for one deployment capped at 240 frames. Used seeds 94000–94024, alternating
full and weak starts against the opponent three places ahead in catalog
order. All 50 completed with finite harm scores. Loaded the existing weights
read-only. These short deployments check compatibility only.

Repeated the 625 ordered Original matchups after the cooldown fix. All
completed and all 25 pilots requested both abilities. In 100 short rounds
through the battle AI manager, Original flew both sides against Coded
and User-Trained. The expected badges stayed in place for all 6,000
frames without fallback. Full source suite passed (2,014 tests).

### 2026-12-14. Scripted opponent mix

Increased Original's fraction of scripted training fights from 20% to
30% after playtesting. All 65 league tests passed, including seeded
draws with and without pool versions and the Coded fallback for
exploiters.

Two temporary CPU training batches each flew 300 Kohr-Ah fights of
32 ticks. Without a pool the learner met 202 Coded and 98 Original
opponents. With one temporary entry per ship it met 103 Coded, 45
Original and 152 neural opponents. Both policy updates completed.
This checks the training path only. The saved pilots and schedule were
untouched.

### 2026-12-15. Campaign preparation

Confirmed the local HD version, archive layout and PC cutscene resources
by inspecting files and archive entries. Recorded the scope, original bug
review policy and precautions for live training. No campaign code or
playback tests yet. Start with step 1 of the [next milestone](#next-milestone).

### 2026-12-15. HD BETA inventory (step 1)

- Compared all 11,442 loose base files to the 11,442 files in `base.uqm`.
  Of 11,440 shared paths, four differ by CRC. Loose `intro.txt` says
  Stardock and 2012 where the archive says Atari and 2013. Loose
  `credits.txt` adds dczanik's alias. Two setup menu PNGs differ and
  each tree has two differently named setup copies. Size and CRC matches
  against StarAI media under `src/` numbered 91 in base, 70 in 4× and
  one in 3DO music (battle.ogg), none in 2× or voice. No matching
  introduction or commander media identified.
- `stderr.txt` loads `uqm.rmp` (1,068 keys), then 3DO music (12 base
  overrides of 13), voice (27/27), video (27/27), then hires4x
  (642/647). The alternative hires2x map overrides 642 of 646. There
  is also a stale-looking `hires2x - Copy.rmp` outside that sequence.
  Add-on members omit the leading `addons/`. All 27 video targets are
  absent. Base `graphics.ipganymedemask` points to a missing ANI,
  distinct from `graphics.ganymedemask`. Left it untouched pending
  review if needed. Neither issue blocks the PC introduction.
- `slides.intro` is a STRTAB. Each #(...) starts a command record,
  including multiline text. FONT2X/4X use player.fon then slides.fon
  (hex codepoint PNGs). ANI2X/4X use title.ani indices 0 and 1 then
  intro.ani indices 0–4, all present. Title 0 is 1280×960 at 4×,
  the others 1280×800, half each dimension at 2×. 4× has an unused
  third title. After the first title MUSIC starts the base 76,202-byte
  `introx.mod` (decoded in memory with pygame-ce). RESYNC anchors SYNC
  at 5, 8, 12, 16, 20, 35 and 41 seconds. See `intro.c` for relative
  waits, fades plus 100 ms, top/bottom traced text and fade colours,
  and `gfx_common.c` for synchronous 31/60 s text transitions.
- `comm.commander.dialogue` combines base commander.txt with
  `addons/3dovoice/commander/` and commander.ts. All 50 referenced
  Oggs exist. The 101 entries have corresponding timing rows, with
  one duration per voiced line before the last. ARE_YOU_SUPPLY_SHIP
  uses commander-003.ogg and seven intervals. Both HD commander.ani
  lists resolve all 84 frames with offsets and use player.fon.
  commander.ct and commander.mod remain in base. Later
  `comm.starbase.dialogue` has a separate text and voice set.
- Local COPYING and license.txt state GPL-2.0-or-later for code and
  CC BY-NC-SA 2.5 for content credited to Toys for Bob or respective
  creators. AUTHORS credits Alex Bennett as commander. HD credits name
  Damon Czanik and Mike Ling for art, Mark McGill-Smith and Jouni
  Airaksinen for new music. Version 2 pack metadata credits Toys for
  Bob for voice and music, Crystal Dynamics for video. No separate
  HD pack licence found. Verify individual HD art, fonts, module,
  recordings and any third-party terms before redistribution. The
  UQM HD distribution clause names that distribution. No media selected
  for StarAI distribution or change to NOTICE.md.

### 2026-12-15. On-demand resources (step 2)

`src/campaign/content.py` prefers loose files, then reads ZIP members
directly, keeping handles only within the campaign content context.
Overlay the named music and voice maps when present, then 4× (2× if
4× absent). Omit the video map to retain PC slides. Verified 1,074
combined keys locally and three isolated fixture tests covering archive
paths, overrides, absent files, incompatible maps and 2× fallback.

### 2026-12-15. Introduction and checkpoint (steps 3–5)

Added Campaign beside Play Game, campaign settings and a Sol checkpoint.
New Game compiles the HD PC script and draws the current frame and bitmap
captions. Both skip and completion return to one initialization site.
Version 1 JSON checkpoints under `STARAI_DATA_DIR/campaign/` use StarAI's
atomic writer. Loading restores the date, ticks, event queue, settings
and starting supplies and escort without invoking the introduction.
`clock.c`, `globdata.c` and `gameev.c` give 17 February 2155, 50 crew,
10 fuel, one lander, one Cruiser and four pending events after the
immediate Slylandro ramp-up. Time remains paused at this checkpoint.

Ten focused source tests passed. Inspected rendered settings, credits
and subtitle frames. A real-time SDL dummy run reached all 32 captions
but the mixer stopped at the module's B07 jump (~138 s). A mixer-clock
trial read a stale position after stop and missed nine captions. Enabled
tracker looping and gated position reads on active playback. The rerun
reached all 32 captions with music active, faded out, saved in Sol and
loaded without replaying. The script spans about 205.3 s plus the final
one-second audio fade. This was a StarAI mixer issue.

### 2026-12-15. Voiced commander and phase 6 verification

From Sol choose **Contact Starbase**. This direct route is temporary
until navigation reaches Earth. `src/campaign/commander.py` follows
`comm/comandr/comandr.c` for the responses available with the initial
supplies, including claiming to be the resupply vessel, asking where
to find radioactives and returning empty-handed. The visit flag
persists. Speech uses the supplied Oggs and cumulative .ts intervals.
The animated portrait uses ANI offsets, blink, mouth, running light
and interference frames. The animation cadence and interference blend
approximate the HD presentation. The ship name is the starting Vindicator.
Settings record pilot and deployment choices for future encounters.

- Source playthroughs used fresh temporary `STARAI_DATA_DIR` values,
  SDL dummy drivers and scripted keyboard and mouse events. Checked
  natural completion, Escape before music, a click during music,
  Settings, missing content, no saves, manual saves, load and Back.
  Rendered every intro cue at both HD resolutions. Inspected representative
  frames and response layouts. Verified decoding and timing coverage for
  the reachable commander lines at both resolutions.
- Played the full timed greeting, asked about the slave planet and
  Mercury, promised to return, saved, reloaded and verified playback
  of the return greeting and farewell. Verified both audio channels
  stopped. Also tested skipping speech and selecting the Vindicator
  branch with keyboard and mouse. No physical speaker or monitor check.
- 114 focused source tests passed across campaign, menu, audio and
  persistence. No builds, packaged tests, simulator sweeps or training
  runs. HD files remained external and read-only.

### 2026-12-15. Isolated campaign launcher

For manual play alongside training, `runCampaign.cmd` calls `runGPU.cmd`
with CUDA hidden and a separate profile at `%TEMP%\StarAI-Campaign`.
It reuses that profile across launches until the temporary folder is
cleared. The environment overrides end when the launcher returns.
Development tests still use fresh temporary directories.

### 2026-12-15. Intro fades and captions

Fixed two StarAI rendering issues. A fade to black now persists across
WAIT and SYNC until fade-in. Previously the League card reappeared for
500 ms and the UQM title for 900 ms. Intro captions now leave space
for both rows' outlines and use a cached circular expansion of the glyph
alpha to cover corners. Commander text keeps its own spacing.

All 16 campaign tests passed. Rendered all 32 captions with 2× and
4× packs at 1536×960 and 1280×960. All 28 line gaps per run were
clear. Compared the “Who vanished” slide with the supplied screenshots.
The reference shows MegaMod 0.8.2. StarAI retains HD BETA's artwork,
typeface and music synchronization. A real-time 4× source run with
isolated data and dummy SDL drivers verified both black intervals and
audio cleanup on skipping at the first story caption.

### 2026-12-15. Start at the UQM title

Omitted the League / Team 6014 studio card from StarAI's opening to
avoid implying that the team produced StarAI. New Game starts the UQM
title fade and music together, 6.3 seconds earlier. Both HD packs retain
all 153 cues from the music start, including the creator credits and
all 32 captions, with unchanged relative timing. All 17 campaign tests
passed. An isolated real-time 4× source check reached the first story
caption and verified the black interval and audio cleanup on skip.

### 2026-12-15. Phase 7 Sol state and reference

Started flight, version 2 saves with version 1 loading, and the campaign
clock. `clock.c` counts 720 ticks per day at the 30 Hz flight cadence in
`solarsys.c`. Dispatch the daily check, monthly Arilou opening and closing,
182-day probe increases and the start of the Kohr-Ah frenzy. Fleet movement
and encounters outside Sol remain for the wider campaign.

Traced `gensol.c`, `orbits.c`, `calc.c`, `plandata.c`, `random2.c` and
`surface.c` for the world data and repeatable deposits. Both HD packs
map all sixteen planetary and lunar surface masks. Use those for globe
projection and the surface, independent of the unused IP mask mapping.
In `comandr.c`, GiveRadios sets RADIOACTIVES_PROVIDED without subtracting
cargo. Preserve this behaviour pending any discussion of a change.

### 2026-12-15. Playable Sol through the lunar report

- New Game and Load Game run `src/campaign/adventure.py`. Arrow keys
  turn and thrust. Click a body or select it with Down and Enter to
  approach. Space stops the ship. Enter Earth's system and approach
  Starbase for Hayes. The pursuing drone plays the Ur-Quan SEND_MESSAGE
  recording once. Backspace leaves orbit or the local system. Esc or
  Menu pauses for Save Game, Settings, Resume and Campaign menu.
- `sol_view.py` and `planet_art.py` use HD masks for rotating globes and
  terrain, including Luna. The chart compresses orbital distances to
  show all nine planets. It uses fixed Sol angles, a separate moon view,
  manual inertia and assisted courses. Scale, contact distances, drone
  pursuit and assisted steering approximate UQM. Sol flight is fuel-free.
  Clock ticks stop in orbit, on the surface, in dialogue and in menus.
- Scan from orbit, then click the map or choose Dispatch lander and use
  the arrows. Confirm with Launch or Enter. Mercury costs 0.74 fuel and
  the Moon costs 0.30. Drive with turn and thrust or click the terrain
  or map. Esc or Return to orbit brings the surviving crew and cargo
  back. A sortie takes up to twelve crew and holds up to fifty units
  within the starting 500-unit bay. Depleted nodes stay depleted even
  on a loss. Save before dispatch or after returning to orbit.
- `commander.py` handles resupply, hints, arrival with radioactives,
  transfer, restored power, the identity and information branches,
  repeat lunar instructions and reporting the base. UQM allows an
  early visit to the Moon. Energy contact displays the supplied report,
  sets both lunar flags and returns the lander. Report to Hayes to
  reach HERE_COMES_ILWRATH. A pending encounter pauses flight and can
  be saved without replaying the report or granting victory.

### 2026-12-15. Phase 7 verification and continuation

139 focused source tests passed across the campaign, menus, audio and
persistence. Coverage includes version 1 migration, flight and drone
state, every Sol destination, saved deadlines, portal recurrence and
probe saturation, keyboard landing and cancellation, partial holds,
loss and replacement, early lunar discovery, Hayes's information
branches and the pending encounter. The lightweight main menu test
caught a new NumPy dependency. Replaced the globe renderer with
Pygame and standard-library texture lookup and reran successfully.

Ran two real-time source playthroughs with fresh temporary
`STARAI_DATA_DIR` profiles, CUDA hidden, dummy SDL drivers and scripted
keyboard and mouse events. Used 4× at 1280×960 and 2× at 800×500
with NumPy hidden on the latter. Skipped the intro, saved and loaded
mid-approach, met the drone and Hayes, scanned and landed on Mercury,
collected uranium, saved and loaded in orbit, delivered it, explored
the Moon and reported back. Both reached the Ilwrath alert with 8.96
fuel, 13 radioactives and both lunar flags. Verified two launch and
return animations, one drone message, one report, a final save and
audio cleanup. The 2× run resumed at tick 719 and rolled to February
18 with the next daily event queued for February 19. Rendered all
sixteen worlds and checked new voice timing, decoding and glyphs in
both packs. Speech was skipped after playback began. No physical
monitor or speaker check, builds, packaged runs or training changes.

**Previous handoff** — Continue [phase 7](#first-playable-sequence) at
`Campaign.ilwrath_pending`. Follow `starbase.c` for Ilwrath dialogue,
the seven-crew Avenger, suppression of salvage and the return to Hayes.
Prepare the starting flagship, Cruiser deployment and loss paths, then
starbase establishment. Keep the current pending save resumable.
The lander uses UQM hazard rates with approximate collisions, movement,
tractor paths and effects. HyperSpace, fleet simulation and later story
events remain unimplemented.
Discuss any proposed original UQM bug fixes before changing behaviour.

**Planned optional Sol route** — Allow players to fly directly to Pluto
and recruit Fwiffo before meeting Hayes. Follow `gensol.c`, `scan.c` and
`comm/spathi/spathic.c` for the energy signal, lander casualties, report,
voiced dialogue and recruitment. Verify that his one-crew Eluder persists
across save and reload and can deploy against the Ilwrath. Keep the
opening playable without visiting Pluto.

### 2026-12-15. Phase 7 encounter integration

The Sol work was already committed at `63790aff`. Version 3 checkpoints
read versions 1 and 2 and map the saved Ilwrath warning to the challenge.
Pluto's energy contact at (20, map height − 8) costs up to eight crew.
Only survivors trigger the report and transmission. Follow the Moon base,
other Spathi and crew questions through the monsters response to unlock
recruitment. Fwiffo occupies a single berth in his Eluder. Hostile answers
lead to combat with that same one-crew ship.

The starting SIS uses the slots in `globdata.c`, with its captain added for
battle only. Its local HD assets and pilot sit outside the 25-ship catalogue.
The live battle loop accepts campaign deployment and orders. Hulls retain
damage between rounds and the campaign receives the result at encounter
end. The Ilwrath Original pilot omits the cloak decision per `ilwrath.c`.
An isolated source fight with Original on both sides reached flagship
victory. The 33 earlier campaign tests passed. Starbase services and broader
verification follow.

### 2026-12-15. Defence of Earth and establishment

- Continue from Hayes's alert with Enter or the on-screen button.
  Esc still opens the campaign menu between stages. Choose an answer
  to the voiced Ilwrath challenge, then deploy a ship. Manual deployment
  shows current crew and resolved pilots. Automatic selection uses the
  first available escort before the flagship. The HUD shows the current
  flight controller. The later system controls revision replaces the
  original cancellation back to deployment with a confirmed session
  exit. Withdrawal becomes available only after establishment, relevant
  in Sol if the player leaves Pluto for later and fights Fwiffo.
- The defence awards no salvage. Surviving escorts keep their crew.
  The SIS counts Zelnick in battle and removes him from the enlisted
  total on return. His death ends play even with surviving escorts.
  Hostile Pluto uses one enemy crew and 225 RU salvage on victory.
  The repeated `what_about_other_spathi` conditional in `spathic.c`
  still gives the first reachable answer, SPATHI_ARE. No original
  behaviour changed to address a suspected UQM bug.
- Victory leads to Hayes's alliance questions. The selected name
  persists. The refit advances 14 days, including daily events, then
  resets the partial day per `MoveGameClockDays`. The separate voiced
  starbase greeting grants 2,500 RU once and clears MOONBASE_ON_SHIP.
  Hayes takes minerals and answers base operations questions. Visit
  Shipyard to hire or dismiss crew, build Cruisers or scrap an escort.
  Outfit starship offers fuel, landers, drives, jets and the initial
  module inventory. Sell and reinstall modules at full value to change
  slots. The configuration determines capacities, combat statistics,
  ion bolt mounts and Sol flight. Save via Menu / Save while docked,
  or depart to continue exploring.

### 2026-12-15. Phase 7 verification and handoff

353 focused source tests passed, including 48 campaign tests. Coverage
includes v1 and v2 migration, encounter cancellation, fatal and surviving
Pluto contacts, recruitment, hostile responses, crew and equipment limits,
deployment, controller fallback, actual Original flagship flight, losses,
simultaneous destruction, salvage, refit events and one-time rewards.

Source playthroughs used fresh temporary `STARAI_DATA_DIR` profiles, hidden
CUDA, dummy SDL and scripted keyboard and mouse events. The battle ran
with fixed 24 Hz steps and accelerated presentation. At 1536×960 with
the 4× pack, visited Pluto before Earth, played WILL_JOIN to completion
in real time and saved and loaded with Fwiffo aboard. Continued through
Mercury, the Moon and Hayes, reloading at the warning, deployment,
victory and refit. Fwiffo won under Original with one crew. Named the
alliance, sold 13 radioactives, hired one crew member and bought a
thruster. Departed on March 4 with 43 enlisted, two escorts and 2,101 RU.

The 2× route without Pluto reached March 3 using the Human Cruiser.
Keyboard input moved the bow gun to spread and the mounts survived
reload. Also checked both packs' new dialogue recordings, timing and
glyphs. Most speech was skipped after playback began. The battle HUD
uses StarAI's normal 1536×960 window. A smaller 800×500 test surface
worked for campaign controls but cropped the fixed-size battle viewport.
No physical monitor or speaker check.

Separate rendered battles verified a User-Trained Cruiser victory using
an isolated copy of the existing Earthling inference files, loss of the
Cruiser followed by an Original flagship victory with seven enlisted
left, and loss of the flagship back to Campaign. Checked withdrawal of
an escort and the five-fuel flagship escape against hostile Fwiffo after
the refit. Withdrawal was immediate in this build. No packaging, training
experiments, broad sweeps or writes to live training data or distribution.

### 2026-12-15. Sol controls and HD presentation

Player feedback on steering, scan visibility and reading speed prompted
a second pass on the opening campaign before expanding beyond Sol.
These controls supersede the earlier flight and survey notes.

- Sol now uses the projected orbits in `gensol.c` and `solarsys.c`, four
  automatic zoom levels and supersampled orbit lines. The HD packs contain
  16 navigation hulls. StarAI rotates the nearest one for each intermediate
  facing. The 64 headings retain the turn period for the installed jets.
  Flight uses the IP velocity scale and zoom adjustments in `ipdisp.c`.
- Turn and thrust manually, click a destination or press Down then Enter.
  Courses and braking use the same turn and thrust cadence as manual flight.
  The ship coasts while turning. If a turn starts too late to avoid an
  exit, assisted flight holds position at the boundary on that axis while
  countering drift. Orbital contact and system transitions reset velocity.
  Backspace leaves a local system or orbit. Space and Esc open the menu
  in flight, following `menu.key`. Use End or Brake to turn and slow down.
  C or Cargo switches between the HD flagship panel and the manifest.
  The HD panel also shows the current equipment and escorts at starbase.
- The PC survey layout uses a central globe and two columns of readings.
  Auto scan sweeps minerals, energy and biology in sequence. Space finishes
  the sweep. Individual scans isolate one layer. Landing and returning to
  orbit retain the discoveries, and the lander map uses all known layers.
  The current display filter lasts for the visit. The checkpoint stores
  the discoveries. Energy signals are white and biological signals green.
- In a transmission, Space skips intervening recordings through to the
  next response menu or the end. An arrow or left click stops playback
  and steps one caption at a time for the rest of that conversation.
  Silent conversations wait for input. Up and Down move between replies.
  Enter or a click answers. Campaign menus also accept UQM's numeric
  keypad controls and Page Up and Page Down page through checkpoints.
- Version 4 stores the fine heading, zoom and braking state. Versions
  1 through 3 still load. Old headings map to every fourth facing.
  Orbit and departure checkpoints follow their body to its new position.
  Other in-flight positions retain their coordinates on the new chart.

184 focused source tests passed, including 56 campaign tests. Simulated
1,400 approaches with varying velocities and equipment and 400 braking
cases. With isolated data and dummy SDL, rendered the 2× and 4× panels,
Sol zoom levels, lunar survey and Hayes conversation. Checked planet
clicks, caption stepping, response selection and audio cleanup. No
physical display, speaker or packaging verification. StarAI's menus,
course buttons, contact radii, thrust limiter and lander presentation
still differ from UQM. Continue checking keyboard and mouse parity as
more campaign screens are ported.

### 2026-12-15. Phase 7 command menus and HD controls

Compared the opening sequence with the local UQM source and both BETA
packs before continuing beyond Sol. These controls update the earlier
playthrough notes. Saves remain at version 4.

- **Navigation.** Following `solarsys.c`, `planets.c`, `menu.c` and
  `menustat.h`, Space, Right Shift, keypad 0 or Esc opens a command
  menu over the paused system. Flight starts on Star Map and orbit on
  Scan. Arrows wrap, Enter, Right Ctrl or keypad Enter selects, and
  clicking a row or the large HD tile selects it. Game opens the existing
  save and settings menu. The later system controls revision assigns F1
  to pause. Navigate returns to flight.
  Star Map previews the local system without advancing time or changing
  the active course until confirmation. Cargo, Roster and Devices show
  current supplies, crews and the recovered lunar base.
- **Orbit and landing.** The scan cycle starts on Auto and continues
  through Dispatch, Minerals, Energy, Biological and Exit scan. As in
  `scan.c`, each pass starts with a clean map. Contacts flash for eight
  scan lines before resolving into the supplied mineral, energy and
  biological symbols. Auto restores the combined map. Individual scans
  retain their tint. Site selection uses all known contacts and the
  pulsing HD cursor. The `lander.c` radar now shows the two rows of six
  crew, launch lights and mineral gauge. Collection and crew losses
  appear over the terrain. The 2× and 4× gauges have different spacing.
- **Conversations.** Added the HD activity slider, left-aligned replies
  and wrapping selection from `comm.c`. During speech, Space still skips
  and arrows or a click step captions. At replies, Left replays the
  current group of recordings and Space shows its paged transcript,
  including skipped lines. Both have clickable controls. Returning
  preserves the selected reply and never repeats quest actions.
- **Earth Starbase.** `workshop.py` follows `shipyard.c`, `starbase.c`
  and `outfit.c`. Choose Fleet to move among the flagship blueprint and
  two rows of six bays. Select a ship to hire with Up or dismiss with
  Down. Select an empty bay to build. In Modules, Up and Down switch
  hardware groups and Left and Right wrap across slots. Either ship
  view accepts clicks. The later starbase revision combines single-item
  sales and installations into one priced action.
  Fuel uses Up and Down for one unit or Page Up and Page Down for a
  ten-unit bar, limited by budget and capacity. Game is available
  from both service menus. Starbase transactions still use the opening
  inventory, crew costs and capacity checks.

**Source verification.** 168 focused tests passed, including 62 campaign
tests. Checked menu pause and course cancellation, individual and Auto
scan layers, skipped and replayed recordings, fuel limits, build and
scrap confirmation, equipment compatibility and scaled slot hits.

Played from initial Sol through departure from the established starbase
at 800×500 with 2× and 1536×960 with 4×. Used fresh temporary
`STARAI_DATA_DIR` profiles, hidden CUDA, dummy SDL drivers and scripted
keyboard and mouse input. Rendered selected flight frames, scan passes,
both lander transitions, surface pickups, reports, replies and the HD
editors. Played the 4× Hayes greeting to completion. The first timed
script sent input at audio stop before the response screen drew.
Waiting for the visible replies verified history, replay and selection.
Most other recordings were skipped. The defence used a seeded,
headless StarAI battle with both pilots on Original.

Both routes sold 13 radioactives, built and crewed a second Cruiser,
traded fuel bars, installed a thruster and moved the bow gun to spread.
Checkpoints restored the crew and equipment. Both departed on March 5
with 1,001 RU, 9 fuel, 50 enlisted and two Cruisers. Separate Pluto
visits in both packs verified the six-response layout, recruitment and
reload with Fwiffo and 42 enlisted. Checked mixer cleanup. No physical
monitor, speaker or packaged verification. Live training and its
distribution remained untouched.

**Remaining differences.** Sol still opens the survey directly on
arrival. StarAI retains course buttons, mouse shortcuts, Backspace
to depart, the gold uranium marker and its own framing and hints.
The chart only covers the current system. The three inventories are
read-only in flight. Landing drift, terrain, hazard collisions, radar
warmup and transit timing remain approximations. Conversations retain
StarAI's caption strip, Esc to leave and approximate portrait animation.
There is no oscilloscope or continuous speech seeking. The hangar lacks
animated doors and power lines, and the blueprint lacks capacity fills.
Scrapping requires confirmation. The roster preserves ships and crew
on reload but empty bay gaps last only for the current shipyard visit.
Moving a module still involves selling and reinstalling at full value.

**Phase 7 handoff** — Phase 7 covers the opening sequence. For phase 8,
resume in Sol or docked via `Campaign.stage`. The next work includes
HyperSpace travel, fleet simulation, later story events, Hayes's history
and mission topics and bulletins. Starbase operations, portraits, combat
geometry and the lander retain approximations. Later flagship hardware,
standalone configuration and training remain deferred. Keep the
[training precautions](#working-alongside-live-training) and discuss
original UQM bugs before changing their behaviour.

### 2026-12-15. Phase 8 HyperSpace and the starmap

The command menu's **Star Map** now opens the galaxy chart, matching
UQM's navigation flow. The phase 7 local chart remains available with
**L** or **Local map** in a system. Local courses still use no fuel
and cannot carry the ship out of a system.

- **Star Map.** Space opens the command menu. Enter chooses Star Map
  in flight. Use arrows or the keypad to move the cursor and pan at
  the edge, or hover and drag with the mouse. Page Up and Page Down,
  keypad plus and minus, the wheel and the zoom buttons step between
  1× and 16× around the cursor. Slash or F6 searches star names.
  Tab cycles matches and Enter ends search. Inspect the name, type,
  coordinates, fuel estimate and range before departure.
- **Autopilot.** Enter, Right Ctrl, keypad Enter or a click plots a
  star or open-space destination. Esc, Space, Right Shift, keypad 0
  or Fly course leaves the chart. Select the current position to
  cancel, or use Clear course. A plotted interstellar course leaves
  orbit, thrusts out of the system and passes intervening planets
  and stars. Turn or thrust manually to take over. In HyperSpace,
  Enter or Right Ctrl also opens the menu. Click a visible star or
  radar contact to preview its course on the chart.
- **Manual flight.** Fly off the outer system view to leave, including
  before establishing the starbase. In HyperSpace, Left and Right turn,
  Up thrusts and releasing thrust slows the ship. Clear the departure
  star before flying back into it. Enter a star to resume interplanetary
  flight. Other systems allow local approaches to numbered planets.
  Returning to Sol restores access to its exploration and services.

**Reference and persistence.** Compared the checkout's `plandata.c`,
`starmap.c`, `planets/pstarmap.c`, `solarsys.c`, `orbits.c`, `hyper.c`,
`units.h`, `ships/sis_ship/sis_ship.c`, `ship.c`, `clock.c`, `menu.key`
and `uqm.key` with the HD BETA maps. The campaign carries all 502
HyperSpace star positions, sizes and colours, named from the supplied
`gamestrings.txt`. The chart uses the HD miscdata stamps. Flight uses
the HyperSpace flagship, animated holes and suns, ambient art and
HyperSpace music. Both packs supply the six sun colours and 59 planet
types. The installation stays read-only.

Retained the reference's original horizontal and vertical speed factors
in `units.h`, including the difference discussed there under #945.
Drive and jet counts affect speed and control timing. The map rounds
straight-line fuel estimates to tenths. Actual consumption follows
`MoveSIS` in hundredths, accumulating absolute movement on both axes
and carrying the fractional remainder when the meter rolls over.
Turning, coasting and the point of star contact can affect the cost.

Interplanetary flight advances one day per 720 frames at 30 Hz.
HyperSpace advances one day per 120 frames at 24 Hz. Rate changes
rescale the remaining day as in `SetGameClockRate`, keeping at least
one tick. The checkpoint continues to count elapsed 720ths. Menus
and the chart pause flight and the calendar. Version 5 records the
course, logical position, velocity, heading, control delays, departure
star, fuel meter and visited systems alongside the existing clock,
events and Sol state. Versions 1–4 load in Sol.

**Source verification.** 73 campaign tests passed, including manual
return, fuel exhaustion, meter rollover, a scheduled event at midnight,
chart controls and an uninterrupted versus reloaded Deneb journey.
Checked all 502 catalog entries and default orbit generation outside Sol.
Used fresh temporary data profiles, hidden CUDA and dummy SDL drivers.
No live training, distribution or packaging work.

At 800×500 with 2× and 1536×960 with 4×, started from a seeded March 5
checkpoint at the established Earth Starbase with three drives and
9.00 fuel. Departed, panned and zoomed with the mouse, plotted Sirius,
saved and loaded in HyperSpace through the campaign menus and compared
the complete arrival state against continuous flight. Approached Sirius I
and reloaded there. Used keyboard search, interrupted autopilot, flew
manually, replotted Alpha Lyrae, entered the system and returned to Sol
with a second interstellar reload. Both runs docked on March 15 at
716/720 with 2.64 fuel, 1,001 RU and lunar discoveries intact.
Rendered selected frames on these accelerated runs. Separate manual
departures from the edge of Sol and returns rendered every flight frame
in the adventure loop at both scales, with frame waits disabled. Checked
music playback and cleanup with dummy audio. No physical display or
speaker verification.

**Remaining differences.** The chart uses StarAI's layout, mouse
hit areas, search matching and route and range overlays. Flight retains
64 headings, floating-point movement, approximate star contact radii
and simplified transitions, radar and background animation. Outside Sol,
systems use default seeded orbits even at special story locations. Moons,
surveys, landings and scripted visits there remain ahead. Daily encounter
events reschedule but do not yet generate fleets, probes or Melnorme
rescue. Running out of fuel in deep space can require an earlier save.
Fleet spheres, QuasiSpace and portal travel remain deferred. Continue
phase 8 with these systems and the outstanding story and starbase work.

### 2026-12-15. Campaign UI playtest results

Implemented the [campaign UI playtest revision](#campaign-ui-playtest-revision)
before adding further Phase 8 content. Compared the three desktop
references with the local UQM source and both HD BETA packs. Navigation,
survey and dialogue share a 4:3 frame and flagship panel. The compact
menus use brighter text, borders, hover and keyboard focus. Removed
persistent control hints while retaining costs, warnings and story clues.
Survey places readings around the globe, with the map below and the
mineral key beside the scan commands.

**Flagship.** Followed `SUPPORT_SHIP_PTS` and `DrawStorageBays` in
`sis.h` and `sis.c`. The 12 escort positions fill from the centre out.
Each installed bay displays 500 units in four steps, filling from the
bottom. The initial revision also displayed totals below the date.
Checked the starting Cruiser, a full roster and three bays at 750/1500
with one full, one half full and one empty. The crew lettering stays
inside the hull artwork's black area.

**Names and playback.** Completing or skipping the introduction opens
one name editor with UQM's 15-byte limit per name. Version 6 saves both
names. Versions 1–5 load Zelnick and Vindicator without prompting.
Custom names appear in the panel, roster, deployment and dialogue text.
Right advances the next intro cue or image. Speech seeking starts the
decoded voice at the caption's sample boundary, including when moving
between recordings in a transmission. Releasing the arrow stops only
the repeats. Replay and history remain available at response menus.

**Initial rotation check.** Compared the projection and texture offsets with
`CreateSphereTiltMap`, `RenderPlanetSphere`, `pl_stuff.c` and
`gensol.c`. Visible features move opposite to the sampling offset.
Corrected StarAI's projection and used UQM's axial tilt parity for the
direction. The checkout's zero tilt for Luna would move its features
left. For Luna only, follow the player's HD observation in both views,
keeping zero tilt and moving features right like Earth. Tracked a
surface marker across all 16 textured Sol bodies and inspected Earth
and Luna at successive rotation steps in both packs. No change to
world data or the UQM checkout.

**Verification.** 176 focused source tests passed, including 81 campaign
tests plus menu, font and audio coverage. Used isolated temporary
profiles, hidden CUDA and dummy SDL video and audio. Visually compared
navigation, survey and conversation with the three references at
800×500 with 2× and 1536×960 with 4×. For the same state the status
pixels matched across all three views at each resolution. Inspected
focus, click targets, wrapping, lander, starbase and chart frames too.

- Let the 4× intro finish automatically. At both scales stepped through
  all 32 text cues, checked whole-intro skip and entered Amin and ORCA.
- Exercised voiced `FUEL_UP0` and `FUEL_UP1` at both scales. Checked
  sample offsets, taps, holds across recordings in both directions,
  continued playback on release, mouse advance, natural completion,
  Space, replay, history, reply selection and audio cleanup.
- Accelerated keyboard and mouse playthroughs at both scales covered
  Mercury's scan and landing, 13 uranium, the drone warning, transfer
  to Hayes, the lunar report and the Ilwrath warning on February 18
  with 8.96 fuel. Checked orbit and encounter reloads. On a separate
  branch, searched for Sirius, zoomed, plotted and reloaded during
  HyperSpace travel. Continuous and resumed arrivals matched in full
  on February 20 with 8.23 fuel.

**Remaining differences.** HD BETA hulls, lunar art and Earth shielding
differ from the MegaMod captures. StarAI keeps brighter labels, bordered
mouse actions and the checkout's scan order. Lighting, rotation speed,
radar, transitions and portrait animation are approximate. Systems
outside Sol initially used static planet stamps. Text wraps differ by pack.
Stepping the intro advances visuals while the module music continues.
Recorded voices are unchanged for custom names. Check physical display
readability, key feel and audible sync on actual hardware. No live
training, distribution or packaging work was performed.

### 2026-12-15. Follow-up playtest

**Navigation.** Previously Down cycled only through celestial bodies,
so Leave and Brake were unreachable in that cycle. Down now pauses
flight and the calendar. Up or Left moves back and Down or Right moves
forward through the visible controls. A1 confirms and A2 resumes the
previous course unchanged. Enter and Esc are secondary. Leave is an
explicit action for exiting a planet's local system. The selection is
temporary and does not change save data. Direct mouse selection and
manual steering remain available. HyperSpace uses the same pause
behaviour for Star Map, Stop, Cargo and Menu.

**Presentation.** Aligned the ship grid and date borders. The storage
gauges are the only mineral indicators on the HUD. Cargo retains exact
totals. Kept landing fuel visible through site selection and removed
the drift tip and flight quest prompts. Recorded the player's preference
against unsolicited tips and instructions in `AGENTS.md`. Aligned reply
bullets with the first line, even for compressed lists, and matched the
playback controls to the outer edges of the oscilloscope.

**Rotation.** The HD playtest called for the same correction throughout
the campaign. Replaced the initial tilt-parity rule and Moon exception
with one direction of rotation about each world's own axis. A tilt past
90° can still produce leftward motion on screen. The navigation and
HyperSpace suns step backwards within their own 32-frame sequences.
The 59 planet types outside Sol each have a single HD portrait. Their
rotating globes use mirrored terrain for the unseen hemisphere, with
the red gas giant's rings held stationary. This is an approximation
until those worlds have full terrain maps. No change to orbital motion,
the UQM checkout or the supplied assets.

**Verification.** 181 focused source tests passed, including 86 campaign
tests. Inspected renders at 800×500 with 2× and 1536×960 with 4× using
isolated profiles and dummy SDL drivers. Checked the shared panel,
wrapped replies, playback controls, landing screen and paused navigation.
At both scales, flew to Jupiter by mouse, paused and cycled through all
options without moving, resumed the course, visited Europa, selected
Leave with A1 and launched on Mercury for 0.74 fuel. Checked A2 with
an active HyperSpace course. Verified changing and repeating frames
for all 16 Sol bodies and 59 other planet types in each pack, plus the
frame ranges of 30 system and 18 HyperSpace sun sequences. Physical
display and input feel remain for playtesting.

### 2026-12-15. Pause, exit and campaign battle cancellation

Followed UQM's `menu.key`, `uqm.key`, `confirm.c`, `gameinp.c`,
`starcon.c` and `pickship.c`. The earlier fleet rollback made it
possible to erase battle losses without leaving play. F10 now asks
“Exit campaign?” with No selected. Either horizontal key toggles
the answer. Yes ends the session at StarAI's Campaign menu without
writing a checkpoint. No keeps the current ship, battle and pause state.
Deployment requires a selection or a confirmed exit when a choice
remains. The flagship enters directly when no escort can deploy.

F1 pauses play, music, speech and scene timers. The shared 4:3 frame
has smaller versions of the battle buttons, with a two-line label
at 800×500 and a single line at 1536×960. The widescreen introduction
has no side margins and accepts the shortcuts by keyboard. Game still
opens saves and settings. A1 selects and A2 backs out of menus. Enter
selects when unassigned and retains its usual role in text fields.

Esc follows `RunAwayAllowed`, `DoRunAway` and `flee_preprocess` in
`battle.c` and `tactrans.c`. The ship loses thrust and weapon control
for 131 simulation ticks and can take damage. An escaped escort keeps
its surviving crew and sits out the rest of the encounter. Flagship
escape costs the lesser of five fuel or the amount aboard. StarAI
uses its own round transition after the UQM colour cycle. The current
campaign covers the starbase prerequisite. The later bomb-carrier
restriction will apply when that story state exists.

**Verification.** 444 focused source tests passed, including 95 campaign
tests. Checked navigation, speech, pause and exit renders with both
HD BETA packs and the battle HUD at 1536×960. Scripted mouse and key
input covered deployment, declining F10 during battle and while paused,
confirmed session exit, the introduction and resuming a voiced line
after opening and dismissing the exit prompt while paused. In separate
human and Original AI Pluto battles both ships withdrew. The flagship
lost four crew during the charge and paid five fuel in each run.
The defence before establishment rejected withdrawal. Checked that
a lethal hit interrupts warp even when the simulation processes
multiple ticks in one frame. Tests used temporary profiles and dummy
SDL drivers. Physical input, display and audible sync remain for
playtesting. Save formats, live training and distribution are unchanged.
No packaging builds ran.

### 2026-12-15. Travel menus and Cargo

The old flight tally stayed enabled behind other screens and allowed
time to pass. Removed that overlay and both duplicate flight buttons.
Cargo now opens the same paused page from the command menu or C.
Navigation selection and menus freeze travel and the background scene.
HyperSpace keeps the radar with destination and fuel cost in the corner.
QuasiSpace travel remains deferred.

The command menu ends in Navigate. Game, Settings and save feedback
stay in the corner, preserving the calling scene and music. This also
applies at the starbase and in its editors. Exit Campaign uses the
existing confirmation. Back returns one level and restores the selection.
Plotting on the Star Map focuses Fly course or Resume for confirmation.
Back discards chart edits, including Clear course. Local map returns to
the chart on cancellation. This supersedes the earlier chart controls.

Split the existing two rows of dialogue padding above and below the
letters so scaling can sample the bottom of glyphs such as g and Q.
The supplied artwork and slide layout are unchanged.

**Verification.** 257 source tests passed, including 101 campaign tests.
With dummy SDL drivers and temporary save folders, checked both HD packs
at 800×500 and 1536×960. Exercised local and HyperSpace menus, saving,
landing-site Game, Cargo dismissal and chart cancellation. Checked
wrapped captions, responses and history with player, commander, Spathi
and Ilwrath fonts. Physical display and audio remain for playtesting.
No packaging builds ran.

### 2026-12-15. Navigation status, chart actions and named saves

The shared status panel now reserves separate space below the date for
RU and Navigating. Only moving ships in active local or HyperSpace
flight show Navigating. This replaces the Paused label during selection.
The lower-right menus have titles. Teal destination cells use two
columns for named bodies and three for numbered planets, with empty
cells left black. Larger sets can add columns to keep the grid to five
rows. System generation is unchanged.

The Star Map shows shortcuts because Tab normally serves as A1 and
arrows initially move the cursor. F6 searches, F7 clears the preview,
L opens the local system view and F8 accepts the preview or resumes
flight or orbit. Esc discards pending changes and returns to the caller.
Assigned player controls take priority. Main keyboard zoom keys work
alongside the keypad, Page Up, Page Down and mouse wheel.

Save Game shows five reusable slots in the corner. Each entry has the
in-game date and a name of up to 20 characters. Selecting a slot opens
the editor. Save or Replace save commits the change atomically. Load
Game lists occupied slots by number before earlier timestamped saves.
The optional description lives outside the version 6 campaign data.

**Verification.** 265 source tests passed, including 109 campaign
tests. Checked destination bounds and keyboard order for all 502
systems, plus layout alone for 12, 15 and 20 numbered destinations.
The current generator has at most nine. Checked both HD packs with
dummy SDL drivers at 800×500 and 1536×960, including the travel display,
chart, local map, selecting planet IX and writing and reading five
named slots in temporary profiles. No packaging builds ran.

### 2026-12-15. Direct navigation, menu layout and save management

Navigate on the Star Map now uses the same label as Commands and
starts flight immediately, including when leaving orbit. F8 selects it.
Back cancels the preview and returns to paused Commands even when
the chart was opened from radar. The separate local map repeated the
destination grid, so browsing the grid now previews the whole system
without changing the course or zoom. Arrow movement follows the grid
and remembers the previous column across Leave, Brake and Back.

Navigate precedes Game. Back replaces Menu during flight. Brake and
Stop have burgundy backgrounds. The corner panels use a common raised
title plate with controls directly beneath it and readings below.

Load Game is available both outside and inside a campaign. Named and
timestamped saves share Load, Delete and Back actions. Deletion and
loading over a running session require confirmation. Loading validates
the selected save before leaving any nested scene. No save migration
is required.

**Verification.** 273 focused source tests passed, including 117
campaign tests. Checked both HD packs using dummy SDL drivers at
800×500 and 1536×960. Exercised chart navigation, cancellation, course
removal, grid movement, save editing, confirmed and cancelled deletion,
and loading from the starbase, outfit and shipyard. Checks used temporary
profiles. No packaging builds ran.

### 2026-12-16. Melee and shared controls

The main menu calls standalone fleet battles Melee to distinguish them
from Campaign. Both modes share the upper-left controls so the training
indicator can stay at the upper right. Cinematics keep the original
slide and caption layout clear. Training messages are still processed
and clicks anywhere on a playing slide still skip the introduction.

**Verification.** Checked all 153 introduction cues at 800×500 and
1536×960 with a simulated training session. The displayed pixels
matched each slide and its captions, and the session was polled for
every frame. Tested keyboard pause, cancelled exit and click-to-skip
in the areas occupied by the controls during gameplay.

### 2026-12-16. Campaign resources in the CPU and GPU builds

Both AI specs use `build_campaign_assets.py` to include the complete
base, voice, music and 2× and 4× packs for current and future scenes.
They retain new and changed loose files, the index, version and
[upstream notices](../NOTICE.md#campaign-content). The unused 3DO video
map, UQM executables and unrelated development files stay out.

**Verification.** All 151 focused source tests passed in each build
environment. Restricting the source loader to the selected files from
the supplied installation gave 153 intro cues at each HD scale. Checked
voiced dialogue, HyperSpace music, flagship assets and all three ending
scripts. The selection includes six loose base files. Live training
continued throughout. No application builds or packaged tests ran.

The map, animation and sound lists referenced 9,512 paths at 4× and
9,352 at 2×. Both checks retained all available files. The supplied
installation lacks `base/planets/ipganymedemask.ani` and
`base/ui/nebula.ani` at both scales. The current campaign uses neither
mapping. The separate `graphics.ganymedemask` and `graphics.nebulae`
resources are present.

### 2026-12-16. Navigation and text entry playtest

The destination grid now includes the requested cancel icon. Cancel
preserves inertia. Down makes Resume autopilot available while browsing
an active course. Local approaches retain focus on the current body.
Interstellar courses focus Resume autopilot, including during departure.

Flying straight ahead could cost extra campaign time. The pilot now
compares straight flight, coasting and turns toward all four exits using
the installed equipment and current zoom. It uses spare coasting time
to face the next star. On leaving a moon system it plans again from the
planet's position. The route uses existing checkpoint data.

The three name fields show the selected text with a blinking caret
before any typing. The save field has a black interior. Star search
shares the same blink timing.

**Verification.** 257 focused source tests passed. Checked the controls
and text fields with dummy SDL drivers at 800×500 and 1536×960 using
temporary profiles. On a course to Sirius, leaving Sol from the starting
position took 97 flight ticks compared with 765 holding the initial
heading. Departures from the Earth and Jupiter views also took fewer
ticks. Reloading during the turn preserved the flight and calendar.

### 2026-12-16. Course clearing and cancel icon

Clear replaces Clear course and Confirm clear. The shorter label fits
beside F7 at the standard button size. A course is easy to plot again,
so clearing it now takes effect immediately. The local cancel icon uses
a smaller, muted red circle to reduce contrast against teal. The full
destination cell remains clickable.

### 2026-12-16. Starbase actions and flagship deployment

The Build, Install and Sell buttons now complete single-item trades
at the displayed price. These transactions are fully refundable.
Scrapping still requires confirmation because a unique escort such as
Fwiffo may be irreplaceable. The deployment screen now skips the ship
picker when the last escort is lost or withdraws.

**Verification.** All 129 campaign source tests passed. Checked the
map, local cancel button and starbase actions with temporary profiles
and dummy SDL drivers at 800×500 and 1536×960.

### 2026-12-16. Campaign controls, inventory and battle presentation

The player's request to choose even a lone flagship supersedes the
earlier direct deployment rule. Manual selection uses the local HD
armada picker. Automatic selection keeps its existing preference for
escorts. Scripted conversations lead directly to the next scene.
Removed the added encounter briefings and quest announcements. Keep
the original reports and “Two weeks later”.

Cargo now jettisons the whole selected stack, as requested. The
selection sound matches UQM's menu sound. Devices uses the icon and
two-line name layout from `devices.c`. Moon Base is the only device
in the current story. Roster uses the same escort positions as the
ship display. Crew transfers preserve the total and cost no RU.

The date uses the visible lettering for alignment. The darker ship
grid and outlined escorts also appear in the lower-left battle inset
without the rest of the status panel. Smaller campaign surfaces fit
both fleet panels and the arena. Human flight accepts both key sets.
The pause plate and dialogue buttons use the revised presentation.
Auto scan fills the map one pass at a time, including skipped passes.
The lander fires directional bolts and has surface descent and ascent
animations with a moving shadow and HD sound cues.

**Verification.** 361 focused source tests passed. Checked both HD
packs at 800×500 and 1536×960 with temporary profiles and dummy SDL
drivers. Exercised all 13 picker targets, flagship-only selection,
both sets of controls in flagship and Cruiser battles, skipped scans,
disposal, transfers, lander firing and both transitions. Verified the
infinite tally and full grid with a simulated fleet. Both playable
Sol fights have finite enemies. Sound playback was exercised without
physical speakers. No packaging work or save format changes.

### 2026-12-16. Navigation, survey and playback playtest

The player reported that a stationary flagship could advance time
without showing Navigating. The indicator now follows active flight.
Down replaces the local autopilot hint with Choose Target in the status
row. The course ends at the target ring, which clears the starbase
and disappears outside Navigation. Brake precedes Leave.

Planetary rotation uses the campaign clock so paused views and scans
keep the same longitude. Interpolation between adjacent texture columns
keeps the existing two-day turn smooth even on small moons. Survey
sweeps and the landing cursor still animate independently.

Keypresses and clicks dismiss one sweep without changing focus or
activating another control. The new scan order keeps the channels
together. Removed scan summaries, the crew and cargo return message,
and the Game and Fire buttons from the landing controls. Each transit
sound starts with the first animation. Mineral outlines and larger
white pickup labels improve contrast against terrain. History opens
only on a click, so pressing Space again after a skip leaves replies
visible. Updated the playback labels and the shared pause border.

**Verification.** 271 focused source tests passed. Checked rendered
frames with the local 2× and 4× packs at 800×500 and 1536×960 using
temporary profiles and dummy SDL drivers. Earth and the Moon each
produced 40 distinct images in 40 consecutive flight ticks at both
scales. Tests checked sound order and both effects played through the
dummy mixer. Physical audio timing remains unverified.

### 2026-12-16. Campaign controls, fuel and required replies

Kept Game in flight and at the main Starbase. Shipyard now opens on the
fleet. Removed duplicate controls, routine transaction messages and
Outfit statistics. Opening Outfit used to change the fuel balance by
rounding it to whole units. Balances now retain and display hundredths,
including through whole-unit trades. Course estimates still show tenths.

Surface steering uses the keyboard. Removed duplicate pickup and cargo
text and restored Dispatch after cancellation or a successful return.
Manual flight no longer highlights or activates a stale destination.
Star search confirmation plots a pending course and departure readings
stay in the navigation panel.

Esc could bypass required replies. Players can skip speech but must
choose an answer. Exiting leaves manual saves intact. Replaying from a
save starts the encounter again without carrying over partial choices.

**Verification.** 279 focused source tests passed. Checked the interface
with the 2× and 4× packs using dummy SDL drivers. Tested F10 and window
close during dialogue with a temporary profile. The manual save stayed
byte-for-byte unchanged and replay reached the first question again.

### 2026-12-16. Pre-combat saves for future encounters

Specification only. Checked the local UQM source under `uqm_src/sc2/src/uqm/`.
`comm.c` calls `InitEncounter` when the initial `BATTLE_SEGUE` flag is set.
`encount.c` offers Converse, Attack! and Game. `gameopt.c` selects Save Game
first. `save.c` preserves space encounters and records the state needed
to recreate a homeworld encounter on load.

Planetary visits use the same decision. The defended Ilwrath homeworld
normally offers the menu, while the Slylandro homeworld opens dialogue
directly (see `planets/generate/genilw.c`, `gensly.c` and the corresponding
scripts under `comm/`). UQM also goes straight to dialogue with Fwiffo
on Pluto and the Ilwrath at Earth Starbase. The requested save opportunity
extends UQM's rule to future scripted contacts that can lead to combat.

### 2026-12-16. Campaign display, Sol and Starbase playtest

The shared date and RU row leaves a full line for the flight state.
Navigating and Autopilot fade twice per second while time passes.
The navigation grid and actions share a font size. Course lines draw
above the bodies they cross. Campaign shortcuts use a separate colour
on the right, and Back has its own colour.

Ilwrath punctuation had been changing the scale of entire captions.
The speaker's font now sets the scale. Fwiffo's captions grew by 25%
and Hayes kept his previous size. Replies use white selection on
uninterrupted blue. Verified that Replay stays within the speech since
the last committed reply.

Compared Sol with the checkout's `gensol.c` and MegaMod 0.8.2 Extended.
Charon was the only missing natural moon. Corrected the four giant
world IDs used for orbit music. Pluto now has its own system view.
The installed packs lack a dedicated Charon map, so the HD Selenic
portrait supplies its terrain with the far hemisphere mirrored. The
survey, lander and five Charon Dust deposits use the same map.

Lunar vehicles and minerals disappear after one hit. Campaign save
version 7 records destroyed vehicles and reads versions 1–6. Existing
Pluto orbit and encounter saves resume inside the new system view.
The lunar and Pluto reports use the HD lander font and a timed green
readout across the viewport.

Earth Starbase groups all five actions on the station scene. Outfit
shows the two selectable hull views and live performance readings.
Shipyard shows the crew blueprint and twelve bays. The workshops use
the installed HD art with mouse and keyboard selection and priced
actions in the right panel.

**Verification.** 304 focused source tests passed with an isolated
profile and dummy SDL drivers. Rendered all 17 Sol worlds, both crew
reports, the station and both workshops at 800×500 and 1536×960.
Checked the six-digit RU balance, caption widths, report playback and
the centres of the equipment and bay targets with both HD packs.
Checked the 2,344 generated planet destinations across the 501 other
systems and rendered all 59 planet types in both packs. Systems beyond
Sol still use default orbits without moon views or surveys.

### 2026-12-17. Campaign timing, hazards and ringed giants

Exploration now shares battle's fixed-step scheduler. Local navigation,
HyperSpace and the lander retain 30, 24 and 35 updates per second.
The configured video rate controls presentation, with interpolation of
positions, turns and planetary rotation. Rendering leaves the saved
clock, fuel and random streams untouched. Held roster transfers use
Shipyard's 400 ms delay and 80 ms repeat interval. Right-aligned the
shared RU balance. The automatic Hayes transition replaces the earlier
Continue stop at the player's request. Existing checkpoints after the
14-day advance proceed to the first greeting without advancing again.

Compared against `lander.c`. Matched the hazard placement ranges, lava
spread, strike timing and injury rolls. The HD lava animation spans the
checkout's 12 active ticks. Contact uses the current HD frame, heading
and hotspots, including the transparent end of each quake. Hazards
continue during transit without injuring crew. Added the six-frame
damage flash, injury sound priority and final explosion. Lunar vehicles
use [MegaMod 0.8.2's destruction effect](https://github.com/JHGuitarFreak/UQM-MegaMod/blob/0.8.2/src/uqm/planets/lander.c#L787-L903)
with the installed HD explosion frames and sounds.

Saturn's rings use its 27° tilt and a chosen 20° viewing elevation.
The C through A rings span 1.24 to 2.27 equatorial radii, following
[NASA's ring data](https://nssdc.gsfc.nasa.gov/planetary/factsheet/satringfact.html).
Outside Sol, a separate seed retains all 62 ringed red giants and
selects another 78 of the remaining 470 giants. Width, colour, bands
and orientation vary by world. Seven HD cloud portraits required
correction for their original viewing angles. Gamma Piscium VIII's
purple portrait already had a 15° slope. Sampling along the cloud
bands before projection keeps the clouds and rings on the same axis.
The unseen hemispheres still use mirrored artwork.

**Verification.** Checked all five video settings and both HD packs
in source. Rendered Saturn in navigation and survey, compared Gamma
Piscium VIII at three longitudes, and checked the automatic transition,
lunar explosion, transparent quakes, Venus landing and lander loss.
Verified both priority sounds on a saturated dummy SDL mixer.

### 2026-12-17. Outfit and Shipyard purchase previews

Replaced immediate single-item purchases with UQM's preview and
confirmation sequence at the player's request. The first A1 on an
empty slot shows the HD artwork and price. The second commits. A2
returns to the same slot. Diagram clicks open the same previews.
Equipment sales still take one A1 and scrapping still needs confirmation.

Outfit now has a temporary five-row price list, larger equipment
pictures, separate click targets for adjacent slots and fuel bars
that fill from the bow after the reserve. Fuel and crew editing
highlight the active readings. Shipyard uses the HD door sprites
and the eight-colour power-line cycle from `hangar.ct`.

**Verification.** 379 campaign, menu, fleet and UI source tests passed.
Scripted key, wheel and mouse events at 800×500 and 1536×960 covered
repeat suppression, preview cancellation, installation, sale, fuel,
construction, crew changes and scrapping. Inspected both HD packs,
checked the slot and button hit areas and compared frames during
door opening and closing. Used dummy SDL and temporary profiles.

### 2026-12-18. Starbase controls and campaign readability

Changed the RU field to dark amber to distinguish it from the grey
panelling. Raised the report blips from 12% to 16%. The in-game Settings
menu now shows each label and value in one row.

Outfit crops the two HD packs at display time so the illustrations can
fill the panel without enlarging the printed captions. Equipment names
and prices use the game font. The five-row list scrolls and accepts L
when free. Replaced the whole-unit limit at full and empty tanks to
allow exact top-offs and sales of remaining fuel. At 20 RU per unit,
filling from 59.32 to 60.00 costs 14 RU.

Restored the Crew entry point and schematic focus from `shipyard.c`
to keep the ship details on the diagram. Only an empty bay opens a
ship preview. Added ten-person changes with individual berth pricing
and kept explicit confirmation for SCRAP so held input cannot sell a
ship. Removed the redundant dismissal sentence.

**Verification.** 429 source tests passed across campaign, menus,
input, audio, fleet and UI. Reviewed 2× and 4× previews and exercised
keyboard, wheel and mouse input with dummy SDL at 800×500 and 1536×960.
Checked fuel rounding, crew price changes, L rebinding, purchase
cancellation, construction and holding a dismissal key at SCRAP.

### 2026-12-18. Persistent escort bays and stable Outfit controls

Each escort now records its bay so re-entering Crew & Ships, scrapping
another escort or losing one in battle leaves the other ships in place.
Old saves lack bay positions and use the previous consecutive layout
on first load. The battle picker uses the hangar layout. The flagship
grid, Roster and battle HUD use the same bay numbers with the existing
centre-out placement. Left and Right in Roster can reach the nearest
escort across a gap.

Replaced the taller sale button to keep its hit area fixed when an
item is installed. The preview, list and sale buttons share a font size.
Sale text has a common narrower width to fit the refund on the same
line. Landers, thrusters and turning jets use the extra space above
the illustration so the lower edge meets the button.

**Verification.** 436 source tests passed. Checked legacy saves, gaps,
recruitment, battle losses, Roster transfers and the picker. Reviewed
both HD packs at 800×500 and 1536×960 and exercised the workshop
controls with scripted keyboard, mouse and wheel events.

### 2026-12-18. Ion Bolt Gun illustration

The original HD picture cuts through the base of the gun. Restored
the missing lower edge with a generated edit of the 4× illustration.
The purchase and sale views each cache a fitted copy on pure black
so the whole silhouette stays visible without a band at the edge.

**Verification.** 195 campaign tests passed. Reviewed the purchase
and sale views with both HD packs. The gun fills about 95% of the
height in each view and the outer pixels are black on all four sides.
Also previewed the red plasma cell and atomic symbol in both fuel
menus at 2× and 4×.

### 2026-12-18. Atomic fuel

Replaced the original fuel picture with the red atom in both Outfit
and fuel trading. Its black background blends into the panel at either
height. Saved the [plasma cell](art/plasma-cell.png) as an alternate
outside the game assets. Its preview used the crop `(0, 60, 1536, 904)`.

**Verification.** 196 campaign tests passed. Both fuel illustrations
matched the selected preview pixel for pixel with the 2× and 4× HD
packs. Checked that all four edges of each picture are black.

### 2026-12-18. Outfit artwork and Back

Changed the Outfit return action to Back and removed its illustration
to match Shipyard. The original Modules artwork includes the bottom
of the green outline. Expanded both HD crops to recover it and left
five pixels of black clearance above the buttons on the campaign canvas.

Revised the fuel atom so each orbit wraps in front of and behind the
nucleus. The three axes in the generated artwork are within about
1.5° of their target orientations. Both fuel panels use the same sprite.

**Verification.** 198 campaign tests passed. Checked Fuel, fuel trading,
Modules and Back at 800×500 and 1536×960 with the 2× and 4× HD packs.
Verified that selecting Back by mouse or keyboard returns to Starbase.

### 2026-12-18. Mouse purchases, Back and fuel orbits

A second click on the same empty slot buys or builds the item in the
preview. Selecting another slot still costs nothing. Selling and
scrapping require the priced action or keyboard A1. Right-click now
acts as Back in the workshops and ordinary menus. The Star Map keeps
right-drag for panning. Active flight, lander and battle controls are
unchanged.

Reduced the red nucleus and left black space around it in both fuel
views. The three continuous orange-red orbits no longer change colour
or direction where they crossed the larger sphere.

**Verification.** 448 source tests passed across campaign, menus,
input, fleet, audio and UI. Scripted mouse events at 800×500 and
1536×960 covered buying a lander and a selected module, switching
ship bays, building, cancelling SCRAP and backing through nested
menus. Checked the nucleus stays separate from the rings at both
panel heights.

### 2026-12-18. Outfit fuel button

Gave the clickable fuel reading a raised dark red face in Outfit.
The border turns white on hover and pulses gold during fuel trades.
The button keeps its original click area. Its visible face ends above
the first escort row. Other screens keep the plain status reading.

**Verification.** 205 campaign tests passed. Checked the idle, hovered
and active button with one and twelve escorts at 800×500 and 1536×960.
Compared the escort area and the Shipyard panel with the original
status display and verified that a top-off updates 59.32 to 60.00.

### 2026-12-18. Equipment sales and mouse input

The earlier diagram safeguard blocked every equipment sale. A click on
the highlighted slot now follows A1, so a newly installed part can be
removed with the next click. The first click on a different occupied
slot still selects it and shows the refund. Sales retain the keyboard
capacity checks. Ship scrapping remains an explicit action.

Kept rapid selection and confirmation on the schematic, but stopped
clicks on a previous price from trading a different item before redraw.
Stable controls such as Buy 1 can accept multiple clicks in a frame.
Moved Scrap above the crew controls so repeating Dismiss 10 cannot
sell a ship. The Star Map tracks the button that started a drag and
cancels the drag when search opens. Right-click or Esc closes search.

**Verification.** 487 source tests passed. With dummy SDL at 800×500
and 1536×960, compared mouse and A1 purchases and refunds across all
45 equipment slots and 99 diagram targets per scale, covering 406
round trips in total. Checked all 12 escort bays, the flagship, rapid
and mixed input, blocked sales, crew dismissal, scrap cancellation,
Star Map panning and search.

### 2026-12-18. Shared keyboard and mouse focus

Campaign and shared menus now keep one selection across input devices.
Hover leaves the selection in place. The first click on a different
control focuses it so the player can check a price, crew count or
dialogue response before acting. A click on the selection performs
the same action as A1. The diagram and its priced action share focus.
Right-click backs out like A2 wherever Back is available.

Keyboard navigation hides the pointer. Four pixels of movement reveal
it at the current selection, with the native position as the fallback.
A hidden left click only reveals the pointer. Movement that already
revealed it leaves the next click available. The two-player setup,
training and combat screens retain their own input behavior.

The wheel only zooms the Star Map in the campaign. Left-drag pans a
zoomed chart and right-click backs out. Roster transfer buttons keep
both directions available by mouse. Module rows stay in place when
clicked so the next click still points to the same part.

**Verification.** 583 source tests passed. Scripted SDL checks at
800×500 and 1536×960 covered pointer placement, jitter, reveal-only
clicks, immediate activation after movement and Back while hidden.
Compared 406 purchase and refund sequences with A1 across all 45
equipment slots and checked all 12 escort bays and the flagship at
both resolutions. These checks used the dummy video driver.

### 2026-12-25. Campaign wheel controls and stationary buttons

Restored wheel navigation to reduce repeated clicks while keeping
confirmation explicit. Fuel and crew controls support deliberate
single-unit adjustments. Shipyard stops at the pending SCRAP decision.
Empty inventory pages select Back. Reserved navigation, radar, history
and save positions and separated opposite workshop actions. The Star
Map rejects stale menu clicks that could break subsequent key navigation.

**Verification.** 227 campaign tests and 132 related menu and input
tests passed. Scripted checks with dummy SDL and the installed 2×
and 4× artwork at 800×500 and 1536×960 covered navigation, radar,
fuel, equipment trades and crew adjustments through SCRAP, recovery
and explicit sale.

### 2026-12-25. Workshop artwork and immediate wheel adjustments

Restored the shared Buy and Sell position and reserved the selector
space to keep module artwork stationary and close the gap above Back.
Two rows of fuel trades keep the atomic symbol at its original size.
The Shipyard hire rate fills the space reserved to prevent accidental
dismissals. Both editors start with focus on the active gauge.
Fuel and crew editors now accept the wheel on entry, just like the
arrow keys. Discarding wheel input in the opening batch prevents menu
scrolling from trading fuel or changing crew before the workshop or
Roster transfer controls appear.

**Verification.** 231 campaign tests and 132 related menu and input
tests passed. Scripted SDL checks at 800×500 with 2× artwork and
1536×960 with 4× artwork found identical picture pixels on entering
Fuel and installing all eight equipment types. Checked fuel buttons,
gauge focus, queued input, Roster transfers, pending SCRAP and recovery
at both sizes.

### 2026-12-25. Campaign menus, save actions and wheel selection

Campaign takes initial focus above Super Melee. Both load menus keep
the chosen save in its original row and put Load and Delete above the
stationary Back button. The explicit Load action now replaces the
additional in-game confirmation to reduce repeated clicks. Loading
still validates the save before replacing the session. Deletion still
defaults to No. Numbered saves and older timestamped saves use aligned
fields without changing the files.

Outfit sizes the equipment controls for the widest refund so installation
keeps the lettering consistent. Wheel navigation hides the pointer so a
stationary click can activate the displayed selection even when the old
pointer location was over another control. Keyboard use retains the
reveal-only click. Paging, zoom and unit adjustments keep their own input.

**Verification.** 561 source tests passed. Checked both load layouts,
save columns and equipment lettering using dummy SDL and the installed
2× and 4× packs at 800×500 and 1536×960. Checked 390 workshop hit targets
across those sizes and exercised wheel selection, purchase, sale, direct
loading and Back with temporary profiles.
