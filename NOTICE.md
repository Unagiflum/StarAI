# Licensing

StarAI is a ship-battle game with trained AI pilots. Its ships are ported
from The Ur-Quan Masters (UQM), the open-source release of Star Control II.
Its parts are under three licences.

## Code: GPL-2.0-or-later

Copyright (C) 2026 the StarAI contributors (see the commit history).

The code, tests, tools, specs and the trained Default pilots are free
software: you can redistribute them and/or modify them under the terms of the
GNU General Public License as published by the Free Software Foundation,
either version 2 of the License, or (at your option) any later version. See
[LICENSE](LICENSE).

The ships' behaviour is ported from UQM's code, Copyright (C) 1992, 2002 Toys
for Bob, Inc., which is under the same licence.

This program is distributed in the hope that it will be entertaining, but
WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more
details.

## Game content: CC BY-NC-SA 2.5

The sprites, sounds and music under `src/` (`.png`, `.wav`, `.mp3` and `.ogg`
files) come from UQM. They are Copyright (C) 1992, 1993, 2002 Toys for Bob,
Inc. or their respective creators, and are used under the Creative Commons
Attribution-NonCommercial-ShareAlike 2.5 licence. See
[LICENSES/CC-BY-NC-SA-2.5.txt](LICENSES/CC-BY-NC-SA-2.5.txt) or
<https://creativecommons.org/licenses/by-nc-sa/2.5/>. Some are renamed or
adapted, and those changes are shared under the same licence.

## Fonts

The DejaVu Sans Mono fonts in `src/Fonts` are under the Bitstream Vera and
DejaVu terms in [src/Fonts/LICENSE.txt](src/Fonts/LICENSE.txt).

The bitmap fonts in `src/Fonts/StarCon` and `src/Fonts/Tiny` are UQM's
battle fonts, one `.png` per character, and are game content under
CC BY-NC-SA 2.5 as above. So are the captains' names listed under "uqm"
in `src/Objects/Ships/captain_names.json`, taken from UQM's ship strings;
the names under "StarAI" were written for StarAI in their style and are
shared under the same licence. Any names under "user" are the user's own
additions.

## UQM source

`uqm_src` points to a commit of <https://github.com/juj/sc2-uqm>, which is
under the terms of its own `sc2/COPYING`.
