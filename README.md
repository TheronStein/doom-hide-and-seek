# Doom Hide and Seek

**Seeker AI and navigation for a Zandronum multiplayer mod**

[Hide and Seek](https://hns.chaoscore.org) · [Theron Steinbrecher](https://theronstein.com)

A hider slips through a door and climbs onto a ledge. Which seeker should follow? Which teammate should watch the exit? In Hide and Seek, the answer depends on what the team saw, which gates are open this round and how each class can move.

This repository contains the bot, navigation and zone systems from the Doom mod. Python prepares movement and search data from level geometry. Action Code Script (ACS) runs the decision loop inside Zandronum, using the generated tables to select routes and steer each bot.

## Run a reproducible check

With **Python 3.11 or newer**, run this from the repository root. The test uses only the standard library. It creates a temporary room with four walls and a player start, builds navigation and search tables, and checks the result against an independent geometry pass.

```sh
python3 -IB tests/test_navigation.py -v
```

| Check | Expected result on the synthetic fixture |
| --- | --- |
| Navigation graph | 96 reachable cells in four regions on a 768 × 512 floor |
| Route replay | All 3,000 seeded start and goal pairs arrive, with no loops or missing links |
| Coverage | No uncovered areas reported on the test floor |
| Zone rules | The pen takes precedence over its enclosing zone. Conflicting gate tags and overlapping or reserved spawn IDs are rejected. |

The fixture checks data generation and route lookup. It does not simulate a live round or establish coverage on production maps.

### Compile the game scripts

For an additional integration check, install **Zandronum ACC** and its matching ACS headers. The project targets Zandronum 3.2.1. Pass the path to the directory containing `zcommon.acs` if it is outside the compiler's `share/acc` directory.

```sh
python3 -IB tests/compile_acs.py
# With a custom compiler installation
python3 -IB tests/compile_acs.py --acc /path/to/acc --include /path/to/headers
```

The check compiles the zone script, a generated map navigation library, the map index and the seeker AI. All generated data and object files stay in a temporary directory. Neither check starts the engine or requires a game installation.

## From a map to a decision

1. **Measure where a player fits.** [Geometry](tools/nav_map.py) reads Universal Doom Map Format (UDMF) data, including slopes, solid 3D floors and moving surfaces. [Link analysis](tools/nav_links.py) identifies positions from which a bot can use a switch or cross a trigger.
2. **Precompute movement.** [The navigation builder](tools/nav-build.py) groups reachable cells into regions and computes the directions to follow within and between them. [The ACS walker](maps/lib/navwalk.acs) checks the current gate and mover state as it steers the player body.
3. **Divide the search.** [The search builder](tools/seek-build.py) reads the navigation arrays back into Python. It groups search spots into places and areas so teammates can spread out. [The coverage checker](tools/nav-coverage.py) uses a separate geometry implementation to find reachable floor the builder missed.
4. **Control the round.** [The zone validator](tools/zone_table.py) checks a TOML description of pens, gates, spawn points and borders. [The round script](maps/lib/zones.acs) opens neighboring zones according to team size. A small example table lives in [the tests](tests/test_navigation.py).

## Inside the seeker loop

Start with [`BP_Think` and `sk_seeker`](bots/SEEKER.acs). Each game tick, the current decision produces the buttons a bot holds. The behavior is split by responsibility.

| Question | Where to look |
| --- | --- |
| What did the team see or hear? | [Perception](bots/seek-sense.acs) combines sight checks, sound events, reaction delays and shared target memory. The [default settings](bots/CVARINFO.txt) allow four seconds of tracking after a sighting. |
| Where should a seeker look next? | [Search](bots/seek-search.acs) records visits and assigns places to check. [Team roles](bots/seek-role.acs) let a Scouter flush a hider out while a Tactician covers a narrow exit. |
| Can this class reach the ledge? | [Ability selection](bots/seek-ability.acs), [high ground](bots/seek-high.acs) and [grappling](bots/seek-grapple.acs) handle destinations beyond ordinary walking routes. |
| What happens during pursuit? | [Pursuit and combat](bots/seek-fight.acs) handle aiming and movement. [Test hooks](bots/seek-test.acs) expose decisions for controlled trials. |

## Scope

This is a source snapshot of the gameplay systems above. The full mod also requires the engine, base game, player classes, bot roster and puppet script, and level and media packs. Those dependencies and the original release pipeline are outside this repository. References to specific levels, packaging steps or internal design notes in the source describe integration with the full project.

The public checks use synthetic inputs only. No commercial maps, artwork, audio, compiled game files or player records are bundled.
