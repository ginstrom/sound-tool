# Recipes

How the tool reads them, step by step, is at the top of [`recipe.py`](../src/sound_tool/recipe.py).

TOML, one cue per file. Top level: `variants` (count), `seed`, `group`, optional `max_ms`. `[[layer]]` entries are mixed after their offsets; `[post]` runs on the mix. Per variant `k`, the interpreter seeds numpy's generator from `(seed, k)`, so variant `k` is fixed.

- **Variation:** any numeric field may be `[lo, hi]` (uniform per variant). `pick = [ids…]` chooses a source per variant from a deterministic shuffle of the list, without repeats until the list is used up. `chance = 0.5` includes the layer in a variant with that probability.
- **Layer fields:** `source` or `pick` or `synth`; `gain` (dB), `offset` (ms), `pitch` (semitones, by resampling, so it changes length), `start`/`length` (ms, trims the source), `reverse`, `fade_in`/`fade_out` (ms), `envelope` (points `[[ms, dB], …]`, linear in dB between points), `filter` (a list, below), `saturate` (drive dB).
- **Synthesis** (`synth = { kind = …, … }`): `sine|triangle|saw|square` (`hz`, `hz_end`, `curve` `lin|exp`); `noise` (`color` `white|pink|brown`); `fm` (`carrier_hz`, `ratio`, `index`, `index_end`); `crackle` (`density` clicks a second, `click_ms`); `impulse` (a single click). Each needs `length`.
- **Filters:** `highpass`, `lowpass`, `bandpass` (`hz`, `q`), with optional `hz_end` to sweep over the layer; `peak` (`hz`, `gain_db`, `q`); `lowshelf`, `highshelf` (`hz`, `gain_db`).
- **Post chain:** `compress` (`threshold_db`, `ratio`, `attack_ms`, `release_ms`), `saturate`, `reverb` (`impulse`, `wet_db`, `predelay_ms`, by convolution), `delay` (`ms`, `feedback`, `wet_db`), `limit` (`ceiling_db`), `trim` (`threshold_db`, `keep_tail_ms`), `fade_out` (`ms`). Loudness normalisation to the group target is always last.
- Anything the player decides, such as volume, pitch jitter or how many may sound at once, belongs in your program and not in a recipe.

## Examples

**A weapon impact** (`sfx/battle/hit.slash.toml`):

```toml
# A blade biting home: a flesh cut, a bright edge, weight, a small room.
variants = 6
seed = 11
group = "impact"
max_ms = 500

[[layer]]                          # the body of the hit
pick = ["rpg_knife_slice_1", "rpg_knife_slice_2", "fs_flesh_hit_3", "oga_hit_flesh_7"]
pitch = [-2.0, 1.0]
filter = [{ type = "highpass", hz = 120 }]

[[layer]]                          # the edge
source = "kenney_impact_metal_light_2"
gain = [-12, -8]
pitch = [0.0, 3.0]
filter = [{ type = "highpass", hz = 2500 }]
fade_out = 60

[[layer]]                          # weight
synth = { kind = "sine", hz = 90, hz_end = 45, curve = "exp", length = 70 }
envelope = [[0, 0], [5, 0], [70, -60]]
gain = -9

[post]
chain = [
  { type = "compress", threshold_db = -16, ratio = 3, attack_ms = 1, release_ms = 50 },
  { type = "reverb", impulse = "small_room", wet_db = -18, predelay_ms = 6 },
  { type = "trim", threshold_db = -55, keep_tail_ms = 40 },
  { type = "fade_out", ms = 25 },
]
```

**A spell impact mostly synthesised** (`sfx/battle/impact.fireball.toml`):

```toml
# Fireball: sub boom, a noise burst opening up, a fire whoosh, a crackling tail.
variants = 3
seed = 23
group = "impact"
max_ms = 1800

[[layer]]                          # sub boom
synth = { kind = "sine", hz = 70, hz_end = 28, curve = "exp", length = 500 }
envelope = [[0, -3], [10, 0], [500, -60]]
saturate = 4

[[layer]]                          # the blast
synth = { kind = "noise", color = "brown", length = 700 }
filter = [{ type = "lowpass", hz = 300, hz_end = 6000, q = 0.7 }]
envelope = [[0, -40], [15, 0], [120, -6], [700, -60]]
gain = [-4, -1]

[[layer]]                          # the flame
pick = ["fs_fire_whoosh_1", "fs_fire_whoosh_2", "fs_fire_whoosh_4"]
offset = [20, 60]
pitch = [-3.0, 0.0]
gain = -6

[[layer]]                          # embers
synth = { kind = "crackle", density = [35, 60], click_ms = 2, length = 900 }
offset = 250
filter = [{ type = "bandpass", hz = 3000, q = 0.8 }]
envelope = [[0, -20], [100, -8], [900, -60]]
gain = -14

[post]
chain = [
  { type = "compress", threshold_db = -14, ratio = 4, attack_ms = 2, release_ms = 120 },
  { type = "reverb", impulse = "open_air", wet_db = -14, predelay_ms = 12 },
  { type = "limit", ceiling_db = -1.5 },
  { type = "trim", threshold_db = -60, keep_tail_ms = 80 },
]
```

**A UI tick from synthesis alone** (`sfx/ui/click.toml`):

```toml
# A dry wooden tick: a click through a resonant band, a little noise and a low thump.
variants = 4
seed = 3
group = "ui"
max_ms = 90

[[layer]]
synth = { kind = "impulse", length = 40 }
filter = [{ type = "bandpass", hz = [1200, 3600], q = 6 }]
envelope = [[0, 0], [30, -48]]

[[layer]]
synth = { kind = "noise", length = 20 }
filter = [{ type = "highpass", hz = [2000, 6000] }]
envelope = [[0, 0], [20, -50]]
gain = [-12, -4]

[[layer]]
synth = { kind = "sine", hz = [140, 260], hz_end = 110, length = 25 }
filter = [{ type = "highpass", hz = 90 }]
envelope = [[0, -6], [25, -60]]
gain = -12
```

**Impulses** (`small_room`, `stone_hall`, `open_air`) are made by the tool (`sound impulse build`) as exponentially decaying filtered noise from a short recipe in `impulses/<name>.toml`, committed as FLAC, licence `own`.

Tool conventions a recipe relies on: `trim`'s `threshold_db` is below the
mix's peak and it never cuts the start; `reverb` scales its impulse to unit
energy, so `wet_db` is the tail's level against the dry sound; a synth
sweep's `curve` defaults to `exp`; `q` defaults to 0.707.
