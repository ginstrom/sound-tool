# sound-tool

A command-line tool (`sound`) that turns text into finished sound effects and
recorded voices for a game or an app. It's built to be driven by a coding agent
as much as by a person.

You keep recipes, lines and the record of where every source came from in your
project, as text. The tool renders them, matches their loudness, checks them
and writes files that are ready to ship. A diff shows what changed, and nothing
is generated while your program runs.

It began inside [Yomi](https://github.com/ginstrom/yomi), and
[Office Species](https://github.com/ginstrom/office-species) uses it too. It's
the sound half of a pair with [sprite-tool](https://github.com/ginstrom/sprite-tool).

## What it won't do

- **Use a source you can't redistribute.** `source add` takes CC0 or your own
  work and refuses anything else. A recipe that names an unregistered or altered
  file doesn't render.
- **Clone a real person.** Voices are designed from a written description.
- Make music, or play anything back.

## Install

It needs [uv](https://docs.astral.sh/uv/) and `ffmpeg`. Pin a commit or a tag:

```sh
uvx --from "git+https://github.com/ginstrom/sound-tool@<commit>" sound sfx check
uvx --from "sound-tool[tts] @ git+https://github.com/ginstrom/sound-tool@<commit>" sound voice render
```

`sfx audition --spectrogram` needs the `spectrogram` extra, asked for the same way as `tts`.

Effects build anywhere. Making voices takes an Apple silicon Mac and several
gigabytes of models, which download on first use. That's a developer's problem
only, because the finished files play anywhere.

## Commands

Run them from your repository. The tool looks for the nearest `audio/` with an
`audio.toml`, or takes `--root`.

| Command | What it does |
|---|---|
| `sound source add <file> --id … --collection … --licence … --author … --url …` | Trim, convert and register a source |
| `sound source remove <id>` | Remove one that no recipe uses |
| `sound impulse build` | Render the reverb impulses |
| `sound sfx audition <cue> …` | Render a cue to listen to, with its measurements |
| `sound sfx build` | Render what changed, check it, write the banks and manifest |
| `sound sfx check` | Fail if a built file is stale, altered or over budget |
| `sound voice bakeoff` | Render a blind listening test from `bakeoff.toml` |
| `sound voice design <voice>` | Make emotion clips to choose from |
| `sound voice render [--language ja]` | Record the lines that changed |
| `sound voice check` | Fail if `voices.toml` names other models than this version loads |

A mistake prints one line that names the file or cue, and exits 1.

## Project files

Everything is relative to `audio/`:

| File | What's in it |
|---|---|
| `audio.toml` | Sample rate, banks, loudness targets, size budgets, encoding, paths |
| `sfx/<bank>/<name>.toml` | One [recipe](docs/recipes.md) for each cue |
| `sources.toml` | Where every source came from. Written by the tool |
| `voices.toml` | Each voice's engine, pinned model, language and reference clips |
| `bakeoff.toml` | What a listening test compares. The format is at the top of [`bakeoff.py`](src/sound_tool/bakeoff.py) |

Unless `audio.toml` says otherwise, finished files go in `../public/assets/`, as
Opus and MP3. A project that records several languages can give each its own
folder:

```toml
formats = ["opus"]

[paths]
sfx = "../assets/sfx"
voice = "../src/locales/{language}/voice"
voice_manifest = "../src/locales/{language}/voice/manifest.json"
voice_jobs = "voice.{language}.jobs.json"
```

Your project writes the job file, because only it knows where its lines live.
[`render.py`](src/sound_tool/render.py) reads it, and
[Yomi's exporter](https://github.com/ginstrom/yomi/blob/main/scripts/narration.ts)
is a working example.

## Voices and languages

Give a voice a `language` in `voices.toml`. It's English if you don't. An engine
that can't speak the language says so before it loads anything.

| Engine | Languages | How it gets its voice | Model licence |
|---|---|---|---|
| `chatterbox` | English | Clones the clip for the line's emotion | MIT |
| `chatterbox_turbo` | English | Clones one clip. Reads tags such as `[sigh]` | MIT |
| `chatterbox_multilingual` | 23, Japanese included | Clones the clip for the line's emotion | MIT |
| `qwen3_clone` | 10, Japanese included | Clones a clip, given what the clip says | Apache-2.0 |
| `qwen3_custom` | 10, Japanese included | A built-in speaker, told how to say it | Apache-2.0 |
| `qwen3_design` | 10, Japanese included | From a written description. Used to make the clips | Apache-2.0 |

Models are pinned to a commit in
[`models.py`](src/sound_tool/tts/models.py), with the date their licence was read.

For Japanese, give a line `spoken` text in kana when its reading matters. The
engines guess at kanji, and a test can't hear a wrong guess. Someone fluent has
to listen.

## Development

```sh
uv run pytest -n 4
```

The tests use no models and no network. If one says the golden samples changed,
decide whether you meant it. If you did, raise `RENDERER_VERSION`, which tells
every project to render its sounds again.

## Licence

[MIT](LICENSE). The `tts` extra installs pykakasi, which is GPL-3.0. It reads
kanji while a line is being recorded and isn't part of the recording.
