# Sphere-Style 7.1 Audio Simulator

A personal audio-processing pipeline inspired by a simple yet bittersweet motivation: not being able to make it to Metallica's concert at the Las Vegas Sphere in person.

Curious about how to recreate some of that immersive concert experience at home, I started experimenting with spatial audio processing on my home theater system (a soundbar, a subwoofer, and two rear surround speakers). The goal is to explore how audio processing and spatial positioning can bring a sense of the Sphere's immersive sound into a home theater environment.

> **This is an approximation, not a reproduction of the Sphere.** The Sphere's measured impulse responses and its Holoplot wave-field system are not public. The reverb here is synthesized, and the output is standard 7.1 with no height channels.

The project currently has two versions, each exploring a different approach with its own strengths and limitations.

## The two versions

### Version 1: Whole-mix spatial processing (`sphere_sim.py`)

The stereo mix is treated as a single source. It is encoded into first-order Ambisonics, passed through a synthesized large-dome reverb, and decoded to 7.1.

- **Acoustic perspective:** The original stereo mix influences the perceived listening position. Official mixes are close-miked, so it can feel as though you are sitting right next to the drum kit. That is exciting and punchy, but it does not reflect the perspective of a large spherical venue. Because the whole mix is processed as one source, individual instruments cannot be moved farther away.
- **Current effect:** Guitars and vocals can be heard echoing and reflecting off distant surfaces across a vast dome.
- **No height channels:** Currently tailored to standard surround layouts, without dedicated overhead (Atmos) height channels. (Tested using Metallica's "One" and Tool's "Jambi".)
- **`spk_viz`(https://github.com/sharonHS127/spk_viz) integration:** For those without a full 7.1 home theater at hand, the companion project `spk_viz` can import the original stereo track or the 7.1 output of `sphere_sim` and render a top-down animated preview of how the audio is distributed across the speakers.

### Version 2: Source separation and object-based rendering (`separate_stems.py` + `sphere_objects.py`)

Meta's [Demucs](https://github.com/facebookresearch/demucs) is used to split a song into stems (vocals, drums, bass, other). Each stem becomes a *sound object* with its own azimuth and distance, so the drums can be placed far away while the vocals stay closer. Distance automatically drives direct-sound level, high-frequency roll-off, transient softening, stereo width, early reflections, and the dry/reverb balance. All objects share the same dome reverb.

- **Demucs integration:** The separation works well enough to position instruments independently. The drum stem in particular is clear and punchy.
- **Current challenge:** The low-end of the bass stem sounds somewhat muddy and diffused, even before any spatial processing.
- **Other known separation issues** (these come from the model, not from the rendering):
  - Intro sound effects and a little vocal bleed can end up in the "other" stem; non-musical sounds (for example a helicopter intro) can end up in the drum stem.
  - The 4-stem model cannot separate two guitars. If a clean and a distorted guitar play together, the distorted one may sound less distinct, and the two cannot be adjusted separately.
  - Reverb that is baked into the original mix is distributed across stems, so a stem pushed far away can carry odd tails or leftovers from other instruments.
- **Still no height channels:** Stems carry no height information. Height would have to be assigned manually by the user, which is not implemented yet.

## Requirements

- Python 3.10 or newer
- ffmpeg (including ffprobe)
- numpy and scipy
- Demucs (only for `separate_stems.py`)

```bash
# macOS
brew install ffmpeg

python3 -m venv ~/demucs_env
source ~/demucs_env/bin/activate
pip install numpy scipy
pip install demucs    # only needed for stem separation; models download on first run
```

Activate the environment (`source ~/demucs_env/bin/activate`) in every new terminal window.

> **Linux on arm64** (for example an Ubuntu VM on Apple silicon): `pip install demucs` currently has to compile `sphn` from source and tends to fail. On macOS, prebuilt wheels are available and nothing needs to be compiled, so I recommend running separation directly on macOS.

## Recommended workflow

### Step 0: Check your setup (once)

```bash
python sphere_sim.py --selftest                  # decoder localization check
python sphere_sim.py --channel-test ch_test.wav  # 7.1 channel check file
```

Play `ch_test.wav` in VLC. The channel order is **FL FR FC LFE BL BR SL SR**, and channel *N* beeps *N* times. Make sure every channel comes out of the right speaker before continuing.

Playback tips:

- Turn off any surround processing in your audio system (for example Sony's Immersive AE), otherwise your spatial processing gets processed a second time.
- Set the system output to 7.1 (macOS: *Audio MIDI Setup* → 8 ch).
- Use **VLC** or **IINA**. Apple's Music app and QuickTime handle 8-channel files poorly.
- Audacity splits an 8-channel file into 8 mono tracks. It is useful for *inspecting* channels, but not for listening to the surround effect.

### Path A: process a whole song directly (fastest)

```bash
python sphere_sim.py song.mp3 output.flac
```

### Path B: separate first, then place each stem

```bash
# 1) Separate (do this once; it is slow, so try a short song first)
python separate_stems.py song.mp3

# 2) Edit song_stems/song.json: change azimuth / distance of each stem

# 3) Render (repeat as often as you like; no need to separate again)
python sphere_objects.py song_stems/song.json song_stems/out.flac
```

When separation finishes, the last line printed is the render command, ready to copy.

---

## Command reference

### `sphere_sim.py`

```
python sphere_sim.py INPUT OUTPUT [options]
python sphere_sim.py --channel-test OUT.wav
python sphere_sim.py --selftest
```

- **INPUT:** any video or audio file ffmpeg can read (mp4, mkv, mov, mp3, wav, flac, m4a, ...). Mono is duplicated to stereo.
- **OUTPUT:** `.flac` or `.wav` (audio only), or `.mkv` (video copied as-is + 7.1 audio). **`.mp4` is not supported.**
  - `.mkv` output **requires an input that has video**. With an audio-only input, processing runs to the end and then fails with a cryptic ffmpeg error (`Failed to set value '0:v:0'`). Use `.flac` or `.wav` for audio files.
  - **The output folder must already exist** (this script does not create it).

| Option | Default | Description |
|---|---|---|
| `--rt60 SECONDS` | 1.6 | Mid-frequency reverb time; larger is more spacious |
| `--predelay MS` | 40 | Reverb pre-delay |
| `--wet-db DB` | -9 | Reverb level relative to the dry signal |
| `--gain-db DB` | 0 | Overall gain |
| `--stereo-angle DEG` | 30 | Azimuth at which the stereo L/R channels are placed; 45-60 gives a wider sound field |
| `--lfe-gain X` | 0.5 | LFE channel gain (linear multiplier) |
| `--lfe-cutoff HZ` | 100 | LFE low-pass frequency |
| `--audio-codec` | flac | `flac`, `pcm_s24le`, or `pcm_s16le`. **Only affects `.mkv` output** |
| `--keep-original` | off | In `.mkv` output, also keep the original audio as a second track for A/B comparison |
| `--channel-test OUT.wav` | | Write the 7.1 channel check file and exit |
| `--selftest` | | Print the decoder localization error and exit |

Examples:

```bash
python sphere_sim.py concert.mp4 concert_7.1.mkv --keep-original
python sphere_sim.py song.wav song_7.1.wav --rt60 2.2 --wet-db -6 --stereo-angle 45
```

Notes:

- `.wav` output is always 24-bit; `.flac` output is lossless FLAC.
- If the peak exceeds -1 dBFS, the overall gain is lowered automatically to avoid clipping. It never boosts the level.
- While processing, an uncompressed 8-channel temporary file (about 92 MB per minute) is written to the output folder and deleted when done.

### `separate_stems.py`

```
python separate_stems.py INPUT [options]
```

- **INPUT:** a song or video (it only needs an audio stream).
- **Output** (by default in `<name>_stems/`, created automatically):
  - `stems/*.wav`: the separated stems (32-bit float, unclipped)
  - `<name>.json`: the config file for `sphere_objects.py`

| Option | Default | Description |
|---|---|---|
| `-o`, `--out FOLDER` | `<name>_stems` | Output folder |
| `-m`, `--model NAME` | `htdemucs` | `htdemucs` (4 stems), `htdemucs_ft` (4 stems, slower), `htdemucs_6s` (6 stems, adds guitar and piano) |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, or `mps` |
| `--shifts N` | 1 | Number of random shifts; higher is slightly better but slower |
| `--demucs-args "..."` | empty | Extra arguments passed to Demucs, e.g. `"--segment 7"` when memory is short |
| `--redo` | off | Separate again even if stems already exist in the folder |
| `--keep-work` | off | Keep intermediate files (`_work/`) |

Examples:

```bash
python separate_stems.py song.mp3
python separate_stems.py song.mp3 -o song_ft -m htdemucs_ft --shifts 3
python separate_stems.py concert.mp4 -m htdemucs_6s
python separate_stems.py song.mp3 --device cpu --demucs-args "--segment 7"
```

Behavior:

- **If stems already exist, separation is skipped.** To compare models, use `-o` to pick another folder, or add `--redo`.
- **Your edited config is never overwritten.** If `<name>.json` already exists, the new one is saved as `<name>_2.json`.
- It prints each stem's level and how far the sum of all stems is from the original (useful for spotting a stem that went missing). Stems below -60 dBFS are marked `"mute": true` in the config.
- If the input is a video, the config records the video's **absolute path**, so you can render straight to `.mkv` later.
- Default placement (azimuth in degrees, left is positive / distance in meters / width in degrees):

| Stem | Azimuth | Distance | Width |
|---|---|---|---|
| vocals | 0 | 15 | 20 |
| drums | 0 | 40 | 50 |
| bass | 15 | 30 | 0 |
| guitar | -30 | 25 | 40 |
| piano | 30 | 25 | 50 |
| other | -20 | 25 | 60 |

### `sphere_objects.py`

```
python sphere_objects.py CONFIG.json OUTPUT [options]
python sphere_objects.py --demo FOLDER
python sphere_objects.py --example-config EXAMPLE.json
```

`sphere_objects.py` imports the decoder, reverb, and output code from `sphere_sim.py`, so **both files must be in the same folder**.

- **OUTPUT:** `.flac`, `.wav`, or `.mkv`. **The output folder is created automatically** (unlike `sphere_sim.py`).
- `.mkv` output needs a video: pass `--video ORIGINAL`, or set `"video": "..."` at the top level of the config (a relative path is resolved against the folder you run the command from, so an absolute path is safer).

| Option | Default | Description |
|---|---|---|
| `--video FILE` | | Original video to use for `.mkv` output |
| `--audio-codec` | flac | `flac`, `pcm_s24le`, or `pcm_s16le`. **Only affects `.mkv` output** |
| `--demo FOLDER` | | Generate three synthetic stems plus a config, and render to `FOLDER/demo_7.1.flac`. **Running it again overwrites `demo.json`, resetting any distances you edited** |
| `--example-config FILE` | | Write an example config and exit (you must supply the wav files it refers to) |

#### Config format (JSON)

```json
{
  "room":  { "rt60": 1.6, "predelay_ms": 30, "wet_db": -9 },
  "world": { "reference_distance": 5, "rolloff": 0.6 },
  "video": "/absolute/path/concert.mp4",
  "objects": [
    { "name": "vocals", "file": "stems/vocals.wav", "azimuth": 0, "distance": 15, "width": 20 },
    { "name": "drums",  "file": "stems/drums.wav",  "azimuth": 0, "distance": 40, "width": 50 }
  ]
}
```

- Every block only needs the fields you want to change; everything else uses defaults. **A misspelled field prints a warning** (it is not an error, so watch for warnings).
- Relative paths in `objects[].file` are resolved against the **folder containing the config file**.
- JSON requires straight double quotes `"`, and no trailing comma after the last item.

**`room`** (reverb shared by all objects)

| Field | Default | Description |
|---|---|---|
| `rt60` | 1.6 | Mid-frequency reverb time (seconds) |
| `predelay_ms` | 30 | Reverb pre-delay |
| `wet_db` | -9 | Reverb level |

**`world`**

| Field | Default | Description |
|---|---|---|
| `reference_distance` | 5 | Meters. At this distance the direct sound is not attenuated or filtered |
| `rolloff` | 0.6 | Direct-sound attenuation exponent (1.0 = physical -6 dB per doubling of distance) |
| `air_absorption` | 1.0 | High-frequency loss strength; 0 disables it |
| `time_of_flight_scale` | 0.0 | Time-of-flight delay scale; 0 = off. Fully physical (1.0) delays a source at 40 m by about 100 ms, which can make it sound late |
| `speed_of_sound` | 343 | Meters per second |
| `er_level_db` | -12 | Early-reflection level relative to the reverb (too high sounds metallic) |
| `lfe_gain` | 0.5 | LFE gain (linear multiplier) |
| `lfe_cutoff` | 100 | LFE low-pass (Hz) |
| `master_gain_db` | 0 | Overall gain |

**`objects[]`** (one entry per sound object)

| Field | Default | Description |
|---|---|---|
| `file` | required | Audio file (anything ffmpeg can read; mono is duplicated to stereo) |
| `name` | file name | Display name |
| `azimuth` | 0 | Azimuth in degrees. 0 = straight ahead, **left is positive** |
| `distance` | `reference_distance` | Distance in meters (minimum 0.5); automatically converted into the effects below |
| `width` | 30 | Stereo width (degrees) at the reference distance; 0 = mono. Narrows automatically with distance |
| `gain_db` | 0 | Level adjustment |
| `send_db` | 0 | Adjustment of how much this object is sent to the reverb |
| `er_db` | 0 | Adjustment of this object's early reflections |
| `transient_soften` | auto | 0-1, attack softening; derived from distance if omitted |
| `lowpass_hz` | auto | High-frequency low-pass; derived from distance if omitted |
| `predelay_ms` | 0 | Extra reverb pre-delay for this object |
| `mute` | false | Silence this object |
| `solo` | false | Only play this object (if any object has `solo`, all others are silent) |

What happens automatically as `distance` increases: the direct sound gets quieter (relative to the reference distance; very close sources get up to about +7 dB), the high end is low-passed (roughly between 2 and 20 kHz), attacks get softer (up to 0.7), the stereo image narrows, early reflections arrive closer to the direct sound, and the reverb makes up a larger share of the sound. The direct sound is only delayed if `time_of_flight_scale` is above 0.

Example tweak for a muddy or quiet bass:

```json
{ "name": "bass", "file": "stems/bass.wav", "azimuth": 15, "distance": 10,
  "transient_soften": 0, "lowpass_hz": 20000, "gain_db": 6 }
```

---

## Output formats

| Extension | Content | Notes |
|---|---|---|
| `.flac` | 8-channel 7.1, lossless | Recommended; roughly half to two-thirds the size of wav |
| `.wav` | 8-channel 7.1, 24-bit | About 69 MB per minute; Apple's Music app and QuickTime may not play it |
| `.mkv` | Video + 7.1 audio | Keep the default `flac` audio: in my tests, `pcm_s24le` inside mkv reports the channel layout as `unknown`, so a player may use the wrong channel order |

Channel order is always **FL FR FC LFE BL BR SL SR**. FL/FR are at ±30°, SL/SR at ±90°, and BL/BR at ±150°. These are approximations built into the code; if your speaker placement differs a lot, edit `SPK_AZ` in `sphere_sim.py`.

## Known limitations

- **No height channels.** 7.1 has no overhead channels, and the height (Z) component of the first-order Ambisonics is discarded when decoding. Sending height to a soundbar would also need either more than 8 PCM channels or Dolby Atmos encoding, neither of which is implemented or verified here.
- **The reverb is synthesized**, not the Sphere's measured impulse response.
- **First-order Ambisonics is fairly diffuse.** The measured maximum localization error is about 7 degrees; the result feels enveloping rather than pin-point.
- **Source separation is imperfect** (see Version 2 above).
- **Not yet implemented:** time-range selection per stem (using only part of a stem), left/right channel selection (for example treating the left and right channels of a stem as two objects), bass high-pass / harmonic enhancement, and height channels. For now these have to be done by trimming or splitting stems in an audio editor.
- **Offline only.** Everything is rendered offline, not in real time.
- Audio-only input cannot be written to `.mkv` by `sphere_sim.py` (see above).

## Quick sanity check

Try these with a short song (30-60 seconds) and a short video:

```bash
python sphere_sim.py --selftest
# -> max azimuth error 7.4 degrees; loudness variation 1.19 dB

python sphere_sim.py --channel-test ch_test.wav
# -> play it in VLC: channel N beeps N times

python sphere_sim.py song.wav a.flac
python sphere_sim.py clip.mp4 b.mkv --keep-original
# -> ffprobe shows 8 channels / 7.1; b.mkv has video + 7.1 + the original audio track

python sphere_objects.py --demo demo_dir
python sphere_objects.py demo_dir/demo.json demo_dir/out.wav
python sphere_objects.py demo_dir/demo.json out_dir/out.mkv --video clip.mp4
# -> out_dir is created automatically

python separate_stems.py song.mp3
python sphere_objects.py song_stems/song.json song_stems/out.flac
```

---

Please feel free to try it out, play around with it, and let me know your thoughts! Fingers crossed I'll be able to make it to the concert next year. Thank you! :)
