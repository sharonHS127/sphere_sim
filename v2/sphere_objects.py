#!/usr/bin/env python3
"""
sphere_objects.py - Object-based rendering: each instrument/vocal has its own azimuth and distance; outputs 7.1

How it differs from sphere_sim.py:
    sphere_sim.py      treats the whole stereo mix as a single source
    sphere_objects.py  takes multiple audio files (stems); each one is a "sound object"
                       with its own azimuth, distance and width. Distance affects all of:
                         direct-sound level, time-of-flight delay, high-frequency loss (low-pass),
                         early reflections (gap after the direct sound), reverb send (dry/wet ratio),
                         transient softening, and stereo width
                       All objects share one dome reverb; only their send levels differ.

Pipeline:
    stems --ffmpeg--> each object processed separately (streamed in chunks, low memory use)
          --> first-order Ambisonics encoding (direct sound + early reflections)
          --> shared dome reverb (diffuse field, one convolution)
          --> decode to 7.1 (same decoder as sphere_sim.py)
          --> .wav / .flac / .mkv (use --video for video output)

Usage:
    python sphere_objects.py config.json out.flac
    python sphere_objects.py config.json out.mkv --video original.mp4
    python sphere_objects.py --demo demo_dir          # generate synthetic demo stems and render them
    python sphere_objects.py --example-config ex.json # write an example config file

Requirements: in the same folder as sphere_sim.py; Python 3, numpy, scipy, ffmpeg
Coordinates: azimuth 0 = straight ahead, counterclockwise positive (left is positive); distance in meters
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy import signal

try:
    from sphere_sim import (SR, CH_ORDER, MAINS, CHUNK, make_decoder, make_dome_irs,
                            Convolver, encode_foa, read_exact, merge)
except ImportError:
    sys.exit("Error: sphere_sim.py not found; put both files in the same folder.")

# ----------------------------------------------------------------------------
# Defaults
# ----------------------------------------------------------------------------
DEFAULT_ROOM = {"rt60": 1.6, "predelay_ms": 30.0, "wet_db": -9.0}
DEFAULT_WORLD = {
    "reference_distance": 5.0,   # Meters. At this distance the direct sound has no attenuation or low-pass
    "rolloff": 0.6,              # Direct-sound rolloff exponent: 1.0 = physical -6 dB per doubling; 0.6 is about -3.6 dB
    "air_absorption": 1.0,       # High-frequency loss strength; 0 = off
    "time_of_flight_scale": 0.0, # Time-of-flight delay scale; 0 = off, 1 = fully physical (see notes)
    "speed_of_sound": 343.0,
    "er_level_db": -12.0,        # Early-reflection level relative to the reverb, in dB (too high gives metallic comb filtering)
    "lfe_gain": 0.5,
    "lfe_cutoff": 100.0,
    "master_gain_db": 0.0,
}
DEFAULT_OBJECT = {
    "name": None, "file": None,
    "azimuth": 0.0,        # Degrees
    "distance": None,      # Meters; defaults to reference_distance
    "width": 30.0,         # Stereo width (degrees) at the reference distance; 0 = mono
    "gain_db": 0.0,
    "send_db": 0.0,        # Reverb send trim for this object (dB)
    "er_db": 0.0,          # Early-reflection trim for this object (dB)
    "transient_soften": None,  # 0-1; None = automatic from distance
    "lowpass_hz": None,    # None = automatic from distance
    "predelay_ms": 0.0,    # Extra reverb pre-delay
    "mute": False, "solo": False,
}
ER_GAPS_MS = [11, 19, 29, 41, 56, 74]   # Gaps between early reflections and the direct sound (baseline for nearby sources)
HIST = int(0.25 * SR)                   # Delay-line length (0.25 s)


# ----------------------------------------------------------------------------
# Config file
# ----------------------------------------------------------------------------
def load_config(path):
    try:
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        sys.exit(f"Error: cannot read config file {path}: {e}")
    base = os.path.dirname(os.path.abspath(path))

    def merged(default, given, what):
        for k in given:
            if k not in default:
                print(f"Warning: {what} has an unknown field '{k}' (typo?)")
        return {**default, **given}

    room = merged(DEFAULT_ROOM, cfg.get("room", {}), "room")
    world = merged(DEFAULT_WORLD, cfg.get("world", {}), "world")
    raw_objs = cfg.get("objects", [])
    if not raw_objs:
        sys.exit("Error: the config file has no objects.")
    objs = []
    for i, o in enumerate(raw_objs):
        o = merged(DEFAULT_OBJECT, o, f"objects[{i}]")
        if not o["file"]:
            sys.exit(f"Error: objects[{i}] has no file.")
        p = o["file"] if os.path.isabs(o["file"]) else os.path.join(base, o["file"])
        if not os.path.exists(p):
            sys.exit(f"Error: audio file not found: {p} (objects[{i}]).")
        o["path"] = p
        o["idx"] = i  # Fixed index: solo/mute won't change other objects' reflection directions
        o["name"] = o["name"] or os.path.splitext(os.path.basename(p))[0]
        if o["distance"] is None:
            o["distance"] = world["reference_distance"]
        o["distance"] = max(float(o["distance"]), 0.5)
        objs.append(o)
    solo = [o for o in objs if o["solo"]]
    objs = solo if solo else [o for o in objs if not o["mute"]]
    if not objs:
        sys.exit("Error: all objects are muted.")
    return cfg, room, world, objs, base


def derive(o, world, dmin):
    """Convert distance into the individual processing parameters."""
    d_ref = world["reference_distance"]
    d = o["distance"]
    ratio = d_ref / d
    p = {}
    p["direct_gain"] = min(ratio, 4.0) ** world["rolloff"]        # Up to about +7 dB when close
    p["delay_s"] = max(0.0, d - dmin) / world["speed_of_sound"] * world["time_of_flight_scale"]
    if o["lowpass_hz"] is not None:
        fc = float(o["lowpass_hz"])
    else:
        fc = 20000.0 * min(1.0, ratio) ** (0.5 * world["air_absorption"]) if world["air_absorption"] > 0 else 20000.0
        fc = float(np.clip(fc, 2000.0, 20000.0))
    p["lowpass"] = fc if fc < 19000.0 else None
    if o["transient_soften"] is not None:
        p["soften"] = float(np.clip(o["transient_soften"], 0.0, 1.0))
    else:
        p["soften"] = float(np.clip((d / d_ref - 1.0) / 12.0, 0.0, 0.7))
    p["width"] = o["width"] * min(1.0, ratio) ** 0.5
    er_scale = min(1.0, ratio) ** 0.5
    p["er_gaps"] = [max(4.0, g * er_scale) for g in ER_GAPS_MS]
    return p


def print_summary(objs, derived, room):
    print(f"Room: RT60 {room['rt60']} s, reverb {room['wet_db']} dB, reverb pre-delay {room['predelay_ms']} ms")
    print(f"{'Object':<12}{'Az':>6}{'Dist m':>7}{'Dir dB':>8}{'Dly ms':>8}{'LP Hz':>8}{'Soft':>6}{'Width':>6}{'1st ER ms':>11}")
    for o, p in zip(objs, derived):
        lp = f"{p['lowpass']:.0f}" if p["lowpass"] else "-"
        print(f"{o['name'][:11]:<12}{o['azimuth']:>6.0f}{o['distance']:>7.1f}"
              f"{20 * np.log10(p['direct_gain']):>8.1f}{p['delay_s'] * 1000:>8.1f}{lp:>8}"
              f"{p['soften']:>6.2f}{p['width']:>6.0f}{p['er_gaps'][0]:>11.1f}")


# ----------------------------------------------------------------------------
# Streaming helpers
# ----------------------------------------------------------------------------
class Hist:
    """Delay line: keeps the last H samples so the signal from d samples ago can be read."""

    def __init__(self, tail_shape=()):
        self.H = HIST
        self.buf = np.zeros((self.H,) + tail_shape)

    def push(self, x):
        ext = np.concatenate([self.buf, x], axis=0)
        self.buf = ext[-self.H:]
        return ext

    def tap(self, ext, d, n):
        d = int(min(max(d, 0), self.H))
        s = self.H - d
        return ext[s:s + n]


class StemReader:
    """Stream an audio file through ffmpeg (as 48 kHz stereo float32), with optional zero-padded delay at the start."""

    def __init__(self, path, delay_samples):
        self.pad = int(delay_samples)
        self.eof = False
        self.proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-i", path, "-vn", "-map", "0:a:0",
             "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"],
            stdout=subprocess.PIPE)

    def read(self, n):
        """Return (n x 2 array, number of valid samples)."""
        out = np.zeros((n, 2), dtype=np.float32)
        pos = 0
        if self.pad > 0:
            k = min(self.pad, n)
            self.pad -= k
            pos = k
        if pos < n and not self.eof:
            want = n - pos
            data = read_exact(self.proc.stdout, want * 8)
            frames = len(data) // 8
            if frames:
                out[pos:pos + frames] = np.frombuffer(data[:frames * 8], dtype="<f4").reshape(-1, 2)
            pos += frames
            if frames < want:
                self.eof = True
        return out, pos

    def close(self):
        try:
            self.proc.stdout.close()
        except Exception:
            pass
        self.proc.wait()


def one_pole(tau):
    a = np.exp(-1.0 / (tau * SR))
    return np.array([1 - a]), np.array([1.0, -a])


class SoundObject:
    def __init__(self, idx, o, p, world, room):
        self.o, self.p, self.idx = o, p, idx
        self.reader = StemReader(o["path"], round(p["delay_s"] * SR))
        self.gain = 10 ** (o["gain_db"] / 20)
        self.az = o["azimuth"]
        # Low-pass
        self.sos = None
        if p["lowpass"]:
            self.sos = signal.butter(2, p["lowpass"], "low", fs=SR, output="sos")
            self.zi = np.zeros((self.sos.shape[0], 2, 2))
        # Transient softening (fast/slow envelope ratio)
        self.soften = p["soften"]
        if self.soften > 0:
            self.bf, self.af = one_pole(0.003)
            self.bs, self.as_ = one_pole(0.030)
            self.zf = np.zeros(1)
            self.zs = np.zeros(1)
        # Early reflections (longer paths and wall absorption dull the highs, so low-pass them first)
        self.sos_er = signal.butter(2, 6000.0, "low", fs=SR, output="sos")
        self.zi_er = np.zeros((self.sos_er.shape[0], 2))
        self.hist_m = Hist()
        wet = 10 ** (room["wet_db"] / 20)
        base = wet * 10 ** ((world["er_level_db"] + o["er_db"]) / 20)
        self.er = []
        for k, gap in enumerate(p["er_gaps"]):
            az_k = (idx * 61.0 + k * 137.5 + 40.0) % 360.0
            self.er.append((int(gap / 1000 * SR), az_k, base * 10 ** (-2.5 * k / 20)))
        # Reverb send
        self.send = 10 ** (o["send_db"] / 20)
        self.send_delay = int(np.clip(o["predelay_ms"], 0, 200) / 1000 * SR)
        self.hist_s = Hist((2,))

    def encode_dry(self, y):
        s = 1 / np.sqrt(2)
        w = self.p["width"]
        if w < 1.0:
            m = (y[:, 0] + y[:, 1]) * s
            return np.stack(encode_foa(m, self.az))
        wl, yl, xl = encode_foa(y[:, 0] * s, self.az + w / 2)
        wr, yr, xr = encode_foa(y[:, 1] * s, self.az - w / 2)
        return np.stack([wl + wr, yl + yr, xl + xr])

    def process(self, x):
        """x: (n,2). Returns (foa 3xn, reverb send nx2)."""
        n = len(x)
        raw = x.astype(np.float64) * self.gain
        y = raw
        if self.soften > 0:
            a = np.abs(0.5 * (raw[:, 0] + raw[:, 1]))
            ef, self.zf = signal.lfilter(self.bf, self.af, a, zi=self.zf)
            es, self.zs = signal.lfilter(self.bs, self.as_, a, zi=self.zs)
            g = np.clip(es / (ef + 1e-9), 0.5, 1.0) ** self.soften
            y = raw * g[:, None]
        if self.sos is not None:
            y, self.zi = signal.sosfilt(self.sos, y, axis=0, zi=self.zi)
        y = y * self.p["direct_gain"]
        foa = self.encode_dry(y)

        mono = (raw[:, 0] + raw[:, 1]) / np.sqrt(2)
        mono, self.zi_er = signal.sosfilt(self.sos_er, mono, zi=self.zi_er)
        ext = self.hist_m.push(mono)
        for d, az_k, lvl in self.er:
            tap = self.hist_m.tap(ext, d, n) * lvl
            foa = foa + np.stack(encode_foa(tap, az_k))

        ext2 = self.hist_s.push(raw * self.send)
        send = self.hist_s.tap(ext2, self.send_delay, n)
        return foa, send

    def close(self):
        self.reader.close()


# ----------------------------------------------------------------------------
# Main render
# ----------------------------------------------------------------------------
def render(cfg_path, output, video, chunk, codec):
    cfg, room, world, objs, base = load_config(cfg_path)
    dmin = min(o["distance"] for o in objs)
    derived = [derive(o, world, dmin) for o in objs]
    print_summary(objs, derived, room)
    if world["time_of_flight_scale"] > 0:
        mx = max(p["delay_s"] for p in derived) * 1000
        print(f"Note: time-of-flight delay is on; the farthest object arrives {mx:.0f} ms late and may sound behind the beat.")

    ext = os.path.splitext(output)[1].lower()
    if ext not in (".wav", ".flac", ".mkv"):
        sys.exit("Output must be .wav / .flac (audio only) or .mkv (with --video)")
    if ext == ".mkv" and not (video or cfg.get("video")):
        sys.exit("A .mkv output needs a video: add --video <original video>, or set \"video\" in the config file.")

    D = make_decoder()
    irs = make_dome_irs(room["rt60"], room["predelay_ms"])
    conv = Convolver(irs, chunk)
    wet_gain = 10 ** (room["wet_db"] / 20) / np.sqrt(2)
    master = 10 ** (world["master_gain_db"] / 20)
    sos_lfe = signal.butter(4, world["lfe_cutoff"], "low", fs=SR, output="sos")
    zi_lfe = np.zeros((sos_lfe.shape[0], 2))

    out_dir = os.path.dirname(os.path.abspath(output))
    os.makedirs(out_dir, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(suffix=".raw", dir=out_dir, delete=False)
    raw_path = tmp.name
    sobjs = [SoundObject(o["idx"], o, p, world, room) for o, p in zip(objs, derived)]
    peak, done = 0.0, 0
    tail_left = irs.shape[-1] + int(0.25 * SR)
    try:
        while True:
            reads = [s.reader.read(chunk) for s in sobjs]
            n = max(v for _, v in reads)
            if n == 0:
                if tail_left <= 0:
                    break
                n = min(chunk, tail_left)
                tail_left -= n
            foa = np.zeros((3, n))
            sendL = np.zeros(n)
            sendR = np.zeros(n)
            for s, (arr, _) in zip(sobjs, reads):
                f, snd = s.process(arr[:n])
                foa += f
                sendL += snd[:, 0]
                sendR += snd[:, 1]
            foa += conv.process(sendL, sendR) * wet_gain
            foa *= master

            mains = D @ foa
            lfe, zi_lfe = signal.sosfilt(sos_lfe, foa[0], zi=zi_lfe)
            frame = np.zeros((n, 8))
            for name, row in zip(MAINS, mains):
                frame[:, CH_ORDER.index(name)] = row
            frame[:, CH_ORDER.index("LFE")] = lfe * world["lfe_gain"]
            peak = max(peak, float(np.max(np.abs(frame))))
            tmp.write(frame.astype("<f4").tobytes())
            done += n
            print(f"\rProcessing {done / SR:7.1f} s", end="", flush=True)
        tmp.close()
        print()
        if done == 0:
            sys.exit("Error: no audio was read.")
        limit = 10 ** (-1 / 20)
        gain = min(1.0, limit / peak) if peak > 0 else 1.0
        if gain < 1.0:
            print(f"Peak {20 * np.log10(peak):+.1f} dBFS; lowering overall gain by {-20 * np.log10(gain):.1f} dB to avoid clipping")
        else:
            print(f"Peak {20 * np.log10(peak):+.1f} dBFS")
        margs = argparse.Namespace(input=video or cfg.get("video"), output=output,
                                   audio_codec=codec, keep_original=False)
        merge(margs, raw_path, gain)
    finally:
        for s in sobjs:
            s.close()
        try:
            tmp.close()
        except Exception:
            pass
        if os.path.exists(raw_path):
            os.remove(raw_path)


# ----------------------------------------------------------------------------
# Example and demo
# ----------------------------------------------------------------------------
EXAMPLE = {
    "room": {"rt60": 1.6, "predelay_ms": 30, "wet_db": -9},
    "world": {"reference_distance": 5, "rolloff": 0.6, "air_absorption": 1.0,
              "time_of_flight_scale": 0.0},
    "objects": [
        {"name": "vocals", "file": "vocals.wav", "azimuth": 0, "distance": 15, "width": 20},
        {"name": "drums", "file": "drums.wav", "azimuth": 0, "distance": 40, "width": 50},
        {"name": "bass", "file": "bass.wav", "azimuth": 15, "distance": 30, "width": 0},
        {"name": "other", "file": "other.wav", "azimuth": -20, "distance": 25, "width": 60},
    ],
}


def make_demo(folder):
    """Generate three synthetic stems (a voice-like melody, drums, bass) and a config file, then render."""
    from scipy.io import wavfile
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(3)
    dur = 12.0
    t = np.arange(int(dur * SR)) / SR
    beat = 0.5  # 120 bpm

    # Melody (with vibrato and harmonics)
    notes = [220, 247, 262, 294, 330, 294, 262, 247]
    f = np.array([notes[int(x / beat) % len(notes)] for x in t])
    ph = 2 * np.pi * np.cumsum(f * (1 + 0.004 * np.sin(2 * np.pi * 5.5 * t))) / SR
    mel = sum(a * np.sin(k * ph) for k, a in [(1, 1.0), (2, 0.5), (3, 0.3), (4, 0.15)])
    mel *= 0.18 * (0.6 + 0.4 * np.abs(np.sin(np.pi * t / beat)))
    voc = np.stack([mel, mel * 0.97], axis=1)

    # Drums: kick + snare + hi-hat
    drums = np.zeros((len(t), 2))
    def hit(sig, at):
        i = int(at * SR)
        j = min(len(t), i + len(sig))
        drums[i:j, 0] += sig[: j - i]
        drums[i:j, 1] += sig[: j - i]
    tk = np.arange(int(0.3 * SR)) / SR
    kick = np.sin(2 * np.pi * (45 + 90 * np.exp(-tk * 40)) * tk) * np.exp(-tk * 12) * 0.9
    ts = np.arange(int(0.2 * SR)) / SR
    snare = rng.standard_normal(len(ts)) * np.exp(-ts * 25) * 0.4
    th = np.arange(int(0.06 * SR)) / SR
    for b in range(int(dur / beat)):
        at = b * beat
        hit(kick if b % 2 == 0 else snare, at)
        for h in (0, 0.25):
            hat = rng.standard_normal(len(th)) * np.exp(-th * 90) * 0.12
            hat = signal.sosfilt(signal.butter(2, 6000, "high", fs=SR, output="sos"), hat)
            i = int((at + h) * SR)
            k = max(0, min(len(th), len(t) - i))
            drums[i:i + k, 1] += hat[:k]
            drums[i:i + k, 0] += hat[:k] * 0.7

    # Bass
    bn = [55, 55, 73.4, 82.4]
    fb = np.array([bn[int(x / (2 * beat)) % len(bn)] for x in t])
    bass = 0.3 * np.sin(2 * np.pi * np.cumsum(fb) / SR) * (0.7 + 0.3 * np.abs(np.sin(np.pi * t / beat)))
    bass = np.stack([bass, bass], axis=1)

    for name, arr in (("vocals", voc), ("drums", drums), ("bass", bass)):
        wavfile.write(os.path.join(folder, name + ".wav"), SR, arr.astype(np.float32))
    cfg = {
        "room": {"rt60": 1.6, "predelay_ms": 30, "wet_db": -9},
        "world": {"reference_distance": 5, "rolloff": 0.6},
        "objects": [
            {"name": "vocals", "file": "vocals.wav", "azimuth": 0, "distance": 15, "width": 20},
            {"name": "drums", "file": "drums.wav", "azimuth": 0, "distance": 40, "width": 50},
            {"name": "bass", "file": "bass.wav", "azimuth": 15, "distance": 30, "width": 0},
        ],
    }
    cfg_path = os.path.join(folder, "demo.json")
    with open(cfg_path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=2)
    return cfg_path


def main():
    ap = argparse.ArgumentParser(description="Object-based rendering: set azimuth and distance per instrument/vocal; outputs 7.1")
    ap.add_argument("config", nargs="?", help="Config file (JSON)")
    ap.add_argument("output", nargs="?", help="Output .wav / .flac / .mkv")
    ap.add_argument("--video", help="Original video to use for .mkv output")
    ap.add_argument("--audio-codec", default="flac", choices=["flac", "pcm_s24le", "pcm_s16le"])
    ap.add_argument("--chunk", type=int, default=CHUNK, help=argparse.SUPPRESS)
    ap.add_argument("--demo", metavar="DIR", help="Generate synthetic demo stems and render to DIR/demo_7.1.flac")
    ap.add_argument("--example-config", metavar="OUT.json", help="Write an example config file and exit")
    args = ap.parse_args()

    if args.example_config:
        with open(args.example_config, "w", encoding="utf-8") as fh:
            json.dump(EXAMPLE, fh, ensure_ascii=False, indent=2)
        print(f"Example written: {args.example_config}")
        return
    if args.demo:
        cfg_path = make_demo(args.demo)
        render(cfg_path, os.path.join(args.demo, "demo_7.1.flac"), None, args.chunk, args.audio_codec)
        return
    if not args.config or not args.output:
        ap.error("config and output are required (or use --demo / --example-config)")
    render(args.config, args.output, args.video, args.chunk, args.audio_codec)


if __name__ == "__main__":
    main()
