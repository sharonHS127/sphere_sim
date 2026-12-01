#!/usr/bin/env python3
"""
separate_stems.py - Split a song (audio or video) into vocals, drums, bass and other (or more stems),
                    and generate a config file ready for sphere_objects.py

Pipeline:
    input (mp3 / wav / flac / m4a / mp4 / mkv ...)
      --ffmpeg--> 44.1 kHz stereo wav
      --Demucs--> stems (float32, no clipping, original relative levels preserved)
      --> checks: difference between the summed stems and the original, and any near-silent stems
      --> output folder: stems/*.wav + config file <song name>.json

Usage:
    python separate_stems.py song.mp3
    python separate_stems.py concert.mp4 -o my_song -m htdemucs_ft
    python separate_stems.py song.flac -m htdemucs_6s          # 6 stems: adds guitar and piano
    then: python sphere_objects.py my_song/song.json out.flac

Models (-m):
    htdemucs      default, 4 stems: vocals drums bass other
    htdemucs_ft   4 stems, fine-tuned; usually better quality but much slower (about 4x)
    htdemucs_6s   6 stems: adds guitar and piano (officially, piano separation quality is weaker)

Installation (one time only):
    pip install demucs
    (On first run Demucs downloads the model automatically; this needs internet access and is a few hundred MB)

Requirements: Python 3.10+, ffmpeg, numpy, demucs
"""
import argparse
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import re
import numpy as np

SR = 44100  # Demucs sample rate

# Default "stage placement": azimuth (degrees, left positive), distance (meters), stereo width (degrees)
# This is only a starting point; adjust it to taste in the config file.
STAGE = {
    "vocals": (0, 15, 20),
    "drums": (0, 40, 50),
    "bass": (15, 30, 0),
    "guitar": (-30, 25, 40),
    "piano": (30, 25, 50),
    "other": (-20, 25, 60),
}
DEFAULT_PLACEMENT = (0, 25, 40)
ORDER = ["vocals", "drums", "bass", "guitar", "piano", "other"]
SILENT_DB = -60.0  # RMS (dBFS) below this counts as near-silent


def die(msg):
    sys.exit("Error: " + msg)


def streams_of(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
                        "-of", "csv=p=0", path], capture_output=True, text=True)
    if r.returncode != 0:
        die(f"ffprobe cannot read {path}: {r.stderr.strip()[:200]}")
    kinds = [x.strip() for x in r.stdout.split() if x.strip()]
    return "audio" in kinds, "video" in kinds


def decode_f32(path, sr=SR):
    """Read audio with ffmpeg as an (n, 2) float array."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-map", "0:a:0",
                        "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True)
    if r.returncode != 0:
        die(f"cannot read {path}: {r.stderr.decode(errors='ignore')[:200]}")
    return np.frombuffer(r.stdout, dtype="<f4").reshape(-1, 2).astype(np.float64)


def db(x):
    return 20 * np.log10(max(float(x), 1e-12))


def check_environment():
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            die(f"{tool} not found; please install ffmpeg first.")
    if importlib.util.find_spec("demucs") is None:
        die("Demucs is not installed. Run first:\n    pip install demucs\n"
            "(If Ubuntu reports externally-managed-environment, use instead:\n"
            "    python3 -m venv ~/demucs_env && source ~/demucs_env/bin/activate && pip install demucs\n"
            "  and run source ~/demucs_env/bin/activate before each use)")

def clip_mode_arg():
    """Newer Demucs supports --clip-mode none (no limiting, keeps the original level ratios);
    older versions only accept rescale / clamp."""
    r = subprocess.run([sys.executable, "-m", "demucs", "--help"], capture_output=True, text=True)
    m = re.search(r"--clip-mode\s+\{([^}]*)\}", r.stdout + r.stderr)
    choices = m.group(1).split(",") if m else []
    if "none" in choices:
        return "none"
    print("Note: this Demucs version has no --clip-mode none; using clamp "
          "(peaks above full scale will be slightly clipped).")
    return "clamp"


def run_demucs(wav_path, work_dir, model, device, shifts, extra):
    cmd = [sys.executable, "-m", "demucs", "-n", model, "-o", work_dir,
           "--float32", "--clip-mode", clip_mode_arg(), "--shifts", str(shifts)]
    if device != "auto":
        cmd += ["-d", device]
    cmd += extra + [wav_path]
    print("Running Demucs (the model downloads on first run, then a progress bar appears):")
    print("  " + " ".join(shlex.quote(c) for c in cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0:
        die("Demucs failed; see the messages above. Common causes: no internet (model download), out of memory "
            "(try --demucs-args \"--segment 7\"), or an unsupported device (try --device cpu).")


def find_demucs_output(work_dir, model, track):
    folder = os.path.join(work_dir, model.replace("hf://", "").replace("/", "_"), track)
    if not os.path.isdir(folder):
        die(f"Demucs finished, but the expected output folder was not found: {folder}")
    stems = {os.path.splitext(f)[0]: os.path.join(folder, f)
             for f in sorted(os.listdir(folder)) if f.lower().endswith(".wav")}
    if not stems:
        die(f"no wav files in {folder}.")
    return stems


def analyze(orig_wav, stem_paths):
    """Return (per-stem RMS in dBFS, difference between summed stems and the original in dB)."""
    orig = decode_f32(orig_wav)
    total = np.zeros_like(orig)
    levels = {}
    for name, p in stem_paths.items():
        s = decode_f32(p)
        n = min(len(s), len(total))
        total[:n] += s[:n]
        levels[name] = db(np.sqrt(np.mean(s ** 2)))
    n = min(len(orig), len(total))
    err = np.sqrt(np.mean((orig[:n] - total[:n]) ** 2))
    ref = np.sqrt(np.mean(orig[:n] ** 2))
    return levels, db(err / max(ref, 1e-12))


def make_config(name, stem_files, levels, video_path):
    objs = []
    names = [n for n in ORDER if n in stem_files] + [n for n in stem_files if n not in ORDER]
    for n in names:
        az, d, w = STAGE.get(n, DEFAULT_PLACEMENT)
        o = {"name": n, "file": stem_files[n], "azimuth": az, "distance": d, "width": w}
        if levels.get(n, 0) < SILENT_DB:
            o["mute"] = True
        objs.append(o)
    cfg = {
        "room": {"rt60": 1.6, "predelay_ms": 30, "wet_db": -9},
        "world": {"reference_distance": 5, "rolloff": 0.6, "air_absorption": 1.0,
                  "time_of_flight_scale": 0.0},
        "objects": objs,
    }
    if video_path:
        cfg["video"] = os.path.abspath(video_path)
    return cfg


def unique_path(path):
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    i = 2
    while os.path.exists(f"{base}_{i}{ext}"):
        i += 1
    return f"{base}_{i}{ext}"


def main():
    ap = argparse.ArgumentParser(description="Split a song into stems with Demucs and generate a config file for sphere_objects.py")
    ap.add_argument("input", help="Song or video file")
    ap.add_argument("-o", "--out", help="Output folder (default: <song name>_stems, created automatically)")
    ap.add_argument("-m", "--model", default="htdemucs",
                    help="Demucs model: htdemucs (default), htdemucs_ft, htdemucs_6s")
    ap.add_argument("--device", default="auto", help="auto / cpu / cuda / mps, default auto")
    ap.add_argument("--shifts", type=int, default=1,
                    help="Number of random shifts; higher is slightly better but slower, default 1")
    ap.add_argument("--demucs-args", default="", help='Extra arguments passed to Demucs, e.g. "--segment 7"')
    ap.add_argument("--redo", action="store_true", help="Separate again even if results already exist")
    ap.add_argument("--keep-work", action="store_true", help="Keep intermediate files (converted wav and raw Demucs output)")
    args = ap.parse_args()

    if not os.path.isfile(args.input):
        die(f"file not found: {args.input}")
    check_environment()
    has_audio, has_video = streams_of(args.input)
    if not has_audio:
        die(f"{args.input} has no audio.")

    song = os.path.splitext(os.path.basename(args.input))[0]
    out_dir = os.path.abspath(args.out or f"{song}_stems")
    stems_dir = os.path.join(out_dir, "stems")
    work_dir = os.path.join(out_dir, "_work")
    os.makedirs(out_dir, exist_ok=True)

    existing = [f for f in os.listdir(stems_dir)] if os.path.isdir(stems_dir) else []
    existing = [f for f in existing if f.lower().endswith(".wav")]
    orig_wav = os.path.join(work_dir, song + ".wav")

    if existing and not args.redo:
        print(f"Separated stems already exist ({len(existing)} stems); skipping separation. Add --redo to separate again.")
        stem_files = {os.path.splitext(f)[0]: os.path.join("stems", f) for f in sorted(existing)}
        stem_paths = {n: os.path.join(out_dir, rel) for n, rel in stem_files.items()}
        os.makedirs(work_dir, exist_ok=True)
        if not os.path.exists(orig_wav):
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", args.input, "-vn", "-map", "0:a:0",
                            "-ac", "2", "-ar", str(SR), "-c:a", "pcm_f32le", orig_wav], check=True)
    else:
        os.makedirs(work_dir, exist_ok=True)
        print("Converting to 44.1 kHz stereo wav ...")
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", args.input, "-vn", "-map", "0:a:0",
                            "-ac", "2", "-ar", str(SR), "-c:a", "pcm_f32le", orig_wav],
                           capture_output=True, text=True)
        if r.returncode != 0:
            die("conversion failed: " + r.stderr[:300])
        run_demucs(orig_wav, work_dir, args.model, args.device, args.shifts, shlex.split(args.demucs_args))
        found = find_demucs_output(work_dir, args.model, song)
        os.makedirs(stems_dir, exist_ok=True)
        for old in existing:
            os.remove(os.path.join(stems_dir, old))
        stem_files, stem_paths = {}, {}
        for name, src in found.items():
            dst = os.path.join(stems_dir, name + ".wav")
            shutil.copyfile(src, dst)
            stem_files[name] = os.path.join("stems", name + ".wav")
            stem_paths[name] = dst

    print("Checking separation results ...")
    levels, err_db = analyze(orig_wav, stem_paths)
    for n in stem_files:
        flag = "   <- near-silent, marked mute in config" if levels[n] < SILENT_DB else ""
        print(f"  {n:<8} RMS {levels[n]:7.1f} dBFS{flag}")
    print(f"  Summed stems vs. original: {err_db:.1f} dB (relative to the original; lower is closer. "
          "Mainly for catching obvious errors, such as a missing stem)")

    cfg = make_config(song, stem_files, levels, args.input if has_video else None)
    cfg_path = unique_path(os.path.join(out_dir, song + ".json"))
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    if os.path.basename(cfg_path) != song + ".json":
        print(f"Note: {song}.json already exists (you may have edited it), so the new config was saved as {os.path.basename(cfg_path)} instead of overwriting it.")

    if not args.keep_work:
        shutil.rmtree(work_dir, ignore_errors=True)
    print(f"\nDone. Stems and config are in: {out_dir}")
    print(f"Config: {cfg_path}")
    print("Next: edit each stem's azimuth / distance in the config, then run:")
    ext = "mkv" if has_video else "flac"   # If the input has video, the config already stores its path, so .mkv can be output directly
    print(f"  python sphere_objects.py {shlex.quote(cfg_path)} {shlex.quote(os.path.join(out_dir, 'out.' + ext))}")


if __name__ == "__main__":
    main()
