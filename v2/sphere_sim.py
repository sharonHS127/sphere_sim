#!/usr/bin/env python3
"""
sphere_sim.py - Turn a video's audio into 7.1 surround that feels like a large dome venue (first-order Ambisonics pipeline)

Pipeline:
    video --ffmpeg--> stereo PCM (streamed and processed in chunks, low memory use)
         --> first-order Ambisonics encoding (ACN ordering, SN3D normalization: W, Y, Z, X)
         --> large-dome reverb (synthetic diffuse-field IR, decorrelated per Ambisonics channel)
         --> first-order Ambisonics decode to 7.1 horizontal speakers (max-rE weighting + angular-spacing weighting)
         --> ffmpeg muxes the 7.1 with the original video into .mkv (video stream copied, not re-encoded)

Notes:
  * This is an approximation. The Sphere's measured impulse responses and Holoplot system are not public, so the reverb is synthetic.
  * First-order Ambisonics + plain 7.1 has no height channels; the Z channel is dropped at decode.
  * Coordinate convention: azimuth measured from straight ahead, counterclockwise positive (left is positive).
  * 7.1 channel order (WAV/ffmpeg standard): FL FR FC LFE BL BR SL SR

Usage:
    python sphere_sim.py in.mp4 out.mkv
    python sphere_sim.py in.mp4 out.mkv --rt60 1.6 --wet-db -9 --stereo-angle 45
    python sphere_sim.py --channel-test test_7.1.wav     # generate a channel-check file
    python sphere_sim.py --selftest                       # check decoder localization quality

Requirements: Python 3, numpy, scipy, ffmpeg (with ffprobe)
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy import signal

SR = 48000
CH_ORDER = ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"]
# Horizontal speaker azimuths (degrees, counterclockwise positive)
SPK_AZ = {"FL": 30, "FR": -30, "FC": 0, "SL": 90, "SR": -90, "BL": 150, "BR": -150}
MAINS = ["FL", "FR", "FC", "BL", "BR", "SL", "SR"]  # Decoder output order (excluding LFE)
CHUNK = 2 ** 18  # 262144 samples per chunk (about 5.5 s)


# ----------------------------------------------------------------------------
# Ambisonics: encoding and decoding
# ----------------------------------------------------------------------------
def encode_foa(sig, az_deg):
    """Place a mono signal on the horizontal plane at az_deg; return W, Y, X (Z=0 omitted). ACN/SN3D."""
    az = np.deg2rad(az_deg)
    return sig, sig * np.sin(az), sig * np.cos(az)


def make_decoder(max_re=True):
    """
    First-order sampling decoder for 7 horizontal speakers.
    - max-rE weighting: suppresses side lobes for tighter localization (g1 = cos(pi/4) at first order).
    - Per-speaker angular sector weighting: keeps the front from being too loud when
      speakers are unevenly spaced (dense front, sparse rear).
    - Overall normalization: average total power = 1.
    Returns D with shape (7, 3); input channel order is [W, Y, X].
    """
    az = np.deg2rad([SPK_AZ[n] for n in MAINS])
    order = np.argsort(az)
    sa = az[order]
    gap_next = np.roll(sa, -1) - sa
    gap_next[-1] += 2 * np.pi
    gap_prev = sa - np.roll(sa, 1)
    gap_prev[0] += 2 * np.pi
    sector = (gap_next + gap_prev) / 2
    w = np.empty(len(az))
    w[order] = sector / (2 * np.pi)

    g1 = np.cos(np.pi / 4) if max_re else 1.0
    D = np.stack([w, w * 2 * g1 * np.sin(az), w * 2 * g1 * np.cos(az)], axis=1)

    # Normalize average power
    phis = np.deg2rad(np.arange(0, 360, 5))
    p = []
    for phi in phis:
        g = D @ np.array([1.0, np.sin(phi), np.cos(phi)])
        p.append(np.sum(g ** 2))
    D /= np.sqrt(np.mean(p))
    return D


def selftest():
    """Sweep a plane wave through 360 degrees and check the decoded energy-vector direction error and loudness variation."""
    D = make_decoder()
    az = np.deg2rad([SPK_AZ[n] for n in MAINS])
    errs, rEs, pw = [], [], []
    print("Src(deg)      rE (deg)    Error   |rE|  Pwr(dB)")
    for phi_d in range(0, 360, 5):
        phi = np.deg2rad(phi_d)
        g = D @ np.array([1.0, np.sin(phi), np.cos(phi)])
        e = g ** 2
        P = e.sum()
        rv = np.array([np.sum(e * np.cos(az)), np.sum(e * np.sin(az))]) / P
        ang = np.rad2deg(np.arctan2(rv[1], rv[0]))
        err = (ang - phi_d + 180) % 360 - 180
        errs.append(err)
        rEs.append(np.linalg.norm(rv))
        pw.append(10 * np.log10(P))
        if phi_d % 30 == 0:
            print(f"{phi_d:8d}      {ang % 360:8.1f}   {err:6.1f}  {rEs[-1]:5.2f}  {pw[-1]:7.2f}")
    print(f"\nMax azimuth error {np.max(np.abs(errs)):.1f} deg; mean |rE| {np.mean(rEs):.2f}; "
          f"loudness variation {max(pw) - min(pw):.2f} dB")
    print("Speaker decode gain matrix (rows = speakers, columns = W, Y, X):")
    for n, row in zip(MAINS, D):
        print(f"  {n}: " + "  ".join(f"{v:+.3f}" for v in row))


# ----------------------------------------------------------------------------
# Synthetic dome reverb
# ----------------------------------------------------------------------------
def make_dome_irs(rt60, predelay_ms, seed=7):
    """
    Generate decorrelated diffuse-field IRs for 2 sources (L, R) x 3 Ambisonics channels (W, Y, X).
    - Three bands with separate decay times: longer in the lows, shorter in the highs
      (air and absorptive materials soak up high frequencies).
    - First-order channels are scaled by 1/sqrt(3), the SN3D diffuse-field ratio.
    - Pre-delay simulates the first reflections from the dome's far wall.
    """
    rng = np.random.default_rng(seed)
    band_mult = [1.25, 1.0, 0.55]
    n = int((predelay_ms / 1000 + 1.5 * rt60 * max(band_mult)) * SR)
    t = np.arange(n) / SR
    pre = int(predelay_ms / 1000 * SR)
    tt = np.clip(t - pre / SR, 0, None)
    onset = 1 - np.exp(-tt / 0.02)  # Diffuse-field fade-in
    sos_lo = signal.butter(4, 300, "low", fs=SR, output="sos")
    sos_mid = signal.butter(2, [300, 4000], "band", fs=SR, output="sos")
    sos_hi = signal.butter(4, 4000, "high", fs=SR, output="sos")

    def one_ir():
        noise = rng.standard_normal(n)
        out = np.zeros(n)
        for sos, m in zip((sos_lo, sos_mid, sos_hi), band_mult):
            env = 10 ** (-3 * tt / (rt60 * m))
            out += signal.sosfilt(sos, noise) * env
        out *= onset
        out[:pre] = 0
        return out

    irs = np.zeros((2, 3, n))
    for s in range(2):
        for c in range(3):
            irs[s, c] = one_ir()
    irs /= np.sqrt(np.sum(irs[0, 0] ** 2))  # W-channel IR energy = 1
    irs[:, 1:, :] /= np.sqrt(3)             # Y, X: SN3D diffuse-field ratio
    return irs


class Convolver:
    """Block-wise (overlap-add) FFT convolution; memory use is independent of video length."""

    def __init__(self, irs, chunk):
        self.L = irs.shape[-1]
        self.chunk = chunk
        self.nfft = 1 << int(np.ceil(np.log2(chunk + self.L)))
        self.H = np.fft.rfft(irs, self.nfft, axis=-1)  # (2, 3, nbins)
        self.carry = np.zeros((3, self.L - 1))

    def process(self, left, right):
        n = len(left)
        XL = np.fft.rfft(left, self.nfft)
        XR = np.fft.rfft(right, self.nfft)
        out = np.empty((3, n))
        new_carry = np.empty_like(self.carry)
        for c in range(3):
            y = np.fft.irfft(XL * self.H[0, c] + XR * self.H[1, c], self.nfft)
            y = y[: n + self.L - 1]
            y[: self.L - 1] += self.carry[c]
            out[c] = y[:n]
            new_carry[c] = y[n: n + self.L - 1]
        self.carry = new_carry
        return out


# ----------------------------------------------------------------------------
# ffmpeg helpers
# ----------------------------------------------------------------------------
def probe_duration(path):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=codec_type:format=duration", "-of", "default=nw=1:nk=1", path],
        capture_output=True, text=True)
    lines = [l for l in r.stdout.split() if l]
    if r.returncode != 0 or "audio" not in lines:
        sys.exit(f"Error: no audio stream found in {path}.\n{r.stderr.strip()}")
    try:
        return float(lines[-1])
    except ValueError:
        return None


def read_exact(f, nbytes):
    buf = b""
    while len(buf) < nbytes:
        b = f.read(nbytes - len(buf))
        if not b:
            break
        buf += b
    return buf


LAYOUT_VARIANTS = [["-ch_layout", "7.1"], ["-ac", "8", "-channel_layout", "7.1"]]


def run_with_layout(build_cmd):
    """ffmpeg versions differ in the option name for the channel layout; try each in turn."""
    last = None
    for variant in LAYOUT_VARIANTS:
        r = subprocess.run(build_cmd(variant), capture_output=True, text=True)
        if r.returncode == 0:
            return
        last = r
    sys.exit("ffmpeg failed:\n" + last.stderr[-2000:])


# ----------------------------------------------------------------------------
# Main processing
# ----------------------------------------------------------------------------
def process(args):
    duration = probe_duration(args.input)
    D = make_decoder()
    irs = make_dome_irs(args.rt60, args.predelay)
    conv = Convolver(irs, CHUNK)
    wet_gain = 10 ** (args.wet_db / 20) / np.sqrt(2)
    dry_gain = 10 ** (args.gain_db / 20) / np.sqrt(2)
    wet_gain *= 10 ** (args.gain_db / 20)
    lfe_gain = args.lfe_gain
    sos_lfe = signal.butter(4, args.lfe_cutoff, "low", fs=SR, output="sos")
    zi = np.zeros((sos_lfe.shape[0], 2))

    out_dir = os.path.dirname(os.path.abspath(args.output))
    tmp = tempfile.NamedTemporaryFile(suffix=".raw", dir=out_dir, delete=False)
    raw_path = tmp.name
    peak = 0.0
    done = 0
    try:
        dec = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-i", args.input, "-vn", "-map", "0:a:0",
             "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"],
            stdout=subprocess.PIPE)
        while True:
            data = read_exact(dec.stdout, CHUNK * 2 * 4)
            if not data:
                break
            x = np.frombuffer(data, dtype="<f4")
            x = x[: (len(x) // 2) * 2].reshape(-1, 2).astype(np.float64)
            n = len(x)
            left, right = x[:, 0], x[:, 1]

            # 1) Encode: L to front-left, R to front-right
            wl, yl, xl = encode_foa(left, +args.stereo_angle)
            wr, yr, xr = encode_foa(right, -args.stereo_angle)
            foa = np.stack([wl + wr, yl + yr, xl + xr]) * dry_gain  # [W, Y, X]

            # 2) Dome reverb (W/Y/X only; Z isn't needed since 7.1 has no height channels)
            wet = conv.process(left, right) * wet_gain
            foa = foa + wet

            # 3) Decode to 7 horizontal speakers
            mains = D @ foa  # (7, n)

            # 4) LFE: low-passed W
            lfe, zi = signal.sosfilt(sos_lfe, foa[0], zi=zi)
            lfe = lfe * lfe_gain

            frame = np.zeros((n, 8))
            for name, row in zip(MAINS, mains):
                frame[:, CH_ORDER.index(name)] = row
            frame[:, CH_ORDER.index("LFE")] = lfe
            peak = max(peak, float(np.max(np.abs(frame))))
            tmp.write(frame.astype("<f4").tobytes())

            done += n
            if duration:
                print(f"\rProcessing {done / SR:7.1f} / {duration:.1f} s", end="", flush=True)
        dec.wait()
        tmp.close()
        print()
        if done == 0:
            sys.exit("Error: no audio data was read.")

        # Peak protection: only reduce gain when it would clip; never boost
        limit = 10 ** (-1 / 20)
        gain = min(1.0, limit / peak) if peak > 0 else 1.0
        if gain < 1.0:
            print(f"Peak {20 * np.log10(peak):+.1f} dBFS; lowering overall gain by {-20 * np.log10(gain):.1f} dB to avoid clipping")
        else:
            print(f"Peak {20 * np.log10(peak):+.1f} dBFS")

        merge(args, raw_path, gain)
    finally:
        try:
            tmp.close()
        except Exception:
            pass
        if os.path.exists(raw_path):
            os.remove(raw_path)


def merge(args, raw_path, gain):
    ext = os.path.splitext(args.output)[1].lower()
    audio_only = ext in (".wav", ".flac")
    codec = args.audio_codec
    vol = ["volume=%f" % gain] if gain < 1.0 else None

    def build(variant):
        cmd = ["ffmpeg", "-y", "-v", "error"]
        if not audio_only:
            cmd += ["-i", args.input]
        cmd += ["-f", "f32le", "-ar", str(SR)] + variant + ["-i", raw_path]
        if audio_only:
            cmd += ["-map", "0:a"]
        else:
            cmd += ["-map", "0:v:0", "-map", "1:a"]
            if args.keep_original:
                cmd += ["-map", "0:a:0"]
        if not audio_only:
            cmd += ["-c:v", "copy"]
        cmd += ["-c:a:0", codec if not audio_only else ("pcm_s24le" if ext == ".wav" else "flac")]
        if args.keep_original and not audio_only:
            cmd += ["-c:a:1", "copy"]
        if vol:
            cmd += ["-filter:a:0", vol[0]]
        cmd += [args.output]
        return cmd

    run_with_layout(build)
    print(f"Done: {args.output}")


# ----------------------------------------------------------------------------
# Channel-check file
# ----------------------------------------------------------------------------
def channel_test(path):
    """
    Play noise bursts on each channel in the order FL FR FC LFE BL BR SL SR;
    channel N gets N bursts (FL once, FR twice ... SR eight times).
    """
    rng = np.random.default_rng(1)
    seg = int(4.0 * SR)  # One segment per channel; up to 8 bursts needs 0.2 + 8*0.4 = 3.4 s
    burst = int(0.25 * SR)
    gap = int(0.15 * SR)
    sos_mid = signal.butter(2, [400, 3000], "band", fs=SR, output="sos")
    sos_lf = signal.butter(4, 80, "low", fs=SR, output="sos")
    total = np.zeros((seg * 8, 8))
    for i, name in enumerate(CH_ORDER):
        noise = rng.standard_normal(burst)
        b = signal.sosfilt(sos_lf if name == "LFE" else sos_mid, noise)
        b = b / np.max(np.abs(b)) * 0.4
        fade = np.minimum(1, np.minimum(np.arange(burst), np.arange(burst)[::-1]) / (0.01 * SR))
        b = b * fade
        pos = i * seg + int(0.2 * SR)
        for k in range(i + 1):
            total[pos: pos + burst, i] = b
            pos += burst + gap
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
        f.write(total.astype("<f4").tobytes())
        raw = f.name
    try:
        run_with_layout(lambda v: ["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(SR)]
                        + v + ["-i", raw, "-c:a", "pcm_s24le", path])
    finally:
        os.remove(raw)
    print(f"Created: {path} (order FL FR FC LFE BL BR SL SR; channel N plays N bursts)")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Turn a video's audio into dome-like 7.1 surround (first-order Ambisonics pipeline)")
    ap.add_argument("input", nargs="?", help="Input video or audio")
    ap.add_argument("output", nargs="?", help="Output file: .mkv (video + 7.1) or .wav/.flac (audio only)")
    ap.add_argument("--rt60", type=float, default=1.6, help="Mid-band reverb time RT60 (s), default 1.6")
    ap.add_argument("--predelay", type=float, default=40.0, help="Reverb pre-delay (ms), default 40")
    ap.add_argument("--wet-db", type=float, default=-9.0, help="Reverb level (dB, relative to dry), default -9")
    ap.add_argument("--gain-db", type=float, default=0.0, help="Overall gain (dB), default 0")
    ap.add_argument("--stereo-angle", type=float, default=30.0,
                    help="Azimuth (deg) for the stereo L/R channels, default 30; raise to 45-60 for a wider sound stage")
    ap.add_argument("--lfe-gain", type=float, default=0.5, help="LFE channel gain (linear), default 0.5")
    ap.add_argument("--lfe-cutoff", type=float, default=100.0, help="LFE low-pass cutoff (Hz), default 100")
    ap.add_argument("--audio-codec", default="flac", choices=["flac", "pcm_s24le", "pcm_s16le"],
                    help="Audio codec inside the mkv, default flac (lossless)")
    ap.add_argument("--keep-original", action="store_true", help="Also keep the original audio as a second track in the mkv for A/B comparison")
    ap.add_argument("--channel-test", metavar="OUT.wav", help="Generate a 7.1 channel-check file and exit")
    ap.add_argument("--selftest", action="store_true", help="Check decoder localization quality and exit")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if args.channel_test:
        channel_test(args.channel_test)
        return
    if not args.input or not args.output:
        ap.error("input and output are required (or use --channel-test / --selftest)")
    if os.path.splitext(args.output)[1].lower() not in (".mkv", ".wav", ".flac"):
        ap.error("Output must be .mkv (video + 7.1) or .wav/.flac (audio only); mp4 is not suited to multichannel LPCM/FLAC")
    process(args)


if __name__ == "__main__":
    main()
