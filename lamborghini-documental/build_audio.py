#!/usr/bin/env python3
"""
Builds the 60.000-second synchronized voiceover master, original cinematic
orchestral score (no vocals/lyrics), and ducked broadcast stereo mix for the
Lamborghini vertical mini-documentary.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from scipy import signal
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
DOC_DIR = Path(__file__).resolve().parent
AUDIO_DIR = DOC_DIR / "assets" / "audio"
CACHE_DIR = ROOT / ".cache" / "audio_build"

SR = 48000
TOTAL_DURATION = 60.0
TOTAL_SAMPLES = int(SR * TOTAL_DURATION)


def tighten_pauses(
    x: np.ndarray,
    sr: int,
    max_pause_s: float = 0.28,
    keep_pause_s: float = 0.24,
) -> np.ndarray:
    """Trim outer silence and gently cap dead-air gaps while preserving natural breaths."""
    frame = int(0.01 * sr)  # 10 ms analysis window
    n = len(x) // frame
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1))
    voiced = rms > 0.0065
    idx = np.where(voiced)[0]
    if len(idx) == 0:
        return x

    s0 = max(0, idx[0] - 4)
    s1 = min(n, idx[-1] + 5)
    sub_v = voiced[s0:s1]

    pieces: list[np.ndarray] = []
    i = 0
    length = len(sub_v)
    max_f = int(round(max_pause_s / 0.01))
    keep_f = int(round(keep_pause_s / 0.01))
    xf = int(0.015 * sr)

    while i < length:
        if sub_v[i]:
            j = i
            while j < length and sub_v[j]:
                j += 1
            pieces.append(x[(s0 + i) * frame : (s0 + j) * frame])
            i = j
        else:
            j = i
            while j < length and not sub_v[j]:
                j += 1
            gap_f = j - i
            if gap_f > max_f:
                h1 = (keep_f // 2) * frame
                h2 = (keep_f - keep_f // 2) * frame
                p1 = x[(s0 + i) * frame : (s0 + i) * frame + h1 + xf]
                p2 = x[(s0 + j) * frame - h2 - xf : (s0 + j) * frame]
                w = np.linspace(0.0, 1.0, xf, dtype=np.float32)
                mid = p1[-xf:] * (1.0 - w) + p2[:xf] * w
                seg = np.concatenate([p1[:-xf], mid, p2[xf:]])
                pieces.append(seg)
            else:
                pieces.append(x[(s0 + i) * frame : (s0 + j) * frame])
            i = j

    out = np.concatenate(pieces).astype(np.float32)
    fi = int(0.025 * sr)
    fo = int(0.035 * sr)
    if len(out) > fi + fo:
        out[:fi] *= 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fi, dtype=np.float32)))
        out[-fo:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fo, dtype=np.float32)))
    return out


def build_voice_clips() -> tuple[np.ndarray, list[dict]]:
    """Process all 7 scene narrations and place them onto a 60.0s timeline."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Calibrated so every scene keeps a natural ~5.5-5.9 syllables/sec storytelling pace
    # and fits cleanly inside a 60.000s documentary structure with breathing room at cuts.
    scene_cfg = [
        {"id": 1, "tempo": 1.25, "max_p": 0.27, "keep_p": 0.23},
        {"id": 2, "tempo": 1.25, "max_p": 0.34, "keep_p": 0.29},  # preserves "Error." pause
        {"id": 3, "tempo": 1.24, "max_p": 0.27, "keep_p": 0.23},
        {"id": 4, "tempo": 1.21, "max_p": 0.27, "keep_p": 0.23},
        {"id": 5, "tempo": 1.16, "max_p": 0.32, "keep_p": 0.28},  # slower melancholic delivery
        {"id": 6, "tempo": 1.21, "max_p": 0.27, "keep_p": 0.23},
        {"id": 7, "tempo": 1.22, "max_p": 0.26, "keep_p": 0.22},
    ]

    clips: list[np.ndarray] = []
    durs: list[float] = []

    for cfg in scene_cfg:
        idx = cfg["id"]
        src_mp3 = AUDIO_DIR / f"vo_scene{idx}.mp3"
        raw_wav = CACHE_DIR / f"raw_{idx}.wav"
        tight_wav = CACHE_DIR / f"tight_{idx}.wav"
        proc_wav = CACHE_DIR / f"proc_{idx}.wav"

        subprocess.run(
            [ffmpeg, "-y", "-i", str(src_mp3), "-ac", "1", "-ar", str(SR), str(raw_wav)],
            capture_output=True,
            check=True,
        )
        sr_in, data = wavfile.read(raw_wav)
        x = data.astype(np.float32) / 32768.0
        tight = tighten_pauses(x, sr_in, cfg["max_p"], cfg["keep_p"])
        wavfile.write(tight_wav, sr_in, np.clip(tight * 32767.0, -32768, 32767).astype(np.int16))

        # High-grade formant-preserving time-stretch + warm storytelling broadcast EQ & compression
        af_chain = (
            f"rubberband=tempo={cfg['tempo']}:formant=preserved:pitchq=quality:transients=crisp,"
            "highpass=f=65,"
            "equalizer=f=115:t=q:w=1.1:g=2.0,"
            "equalizer=f=3200:t=q:w=1.2:g=1.2,"
            "acompressor=threshold=-19dB:ratio=2.6:attack=12:release=140:makeup=2.5dB,"
            f"aresample={SR}"
        )
        subprocess.run(
            [ffmpeg, "-y", "-i", str(tight_wav), "-af", af_chain, str(proc_wav)],
            capture_output=True,
            check=True,
        )
        _, proc_i16 = wavfile.read(proc_wav)
        proc = proc_i16.astype(np.float32) / 32768.0

        # Normalize RMS across clips for consistent narrator loudness
        rms = float(np.sqrt(np.mean(proc[np.abs(proc) > 0.01] ** 2)))
        target_rms = 0.165
        if rms > 1e-4:
            proc = proc * (target_rms / rms)

        # Gentle fade-in/out after EQ/compression
        fi = int(0.02 * SR)
        fo = int(0.03 * SR)
        proc[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
        proc[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)

        clips.append(proc)
        durs.append(len(proc) / SR)

    total_vo = sum(durs)
    spare = TOTAL_DURATION - total_vo
    if spare < 1.2:
        raise RuntimeError(f"Insufficient breathing room ({spare:.2f}s) for 60s master; total_vo={total_vo:.2f}s")

    # Distribute spare time gracefully: opening lead-in (0.32s), outro ring-out (0.48s),
    # and equal front/back breaths around each of the 6 internal transitions.
    lead_in = 0.32
    tail_out = 0.48
    between_total = spare - lead_in - tail_out
    gap_each = between_total / 6.0  # gap between consecutive voice clips

    voice_mono = np.zeros(TOTAL_SAMPLES, dtype=np.float32)
    timeline: list[dict] = []

    cursor = lead_in
    vo_starts: list[float] = []
    vo_ends: list[float] = []

    for i, clip in enumerate(clips):
        s_sec = cursor
        e_sec = s_sec + len(clip) / SR
        vo_starts.append(s_sec)
        vo_ends.append(e_sec)

        s_idx = int(round(s_sec * SR))
        e_idx = min(TOTAL_SAMPLES, s_idx + len(clip))
        voice_mono[s_idx:e_idx] += clip[: e_idx - s_idx]
        cursor = e_sec + gap_each

    # Scene visual cut points sit right at the midpoint of each inter-scene breath!
    cuts = [0.0]
    for i in range(6):
        cut_t = 0.5 * (vo_ends[i] + vo_starts[i + 1])
        cuts.append(round(cut_t, 3))
    cuts.append(TOTAL_DURATION)

    for i in range(7):
        timeline.append(
            {
                "scene": i + 1,
                "start": cuts[i],
                "end": cuts[i + 1],
                "duration": round(cuts[i + 1] - cuts[i], 3),
                "vo_start": round(vo_starts[i], 3),
                "vo_end": round(vo_ends[i], 3),
                "vo_duration": round(durs[i], 3),
            }
        )

    return voice_mono, timeline


# ---------------------------------------------------------------------------
# Original Cinematic Orchestral Score Synthesis (D minor, 72 BPM, 18 bars = 60s)
# ---------------------------------------------------------------------------

def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def synth_string_section(
    midi_note: float,
    dur: float,
    amp: float = 0.12,
    attack: float = 0.65,
    release: float = 0.85,
    bright: float = 1500.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Warm ensemble bowed strings (6 unison players in stereo with natural vibrato & body resonance)."""
    if rng is None:
        rng = np.random.default_rng(42)
    n_samp = int(round(dur * SR))
    if n_samp <= 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    t = np.arange(n_samp, dtype=np.float32) / SR
    f0 = midi_to_hz(midi_note)

    left = np.zeros(n_samp, dtype=np.float32)
    right = np.zeros(n_samp, dtype=np.float32)

    detunes_cents = [-9.5, -5.0, -1.8, 2.1, 5.4, 9.8]
    pans = [0.18, 0.32, 0.45, 0.56, 0.70, 0.84]

    # Smooth bow envelope
    env = np.ones(n_samp, dtype=np.float32)
    att_n = min(n_samp // 2, max(1, int(attack * SR)))
    rel_n = min(n_samp - att_n, max(1, int(release * SR)))
    env[:att_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att_n, dtype=np.float32)))
    if rel_n > 0:
        env[-rel_n:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, rel_n, dtype=np.float32)))

    max_harm = min(18, int((SR * 0.42) / f0))

    for det, pan in zip(detunes_cents, pans):
        fv = f0 * (2.0 ** (det / 1200.0))
        vib_rate = rng.uniform(4.6, 5.5)
        vib_depth = 0.0022 * np.clip((t - 0.25) / 0.5, 0.0, 1.0)
        vib_phase = rng.uniform(0, 2 * np.pi)
        inst_freq = fv * (1.0 + vib_depth * np.sin(2.0 * np.pi * vib_rate * t + vib_phase))
        phase = 2.0 * np.pi * np.cumsum(inst_freq) / SR

        voice = np.zeros(n_samp, dtype=np.float32)
        for h in range(1, max_harm + 1):
            fh = fv * h
            # Warm wooden string body roll-off
            roll = 1.0 / ((h ** 1.32) * (1.0 + (fh / bright) ** 2.4))
            ph0 = rng.uniform(0, 2 * np.pi)
            voice += (roll * np.sin(h * phase + ph0)).astype(np.float32)

        g_l = math.cos(pan * math.pi * 0.5)
        g_r = math.sin(pan * math.pi * 0.5)
        left += voice * g_l
        right += voice * g_r

    scale = (amp / 3.2) * env
    return left * scale, right * scale


def synth_felt_piano(
    midi_note: float,
    dur: float,
    amp: float = 0.14,
    pan: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Intimate cinematic felt-piano note with soft hammer transient & natural harmonic decay."""
    n_samp = int(round(dur * SR))
    t = np.arange(n_samp, dtype=np.float32) / SR
    f0 = midi_to_hz(midi_note)

    sig = np.zeros(n_samp, dtype=np.float32)
    inharm_b = 0.00018
    partials = [
        (1, 1.00, 2.6),
        (2, 0.44, 2.0),
        (3, 0.20, 1.55),
        (4, 0.09, 1.15),
        (5, 0.04, 0.85),
        (6, 0.018, 0.65),
    ]
    for n, h_amp, tau in partials:
        fn = n * f0 * math.sqrt(1.0 + inharm_b * (n ** 2))
        if fn < SR * 0.45:
            decay = np.exp(-t / tau)
            sig += h_amp * decay * np.sin(2.0 * np.pi * fn * t)

    # Soft felt hammer thump (< 260 Hz, 28 ms)
    thump_env = np.exp(-t / 0.014)
    thump = 0.09 * thump_env * np.sin(2.0 * np.pi * (f0 * 0.5) * t)
    sig += thump

    # Smooth 8 ms attack & cosine tail release
    att = min(n_samp, int(0.008 * SR))
    rel = min(n_samp - att, int(0.18 * SR))
    sig[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    if rel > 0:
        sig[-rel:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, rel, dtype=np.float32)))

    sig *= amp
    return sig * math.cos(pan * math.pi * 0.5), sig * math.sin(pan * math.pi * 0.5)


def synth_spiccato_cello(
    midi_note: float,
    dur: float = 0.36,
    amp: float = 0.085,
    pan: float = 0.42,
) -> tuple[np.ndarray, np.ndarray]:
    """Short rhythmic muted cello ostinato pulse for momentum."""
    n_samp = int(round(dur * SR))
    t = np.arange(n_samp, dtype=np.float32) / SR
    f0 = midi_to_hz(midi_note)

    env = np.exp(-t / 0.14).astype(np.float32)
    att = min(n_samp, int(0.018 * SR))
    env[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)

    sig = np.zeros(n_samp, dtype=np.float32)
    for h, w in [(1, 1.0), (2, 0.58), (3, 0.34), (4, 0.16), (5, 0.08)]:
        sig += w * np.sin(2.0 * np.pi * (f0 * h) * t)

    b, a = signal.butter(2, 900.0 / (SR * 0.5), btype="low")
    sig = signal.lfilter(b, a, sig).astype(np.float32) * env * amp
    return sig * math.cos(pan * math.pi * 0.5), sig * math.sin(pan * math.pi * 0.5)


def synth_warm_brass_pad(
    midi_note: float,
    dur: float,
    amp: float = 0.09,
    pan: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Noble warm French-horn / analog-cinema brass swell for Countach & Revuelto climax."""
    n_samp = int(round(dur * SR))
    t = np.arange(n_samp, dtype=np.float32) / SR
    f0 = midi_to_hz(midi_note)

    swell = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 0.85
    sig_l = np.zeros(n_samp, dtype=np.float32)
    sig_r = np.zeros(n_samp, dtype=np.float32)

    for det, s_pan in [(-4.5, max(0.1, pan - 0.18)), (4.5, min(0.9, pan + 0.18))]:
        fv = f0 * (2.0 ** (det / 1200.0))
        sig = np.zeros(n_samp, dtype=np.float32)
        for h in range(1, 12):
            # Higher harmonics bloom at peak of swell like real brass
            bloom = (swell ** (1.0 + 0.22 * h)) / (h ** 1.18)
            if fv * h < SR * 0.4:
                sig += bloom * np.sin(2.0 * np.pi * fv * h * t)
        b, a = signal.butter(2, 1350.0 / (SR * 0.5), btype="low")
        sig = signal.lfilter(b, a, sig).astype(np.float32)
        sig_l += sig * math.cos(s_pan * math.pi * 0.5)
        sig_r += sig * math.sin(s_pan * math.pi * 0.5)

    return sig_l * (amp * 0.5), sig_r * (amp * 0.5)


def synth_cinema_drum(amp: float = 0.22, dur: float = 1.4) -> tuple[np.ndarray, np.ndarray]:
    """Deep soft-mallet concert bass drum / cinematic sub impact."""
    n_samp = int(round(dur * SR))
    t = np.arange(n_samp, dtype=np.float32) / SR
    # Exponential pitch drop from 86 Hz down to 38 Hz
    freq = 38.0 + 48.0 * np.exp(-t / 0.065)
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-t / 0.34)
    sub = 0.55 * np.sin(2.0 * np.pi * 38.0 * t) * np.exp(-t / 0.55)

    rng = np.random.default_rng(7)
    noise = rng.standard_normal(n_samp).astype(np.float32)
    b, a = signal.butter(2, 220.0 / (SR * 0.5), btype="low")
    mallet = signal.lfilter(b, a, noise) * np.exp(-t / 0.028) * 0.35

    hit = (body + sub + mallet).astype(np.float32)
    att = int(0.006 * SR)
    hit[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    hit *= amp
    return hit, hit.copy()


def add_stereo(
    mix_l: np.ndarray,
    mix_r: np.ndarray,
    seg_l: np.ndarray,
    seg_r: np.ndarray,
    start_s: float,
) -> None:
    s_idx = int(round(start_s * SR))
    if s_idx >= TOTAL_SAMPLES or s_idx + len(seg_l) <= 0:
        return
    if s_idx < 0:
        seg_l = seg_l[-s_idx:]
        seg_r = seg_r[-s_idx:]
        s_idx = 0
    e_idx = min(TOTAL_SAMPLES, s_idx + len(seg_l))
    n = e_idx - s_idx
    mix_l[s_idx:e_idx] += seg_l[:n]
    mix_r[s_idx:e_idx] += seg_r[:n]


def apply_concert_hall_reverb(
    dry_l: np.ndarray, dry_r: np.ndarray, wet: float = 0.34
) -> tuple[np.ndarray, np.ndarray]:
    """True stereo scoring-stage hall impulse response with warm HF damping."""
    rng = np.random.default_rng(1963)
    ir_dur = 2.4
    ir_len = int(ir_dur * SR)
    t = np.arange(ir_len, dtype=np.float32) / SR

    decay = np.exp(-t / 0.62).astype(np.float32)
    ir_l = rng.standard_normal(ir_len).astype(np.float32) * decay
    ir_r = rng.standard_normal(ir_len).astype(np.float32) * decay

    # Pre-delay 24 ms + discrete early hall reflections
    pre = int(0.024 * SR)
    ir_l[:pre] = 0.0
    ir_r[:pre] = 0.0
    for delay_ms, gain in [(19, 0.45), (31, 0.34), (47, 0.28), (67, 0.22)]:
        idx = int(delay_ms * 0.001 * SR)
        if idx < ir_len:
            ir_l[idx] += gain
            ir_r[min(ir_len - 1, idx + int(0.004 * SR))] += gain * 0.95

    # Warm hall high-frequency absorption above 2.8 kHz
    b, a = signal.butter(2, 2800.0 / (SR * 0.5), btype="low")
    ir_l = signal.lfilter(b, a, ir_l).astype(np.float32)
    ir_r = signal.lfilter(b, a, ir_r).astype(np.float32)

    # Normalize IR energy
    norm = math.sqrt(float(np.sum(ir_l ** 2) + 1e-9))
    ir_l /= norm
    ir_r /= norm

    rev_l = signal.fftconvolve(dry_l, ir_l)[: len(dry_l)]
    rev_r = signal.fftconvolve(dry_r, ir_r)[: len(dry_r)]

    out_l = (1.0 - wet) * dry_l + wet * (0.82 * rev_l + 0.18 * rev_r)
    out_r = (1.0 - wet) * dry_r + wet * (0.82 * rev_r + 0.18 * rev_l)
    return out_l.astype(np.float32), out_r.astype(np.float32)


def compose_score(timeline: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """
    Compose a 60.0s 18-bar cinematic documentary score in D minor (72 BPM, 3.333s/bar).
    Aligned to the 4 narrative movements:
      Bars 0-6   (0.0 - 23.3s): Intrigue & Ferruccio's defiance (Scenes 1-2)
      Bars 7-11  (23.3 - 40.0s): Birth of icons: Miura & Countach (Scenes 3-4)
      Bars 12-13 (40.0 - 46.7s): Melancholic trials & resilience (Scene 5)
      Bars 14-16 (46.7 - 56.7s): Heroic V12 climax: Revuelto (Scene 6)
      Bar  17    (56.7 - 60.0s): Resonant D-minor resolution & fade (Scene 7)
    """
    rng = np.random.default_rng(1966)
    mix_l = np.zeros(TOTAL_SAMPLES, dtype=np.float32)
    mix_r = np.zeros(TOTAL_SAMPLES, dtype=np.float32)

    beat = 60.0 / 72.0  # 0.833333s
    bar = 4.0 * beat    # 3.333333s (18 bars = 60.000s exact!)

    # MIDI pitch constants (D minor: D=50, E=52, F=53, G=55, A=57, Bb=58, C=60, C#=61, D4=62)
    # 18-bar chord progression: (bass_midi, [mid_chord_midis],arp_midis, intensity, mode)
    progression = [
        # Act I: Scene 1 & 2 — Restraint, tension, pride
        (38, [50, 57, 62, 65], [62, 65, 69, 74], 0.55, "intro"),   # Bar 0: Dm
        (34, [46, 53, 58, 62], [62, 65, 70, 74], 0.60, "intro"),   # Bar 1: Bbmaj7
        (31, [43, 50, 55, 58], [58, 62, 67, 70], 0.62, "intro"),   # Bar 2: Gm7
        (33, [45, 52, 57, 62], [62, 64, 69, 74], 0.66, "intro"),   # Bar 3: Asus4
        (38, [50, 57, 62, 65], [62, 69, 74, 77], 0.70, "defy"),    # Bar 4: Dm
        (34, [46, 53, 58, 65], [65, 70, 74, 77], 0.74, "defy"),    # Bar 5: Bb
        (33, [45, 52, 57, 61], [61, 64, 69, 73], 0.78, "defy"),    # Bar 6: A7 ("1963...")
        # Act II: Scene 3 (Miura) & Scene 4 (Countach) — Momentum & wonder
        (38, [50, 57, 62, 65], [69, 74, 77, 81], 0.88, "miura"),   # Bar 7: Dm
        (34, [46, 53, 58, 62], [70, 74, 77, 82], 0.90, "miura"),   # Bar 8: Bb
        (29, [41, 48, 53, 60], [69, 72, 77, 81], 0.92, "miura"),   # Bar 9: F
        (36, [48, 55, 60, 64], [67, 72, 76, 79], 0.94, "countach"),# Bar 10: C
        (34, [46, 53, 58, 65], [70, 74, 77, 81], 0.95, "countach"),# Bar 11: Bbmaj7
        (33, [45, 52, 57, 64], [69, 73, 76, 81], 0.88, "countach"),# Bar 12: A
        # Act III: Scene 5 — Melancholic crisis & endurance (~42-47s)
        (31, [43, 50, 55, 58], [62, 67, 70, 74], 0.62, "melanch"), # Bar 13: Gm (bar 13 = 43.3s)
        # Act IV: Scene 6 — Revuelto heroic climax (~46.7-55s)
        (38, [50, 57, 62, 65], [74, 77, 81, 86], 1.05, "climax"),  # Bar 14: Dm (46.67s)
        (34, [46, 53, 58, 65], [74, 77, 82, 86], 1.08, "climax"),  # Bar 15: Bb (50.00s)
        (36, [48, 55, 60, 67], [72, 76, 79, 84], 1.06, "climax"),  # Bar 16: C  (53.33s)
        # Outro: Scene 7 — Final question & warm resolve (56.67-60.0s)
        (38, [50, 57, 62, 64, 65], [69, 74, 76, 81], 0.72, "outro"),# Bar 17: Dm(add9)
    ]

    for b_idx, (bass_m, chord_ms, arp_ms, inten, mode) in enumerate(progression):
        t0 = b_idx * bar
        dur_pad = bar + 0.55  # smooth legato overlap across bars

        # 1. Deep contrabass + cello pedal
        bl, br = synth_string_section(
            bass_m,
            dur_pad,
            amp=0.115 * inten,
            attack=0.45,
            release=0.65,
            bright=750.0,
            rng=rng,
        )
        add_stereo(mix_l, mix_r, bl, br, t0)

        # 2. Warm ensemble string chords (cellos, violas, 2nd violins)
        bright_hz = 1350.0 if mode in ("intro", "melanch", "outro") else 1950.0
        for cm in chord_ms:
            sl, sr_c = synth_string_section(
                cm,
                dur_pad,
                amp=0.072 * inten,
                attack=0.55,
                release=0.75,
                bright=bright_hz,
                rng=rng,
            )
            add_stereo(mix_l, mix_r, sl, sr_c, t0)

        # 3. Intimate felt-piano slow storytelling arpeggios
        if mode in ("intro", "defy", "melanch", "outro"):
            for step_i, pm in enumerate(arp_ms):
                pt = t0 + step_i * beat
                pan_p = 0.36 + 0.09 * step_i
                pl, pr = synth_felt_piano(pm, dur=2.2, amp=0.095 * inten, pan=pan_p)
                add_stereo(mix_l, mix_r, pl, pr, pt)
        elif mode in ("miura", "countach", "climax"):
            # Accentuated piano octave melody touches on beats 1 and 3
            for step_i, pm in [(0, arp_ms[-1]), (2, arp_ms[1])]:
                pt = t0 + step_i * beat
                pl, pr = synth_felt_piano(pm, dur=1.8, amp=0.075 * inten, pan=0.58)
                add_stereo(mix_l, mix_r, pl, pr, pt)

        # 4. Rhythmic muted cello spiccato 8th-note ostinato for driving chapters
        if mode in ("miura", "countach", "climax"):
            eighth = beat * 0.5
            ost_notes = [bass_m + 12, bass_m + 19, bass_m + 24, bass_m + 19] * 2
            for e_i, om in enumerate(ost_notes):
                accent = 1.15 if (e_i % 4 == 0) else (0.92 if e_i % 2 == 0 else 0.72)
                ol, or_c = synth_spiccato_cello(
                    om,
                    dur=0.34,
                    amp=0.068 * inten * accent,
                    pan=0.38 if e_i % 2 == 0 else 0.62,
                )
                add_stereo(mix_l, mix_r, ol, or_c, t0 + e_i * eighth)

        # 5. Noble French-horn / warm analog brass swell on Countach & Climax
        if mode in ("countach", "climax"):
            for hm in [bass_m + 12, bass_m + 19, chord_ms[-1]]:
                hl, hr = synth_warm_brass_pad(
                    hm,
                    dur=bar + 0.3,
                    amp=0.065 * inten,
                    pan=0.5,
                )
                add_stereo(mix_l, mix_r, hl, hr, t0)

        # 6. Deep concert bass drum impacts on dramatic downbeats
        if mode == "defy" and b_idx == 6:
            dl, dr = synth_cinema_drum(amp=0.18)
            add_stereo(mix_l, mix_r, dl, dr, t0)
        elif mode in ("miura", "countach"):
            dl, dr = synth_cinema_drum(amp=0.19)
            add_stereo(mix_l, mix_r, dl, dr, t0)
        elif mode == "climax":
            dl, dr = synth_cinema_drum(amp=0.25)
            add_stereo(mix_l, mix_r, dl, dr, t0)
            dl2, dr2 = synth_cinema_drum(amp=0.16)
            add_stereo(mix_l, mix_r, dl2, dr2, t0 + 2.5 * beat)

    # Subtle cinematic sub-impact right on key scene transitions (Scene 3 Miura, Scene 4 Countach, Scene 6 Revuelto)
    for sc_num, hit_amp in [(3, 0.16), (4, 0.16), (6, 0.22)]:
        sc_start = timeline[sc_num - 1]["start"]
        dl, dr = synth_cinema_drum(amp=hit_amp, dur=1.5)
        add_stereo(mix_l, mix_r, dl, dr, sc_start)

    # Apply lush stereo concert-hall reverb
    mix_l, mix_r = apply_concert_hall_reverb(mix_l, mix_r, wet=0.36)

    # Normalize score peak to healthy headroom before ducking
    peak = max(float(np.max(np.abs(mix_l))), float(np.max(np.abs(mix_r))), 1e-6)
    mix_l = (mix_l / peak) * 0.55
    mix_r = (mix_r / peak) * 0.55

    # Smooth fade-in (0.0 -> 0.8s) and clean cinematic fade-out (58.6 -> 60.0s)
    fi = int(0.80 * SR)
    fo = int(1.40 * SR)
    mix_l[:fi] *= 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fi, dtype=np.float32)))
    mix_r[:fi] *= 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fi, dtype=np.float32)))
    mix_l[-fo:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fo, dtype=np.float32)))
    mix_r[-fo:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fo, dtype=np.float32)))

    return mix_l, mix_r


def duck_and_master(
    voice_mono: np.ndarray,
    music_l: np.ndarray,
    music_r: np.ndarray,
) -> np.ndarray:
    """Apply smooth lookahead sidechain ducking and broadcast limiter."""
    # Compute smooth voice activity envelope (60 ms lookahead, 80 ms attack, 520 ms release)
    win = int(0.02 * SR)
    env = np.convolve(np.abs(voice_mono), np.ones(win, dtype=np.float32) / win, mode="same")

    # Shift envelope slightly earlier for lookahead ducking
    lookahead = int(0.06 * SR)
    env_la = np.pad(env[lookahead:], (0, lookahead), mode="edge")

    active = np.clip(env_la / 0.035, 0.0, 1.0)
    # Smooth with asymmetric attack/release filter in 10ms steps
    step = int(0.005 * SR)
    coarse = active[::step]
    smoothed = np.zeros_like(coarse)
    a_att = math.exp(-0.005 / 0.075)
    a_rel = math.exp(-0.005 / 0.480)
    cur = 0.0
    for idx_c, val in enumerate(coarse):
        if val > cur:
            cur = a_att * cur + (1.0 - a_att) * float(val)
        else:
            cur = a_rel * cur + (1.0 - a_rel) * float(val)
        smoothed[idx_c] = cur

    duck_curve = np.interp(
        np.arange(TOTAL_SAMPLES, dtype=np.float32),
        np.arange(len(smoothed), dtype=np.float32) * step,
        smoothed,
    ).astype(np.float32)

    # Music sits at 0.46 gain during pauses and gently ducks to 0.21 (-13.5 dB under VO) during speech
    music_gain = 0.46 - 0.25 * duck_curve

    # Voice centered with subtle stereo studio air
    vo_gain = 1.08
    out_l = voice_mono * vo_gain + music_l * music_gain
    out_r = voice_mono * vo_gain + music_r * music_gain

    # Transparent soft saturation / limiter so peaks never exceed -1.0 dBFS (0.891)
    ceiling = 0.89
    peak = max(float(np.max(np.abs(out_l))), float(np.max(np.abs(out_r))), 1e-6)
    if peak > ceiling:
        # Soft-knee tanh limiting only above 0.78
        for arr in (out_l, out_r):
            over = np.abs(arr) > 0.78
            arr[over] = np.sign(arr[over]) * (0.78 + 0.11 * np.tanh((np.abs(arr[over]) - 0.78) / 0.11))

    stereo = np.stack([out_l, out_r], axis=1)
    return stereo


def main() -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    print("1) Processing 7 voiceover tracks...")
    voice_mono, timeline = build_voice_clips()

    print("2) Synthesizing 60.0s original cinematic score...")
    music_l, music_r = compose_score(timeline)

    print("3) Mixing & mastering with sidechain ducking...")
    stereo_mix = duck_and_master(voice_mono, music_l, music_r)

    music_stereo = np.stack([music_l, music_r], axis=1)
    wavfile.write(
        AUDIO_DIR / "music_score.wav",
        SR,
        np.clip(music_stereo * 32767.0, -32768, 32767).astype(np.int16),
    )
    wavfile.write(
        AUDIO_DIR / "voice_master.wav",
        SR,
        np.clip(voice_mono * 32767.0, -32768, 32767).astype(np.int16),
    )
    wavfile.write(
        AUDIO_DIR / "final_mix.wav",
        SR,
        np.clip(stereo_mix * 32767.0, -32768, 32767).astype(np.int16),
    )

    timeline_path = DOC_DIR / "timeline.json"
    timeline_path.write_text(json.dumps(timeline, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("Timeline summary:")
    for item in timeline:
        print(
            f"  Scene {item['scene']}: {item['start']:5.2f}s - {item['end']:5.2f}s "
            f"(dur={item['duration']:5.2f}s | VO {item['vo_start']:5.2f}s-{item['vo_end']:5.2f}s)"
        )


if __name__ == "__main__":
    main()
