#!/usr/bin/env python3
"""Monta el vídeo "Curiosidades del mundo del automóvil" (1:30).

Requisitos: pip install imageio-ffmpeg numpy
Uso:        python3 video_curiosidades/build.py
"""
import os
import re
import subprocess
import wave

import imageio_ffmpeg
import numpy as np

FF = imageio_ffmpeg.get_ffmpeg_exe()
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(HERE, "tmp")
OUT = os.path.join(HERE, "curiosidades_automovil.mp4")
FONT_DIR = "/usr/share/fonts/truetype/dejavu"

TOTAL = 90.0       # duración final exacta (1:30)
TEMPO = 1.06       # ligera aceleración de la locución
LEAD = 0.5         # silencio inicial
GAP = 0.35         # pausa entre escenas
XF = 0.6           # duración del fundido entre imágenes
FPS = 30
W, H = 1920, 1080

SCENES = [
    ("01_intro", "01", "CURIOSIDADES DEL MOTOR",
     "¿Crees que lo sabes todo sobre coches? Abróchate el cinturón, porque estas son "
     "algunas de las curiosidades más sorprendentes del mundo del motor."),
    ("02_benz", "02", "1886 · EL PRIMER COCHE",
     "En 1886, Karl Benz patentó el primer automóvil de la historia. Dos años después, "
     "su esposa Bertha lo condujo más de cien kilómetros sin avisarle, y repostó en una "
     "farmacia, que se convirtió en la primera gasolinera del mundo."),
    ("03_multa", "03", "1896 · LA PRIMERA MULTA",
     "La primera multa por exceso de velocidad se puso en Inglaterra en 1896. El conductor "
     "circulaba a unos trece kilómetros por hora: ¡cuatro veces más rápido de lo permitido!"),
    ("05_limpiaparabrisas", "05", "1903 · EL LIMPIAPARABRISAS",
     "El limpiaparabrisas lo inventó una mujer, Mary Anderson, en 1903, después de ver a un "
     "conductor de tranvía asomarse una y otra vez para quitar la nieve del cristal."),
    ("06_fordt", "06", "FORD MODELO T",
     "Henry Ford decía que podías tener el Modelo T del color que quisieras, siempre que "
     "fuera negro. ¿El motivo? La pintura negra se secaba antes y aceleraba la producción."),
    ("07_aparcado", "07", "TOYOTA COROLLA · +50 MILLONES",
     "El coche más vendido de la historia es el Toyota Corolla, con más de cincuenta millones "
     "de unidades. Y curiosamente, un coche pasa alrededor del noventa y cinco por ciento de "
     "su vida aparcado."),
    ("08_hiper", "08", "+490 KM/H",
     "En 2019, un Bugatti Chiron superó los cuatrocientos noventa kilómetros por hora. Y tú, "
     "¿cuál de estas curiosidades no conocías? Cuéntanoslo en los comentarios."),
]


def run(args):
    subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def duration(path):
    out = subprocess.run([FF, "-i", path], capture_output=True, text=True).stderr
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", out).groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


def ass_time(t):
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def chunks(text, maxlen=80):
    """Divide la narración en frases cortas para los subtítulos."""
    parts = re.split(r"(?<=[.!?:])\s+", text)
    out = []
    for p in parts:
        while len(p) > maxlen:
            cut = p.rfind(", ", 0, maxlen)
            if cut < 20:
                cut = p.rfind(" ", 0, maxlen)
                out.append(p[:cut])
                p = p[cut + 1:]
            else:
                out.append(p[:cut + 1])
                p = p[cut + 2:]
        out.append(p)
    return out


def make_music(path, total):
    """Pad ambiental suave (Am - F - C - G) generado por síntesis."""
    sr = 44100
    t = np.arange(int(sr * total)) / sr
    chords = [
        [220.00, 261.63, 329.63],  # Am
        [174.61, 220.00, 261.63],  # F
        [196.00, 261.63, 329.63],  # C
        [196.00, 246.94, 293.66],  # G
    ]
    bar = 4.0
    sig = np.zeros_like(t)
    n_bars = int(np.ceil(total / bar)) + 1
    for b in range(n_bars):
        start = b * bar - 0.5
        seg = (t >= start) & (t < start + bar + 1.0)
        tt = t[seg] - start
        env = np.minimum(1, tt / 0.8) * np.minimum(1, np.maximum(0, (bar + 1.0 - tt) / 1.0))
        notes = chords[b % 4]
        voice = np.zeros_like(tt)
        for f in notes:
            for det in (-0.6, 0.6):
                voice += np.sin(2 * np.pi * (f + det) * tt)
                voice += 0.25 * np.sin(2 * np.pi * 2 * (f + det) * tt)
        voice += 0.8 * np.sin(2 * np.pi * notes[0] / 2 * tt)  # bajo
        sig[seg] += voice * env
    # pulso suave tipo latido cada media negra (120 bpm)
    beat = 0.5
    ph = np.mod(t, beat)
    kick = np.sin(2 * np.pi * (55 + 60 * np.exp(-ph * 30)) * ph) * np.exp(-ph * 9)
    sig = sig / np.max(np.abs(sig)) * 0.6 + kick * 0.35
    fade = np.minimum(1, t / 2.0) * np.minimum(1, (total - t) / 3.0)
    sig = sig * fade
    sig = sig / np.max(np.abs(sig)) * 0.9
    data = (sig * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())


def main():
    os.makedirs(TMP, exist_ok=True)

    # 1) Locución: acelerar ligeramente y medir
    durs = []
    for _, a, _, _ in SCENES:
        dst = os.path.join(TMP, f"v{a}.wav")
        run(["-i", os.path.join(HERE, "audio", f"{a}.mp3"),
             "-af", f"atempo={TEMPO}", "-ar", "44100", "-ac", "1", dst])
        durs.append(duration(dst))
    speech = sum(durs)
    extra = TOTAL - (LEAD + speech + GAP * (len(SCENES) - 1))
    assert extra > 0.5, f"La locución es demasiado larga: {speech:.2f}s"
    print(f"Locución {speech:.2f}s, cola final {extra:.2f}s")

    # Tiempos de inicio de cada locución y duración de cada escena
    starts, t = [], LEAD
    for d in durs:
        starts.append(t)
        t += d + GAP
    bounds = [0.0] + [s - GAP / 2 for s in starts[1:]] + [TOTAL]
    scene_len = [bounds[i + 1] - bounds[i] for i in range(len(SCENES))]

    # 2) Pista de voz completa
    inputs, filt = [], []
    for i, (_, a, _, _) in enumerate(SCENES):
        inputs += ["-i", os.path.join(TMP, f"v{a}.wav")]
        ms = int(starts[i] * 1000)
        filt.append(f"[{i}:a]adelay={ms}|{ms}[d{i}]")
    mix = "".join(f"[d{i}]" for i in range(len(SCENES)))
    filt.append(f"{mix}amix=inputs={len(SCENES)}:normalize=0,apad,atrim=0:{TOTAL}[vo]")
    voice = os.path.join(TMP, "voice.wav")
    run([*inputs, "-filter_complex", ";".join(filt), "-map", "[vo]", voice])

    # 3) Música + mezcla final
    music = os.path.join(TMP, "music.wav")
    make_music(music, TOTAL)
    mixwav = os.path.join(TMP, "mix.wav")
    run(["-i", voice, "-i", music, "-filter_complex",
         "[1:a]volume=0.10,lowpass=f=3000[m];[0:a]volume=1.0[v];"
         "[v][m]amix=inputs=2:normalize=0,alimiter=limit=0.95[a]",
         "-map", "[a]", "-ar", "44100", "-ac", "2", mixwav])

    # 4) Clips de imagen con efecto Ken Burns
    clips = []
    for i, (img, _, _, _) in enumerate(SCENES):
        L = scene_len[i] + (XF if i < len(SCENES) - 1 else 0)
        frames = int(round(L * FPS))
        z_in = i % 2 == 0
        zexpr = (f"1+0.12*on/{frames}" if z_in else f"1.12-0.12*on/{frames}")
        dst = os.path.join(TMP, f"c{i}.mp4")
        run(["-loop", "1", "-framerate", str(FPS), "-i",
             os.path.join(HERE, "img", f"{img}.jpg"),
             "-vf", (f"scale={W*2}:{H*2}:force_original_aspect_ratio=increase,"
                     f"crop={W*2}:{H*2},"
                     f"zoompan=z='{zexpr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
                     f":d={frames}:s={W}x{H}:fps={FPS},format=yuv420p"),
             "-frames:v", str(frames), "-c:v", "libx264", "-preset", "veryfast",
             "-crf", "18", dst])
        clips.append(dst)

    # 5) Subtítulos y rótulos (ASS)
    ass = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Sub,DejaVu Sans,54,&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,"
        "100,100,0,0,1,3.5,1.5,2,160,160,70,1",
        "Style: Tag,DejaVu Sans,46,&H00FFFFFF,&H00FFFFFF,&H000030E0,&H000030E0,1,0,0,0,"
        "100,100,2,0,3,14,0,7,70,70,60,1",
        "Style: Num,DejaVu Sans,34,&H0000C8FF,&H00FFFFFF,&H00000000,&H80000000,1,0,0,0,"
        "100,100,4,0,1,2,1,7,78,78,140,1",
        "Style: Title,DejaVu Sans,110,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,1,0,0,0,"
        "100,100,4,0,1,5,3,5,100,100,0,1",
        "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    # Título de apertura
    ass.append(f"Dialogue: 1,{ass_time(0.3)},{ass_time(starts[1] - 0.6)},Title,,0,0,0,,"
               r"{\fad(500,500)\pos(960,470)}CURIOSIDADES" r"\N{\fs80\c&H0000C8FF&}DEL MUNDO DEL MOTOR")
    for i, (_, _, tag, text) in enumerate(SCENES):
        s0, s1 = bounds[i] + 0.3, bounds[i + 1] - 0.2
        if i > 0:
            ass.append(f"Dialogue: 2,{ass_time(s0)},{ass_time(s1)},Num,,0,0,0,,"
                       r"{\fad(300,300)}" f"CURIOSIDAD #{i}")
            ass.append(f"Dialogue: 2,{ass_time(s0)},{ass_time(s1)},Tag,,0,0,0,,"
                       r"{\fad(300,300)\move(40,200,70,200,0,350)}" f" {tag} ")
        parts = chunks(text)
        total_chars = sum(len(p) for p in parts)
        t = starts[i]
        for p in parts:
            d = durs[i] * len(p) / total_chars
            ass.append(f"Dialogue: 0,{ass_time(t)},{ass_time(t + d)},Sub,,0,0,0,,{p}")
            t += d
    ass_path = os.path.join(TMP, "subs.ass")
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write("\n".join(ass) + "\n")

    # 6) Encadenar clips con fundidos, añadir viñeta, subtítulos y audio
    inputs = []
    for c in clips:
        inputs += ["-i", c]
    filt, prev, off = [], "[0:v]", 0.0
    for i in range(1, len(clips)):
        off += scene_len[i - 1]
        filt.append(f"{prev}[{i}:v]xfade=transition=fade:duration={XF}:offset={off:.3f}[x{i}]")
        prev = f"[x{i}]"
    filt.append(f"{prev}vignette=PI/5,fade=t=in:st=0:d=0.8,fade=t=out:st={TOTAL-1.2}:d=1.2,"
                f"subtitles={ass_path}:fontsdir={FONT_DIR},format=yuv420p[v]")
    run([*inputs, "-i", mixwav, "-filter_complex", ";".join(filt),
         "-map", "[v]", "-map", f"{len(clips)}:a", "-t", str(TOTAL),
         "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-r", str(FPS),
         "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", OUT])
    print("OK ->", OUT, f"({duration(OUT):.2f}s)")


if __name__ == "__main__":
    main()
