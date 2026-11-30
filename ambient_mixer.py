#!/usr/bin/env python3
"""
Cozy Ambient Audio Mixer for Long-Form Audiobooks.
Blends gentle studio rain + occasional soft distant thunder at low volume
without attenuating narrator loudness (uses normalize=0 in FFmpeg amix).
"""

import os
import subprocess

SOUNDS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "sounds")
RAIN_FILE = os.path.join(SOUNDS_DIR, "rain.mp3")
THUNDER_FILE = os.path.join(SOUNDS_DIR, "thunder.mp3")


def ensure_sound_assets():
    """Ensure ambient studio audio assets exist locally."""
    import urllib.request

    os.makedirs(SOUNDS_DIR, exist_ok=True)
    tracks = [
        ("rain.mp3", "https://raw.githubusercontent.com/karthiknvd/noctune/main/sounds/rain.mp3"),
        ("thunder.mp3", "https://raw.githubusercontent.com/karthiknvd/noctune/main/sounds/thunder.mp3"),
    ]
    for fname, url in tracks:
        dest = os.path.join(SOUNDS_DIR, fname)
        if not os.path.exists(dest) or os.path.getsize(dest) < 1000:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as r, open(dest, "wb") as f:
                    f.write(r.read())
            except Exception as e:
                print(f"[!] Warning downloading {fname}: {e}", flush=True)


def generate_seamless_rain_loop(output_wav_path: str, loop_seconds: float = 120.0, volume: float = 0.05) -> str:
    """
    Generates an EQ-shaped ambient rain + thunder loop so background sound sits
    cleanly beneath speech frequencies without muddying narration.
    """
    ensure_sound_assets()

    if not os.path.exists(RAIN_FILE):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"anullsrc=r=48000:cl=stereo:d={loop_seconds}",
                output_wav_path,
            ],
            check=True,
        )
        return output_wav_path

    rain_vol = float(volume)
    thunder_vol = rain_vol * 0.70

    if os.path.exists(THUNDER_FILE):
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            RAIN_FILE,
            "-i",
            THUNDER_FILE,
            "-filter_complex",
            f"[0:a]highpass=f=120,lowpass=f=6500,volume={rain_vol:.4f}[r];"
            f"[1:a]lowpass=f=4500,adelay=35000|35000,volume={thunder_vol:.4f}[t];"
            f"[r][t]amix=inputs=2:duration=first:dropout_transition=3:normalize=0[m];"
            f"[m]atrim=0:{int(loop_seconds)},afade=t=in:ss=0:d=2,afade=t=out:st={max(1, int(loop_seconds) - 2)}:d=2[aout]",
            "-map",
            "[aout]",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s16le",
            output_wav_path,
        ]
    else:
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            RAIN_FILE,
            "-filter_complex",
            f"[0:a]highpass=f=120,lowpass=f=6500,volume={rain_vol:.4f},atrim=0:{int(loop_seconds)},afade=t=in:ss=0:d=2,afade=t=out:st={max(1, int(loop_seconds) - 2)}:d=2[aout]",
            "-map",
            "[aout]",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s16le",
            output_wav_path,
        ]

    subprocess.run(cmd, check=True)
    return output_wav_path


def mix_voice_with_ambient(voice_audio_path: str, output_path: str, ambient_type: str = "none", volume: float = 0.0) -> str:
    """Mixes narrator voice track with ambient background using normalize=0 so voice loudness stays untouched."""
    if not ambient_type or ambient_type.lower() == "none" or float(volume or 0.0) <= 0:
        return voice_audio_path

    temp_amb_wav = os.path.join(
        os.path.dirname(os.path.abspath(output_path)),
        f"temp_ambient_{os.getpid()}.wav",
    )
    try:
        generate_seamless_rain_loop(temp_amb_wav, loop_seconds=120.0, volume=volume)

        ext = os.path.splitext(output_path)[1].lower()
        if ext == ".wav":
            codec_args = ["-c:a", "pcm_s16le"]
        elif ext == ".mp3":
            codec_args = ["-c:a", "libmp3lame", "-b:a", "192k"]
        else:
            codec_args = ["-c:a", "libopus", "-b:a", "64k", "-vbr", "on", "-application", "audio"]

        mix_cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-i",
            voice_audio_path,
            "-stream_loop",
            "-1",
            "-i",
            temp_amb_wav,
            "-filter_complex",
            "[0:a]aformat=channel_layouts=stereo[voice];"
            "[1:a]aformat=channel_layouts=stereo[amb];"
            "[voice][amb]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,alimiter=limit=0.95[aout]",
            "-map",
            "[aout]",
            "-ar",
            "48000",
            *codec_args,
            output_path,
        ]
        subprocess.run(mix_cmd, check=True)
        return output_path
    finally:
        if os.path.exists(temp_amb_wav):
            try:
                os.remove(temp_amb_wav)
            except Exception:
                pass
