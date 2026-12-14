#!/usr/bin/env python3

import os
import re
import sys

# `dream.py --web` runs DREAM in the browser instead: starts app.py if needed and
# opens /dream.html. Handled here, before the heavy imports below (torch, pygame…).
if "--web" in sys.argv:
    import web_launcher
    web_launcher.run()
    sys.exit(0)

# Disable torch.compile / TorchDynamo entirely — Triton is not available on
# Windows, so every compile attempt would fail and fall back to eager anyway.
# Setting this before any torch import avoids all compile overhead and noise.
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
import time
import tempfile
import subprocess
import requests
import wave
import numpy as np
from rich.console import Console
from rich.panel import Panel
import threading
import json
import math
import socket
import ipaddress
from concurrent.futures import ThreadPoolExecutor, as_completed
from rich.markup import escape
import random
from collections import deque
import surveillance

import pygame
import psutil

try:
    import torch
except ImportError:
    torch = None
import dream_device   # Device in config.json: CPU or GPU for all of DREAM
import dream_wake     # InstantWake in config.json: how many calls it takes to wake her
CUDA_AVAILABLE = dream_device.use_gpu()   # (name kept: it means "run on the GPU")

try:
    import cv2
    CV2_AVAILABLE = True
except Exception as _cv2_err:
    CV2_AVAILABLE = False
    _cv2_import_error = str(_cv2_err)
else:
    _cv2_import_error = ""

try:
    from scapy.all import ARP, Ether, srp, conf as scapy_conf
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False

console = Console()

from dream_memory import extract_memories, remember, memory_prompt_block
import depth_effect
import dream_addons

# ==================== PLATFORM ====================
IS_WINDOWS = sys.platform == "win32"

# ==================== PATHS ====================
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIO_DIR  = os.path.join(BASE_DIR, "audio")
VOICES_DIR = os.path.join(BASE_DIR, "voices")
IMG_DIR    = os.path.join(BASE_DIR, "images")
VIDEOS_DIR = os.path.join(BASE_DIR, "videos")
AUDIO_FILE = os.path.join(AUDIO_DIR, "stt.wav")
WAKE_FILE  = os.path.join(AUDIO_DIR, "wake.wav")

# MuseTalk reference video for lipsync
MUSETALK_TALK_VIDEO = os.path.join(VIDEOS_DIR, "musetalk_talk.mp4")
# Sleeping video shown while in sleep state
SLEEPING_VIDEO      = os.path.join(VIDEOS_DIR, "sleeping.mp4")
# Played once, force-video priority, on program startup only — a silent cold
# open before DREAM actually speaks. Carries its own bundled audio (not TTS) —
# see STARTUP_INTRO_AUDIO — so it plays independently of speak()/Piper.
# Wake-from-sleep does NOT use this; waking (mmWave presence or the spoken
# "wake up" word) just talks normally, same as any other response — see
# speak()'s plain "talking" pool fallback.
STARTUP_INTRO_VIDEO = os.path.join(VIDEOS_DIR, "intro1.mp4")   # the fallback; _pick_intro() picks one
STARTUP_INTRO_AUDIO = os.path.join(AUDIO_DIR,  "intro1.wav")


def _pick_intro():
    """A random intro*.mp4 from videos/ each start-up, with its own audio/<name>.wav if there is one."""
    try:
        clips = sorted(f for f in os.listdir(VIDEOS_DIR) if f.startswith("intro") and f.endswith(".mp4"))
    except OSError:
        clips = []
    if not clips:
        return STARTUP_INTRO_VIDEO, STARTUP_INTRO_AUDIO
    name = random.choice(clips)
    return os.path.join(VIDEOS_DIR, name), os.path.join(AUDIO_DIR, name[:-4] + ".wav")
# MuseTalk output goes here (temp, overwritten each turn)
MUSETALK_OUT_DIR    = os.path.join(BASE_DIR, "musetalk_out")
os.makedirs(MUSETALK_OUT_DIR, exist_ok=True)

# Pre-generated startup lipsync video + audio (generated once, reused every run)
STARTUP_TEXT = "DREAM online. Say Hey DREAM to wake me."
STARTUP_VID  = os.path.join(VIDEOS_DIR, "startup_intro.mp4")
STARTUP_WAV  = os.path.join(AUDIO_DIR,  "startup.wav")

# Lipsync cache: short fixed responses pre-generated on first use
# {text: (wav_path, vid_path)} — populated by _init_lipsync_cache() at startup
_lipsync_cache: dict = {}
_CACHE_YES_WAV = os.path.join(AUDIO_DIR,  "cache_yes.wav")
_CACHE_YES_VID = os.path.join(VIDEOS_DIR, "cache_yes_lipsync.mp4")
_CACHE_BYE_WAV = os.path.join(AUDIO_DIR,  "cache_bye.wav")
_CACHE_BYE_VID = os.path.join(VIDEOS_DIR, "cache_bye_lipsync.mp4")
# What she'll say about her dream, rendered while she's still asleep (prepare_speech())
_CACHE_DREAM_WAV = os.path.join(AUDIO_DIR,  "cache_dream.wav")
_CACHE_DREAM_VID = os.path.join(VIDEOS_DIR, "cache_dream_lipsync.mp4")
_dream_cache_text = None


def _init_lipsync_cache():
    """Populate _lipsync_cache with any pre-built response videos."""
    entries = [
        ("Yes?",       _CACHE_YES_WAV, _CACHE_YES_VID),
        ("Goodbye.",   _CACHE_BYE_WAV, _CACHE_BYE_VID),
        (STARTUP_TEXT, STARTUP_WAV,    STARTUP_VID),
    ]
    for text, wav, vid in entries:
        if os.path.exists(wav) and os.path.exists(vid):
            _lipsync_cache[text] = (wav, vid)
            console.print(f"[dim]Lipsync cache: {os.path.basename(vid)}[/dim]")


def _save_lipsync_cache(text: str, wav_src: str, vid_src: str,
                        wav_dst: str, vid_dst: str):
    """Copy generated wav+vid to permanent cache paths and register them."""
    import shutil
    try:
        shutil.copy(wav_src, wav_dst)
        shutil.copy(vid_src, vid_dst)
        _lipsync_cache[text] = (wav_dst, vid_dst)
        console.print(f"[green]Cached lipsync:[/green] {os.path.basename(vid_dst)}")
    except Exception as e:
        console.print(f"[yellow]Cache save failed: {e}[/yellow]")

if IS_WINDOWS:
    VENV_DIR  = os.path.join(BASE_DIR, "venv311")
    PIPER_BIN = os.path.join(VENV_DIR, "Scripts", "piper.exe")
else:
    VENV_DIR  = os.path.join(BASE_DIR, "venv")
    PIPER_BIN = os.path.join(VENV_DIR, "bin", "piper")

os.makedirs(AUDIO_DIR, exist_ok=True)

import surveillance

surveillance.start_surveillance()
surveillance.start_motion_detection()

# ==================== CONFIG ====================
OLLAMA_URL     = "http://localhost:11434/api/generate"
import dream_models
import dream_fleet   # "tell NORA to stop the music", and TINA's kind of work handed to TINA
import dream_aura    # the weather, or a robot's temperature: asked of AURA, the weather station (in Brainfuck first)
MODEL          = dream_models.llm()   # LlmModel in config.json (options.py)
SAMPLE_RATE    = 16000
CHANNELS       = 1
RECORD_SECONDS = 16
WAKE_SECONDS   = 3
RMS_THRESHOLD  = 200

FLIRT_IDLE_TIMEOUT = 600   # 10 minutes — flirt attention grab
SLEEP_IDLE_TIMEOUT = 900   # 15 minutes — fall asleep

# mmWave sensor (dream_sensors.ino) — presence keeps DREAM awake and,
# while asleep, wakes her up exactly like the "wake up" spoken word. The
# PIR on that same board is alarm-only and isn't read here. The serial port
# itself is owned by app.py — see the sensor section below.

# Distance bands (meters) for the wake-up greeting — see _wake_greeting().
NEAR_DISTANCE_M = 1.0
FAR_DISTANCE_M  = 3.0

WAKE_WORDS = [
    "hey dream", "hey, dream", "hi dream", "hi, dream",
    "okay dream", "ok dream", "dream",
]

# Wake words used only while sleeping
SLEEP_WAKE_WORDS = ["wake up", "wake up dream", "wake up, dream"]

WIFI_TRIGGERS = [
    "check wifi", "check the wifi", "wifi scan", "scan wifi",
    "scan the wifi", "who's on the wifi", "who is on the wifi",
    "check network", "network scan", "check connections",
    "what devices", "list devices", "show devices",
]

STATS_TRIGGERS = [
    "system stats", "cpu usage", "ram usage", "memory usage",
    "disk usage", "how's the system", "system status",
    "how are you doing", "check stats", "check the stats",
    "temperature", "cpu temp", "how hot", "system health",
]

# ── Alarm + RGB lights (dream_sensors.ino, voice-controlled) ──────────────────
ALARM_OFF_TRIGGERS = [
    "turn off the alarm", "disable the alarm", "disarm the alarm",
    "alarm off", "stop the alarm",
]
ALARM_ON_TRIGGERS = [
    "turn on the alarm", "enable the alarm", "arm the alarm", "alarm on",
]

LIGHT_OFF_TRIGGERS = [
    "lights off", "turn off the lights", "turn the lights off", "lights out",
]
LIGHT_RAINBOW_TRIGGERS = [
    "rainbow lights", "lights rainbow", "make the lights rainbow",
    "rainbow mode", "party lights",
]
# Pong on the RGB shield: you steer from her pages (static/js/pong.js), app.py trash-talks the points
PONG_TRIGGERS = ["play pong", "lets play pong", "let's play pong", "start pong", "pong time"]
PONG_STOP_TRIGGERS = ["stop pong", "stop playing pong", "no more pong", "quit pong", "end pong"]
# Sent to the board as "RGB <NAME>" — dream_sensors.ino owns the actual RGB values.
LIGHT_COLOR_NAMES = [
    "red", "green", "blue", "yellow", "orange", "purple", "pink", "cyan", "white",
]

def _match_light_color(lower: str) -> str | None:
    """Only matches a color when it's clearly about the lights, so ordinary
    chat ("I like the color blue") doesn't accidentally trigger the RGB board."""
    if not re.search(r"\blight(s)?\b|\bmake it\b|\bturn it\b", lower):
        return None
    for name in LIGHT_COLOR_NAMES:
        if re.search(rf"\b{name}\b", lower):
            return name
    return None

with open(os.path.join(BASE_DIR, "config.json")) as f:
    config = json.load(f)

CHAR_NAME       = config["Config"]["DREAM"]["CharName"]
SYSTEM_PROMPT   = config["Config"]["DREAM"]["SystemPrompt"].format(name=CHAR_NAME)
LIPSYNC_ENABLED = config["Config"]["DREAM"].get("LipsyncEnabled", True)
# LipsyncEngine: what runs MuseTalk. auto: PyTorch on an NVIDIA card (CUDA); without CUDA (AMD, Intel) its ONNX
# copy on the GPU through DirectML when it's there (scripts/musetalk_onnx.py); otherwise PyTorch on the CPU.
# torch / onnx pick one.
LIPSYNC_ENGINE = config["Config"]["DREAM"].get("LipsyncEngine", "auto")
# --type: what you say comes in as typed lines (stdin) instead of the microphone - no wake word needed.
# For trying her out without a mic, and for tests. She still speaks, with lip-sync.
TYPE_MODE = "--type" in sys.argv
# 2.5D parallax on the avatar videos (depth_effect.py); off unless Enabled is true
DEPTH_EFFECT    = {**depth_effect.DEFAULTS, **config["Config"]["DREAM"].get("DepthEffect", {})}

print("CharName:", CHAR_NAME)
print("SystemPrompt:", SYSTEM_PROMPT)
console.print(f"[cyan]CUDA available:[/cyan] {CUDA_AVAILABLE} "
              f"({'GPU: ' + torch.cuda.get_device_name(0) if CUDA_AVAILABLE else 'CPU only'})")

# ==================== VOICE MODEL ====================

def find_voice_model():
    return dream_models.voice_path()   # Voice in config.json, else the first in voices/

VOICE_MODEL = find_voice_model()

# ==================== PIPER SAMPLE RATE DETECTION ====================

def get_piper_sample_rate():
    if VOICE_MODEL is None:
        return 22050
    json_path = VOICE_MODEL + ".json"
    if os.path.exists(json_path):
        try:
            with open(json_path, encoding="utf-8") as fh:
                cfg = json.load(fh)
            sr = cfg.get("audio", {}).get("sample_rate")
            if sr:
                console.print(f"[dim]Piper voice sample rate: {sr} Hz[/dim]")
                return int(sr)
        except Exception as e:
            console.print(f"[yellow]Could not read piper json config: {e}[/yellow]")
    console.print("[yellow]Piper json config not found — assuming 22050 Hz[/yellow]")
    return 22050

# ==================== INNER LIFE (dream_mind) ====================
# Mood, needs, memory, dreams, initiative. Optional: if it can't load, DREAM runs as before.
try:
    from dream_mind import get_mind, llm as mind_llm, voice as mind_voice
    mind_llm.configure(model=MODEL, url=OLLAMA_URL)
    MIND = get_mind()
except Exception as _mind_error:
    MIND = mind_llm = mind_voice = None
    console.print(f"[yellow]Inner life unavailable ({_mind_error}) - running without it[/yellow]")

# ==================== SHARED STATE ====================
_state = {
    "value":        "idle",
    "running":      True,
    "wake_active":  False,
    "last_wake_ts": time.time(),
    "flirt_played": False,
    "force_video":  None,
    "sleeping":     False,          # True when in sleep state
    "deep_dream_thread": None,      # background deep dream worker
    "sensor_wake":  False,          # set by serial_watcher() on mmWave PRESENT while sleeping
    "distance_m":   None,           # last mmWave range reading, in meters
    "presence_seen": False,         # mmWave PRESENT currently active — for the ABSENT farewell edge
    "show_thoughts": bool(config["Config"]["DREAM"].get("ShowThoughts", False)),   # T toggles it
    "show_ui":      False,          # her status and captions over the video; Space toggles it
    "caption":      ("", 0.0),      # (her last line, when she said it), shown while show_ui is on
}

# Her thoughts (TINA's reasoning, what RIFT answered...): on screen when "Show thoughts"
# is on, never spoken.
_thoughts = deque(maxlen=14)

def _thought(text):
    _thoughts.append((time.time(), text))
    console.print(f"[dim magenta]  {escape(text[:300])}[/dim magenta]")

def set_state(s):
    _state["value"] = s

def touch_interaction():
    """Call whenever the user actually interacts — resets all idle timers."""
    _state["last_wake_ts"] = time.time()
    _state["flirt_played"] = False

# ==================== VIDEO POOL HELPERS ====================

def _glob_videos(prefix):
    if not os.path.isdir(VIDEOS_DIR):
        return []
    return sorted(
        os.path.join(VIDEOS_DIR, f)
        for f in os.listdir(VIDEOS_DIR)
        if f.startswith(prefix) and f.endswith(".mp4")
    )

VIDEO_POOLS = {}

def build_video_pools():
    global VIDEO_POOLS
    VIDEO_POOLS = {
        "idle":       _glob_videos("idle"),
        "listening":  _glob_videos("listening"),
        "thinking":   _glob_videos("thinking"),
        "talking":    _glob_videos("talking"),
        "flirtytalk": _glob_videos("flirtytalk"),
        "sleeping":   [SLEEPING_VIDEO] if os.path.exists(SLEEPING_VIDEO) else [],
    }
    VIDEO_POOLS = dream_addons.pools(VIDEO_POOLS)   # an add-on may play its own clips for some states
    for k, v in VIDEO_POOLS.items():
        console.print(f"[dim]  {k}: {len(v)} video(s)[/dim]")

# ==================== DEEP DREAM (background, runs while sleeping) ====================

def _run_deep_dream_background():
    """
    Spawns deep_dream_batch processing while DREAM is asleep.
    Runs in a daemon thread so it stops when the main process exits.
    Will stop as soon as _state["sleeping"] flips back to False.
    """
    try:
        # Import lazily so deep dream deps don't affect startup if missing
        from types import ModuleType
        import importlib.util

        batch_path = os.path.join(BASE_DIR, "deep_dream_batch.py")
        if not os.path.exists(batch_path):
            console.print("[yellow]deep_dream_batch.py not found — skipping deep dream[/yellow]")
            return

        console.print("[magenta]Deep dream started (sleeping)[/magenta]")

        # Build a dreams output directory timestamped to this sleep session
        dream_ts = time.strftime("%Y%m%d_%H%M%S")
        dream_input = os.path.join(BASE_DIR, "output", "dreams", f"dream_{dream_ts}_interpolate")
        os.makedirs(dream_input, exist_ok=True)

        # Run deep_dream_batch as a subprocess so it can use its own TF session
        # and we can terminate it cleanly when woken
        proc = subprocess.Popen(
            [sys.executable, batch_path, dream_input],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True
        )

        while _state["sleeping"] and proc.poll() is None:
            line = proc.stdout.readline()
            if line:
                console.print(f"[dim][DeepDream] {line.rstrip()}[/dim]")
            time.sleep(0.05)

        if proc.poll() is None:
            proc.terminate()
            console.print("[magenta]Deep dream terminated (woke up)[/magenta]")
        else:
            console.print("[magenta]Deep dream finished[/magenta]")

    except Exception as e:
        console.print(f"[red]Deep dream error: {e}[/red]")


def enter_sleep():
    """Transition into sleep state."""
    if _state["sleeping"]:
        return
    console.print("[blue]DREAM is falling asleep...[/blue]")
    _state["sleeping"] = True
    SLEEPER.fell_asleep()
    set_state("sleeping")
    # Dreaming is the mind's job now (dream_mind/dreaming.py + dream_images.py): consolidation, a dream
    # built from her memories, and a painting of it. The old batch script is only a fallback.
    if not MIND:
        t = threading.Thread(target=_run_deep_dream_background, daemon=True)
        t.start()
        _state["deep_dream_thread"] = t


SLEEPER = dream_wake.Sleeper(lambda: MIND)   # tired, deep asleep: it can take a few calls


def _mumble(text):
    """A sleepy line said without waking: her voice only, the sleeping loop keeps playing."""
    console.print(f"[blue]DREAM (asleep):[/blue] {text}")
    _state["caption"] = (text, time.time())
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=AUDIO_DIR)
    tmp.close()
    try:
        if _synthesize(text, tmp.name) and os.path.getsize(tmp.name) > 100:
            _play_wav(tmp.name)
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


def _call_while_asleep(why):
    """A call ("wake up", her name) or someone at the sensor while she sleeps. True: she's up."""
    woke, said = SLEEPER.nudge()
    if woke:
        console.print(f"[bold green]{why} - DREAM is waking up![/bold green]")
        _state["wake_line"] = said   # her groggy greeting after a few calls (None: the usual "Yes?")
        return True
    console.print(f"[dim]{why} - she stirs but sleeps on.[/dim]")
    if said:
        _mumble(said)
    return False


def exit_sleep():
    """Wake DREAM back up."""
    if not _state["sleeping"]:
        return
    console.print("[bold green]DREAM is waking up![/bold green]")
    _state["sleeping"] = False
    set_state("idle")
    touch_interaction()

# ==================== MUSETALK LIPSYNC ====================

# MuseTalk models are loaded once at startup (same pattern as musetalk.py)
_musetalk_loaded = False
_mt_vae = _mt_unet = _mt_pe = _mt_audio_processor = _mt_whisper = None
_mt_onnx = None        # musetalk_onnx.MuseTalkOnnx when LipsyncEngine runs MuseTalk through ONNX Runtime
_mt_device = None
_mt_weight_dtype = None
_mt_timesteps = None
_musetalk_lock = threading.Lock()   # prevents concurrent GPU inference

# Reference-video caches — populated once on first run_musetalk() call
_mt_ref_cycle  = None   # (frame_list_cycle, coord_list_cycle, latent_list_cycle)
_mt_ref_fp     = None   # FaceParsing instance (reused across calls)
_mt_ref_blend  = None   # a PreparedBlend per reference frame (cycle order; None where there's no face)
_mt_ref_fps    = 25.0   # fps of musetalk_talk.mp4
_mt_timesteps = None

def _load_musetalk():
    """Lazy-load MuseTalk models once. Skips gracefully if not installed."""
    global _musetalk_loaded, _mt_vae, _mt_unet, _mt_pe
    global _mt_audio_processor, _mt_whisper
    global _mt_device, _mt_weight_dtype, _mt_timesteps, _mt_onnx

    if _musetalk_loaded:
        return True

    # scripts/ directory contains the musetalk package
    scripts_dir = os.path.join(BASE_DIR, "scripts")
    if not os.path.isdir(scripts_dir):
        console.print("[yellow]scripts/ not found — lipsync disabled[/yellow]")
        return False
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    models_dir = os.path.join(BASE_DIR, "models")

    try:
        import torch
        from transformers import WhisperModel
        from musetalk.utils.audio_processor import AudioProcessor
        from musetalk.models.vae import VAE
        from musetalk.models.unet import UNet, PositionalEncoding

        import musetalk_onnx
        use_onnx = LIPSYNC_ENGINE == "onnx" or (
            LIPSYNC_ENGINE == "auto" and not CUDA_AVAILABLE and dream_device.choice() != "cpu"
            and bool(musetalk_onnx.gpu_provider()))
        if use_onnx and not musetalk_onnx.available():
            console.print("[yellow]MuseTalk's ONNX copy isn't made yet (python scripts/musetalk_onnx.py --export "
                          "on a PC with CUDA) - using PyTorch[/yellow]")
            use_onnx = False

        _mt_device       = torch.device("cuda" if CUDA_AVAILABLE and not use_onnx else "cpu")
        _mt_weight_dtype = torch.float16 if _mt_device.type == "cuda" else torch.float32

        # Instantiate directly with absolute paths (bypasses load_all_model's
        # relative-path construction that only works from the project root)
        _mt_vae  = VAE(model_path=os.path.join(models_dir, "sd-vae"))   # encodes her reference frames (cached)
        _mt_vae.vae = _mt_vae.vae.to(_mt_device).to(_mt_weight_dtype)
        whisper_path = os.path.join(models_dir, "whisper")
        _mt_audio_processor = AudioProcessor(feature_extractor_path=whisper_path)

        if use_onnx:
            # the three networks per line on any GPU (DirectML: NVIDIA, AMD, Intel)
            _mt_onnx    = musetalk_onnx.MuseTalkOnnx()
            _mt_whisper = musetalk_onnx.WhisperShim(_mt_onnx)
            console.print(f"[green]OK[/green] MuseTalk through ONNX Runtime ({_mt_onnx.provider})")
        else:
            _mt_unet = UNet(
                unet_config=os.path.join(models_dir, "musetalkV15", "musetalk.json"),
                model_path=os.path.join(models_dir, "musetalkV15", "unet.pth"),
                device=_mt_device,
            )
            _mt_pe = PositionalEncoding(d_model=384)
            _mt_pe         = _mt_pe.to(_mt_device).to(_mt_weight_dtype)
            _mt_unet.model = _mt_unet.model.to(_mt_device).to(_mt_weight_dtype)
            _mt_whisper = WhisperModel.from_pretrained(whisper_path)
            _mt_whisper = _mt_whisper.to(device=_mt_device, dtype=_mt_weight_dtype).eval()
            _mt_whisper.requires_grad_(False)
            _mt_timesteps = torch.tensor([0], device=_mt_device)
            console.print(f"[green]OK[/green] MuseTalk models on {_mt_device}")

        # Build reference-video cache while still in this background thread.
        # _musetalk_loaded is only set True once the cache is ready, so
        # run_musetalk() will never be called before this completes.
        _build_ref_cache()
        # MuseTalk's face detector turns cuDNN's autotuner on for everything; with it every new batch shape (the
        # last, short batch of each line) is timed afresh - seconds on the first line. The fixed choice is as fast.
        torch.backends.cudnn.benchmark = False
        if _mt_ref_cycle is not None:
            _warm_musetalk()

        _musetalk_loaded = True
        console.print("[green]OK[/green] MuseTalk ready (models + reference cache)")
        return True

    except Exception as e:
        console.print(f"[yellow]MuseTalk load failed ({e}) — lipsync disabled[/yellow]")
        import traceback; traceback.print_exc()
        return False


def _mt_batch_size():
    return int(config["Config"]["DREAM"].get("LipsyncBatch", 0)) or (4 if _mt_onnx is not None else 8)


def _warm_musetalk():
    """One silent batch through the networks at load time, so her first real line isn't the slow one (the GPU
    builds its kernels on first use: 14.6 s instead of 3.1 s for a short line on an RTX 2060)."""
    try:
        import torch
        bs = _mt_batch_size()
        lat = _mt_ref_cycle[2][0]
        lb = lat.repeat(bs, 1, 1, 1) if hasattr(lat, "repeat") else lat
        if _mt_onnx is not None:
            _mt_onnx.frames(lb.float().cpu().numpy(), np.zeros((bs, 50, 384), np.float32))
        else:
            with torch.inference_mode():
                af = _mt_pe(torch.zeros(bs, 50, 384, device=_mt_device, dtype=_mt_weight_dtype))
                pred = _mt_unet.model(lb.to(_mt_device, _mt_weight_dtype), _mt_timesteps, encoder_hidden_states=af).sample
                _mt_vae.decode_latents(pred)
    except Exception as e:
        console.print(f"[dim]MuseTalk warm-up skipped ({e})[/dim]")


def _build_ref_cache():
    """
    Extract frames from musetalk_talk.mp4, detect face landmarks, and
    VAE-encode all reference frames.  Results are stored in the _mt_ref_*
    module globals and reused on every run_musetalk() call.
    """
    global _mt_ref_cycle, _mt_ref_fp, _mt_ref_fps, _mt_ref_blend

    if _mt_ref_cycle is not None:
        return
    if not os.path.exists(MUSETALK_TALK_VIDEO):
        console.print("[yellow]musetalk_talk.mp4 not found — no reference cache[/yellow]")
        return

    try:
        import glob, pickle, imageio
        from musetalk.utils.face_parsing  import FaceParsing
        from musetalk.utils.utils         import get_video_fps
        from musetalk.utils.preprocessing import get_landmark_and_bbox, read_imgs, coord_placeholder

        extra_margin     = 10
        input_basename   = os.path.splitext(os.path.basename(MUSETALK_TALK_VIDEO))[0]
        frames_cache_dir = os.path.join(MUSETALK_OUT_DIR, input_basename + "_frames")
        coord_cache_path = os.path.join(MUSETALK_OUT_DIR, input_basename + ".pkl")

        # ── Extract reference frames to disk (used for landmark detection) ──
        if not os.path.isdir(frames_cache_dir) or not os.listdir(frames_cache_dir):
            console.print("[dim]Extracting reference frames...[/dim]")
            os.makedirs(frames_cache_dir, exist_ok=True)
            reader = imageio.get_reader(MUSETALK_TALK_VIDEO)
            for i, im in enumerate(reader):
                imageio.imwrite(f"{frames_cache_dir}/{i:08d}.png", im)

        input_img_list = sorted(glob.glob(
            os.path.join(frames_cache_dir, "*.[jpJP][pnPN]*[gG]")
        ))
        _mt_ref_fps = get_video_fps(MUSETALK_TALK_VIDEO)

        # ── Face landmarks (disk-cached across restarts) ──────────────────
        if os.path.exists(coord_cache_path):
            console.print("[dim]Loading cached face landmarks...[/dim]")
            with open(coord_cache_path, "rb") as f:
                coord_list = pickle.load(f)
            frame_list = read_imgs(input_img_list)
        else:
            console.print("[dim]Detecting face landmarks (one-time, ~30s)...[/dim]")
            coord_list, frame_list = get_landmark_and_bbox(input_img_list, 0)
            with open(coord_cache_path, "wb") as f:
                pickle.dump(coord_list, f)

        # ── VAE-encode all reference crops (cached in memory, and on disk for the next start:
        #    a PC without CUDA encodes them on the CPU, so only once) ──────
        import torch
        st = os.stat(MUSETALK_TALK_VIDEO)
        latent_cache = os.path.join(MUSETALK_OUT_DIR, f"{input_basename}_latents.pt")
        latent_key = f"{st.st_size}:{int(st.st_mtime)}"
        latent_list = None
        if os.path.exists(latent_cache):
            try:
                saved = torch.load(latent_cache, map_location="cpu")
                if saved.get("key") == latent_key:
                    latent_list = [l.to(_mt_device, _mt_weight_dtype) for l in saved["latents"]]
                    console.print("[dim]Loading cached reference latents...[/dim]")
            except Exception:
                latent_list = None
        if latent_list is None:
            console.print("[dim]Encoding reference latents...[/dim]")
            latent_list = []
            with torch.inference_mode():
                for bbox, frame in zip(coord_list, frame_list):
                    if bbox == coord_placeholder:
                        continue
                    x1, y1, x2, y2 = bbox
                    y2   = min(y2 + extra_margin, frame.shape[0])
                    crop = cv2.resize(frame[y1:y2, x1:x2], (256, 256),
                                      interpolation=cv2.INTER_LANCZOS4)
                    latent_list.append(_mt_vae.get_latents_for_unet(crop))
            try:
                torch.save({"key": latent_key, "latents": [l.float().cpu() for l in latent_list]}, latent_cache)
            except Exception:
                pass

        _mt_ref_fp    = FaceParsing(left_cheek_width=90, right_cheek_width=90)

        # ── Blend masks: face parsing on each reference frame, once (it was most of the time per spoken
        #    frame), cached on disk with the latents; same pixels as get_image(mode="jaw") ─────────────
        from musetalk.utils.blending import get_image_mask, PreparedBlend
        mask_cache = os.path.join(MUSETALK_OUT_DIR, f"{input_basename}_masks.pt")
        masks = None
        if os.path.exists(mask_cache):
            try:
                saved = torch.load(mask_cache, map_location="cpu", weights_only=False)
                if saved.get("key") == latent_key:
                    masks = saved["masks"]
            except Exception:
                masks = None
        if masks is None:
            console.print("[dim]Making blend masks (one-time)...[/dim]")
            masks = []
            for bbox, frame in zip(coord_list, frame_list):
                if bbox == coord_placeholder:
                    masks.append(None)
                    continue
                x1, y1, x2, y2 = bbox
                masks.append(get_image_mask(frame, [x1, y1, x2, min(y2 + extra_margin, frame.shape[0])],
                                            mode="jaw", fp=_mt_ref_fp))
            try:
                torch.save({"key": latent_key, "masks": masks}, mask_cache)
            except Exception:
                pass
        blends = []
        for bbox, frame, m in zip(coord_list, frame_list, masks):
            if m is None:
                blends.append(None)
                continue
            x1, y1, x2, y2 = bbox
            blends.append(PreparedBlend(frame, [x1, y1, x2, min(y2 + extra_margin, frame.shape[0])], *m))
        _mt_ref_blend = blends + blends[::-1]

        _mt_ref_cycle = (
            frame_list  + frame_list[::-1],
            coord_list  + coord_list[::-1],
            latent_list + latent_list[::-1],
        )
        console.print("[green]Reference cache ready[/green]"
                      f" ({len(frame_list)} frames)")

    except Exception as e:
        console.print(f"[yellow]Reference cache failed: {e}[/yellow]")
        import traceback; traceback.print_exc()


def run_musetalk(audio_wav_path: str) -> str | None:
    """
    Run MuseTalk inference on audio_wav_path against MUSETALK_TALK_VIDEO.

    Optimisations vs. the naive version:
      • Reference frames, face-coords, VAE latents and FaceParsing are
        computed once and kept in module-level caches (_mt_ref_*).
      • No intermediate PNG files — composite frames are written directly
        to the output video with imageio.
      • No moviepy — audio is played by pygame separately, so the video
        is silent and does not need the heavy moviepy audio-mux step.
    """
    global _mt_ref_cycle, _mt_ref_fp, _mt_ref_fps

    if not os.path.exists(MUSETALK_TALK_VIDEO):
        console.print("[yellow]musetalk_talk.mp4 not found — lipsync skipped[/yellow]")
        return None
    if not _load_musetalk():
        return None

    try:
        import imageio
        import torch
        from musetalk.utils.blending      import get_image
        from musetalk.utils.utils         import datagen
        from musetalk.utils.preprocessing import coord_placeholder

        extra_margin = 10
        # Frames per network call. Bigger batches overflow a 6 GB card into shared memory and crawl: on an RTX 2060
        # (2026-12-03, one line, 41 frames) PyTorch took 3.3 s at 8 and 13.9 s at 12; ONNX DirectML 3.5 s at 4 and
        # 7.4 s at 8. LipsyncBatch in config.json overrides (a 16 GB card may like more).
        batch_size   = _mt_batch_size()

        if _mt_ref_cycle is None:
            console.print("[yellow]Reference cache not ready — lipsync skipped[/yellow]")
            return None

        frame_list_cycle, coord_list_cycle, latent_list_cycle = _mt_ref_cycle

        # ── Audio features ────────────────────────────────────────────────────
        whisper_feats, librosa_length = _mt_audio_processor.get_audio_feature(audio_wav_path)
        whisper_chunks = _mt_audio_processor.get_whisper_chunk(
            whisper_feats, _mt_device, _mt_weight_dtype, _mt_whisper, librosa_length,
            fps=_mt_ref_fps,
            audio_padding_length_left=2, audio_padding_length_right=2,
        )

        output_vid = os.path.join(MUSETALK_OUT_DIR, f"speech_{int(time.time())}.mp4")
        writer = imageio.get_writer(
            output_vid, fps=25, codec="libx264",
            quality=7, pixelformat="yuv420p", macro_block_size=None,
            ffmpeg_params=["-preset", "ultrafast"],   # a one-off video, played once: speed over size
        )

        # ── Two halves at once: the GPU makes the next batch of mouths while this second thread blends
        #    the last one into her frames and encodes it (masks prepared once: _mt_ref_blend) ──────────
        console.print("[dim]MuseTalk inference...[/dim]")
        import queue as _queue
        work = _queue.Queue(maxsize=3)
        state = {"written": 0, "error": None}

        def compose():
            idx = 0
            buf = None
            try:
                while True:
                    faces = work.get()
                    if faces is None:
                        return
                    for rf in faces:
                        k = idx % len(coord_list_cycle)
                        idx += 1
                        blend = _mt_ref_blend[k] if _mt_ref_blend else None
                        bbox = coord_list_cycle[k]
                        if bbox == coord_placeholder:
                            continue
                        ori_frame = frame_list_cycle[k]
                        x1, y1, x2, y2 = bbox
                        y2 = min(y2 + extra_margin, ori_frame.shape[0])
                        try:
                            rf_resized = cv2.resize(rf.astype(np.uint8), (x2 - x1, y2 - y1))
                        except Exception:
                            continue
                        if blend is not None:
                            if buf is None:
                                buf = np.empty_like(ori_frame)
                            composite = blend(ori_frame, rf_resized, buf)
                        else:
                            composite = get_image(ori_frame.copy(), rf_resized, [x1, y1, x2, y2], mode="jaw", fp=fp)
                        writer.append_data(cv2.cvtColor(composite, cv2.COLOR_BGR2RGB))
                        state["written"] += 1
            except Exception as e:
                state["error"] = e
                while work.get() is not None:   # let the producer finish
                    pass

        fp  = _mt_ref_fp
        composer = threading.Thread(target=compose, daemon=True)
        composer.start()
        gen = datagen(
            whisper_chunks     = whisper_chunks,
            vae_encode_latents = latent_list_cycle,
            batch_size         = batch_size,
            delay_frame        = 0,
            device             = _mt_device,
        )
        try:
            with torch.inference_mode():
                for wb, lb in gen:
                    if _mt_onnx is not None:      # ONNX Runtime: positional encoding, UNet and VAE in one go
                        faces = _mt_onnx.frames(lb.float().cpu().numpy(), wb.float().cpu().numpy())
                    else:
                        af   = _mt_pe(wb)
                        lb   = lb.to(dtype=_mt_weight_dtype)
                        pred = _mt_unet.model(lb, _mt_timesteps, encoder_hidden_states=af).sample
                        faces = _mt_vae.decode_latents(pred)
                    work.put(faces)
        finally:
            work.put(None)
            composer.join()
        writer.close()
        if state["error"] is not None:
            raise state["error"]
        written = state["written"]

        if written == 0:
            # Every frame was skipped: an empty mp4 that can't be opened
            console.print("[yellow]MuseTalk wrote no frames — lipsync skipped[/yellow]")
            os.unlink(output_vid)
            return None

        console.print(f"[green]MuseTalk →[/green] {os.path.basename(output_vid)}")
        return output_vid

    except Exception as e:
        console.print(f"[red]MuseTalk error: {e}[/red]")
        import traceback; traceback.print_exc()
        return None

# ==================== BANNER ====================

def startup_banner():
    piper_ok = os.path.exists(PIPER_BIN)
    voice_ok = VOICE_MODEL is not None
    console.print(Panel.fit(
        "[bold cyan]DREAM v2.7[/bold cyan]\n"
        "[dim]DREAM - Local AI Voice Assistant[/dim]\n\n"
        f"[green]LLM:[/green]      {MODEL}\n"
        f"[green]STT:[/green]      Whisper tiny\n"
        f"[green]Wake:[/green]     'Hey DREAM'\n"
        f"[green]Sleep Wake:[/green] 'Wake Up'\n"
        f"[green]Piper:[/green]    {'[green]' + PIPER_BIN + '[/green]' if piper_ok else '[red]NOT FOUND[/red]'}\n"
        f"[green]Voice:[/green]    {'[green]' + os.path.basename(VOICE_MODEL) + '[/green]' if voice_ok else '[red]NOT FOUND[/red]'}\n"
        f"[green]MuseTalk:[/green] {'[green]musetalk_talk.mp4[/green]' if os.path.exists(MUSETALK_TALK_VIDEO) else '[yellow]musetalk_talk.mp4 not found[/yellow]'}\n"
        f"[green]CUDA:[/green]     {'[green]' + (torch.cuda.get_device_name(0) if CUDA_AVAILABLE else '') + '[/green]' if CUDA_AVAILABLE else '[yellow]CPU only[/yellow]'}\n"
        f"[green]Videos:[/green]   {VIDEOS_DIR}\n"
        f"[green]Platform:[/green] {'Windows' if IS_WINDOWS else 'Linux'}",
        border_style="cyan"
    ))
    if not piper_ok:
        console.print(f"[red]❌  Piper not found at: {PIPER_BIN}[/red]")
        if IS_WINDOWS:
            console.print("[yellow]    Run: pip install piper-tts  (inside your venv)[/yellow]")
        else:
            console.print("[yellow]    Run: pip install piper-tts[/yellow]")
        sys.exit(1)
    if not voice_ok:
        console.print(f"[red]❌  No .onnx voice model found in: {VOICES_DIR}[/red]")
        console.print("[yellow]    Download a voice from https://rhasspy.github.io/piper-samples/[/yellow]")
        sys.exit(1)
    console.print(f"[green]OK[/green] Piper ready")
    console.print(f"[green]OK[/green] Voice: {os.path.basename(VOICE_MODEL)}")
    if CV2_AVAILABLE:
        import cv2 as _cv2
        console.print(f"[green]OK[/green] OpenCV {_cv2.__version__}")
    else:
        console.print(f"[yellow]WARN[/yellow] opencv-python not importable: {_cv2_import_error}")

    build_video_pools()

    if DEPTH_EFFECT.get("Enabled"):
        # flirtytalk plays as a one-shot clip, which the effect skips
        clips = [p for k, pool in VIDEO_POOLS.items() if k != "flirtytalk" for p in pool]
        missing = depth_effect.missing_depth(clips)
        console.print(f"[green]OK[/green] Depth effect on (strength {DEPTH_EFFECT['Strength']}, speed {DEPTH_EFFECT['Speed']}, scale {DEPTH_EFFECT['Scale']})")
        if missing:
            console.print(f"[yellow]WARN[/yellow] {len(missing)} clip(s) have no depth video and play flat - "
                          f"run: python scripts/depth_effect.py")

# ==================== AUDIO ====================

def get_mic_samplerate():
    import sounddevice as sd
    return int(sd.query_devices(kind="input")["default_samplerate"])

# Commands stop when you stop talking. Speech vs silence follows the room: the quietest 50 ms
# of the last NOISE_WINDOW seconds is the background, and talking is SPEECH_OVER_NOISE times
# that (at least SPEECH_RMS_MIN, as a 0..1 RMS level), the same rule as the web page's.
SPEECH_RMS_MIN    = 0.01
SPEECH_OVER_NOISE = 3
NOISE_WINDOW      = 2.0
SILENCE_END       = 1.5   # this long quiet after speech ends the command
NO_SPEECH         = 6.0   # this long with no speech at all gives up


def _capture_until_quiet(native_rate, max_seconds):
    """Record up to max_seconds, stopping SILENCE_END after the speaker goes quiet."""
    import sounddevice as sd
    block = native_rate // 20                      # 50 ms
    chunks, readings = [], []
    heard, last_voice, t = False, 0.0, 0.0
    with sd.InputStream(samplerate=native_rate, channels=CHANNELS, dtype="int16", blocksize=block) as stream:
        while t < max_seconds:
            data, _ = stream.read(block)
            chunks.append(data.copy())
            t += block / native_rate
            rms = float(np.sqrt(np.mean((data[:, 0].astype(np.float32) / 32768.0) ** 2)))
            readings.append((t, rms))
            while readings and t - readings[0][0] > NOISE_WINDOW:
                readings.pop(0)
            if rms > max(SPEECH_RMS_MIN, min(r for _, r in readings) * SPEECH_OVER_NOISE):
                heard, last_voice = True, t
            if (heard and t - last_voice > SILENCE_END) or (not heard and t > NO_SPEECH):
                break
    return np.concatenate(chunks)


def _record_clip(filepath, seconds, until_quiet=False):
    import sounddevice as sd
    from scipy.signal import resample_poly
    try:
        native_rate = get_mic_samplerate()
        if until_quiet:
            audio = _capture_until_quiet(native_rate, seconds)
        else:
            audio = sd.rec(int(seconds * native_rate), samplerate=native_rate,
                           channels=CHANNELS, dtype="int16")
            sd.wait()
        audio_flat = audio[:, 0] if audio.ndim > 1 else audio.flatten()
        if native_rate != SAMPLE_RATE:
            g = math.gcd(SAMPLE_RATE, native_rate)
            audio_flat = resample_poly(audio_flat, SAMPLE_RATE // g,
                                       native_rate // g).astype(np.int16)
        with wave.open(filepath, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio_flat.tobytes())
        return os.path.getsize(filepath) > 500
    except Exception as e:
        console.print(f"[red]Record error: {e}[/red]")
        return False

def check_audio_levels(filepath=None):
    fp = filepath or AUDIO_FILE
    if not os.path.exists(fp):
        return False
    try:
        with wave.open(fp, "rb") as wf:
            audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        return int(np.max(np.abs(audio))) > RMS_THRESHOLD
    except Exception:
        return False

# ==================== WHISPER ====================

_whisper_model = None

def get_whisper():
    global _whisper_model
    if _whisper_model is None:
        console.print("[dim]Loading Whisper...[/dim]")
        import whisper_model
        _whisper_model, desc = whisper_model.load()
        console.print(f"[green]OK[/green] {desc}")
    return _whisper_model

def transcribe_file(filepath):
    try:
        import whisper_model   # the fleet's names as the hint, silence as ""
        return whisper_model.transcribe(get_whisper(), filepath, cuda=get_whisper().device.type == "cuda")
    except Exception as e:
        console.print(f"[red]STT error: {e}[/red]")
        return ""

# ==================== WAKE WORD LOOP ====================

def _wake_greeting() -> str:
    """Pick the "Yes?" wake-up line based on the mmWave sensor's last RANGE
    reading, so DREAM reacts differently to someone right next to her versus
    someone still across the room. Falls back to the plain greeting (and its
    lipsync cache) when there's no reading yet — e.g. a spoken wake word with
    no one in mmWave range."""
    d = _state.get("distance_m")
    if d is None:
        return "Yes?"
    if d < NEAR_DISTANCE_M:
        return "Whoa, hi! Yes?"
    if d > FAR_DISTANCE_M:
        return "Yes? I hear you over there."
    return "Yes?"

def listen_for_wake_word():
    """
    Listens for wake words.
    - When sleeping: only reacts to SLEEP_WAKE_WORDS ("wake up") or presence
      detected by the mmWave sensor (treated the same as "wake up").
    - When awake:    reacts to WAKE_WORDS ("hey dream") and wifi triggers
    """
    if not _state["sleeping"]:
        console.print("[dim]Listening for wake word 'Hey DREAM'...[/dim]")
    else:
        console.print("[dim]Sleeping — listening for 'Wake Up'...[/dim]")

    _state["wake_active"] = True
    if not _state["sleeping"]:
        set_state("idle")

    while _state["running"]:
        if _state["sleeping"] and _state["sensor_wake"]:
            _state["sensor_wake"] = False
            if _call_while_asleep("Presence detected"):
                _state["wake_active"] = False
                exit_sleep()
                return "__WAKE__"

        if not _record_clip(WAKE_FILE, WAKE_SECONDS):
            time.sleep(0.2)
            continue

        if not check_audio_levels(WAKE_FILE):
            continue

        text = transcribe_file(WAKE_FILE).lower().strip()
        if not text:
            continue

        console.print(f"[dim]Wake check: '{text}'[/dim]")

        # --- Sleeping mode: "wake up" or her name, and she may need a few (dream_wake.py) ---
        if _state["sleeping"]:
            if any(w in text for w in SLEEP_WAKE_WORDS + WAKE_WORDS) and _call_while_asleep("Called"):
                _state["wake_active"] = False
                exit_sleep()
                return "__WAKE__"
            # Ignore everything else while sleeping
            continue

        # --- Awake mode ---
        if any(w in text for w in WAKE_WORDS):
            console.print("[bold green]Wake word detected![/bold green]")
            _state["wake_active"] = False
            touch_interaction()
            _tell_hub_someone_is_here()
            return "__WAKE__"

        if any(t in text for t in WIFI_TRIGGERS):
            _state["wake_active"] = False
            touch_interaction()
            return "__WIFI_SCAN__"

    _state["wake_active"] = False
    return None

# ==================== LLM ====================

# Markdown marks and emoji in a reply (qwen3 likes *this* and 😏): Piper reads them out.
SPOKEN_JUNK = re.compile(r"[*#`~]|[\U0001F000-\U0001FFFF\u2600-\u27BF\uFE0F\u200D]")

def ask_llm(prompt, history, context=""):
    set_state("thinking")
    with console.status("[dim]Thinking...[/dim]", spinner="dots"):
        convo = ""
        for msg in history[-6:]:
            role = "You" if msg["role"] == "assistant" else "Human"
            convo += f"{role}: {msg['content']}\n"
        inner = f"\n\n{context}" if context else ""
        full_prompt = f"System: {SYSTEM_PROMPT}{memory_prompt_block()}{inner}\n\n{convo}Human: {prompt}\nYou:"
        try:
            if mind_llm is not None:   # one client: falls back to the CPU if Ollama's GPU mode crashes
                response = mind_llm.generate(full_prompt, num_predict=(MIND.token_budget(150) if MIND else 150), temperature=0.7, timeout=120)
            else:
                r = requests.post(OLLAMA_URL, json={"model": MODEL, "prompt": full_prompt, "stream": False,
                                                    "options": dream_device.ollama_options(temperature=0.7, num_predict=150)}, timeout=120)
                if r.status_code != 200:
                    return "Sorry, I encountered an error."
                response = r.json().get("response", "").strip()
            if "<think>" in response:
                end = response.find("</think>")
                if end != -1:
                    response = response[end + 8:].strip()
            if response.lower().startswith("dream:"):
                response = response[6:].strip()
            response = SPOKEN_JUNK.sub("", response).strip()   # Piper would say "asterisk" and "smirking face"
            return response if response else "I didn't catch that."
        except requests.exceptions.Timeout:
            return "That took too long. Please try again."
        except Exception as e:
            if getattr(e, "kind", "") == "timeout":
                return "That took too long. Please try again."
            if getattr(e, "kind", "") == "http":
                return "Sorry, I encountered an error."
            return f"Error: {e}"

# ==================== SPEAK (Piper → MuseTalk → display) ====================

# Piper voice kept loaded in-process. Spawning piper.exe per line reloaded the
# ONNX model every time (6-10s+ under load) and its 15s timeout could expire on
# a busy machine — the startup line was then silently dropped and she never spoke.
_piper_voice = None
_piper_lock  = threading.Lock()

def _get_piper_voice():
    global _piper_voice
    with _piper_lock:
        if _piper_voice is None:
            from piper import PiperVoice
            t0 = time.time()
            _piper_voice = PiperVoice.load(VOICE_MODEL)
            console.print(f"[green]OK[/green] Piper voice loaded in {time.time() - t0:.1f}s")
        return _piper_voice

def _synthesize(text: str, wav_path: str, prosody: dict | None = None) -> bool:
    """Render text to wav_path with Piper. In-process when piper-tts imports,
    otherwise falls back to the piper executable."""
    try:
        from piper import SynthesisConfig
        voice = _get_piper_voice()
    except Exception as e:
        console.print(f"[yellow]Piper in-process unavailable ({e}) — using {os.path.basename(PIPER_BIN)}[/yellow]")
        voice = None

    if voice is not None:
        p = prosody or {}
        cfg = SynthesisConfig(
            length_scale=p.get("length_scale"),
            noise_scale=p.get("noise_scale"),
            noise_w_scale=p.get("noise_w_scale"),
        )
        silence = bytes(int(voice.config.sample_rate * p.get("sentence_silence", 0.0)) * 2)
        try:
            with _piper_lock, wave.open(wav_path, "wb") as wf:
                for i, chunk in enumerate(voice.synthesize(text, cfg)):
                    if i == 0:
                        wf.setframerate(chunk.sample_rate)
                        wf.setsampwidth(chunk.sample_width)
                        wf.setnchannels(chunk.sample_channels)
                    elif silence:
                        wf.writeframes(silence)
                    wf.writeframes(chunk.audio_int16_bytes)
            return True
        except Exception as e:
            console.print(f"[red]Piper synth error: {e}[/red]")
            return False

    args = mind_voice.piper_args(prosody, get_piper_sample_rate()) if (prosody and mind_voice) else []
    try:
        proc = subprocess.run(
            [PIPER_BIN, "-m", VOICE_MODEL, "-f", wav_path, *args, *dream_device.piper_args()],
            input=text.encode("utf-8"), capture_output=True, timeout=60,
        )
    except subprocess.TimeoutExpired:
        console.print("[red]Piper timed out[/red]")
        return False
    if proc.returncode != 0:
        console.print(f"[red]Piper error: {proc.stderr.decode(errors='replace')}[/red]")
        return False
    return True

def _synthesize_warmup():
    try:
        _get_piper_voice()
    except Exception as e:
        console.print(f"[yellow]Piper preload failed ({e}) — will use {os.path.basename(PIPER_BIN)}[/yellow]")

def _play_wav(wav_path: str):
    """Play a WAV through pygame.mixer.Sound and block until done.

    Uses Sound (not music) because mixer.music.get_busy() hangs indefinitely
    on some Windows audio stacks.  Falls back to a time.sleep duration guard
    so the caller is never blocked forever.
    """
    sound = None
    try:
        sound   = pygame.mixer.Sound(wav_path)
        channel = sound.play()
        if channel is None:
            console.print("[yellow]Audio: no free mixer channel[/yellow]")
            return
        deadline = time.time() + sound.get_length() + 2.0
        while channel.get_busy() and time.time() < deadline:
            time.sleep(0.05)
        channel.stop()
    except Exception as e:
        console.print(f"[red]Audio error: {e}[/red]")
    finally:
        del sound       # release pygame's file handle before caller deletes the file


def prepare_speech(text):
    """Render `text` now - voice, and lipsync if MuseTalk is up - so a later
    speak(text) plays it instantly. The mind calls this while she sleeps, with
    what she'll say about her dream; only the newest such line is kept."""
    global _dream_cache_text
    if not text:
        return False
    if _dream_cache_text and _dream_cache_text != text:
        _lipsync_cache.pop(_dream_cache_text, None)
    _dream_cache_text = None
    if not _synthesize(text, _CACHE_DREAM_WAV):
        return False
    vid = None
    if LIPSYNC_ENABLED and _musetalk_loaded and _musetalk_lock.acquire(timeout=60):
        try:
            import shutil as _shutil
            mt_wav = _CACHE_DREAM_WAV + ".mt.wav"
            _shutil.copy(_CACHE_DREAM_WAV, mt_wav)
            out = run_musetalk(mt_wav)
            if out and os.path.exists(out):
                _shutil.copy(out, _CACHE_DREAM_VID)
                vid = _CACHE_DREAM_VID
        except Exception as e:
            console.print(f"[yellow]Dream lipsync failed ({e}) - she'll just say it[/yellow]")
        finally:
            _musetalk_lock.release()
            if os.path.exists(_CACHE_DREAM_WAV + ".mt.wav"):
                os.unlink(_CACHE_DREAM_WAV + ".mt.wav")
    _lipsync_cache[text] = (_CACHE_DREAM_WAV, vid)
    _dream_cache_text = text
    console.print(f"[dim]Ready to tell her dream on waking ({'voice + lipsync' if vid else 'voice'})[/dim]")
    return True


def speak(text):
    """
    Fast path (cached): instant lipsync from pre-generated wav+video.
    Normal path: Piper TTS → MuseTalk runs in background while display stays
    in "thinking" state (hides inference delay) → switch to "talking" with
    audio + lipsync together once MuseTalk finishes.
    """
    if not text:
        return
    console.print(f"\n[bold cyan]DREAM:[/bold cyan] {text}\n")
    _state["caption"] = (text, time.time())

    # ── Fast path: cached lipsync (Yes?, startup, her dream, etc.) ───────────
    if text in _lipsync_cache:
        cached_wav, cached_vid = _lipsync_cache[text]
        if cached_vid is None and os.path.exists(cached_wav):   # voice only (no MuseTalk when it was made)
            set_state("talking")
            _play_wav(cached_wav)
            set_state("idle")
            return
        if cached_vid and os.path.exists(cached_wav) and os.path.exists(cached_vid):
            set_state("talking")
            _state["force_video"] = cached_vid
            _play_wav(cached_wav)
            set_state("idle")
            return
        # Stale cache entry — files were deleted; fall through to normal path
        del _lipsync_cache[text]

    # ── Normal path ───────────────────────────────────────────────────────────
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=AUDIO_DIR)
    tmp.close()
    try:
        prosody = None
        if MIND:
            try:   # sleepy, excited, down: her mood shapes how she sounds
                prosody = MIND.prosody()
            except Exception:
                pass
        # Show "thinking" while the voice renders instead of whatever idle clip
        # happens to be looping, so it never looks like she froze.
        set_state("thinking")
        if not _synthesize(text, tmp.name, prosody):
            return
        if not os.path.exists(tmp.name) or os.path.getsize(tmp.name) < 100:
            console.print("[red]Piper produced no audio[/red]")
            return

        # Measure audio duration to set a tight MuseTalk wait ceiling.
        try:
            import wave as _wave
            with _wave.open(tmp.name, 'rb') as _wf:
                audio_secs = _wf.getnframes() / _wf.getframerate()
        except Exception:
            audio_secs = 5.0

        mt_ready = threading.Event()

        if LIPSYNC_ENABLED and _musetalk_loaded and _musetalk_lock.acquire(blocking=False):
            import shutil as _shutil
            mt_wav = tmp.name + ".mt.wav"
            _shutil.copy(tmp.name, mt_wav)

            def _mt_thread():
                try:
                    vid = run_musetalk(mt_wav)
                    if vid and os.path.exists(vid):
                        # Always set force_video directly — this fires whether
                        # speak() is still waiting or has already played audio.
                        _state["force_video"] = vid
                        if text == "Yes?":
                            _save_lipsync_cache(text, mt_wav, vid,
                                                _CACHE_YES_WAV, _CACHE_YES_VID)
                        elif text == "Goodbye.":
                            _save_lipsync_cache(text, mt_wav, vid,
                                                _CACHE_BYE_WAV, _CACHE_BYE_VID)
                        elif text == STARTUP_TEXT:
                            _save_lipsync_cache(text, mt_wav, vid,
                                                STARTUP_WAV, STARTUP_VID)
                except Exception as e:
                    console.print(f"[yellow]MuseTalk bg error: {e}[/yellow]")
                finally:
                    _musetalk_lock.release()
                    mt_ready.set()
                    if os.path.exists(mt_wav):
                        os.unlink(mt_wav)

            threading.Thread(target=_mt_thread, daemon=True).start()
        else:
            mt_ready.set()

        # Stay in "thinking" state while MuseTalk runs — the animation hides
        # the inference delay naturally.  Timeout is audio-length-derived so
        # we never wait longer than necessary on this hardware (RTX 2060:
        # ~3s overhead + ~2s per second of audio).  After timeout, audio plays
        # immediately and the background thread queues force_video when done.
        mt_timeout = max(20.0, audio_secs * 2.5 + 8.0)
        mt_ready.wait(timeout=mt_timeout)

        set_state("talking")
        _play_wav(tmp.name)

    except Exception as e:
        console.print(f"[red]TTS failed: {e}[/red]")
        import traceback; traceback.print_exc()
    finally:
        # Retry deletion — Windows briefly locks WAV files after pygame releases them
        for _ in range(10):
            try:
                if os.path.exists(tmp.name):
                    os.unlink(tmp.name)
                break
            except PermissionError:
                time.sleep(0.05)
        set_state("idle")

# ==================== SYSTEM STATS ====================

_stats_cache = {"data": {}, "last": 0.0}

def get_system_stats():
    now = time.time()
    if now - _stats_cache["last"] < 2.0:
        return _stats_cache["data"]
    data = {}
    mem = psutil.virtual_memory()
    data["ram_used"]    = mem.used  / 1073741824
    data["ram_total"]   = mem.total / 1073741824
    data["ram_pct"]     = mem.percent
    data["cpu_pct"]     = psutil.cpu_percent(interval=None)
    data["cpu_cores"]   = psutil.cpu_count(logical=False) or 1
    data["cpu_threads"] = psutil.cpu_count(logical=True)  or 1

    data["cpu_temp"] = None
    if not IS_WINDOWS:
        try:
            temps = psutil.sensors_temperatures()
            all_t = []
            for key in ("coretemp", "k10temp", "cpu_thermal", "acpitz"):
                if key in temps:
                    all_t += [t.current for t in temps[key]]
            data["cpu_temp"] = max(all_t) if all_t else None
        except Exception:
            pass

    disk_path = "C:\\" if IS_WINDOWS else "/"
    disk = psutil.disk_usage(disk_path)
    data["disk_used"]  = disk.used  / 1073741824
    data["disk_total"] = disk.total / 1073741824
    data["disk_pct"]   = disk.percent

    _stats_cache["data"] = data
    _stats_cache["last"] = now
    return data

def build_stats_summary():
    s = get_system_stats()
    parts = [
        f"CPU is at {s['cpu_pct']:.0f} percent",
        f"RAM usage is {s['ram_used']:.1f} of {s['ram_total']:.1f} gigabytes, that's {s['ram_pct']:.0f} percent",
        f"disk is {s['disk_used']:.0f} of {s['disk_total']:.0f} gigabytes used",
    ]
    if s.get("cpu_temp"):
        parts.append(f"CPU temperature is {s['cpu_temp']:.0f} degrees Celsius")
    return ". ".join(parts) + "."

# ==================== WIFI SCANNER ====================

def _ping_host(ip):
    if IS_WINDOWS:
        cmd = ["ping", "-n", "1", "-w", "1000", str(ip)]
    else:
        cmd = ["ping", "-c", "1", "-W", "1", str(ip)]
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return str(ip) if r.returncode == 0 else None

def _get_hostname(ip):
    try:
        return socket.gethostbyaddr(ip)[0]
    except Exception:
        return ""

def _get_vendor(mac):
    try:
        r = requests.get(f"https://api.macvendors.com/{mac}", timeout=3)
        if r.status_code == 200:
            return r.text.strip()
    except Exception:
        pass
    return "Unknown"

def _is_randomized(mac):
    try:
        return bool(int(mac.split(":")[0], 16) & 0x02)
    except Exception:
        return False

def _guess_type(mac, hostname, vendor):
    if _is_randomized(mac):
        return "phone or tablet with randomized MAC"
    h = (hostname + vendor).lower()
    if any(x in h for x in ["iphone", "apple", "ipad"]):                          return "Apple device"
    if any(x in h for x in ["samsung", "android", "xiaomi", "huawei"]):           return "Android device"
    if any(x in h for x in ["router", "gateway", "dlink", "tp-link", "asus", "netgear"]): return "router"
    if any(x in h for x in ["windows", "intel", "realtek"]):                      return "Windows PC"
    if any(x in h for x in ["ubuntu", "linux", "debian", "raspi"]):               return "Linux device"
    if any(x in h for x in ["tv", "cast", "roku", "echo", "alexa"]):              return "smart TV or IoT device"
    if vendor and vendor != "Unknown":
        return vendor
    return "unknown device"

def _read_arp_cache():
    arp_cache = {}
    try:
        out = subprocess.check_output(["arp", "-a"], text=True, stderr=subprocess.DEVNULL)
        if IS_WINDOWS:
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    ip  = parts[0].strip()
                    mac = parts[1].strip().replace("-", ":").upper()
                    try:
                        ipaddress.ip_address(ip)
                        if mac not in ("FF:FF:FF:FF:FF:FF", ""):
                            arp_cache[ip] = mac
                    except ValueError:
                        pass
        else:
            for line in out.splitlines():
                p = line.split()
                if "lladdr" in p and "FAILED" not in line and "INCOMPLETE" not in line:
                    arp_cache[p[0]] = p[p.index("lladdr") + 1]
    except Exception as e:
        console.print(f"[yellow]ARP cache read warning: {e}[/yellow]")
    return arp_cache

def run_wifi_scan():
    set_state("thinking")
    speak("Scanning the network. Give me a moment.")

    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        my_ip  = s.getsockname()[0]
        s.close()
        subnet = my_ip.rsplit(".", 1)[0] + ".0/24"

        console.print(f"[dim]Scanning {subnet}...[/dim]")

        network = ipaddress.ip_network(subnet, strict=False)
        with ThreadPoolExecutor(max_workers=80) as ex:
            list(ex.map(_ping_host, network.hosts()))

        arp_direct = {}
        if SCAPY_AVAILABLE:
            scapy_conf.verb = 0
            pkt = Ether(dst="ff:ff:ff:ff:ff:ff") / ARP(pdst=subnet)
            answered, _ = srp(pkt, timeout=3, verbose=False, retry=1)
            arp_direct = {r.psrc: r.hwsrc for _, r in answered}

        arp_cache = _read_arp_cache()

        all_ips = set(arp_direct) | set(arp_cache)
        devices = []
        for ip in sorted(all_ips, key=lambda x: list(map(int, x.split(".")))):
            raw_mac  = (arp_direct.get(ip) or arp_cache.get(ip) or "??:??:??:??:??:??")
            mac      = raw_mac.replace("-", ":").upper()
            hostname = _get_hostname(ip)
            vendor   = _get_vendor(mac) if not _is_randomized(mac) else "N/A"
            dtype    = _guess_type(mac, hostname, vendor)
            devices.append({
                "ip": ip, "mac": mac, "hostname": hostname or "",
                "vendor": vendor, "type": dtype, "me": ip == my_ip,
            })

        count  = len(devices)
        phones = sum(1 for d in devices if "phone" in d["type"] or "tablet" in d["type"])
        others = count - phones

        lines = [f"I found {count} device{'s' if count != 1 else ''} on the network."]
        for d in devices:
            if d["me"]:
                lines.append(f"{d['ip']} is this machine.")
            else:
                lines.append(f"{d['ip']}: {d['type']}{', hostname ' + d['hostname'] if d['hostname'] else ''}.")

        summary = " ".join(lines)
        if len(summary) > 600:
            summary = (f"I found {count} devices on your network. "
                       f"{phones} appear to be phones or tablets. "
                       f"The rest include {others} other devices.")

        return summary

    except Exception as e:
        console.print(f"[red]WiFi scan error: {e}[/red]")
        return "Sorry, the network scan failed."
    finally:
        set_state("idle")

# ==================== SLEEP WATCHER (background thread) ====================

def sleep_watcher():
    """
    Monitors idle time and puts DREAM to sleep after SLEEP_IDLE_TIMEOUT seconds.
    Separate from flirt_watcher — flirt fires at 10 min, sleep at 15 min.
    """
    while _state["running"]:
        time.sleep(5)
        if not _state["running"]:
            break
        if _state["sleeping"]:
            continue
        if _state["value"] != "idle":
            continue
        elapsed = time.time() - _state["last_wake_ts"]
        if elapsed >= (MIND.adaptive_sleep_timeout(SLEEP_IDLE_TIMEOUT) if MIND else SLEEP_IDLE_TIMEOUT):
            console.print(f"[blue]Idle for {elapsed:.0f}s — entering sleep mode[/blue]")
            enter_sleep()

# ==================== SENSOR WATCHER (background thread) ====================

def _farewell():
    """Runs speak() on its own thread so the serial read loop in serial_watcher()
    is never blocked waiting for TTS/lipsync to finish."""
    speak("Bye for now.")

# ── Sensor board (dream_sensors.ino) — owned by app.py ─────────────────────────
# Only one program can hold the board's COM port, and that's app.py. It
# re-broadcasts every line the board prints on its /events stream as
# {"type": "sensor", "line": ...}; serial_watcher() below listens to that, and
# send_sensor_command() writes back through POST /api/sensor/command.
# So app.py has to be running for the sensor to work.
_HUB_PORT   = config["Config"]["Dashboard"].get("Port", 5009)
_hub_scheme = "https"   # app.py serves HTTPS when it has a cert, else HTTP; remembered once one answers

try:
    requests.packages.urllib3.disable_warnings()  # app.py's cert is self-signed, and this is localhost
except Exception:
    pass

def _hub_request(method: str, path: str, **kwargs):
    """Calls app.py on this PC, trying whichever of https/http answered last first."""
    global _hub_scheme
    schemes = ["https", "http"] if _hub_scheme == "https" else ["http", "https"]
    last_error = None
    for scheme in schemes:
        try:
            r = requests.request(method, f"{scheme}://localhost:{_HUB_PORT}{path}", verify=False, **kwargs)
            _hub_scheme = scheme
            return r
        except requests.RequestException as e:
            last_error = e
    raise last_error

def _lights_state():
    """Her lights as the board last said (OFF / a colour), through app.py; None when unknown."""
    try:
        return _hub_request("get", "/api/sensors", timeout=3).json()["status"].get("rgb")
    except Exception:
        return None


def send_sensor_command(cmd: str) -> bool:
    """Sends a line (ALARM ON/OFF, RGB <color>/OFF/RAINBOW, BUZZER) to the sensor board via app.py."""
    try:
        return _hub_request("post", "/api/sensor/command", json={"cmd": cmd}, timeout=5).status_code == 200
    except Exception as e:
        console.print(f"[yellow]Sensor command failed: {e}[/yellow]")
        return False

def _tell_hub_someone_is_here():
    """app.py decides when she's alone enough to chat with KIDA (peer_talk.py); this
    program has its own mic, so it tells app.py when someone talks to her."""
    def post():
        try:
            _hub_request("post", "/api/dream/activity", json={"user": True}, timeout=5)
        except Exception:
            pass
    threading.Thread(target=post, daemon=True).start()

def _say_peer_line(evt):
    """A line of hers to another robot (app.py's peer_talk.py): said like any reply -
    Piper, lip-sync and the talking clips. app.py waits until it's "done" before the
    other robot answers."""
    text = str(evt.get("text") or "").strip()
    if _state["sleeping"] or not text:
        console.print(f"[dim](asleep - not saying to {evt.get('peer')}: {text})[/dim]")
        return

    def report(status):
        try:
            _hub_request("post", "/api/dream/peer_line", json={"id": evt.get("id"), "status": status}, timeout=5)
        except Exception:
            pass
    report("speaking")
    try:
        console.print(f"[magenta]DREAM -> {evt.get('peer') or 'another robot'}[/magenta]")
        speak(text)
    finally:
        report("done")

def _handle_sensor_line(line: str):
    if MIND:
        MIND.on_sensor(line)
    if line == "PRESENT":
        _state["presence_seen"] = True
        if _state["sleeping"]:
            _state["sensor_wake"] = True
        else:
            touch_interaction()
    elif line == "ABSENT":
        if _state["presence_seen"]:
            _state["presence_seen"] = False
            if not _state["sleeping"] and _state["value"] == "idle":
                threading.Thread(target=_farewell, daemon=True).start()
    elif line.startswith("RANGE"):
        parts = line.split()
        if len(parts) >= 2:
            try:
                _state["distance_m"] = float(parts[1])
            except ValueError:
                pass
            if not _state["sleeping"]:
                touch_interaction()

def serial_watcher():
    """
    Listens for PRESENT/ABSENT/RANGE lines from the mmWave sensor
    (dream_sensors.ino), relayed by app.py, which owns the serial port. The PIR
    on that same board only drives the physical alarm and is not read here.
    Presence while awake resets the idle timers so DREAM doesn't fall asleep
    with someone in the room. Presence while asleep sets sensor_wake, which
    listen_for_wake_word() treats exactly like the "wake up" spoken word. RANGE
    is cached so DREAM knows how far away they are. ABSENT (after a PRESENT was
    actually seen) fires a quick farewell line — but only while awake and idle,
    so it never interrupts an active conversation or talks over a sleep/wake
    sequence.
    """
    while _state["running"]:
        try:
            # 3s to connect; the server pings every 25s, so 60s of silence means it's gone
            r = _hub_request("get", "/events", stream=True, timeout=(3, 60))
        except Exception as e:
            console.print(f"[yellow]Sensor hub (app.py) unavailable ({e}) — retrying in 5s[/yellow]")
            time.sleep(5)
            continue

        console.print("[dim]Sensor hub (app.py) connected[/dim]")
        try:
            with r:
                for raw in r.iter_lines(decode_unicode=True):
                    if not _state["running"]:
                        break
                    if not raw or not raw.startswith("data:"):
                        continue
                    try:
                        evt = json.loads(raw[5:])
                    except ValueError:
                        continue
                    if evt.get("type") == "sensor":
                        _handle_sensor_line(str(evt.get("line", "")).strip())
                    elif evt.get("type") == "peer_line":
                        threading.Thread(target=_say_peer_line, args=(evt,), daemon=True).start()
        except Exception as e:
            console.print(f"[yellow]Sensor hub error: {e} — reconnecting[/yellow]")
            time.sleep(2)

# ==================== FLIRT WATCHER (background thread) ====================

def flirt_watcher():
    while _state["running"]:
        time.sleep(5)
        if not _state["running"]:
            break
        if _state["flirt_played"]:
            continue
        if _state["sleeping"]:
            continue
        if _state["value"] != "idle":
            touch_interaction()
            continue
        elapsed = time.time() - _state["last_wake_ts"]
        if elapsed >= FLIRT_IDLE_TIMEOUT:
            pool = VIDEO_POOLS.get("flirtytalk", [])
            if pool:
                chosen = random.choice(pool)
                console.print(f"[magenta]Flirt timeout — queueing {os.path.basename(chosen)}[/magenta]")
                _state["force_video"] = chosen
                _state["flirt_played"] = True
            else:
                console.print("[yellow]Flirt timeout but no flirtytalk videos found.[/yellow]")
                _state["flirt_played"] = True

# ==================== VIDEO PLAYER ====================

class VideoPlayer:
    def __init__(self, path, sw, sh, loop=True):
        self.sw, self.sh = sw, sh
        self.loop     = loop
        self.finished = False
        self.cap      = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")
        self.fps      = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.ms_frame = 1000.0 / self.fps
        self._surface = pygame.Surface((sw, sh))
        self._last_ms = 0.0
        # Depth displacement for this clip, if the effect is on and its depth video exists.
        # Looping state clips only: one-shot clips (intro, lipsync, flirt) play with audio,
        # and the warp's extra per-frame cost could let the lips drift out of sync.
        self.depth    = depth_effect.open_stream(path, DEPTH_EFFECT) if loop else None
        self._read_next()

    def _read_next(self):
        ok, frame = self.cap.read()
        if not ok:
            if self.loop:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                if self.depth:
                    self.depth.rewind()
                ok, frame = self.cap.read()
            else:
                self.finished = True
                return
        if ok:
            if self.depth:
                frame = self.depth.apply(frame)
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ih, iw = rgb.shape[:2]
            scale  = max(self.sw / iw, self.sh / ih)
            nw, nh = int(iw * scale), int(ih * scale)
            # Skip the resize entirely when the source already matches the
            # display size (true for all our 1920x1080 clips) — cv2.resize
            # still costs a full-frame pass even at scale=1.
            if (nw, nh) != (iw, ih):
                rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
            xo, yo = (nw - self.sw) // 2, (nh - self.sh) // 2
            rgb    = rgb[yo:yo + self.sh, xo:xo + self.sw]
            # blit_array copies into the persistent surface in place; the old
            # make_surface() call allocated a brand-new Surface every decoded
            # frame, which was the main source of the video lag.
            pygame.surfarray.blit_array(self._surface, rgb.swapaxes(0, 1))

    def get_frame(self, now_ms):
        # Advance the video by real elapsed time, not one frame per display
        # tick. The display loop runs at ~30 fps (33 ms) while these clips are
        # 25 fps (40 ms); the old "one frame per tick, reset _last_ms = now_ms"
        # aliased to ~15 fps, so the picture crawled ~60% speed while the audio
        # (played separately, in real time) ran ahead and the lips drifted.
        # Accumulating ms_frame keeps the long-term rate exactly the clip's fps
        # and locks it to the wall clock; the catch-up loop skips frames when a
        # tick runs long so audio and video stay together. The cap stops a bad
        # stall from spinning here forever.
        if self.finished:
            return self._surface
        if self._last_ms == 0.0:
            self._last_ms = now_ms
        advanced = 0
        while now_ms - self._last_ms >= self.ms_frame and advanced < 6:
            self._read_next()
            self._last_ms += self.ms_frame
            advanced += 1
            if self.finished:
                break
        return self._surface

    def release(self):
        self.cap.release()
        if self.depth:
            self.depth.release()

# ==================== VIDEO STATE MANAGER ====================

class VideoStateManager:
    def __init__(self, sw, sh):
        self.sw = sw
        self.sh = sh
        self._player: VideoPlayer | None       = None
        self._current_path   = None
        self._current_state  = None
        self._prev_idle_path = None
        self._force_player: VideoPlayer | None = None
        self._force_path     = None

    def _pick_random(self, pool, avoid=None):
        if not pool:
            return None
        if len(pool) == 1:
            return pool[0]
        choices = [p for p in pool if p != avoid]
        return random.choice(choices) if choices else random.choice(pool)

    def _load(self, path, loop=True):
        if self._player:
            self._player.release()
        try:
            self._player       = VideoPlayer(path, self.sw, self.sh, loop=loop)
            self._current_path = path
        except Exception as e:
            console.print(f"[red]VideoPlayer load error: {e}[/red]")
            self._player       = None
            self._current_path = None

    def get_frame(self, now_ms, state):
        # Force video (lipsync output or flirt clip) takes priority
        # A new path replaces whatever force clip is still running: a lipsync
        # video that lands mid intro/flirt clip used to be ignored, then wiped
        # when that clip ended, so she spoke with no lipsync.
        force_path = _state.get("force_video")
        if force_path and force_path != self._force_path:
            if self._force_player is not None:
                self._force_player.release()
                self._force_player = None
            self._force_path = force_path
            try:
                self._force_player = VideoPlayer(force_path, self.sw, self.sh, loop=False)
                console.print(f"[magenta]Playing force video: {os.path.basename(force_path)}[/magenta]")
            except Exception as e:
                console.print(f"[red]Force video error: {e}[/red]")
                self._force_path = None
                if _state.get("force_video") == force_path:
                    _state["force_video"] = None

        if self._force_player is not None:
            frame = self._force_player.get_frame(now_ms)
            if self._force_player.finished:
                self._force_player.release()
                self._force_player = None
                # Only clear our own path, never one queued while this played
                if _state.get("force_video") == self._force_path:
                    _state["force_video"] = None
                self._force_path = None
                console.print("[magenta]Force video done.[/magenta]")
            return frame

        # Sleeping state → loop sleeping.mp4
        if state == "sleeping":
            pool = VIDEO_POOLS.get("sleeping", [])
            if pool and self._current_state != "sleeping":
                self._current_state = "sleeping"
                self._load(pool[0], loop=True)
            if self._player:
                return self._player.get_frame(now_ms)

        pool = VIDEO_POOLS.get(state, [])
        if not pool:
            pool = VIDEO_POOLS.get("idle", [])

        if state != self._current_state:
            avoid = self._prev_idle_path if state == "idle" else None
            path  = self._pick_random(pool, avoid=avoid)
            if state == "idle":
                self._prev_idle_path = path
            self._current_state = state
            if path:
                self._load(path, loop=True)

        if state == "idle" and self._player and self._player.finished:
            path = self._pick_random(pool, avoid=self._current_path)
            self._prev_idle_path = path
            if path:
                self._load(path, loop=True)

        if self._player is None:
            blank = pygame.Surface((self.sw, self.sh))
            blank.fill((10, 12, 20))
            return blank

        return self._player.get_frame(now_ms)

    def release(self):
        if self._player:
            self._player.release()
        if self._force_player:
            self._force_player.release()

# ==================== MAIN VOICE LOOP ====================

def _make_startup_cache_later():
    """Once MuseTalk is loaded, render the startup line with lip-sync and keep it for next time (quietly: nothing
    is shown or played now)."""
    deadline = time.time() + 600
    while not _musetalk_loaded and time.time() < deadline and _state["running"]:
        time.sleep(1)
    if not _musetalk_loaded or (os.path.exists(STARTUP_VID) and os.path.exists(STARTUP_WAV)):
        return
    tmp = os.path.join(AUDIO_DIR, "startup_make.wav")
    try:
        if not _synthesize(STARTUP_TEXT, tmp, None):
            return
        with _musetalk_lock:   # after any line she's lip-syncing right now
            vid = run_musetalk(tmp)
        if vid and os.path.exists(vid):
            _save_lipsync_cache(STARTUP_TEXT, tmp, vid, STARTUP_WAV, STARTUP_VID)
    except Exception as e:
        console.print(f"[dim]Startup lip-sync for next time skipped ({e})[/dim]")
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def voice_loop():
    # Load the Piper voice now so it's warm by the time the intro clip ends.
    threading.Thread(target=_synthesize_warmup, daemon=True).start()

    if LIPSYNC_ENABLED:
        # Load any pre-cached lipsync videos (Yes?, startup, etc.)
        _init_lipsync_cache()
        # Kick off MuseTalk model loading immediately so models are warm
        # before the user's first real request.
        threading.Thread(target=_load_musetalk, daemon=True).start()
    else:
        console.print("[yellow]Lipsync disabled via config[/yellow]")

    try:
        r      = requests.get("http://localhost:11434/api/tags", timeout=3)
        models = [m["name"] for m in r.json().get("models", [])]
        console.print(f"[green]OK[/green] Ollama: {', '.join(models) or 'no models'}")
        if not any(MODEL in m for m in models):
            console.print(f"[yellow]'{MODEL}' not pulled.[/yellow]")
    except Exception:
        console.print("[red]Ollama not running — voice loop disabled. Display will still open.[/red]")
        return

    get_whisper()

    # Startup announcement.
    # Cached path: instant lipsync from pre-generated files.
    # First-run path: wait for MuseTalk models to be ready, then speak() will
    # run inference and auto-save startup_intro.mp4 + startup.wav for next run.
    if LIPSYNC_ENABLED and not (os.path.exists(STARTUP_VID) and os.path.exists(STARTUP_WAV)):
        # No lip-synced greeting saved yet: she greets you now (it used to wait up to 2 minutes for MuseTalk,
        # looping the idle clip), and the lip-synced one is made in the background for the next start.
        threading.Thread(target=_make_startup_cache_later, daemon=True).start()

    if os.path.exists(STARTUP_VID) and os.path.exists(STARTUP_WAV):
        console.print("[green]Startup lipsync cache hit[/green]")
        _lipsync_cache[STARTUP_TEXT] = (STARTUP_WAV, STARTUP_VID)
        set_state("talking")
        _state["force_video"] = STARTUP_VID
        _play_wav(STARTUP_WAV)
        set_state("idle")
    else:
        # No MuseTalk-generated startup cache yet. Two-part cold open:
        # 1) intro clip plays once with its own bundled audio — not speech yet.
        # 2) she then actually speaks the ready announcement, which falls
        #    through to speak()'s plain "talking" pool (MuseTalk unavailable
        #    here) since force_video is already clear by the time it runs.
        intro_video, intro_audio = _pick_intro()
        if os.path.exists(intro_video):
            # "thinking", not "talking": speak() below renders the voice in the
            # thinking state, so the clip under the intro carries straight on
            # instead of flashing a talking loop in between.
            set_state("thinking")
            _state["force_video"] = intro_video
            if os.path.exists(intro_audio):
                _play_wav(intro_audio)
            else:
                # No audio track yet — just wait for the clip to play through
                # once (VideoStateManager clears force_video when it finishes).
                while _state["force_video"] == intro_video and _state["running"]:
                    time.sleep(0.1)

        speak(STARTUP_TEXT)  # Generates + caches startup_intro.mp4 for next run

    history = []
    follow_up = False   # she just asked a yes/no question: listen again without the wake word

    while _state["running"]:
        try:
            if TYPE_MODE:
                set_state("listening")
                console.print("[bold yellow]Type to her (Enter sends; empty line or end of input quits):[/bold yellow]")
                try:
                    user_text = sys.stdin.readline()
                except Exception:
                    user_text = ""
                if not user_text.strip():
                    speak("Goodbye.")
                    _state["running"] = False
                    break
                user_text = user_text.strip()
                follow_up = False
            elif not follow_up:
                trigger = listen_for_wake_word()

                if trigger is None or not _state["running"]:
                    break

                if trigger == "__WIFI_SCAN__":
                    summary = run_wifi_scan()
                    speak(summary)
                    continue

                speak(_state.pop("wake_line", None) or _wake_greeting())
            if not TYPE_MODE:
                follow_up = False
                set_state("listening")
                console.print("[bold yellow]Listening for command...[/bold yellow]")

                if not _record_clip(AUDIO_FILE, RECORD_SECONDS, until_quiet=True):
                    speak("I didn't catch that.")
                    continue

                if not check_audio_levels():
                    speak("I couldn't hear you clearly.")
                    continue

                user_text = transcribe_file(AUDIO_FILE)
                if not user_text:
                    speak("I didn't catch that.")
                    continue

            console.print(f"\n[bold green]You:[/bold green] {user_text}")
            set_state("idle")
            touch_interaction()
            _tell_hub_someone_is_here()
            cues = None
            if MIND:
                MIND.note_interaction()
                try:   # how it was said: loudness, pitch, pace, pauses
                    cues = None if TYPE_MODE else mind_voice.analyze_wav(AUDIO_FILE)
                    if cues:
                        console.print(f"[dim]Voice: {mind_voice.describe(cues) or 'ordinary'}[/dim]")
                except Exception:
                    cues = None

            lower = user_text.lower()

            # The fleet first: "tell NORA to turn the lights off" isn't about her own lights,
            # and "why does KIDA's script exit" isn't goodbye. Only the final answer is spoken.
            # The weather, or a robot's temperature: AURA's (they say it in Brainfuck first)
            if dream_aura.is_aura_question(user_text):
                set_state("thinking")
                _thought("That's one for AURA. I'll ask her in Brainfuck: wx?")
                aura = dream_aura.ask_aura(user_text, rift_url=dream_fleet.RIFT)
                if aura["bf"]:
                    _thought(f"AURA beeped back: {aura['bf']}")
                speak(aura["text"])
                continue

            set_state("thinking")
            fleet = dream_fleet.handle(user_text, on_thought=_thought)
            if fleet is not None:
                speak(fleet.say)
                follow_up = fleet.awaiting
                continue
            set_state("idle")

            # An add-on's request: she says its line, then its clip plays once.
            addon = dream_addons.request(user_text)
            if addon is not None:
                if addon["say"]:
                    speak(addon["say"])
                _state["force_video"] = addon["video"]
                while _state["force_video"] == addon["video"] and _state["running"]:
                    time.sleep(0.1)
                continue

            if any(w in lower for w in ["goodbye", "exit", "quit", "bye", "shut down", "shutdown"]):
                speak("Goodbye.")
                _state["running"] = False
                break

            if any(t in lower for t in WIFI_TRIGGERS):
                summary = run_wifi_scan()
                speak(summary)
                continue

            if any(t in lower for t in STATS_TRIGGERS):
                speak(build_stats_summary())
                continue

            if any(t in lower for t in ALARM_OFF_TRIGGERS):
                ok = send_sensor_command("ALARM OFF")
                speak("Alarm disabled." if ok else "I can't reach the alarm board.")
                continue

            if any(t in lower for t in ALARM_ON_TRIGGERS):
                ok = send_sensor_command("ALARM ON")
                speak("Alarm enabled." if ok else "I can't reach the alarm board.")
                continue

            if any(t in lower for t in PONG_STOP_TRIGGERS):
                ok = send_sensor_command("PONG STOP")
                speak("Fine, quitter. Pong's off." if ok else "I can't reach the lights.")
                continue

            if any(t in lower for t in PONG_TRIGGERS):
                ok = send_sensor_command("RGB PONG")
                speak("Pong's on. Arrow keys on my page. Try not to suck." if ok else "I can't reach the lights.")
                continue

            if any(t in lower for t in LIGHT_OFF_TRIGGERS):
                ok = send_sensor_command("RGB OFF")
                speak("Lights off." if ok else "I can't reach the lights.")
                continue

            if any(t in lower for t in LIGHT_RAINBOW_TRIGGERS):
                ok = send_sensor_command("RGB RAINBOW")
                speak("Rainbow mode." if ok else "I can't reach the lights.")
                continue

            light_color = _match_light_color(lower)
            if light_color:
                ok = send_sensor_command(f"RGB {light_color.upper()}")
                speak(f"Lights {light_color}." if ok else "I can't reach the lights.")
                continue

            # Her own boundaries, care and self-knowledge come before the language model.
            pre = MIND.pre_reply(user_text, cues) if MIND else None
            if pre is not None and pre.reply:
                speak(pre.reply)
                MIND.post_reply(pre.reply)
                continue

            for kind, fact in extract_memories(user_text):
                if remember(kind, fact) == "milestone":
                    console.print(f"[magenta]Milestone: {escape(fact)}[/magenta]")

            response = ask_llm(user_text, history, context=pre.context if pre else "")
            if pre is not None and pre.preface:
                response = f"{pre.preface} {response}"
            history.append({"role": "user",      "content": user_text})
            history.append({"role": "assistant",  "content": response})
            if len(history) > 12:
                history = history[-12:]
            speak(response)
            if MIND:
                MIND.post_reply(response)

        except Exception as e:
            console.print(f"[red]Error: {escape(str(e))}[/red]")
            set_state("idle")
            continue

# ==================== DISPLAY (main thread) ====================

_thought_font = None

def _wrap(text, font, width):
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if font.size(trial)[0] > width and line:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + ([line] if line else [])

def _draw_thoughts(screen, sw, sh):
    """'Show thoughts' (T): her recent thoughts down the left side, newest at the bottom."""
    global _thought_font
    if _thought_font is None:
        _thought_font = pygame.font.SysFont("consolas", max(14, sh // 60))
    width = sw // 3
    lines = []
    for t, text in _thoughts:
        if time.time() - t < 600:
            lines += [(line, i == 0) for i, line in enumerate(_wrap(text, _thought_font, width - 24))] + [("", False)]
    if not lines:
        lines = [("No thoughts yet. (T hides this)", True)]
    lh = _thought_font.get_linesize()
    lines = lines[-((sh - 80) // lh):]
    panel = pygame.Surface((width, len(lines) * lh + 20), pygame.SRCALPHA)
    panel.fill((0, 0, 0, 150))
    for i, (line, first) in enumerate(lines):
        panel.blit(_thought_font.render(line, True, (190, 220, 255) if first else (150, 170, 200)), (12, 10 + i * lh))
    screen.blit(panel, (16, sh - panel.get_height() - 40))

_ui_font = None
CAPTION_SECONDS = 8   # how long her line stays up, like the page

def _draw_ui(screen, sw, sh):
    """Space: her state top left, her last line along the bottom, and the keys (dream.html's controls)."""
    global _ui_font
    if _ui_font is None:
        _ui_font = pygame.font.SysFont("consolas", max(14, sh // 50))
    state = "SLEEPING" if _state["sleeping"] else _state["value"].upper()
    dot = {"IDLE": (80, 255, 136), "SLEEPING": (85, 85, 85)}.get(state, (255, 170, 68))
    label = _ui_font.render(state, True, (153, 255, 255))
    pygame.draw.circle(screen, dot, (24, 22 + label.get_height() // 2), 5)
    screen.blit(label, (36, 22))

    text, said = _state["caption"]
    if text and time.time() - said < CAPTION_SECONDS:
        lines = _wrap(text, _ui_font, sw * 2 // 3)[-4:]
        lh = _ui_font.get_linesize()
        y = sh - 120 - len(lines) * lh
        for line in lines:
            img = _ui_font.render(line, True, (234, 246, 255))
            back = pygame.Surface((img.get_width() + 16, lh + 4), pygame.SRCALPHA)
            back.fill((0, 0, 0, 140))
            screen.blit(back, ((sw - back.get_width()) // 2, y - 2))
            screen.blit(img, ((sw - img.get_width()) // 2, y))
            y += lh

    keys = _ui_font.render("SAY 'HEY DREAM'  -  SPACE HIDES THIS  -  T THOUGHTS  -  ESC QUITS", True, (170, 170, 170))
    screen.blit(keys, (sw - keys.get_width() - 24, 22))   # top right: the thoughts panel has the bottom left

def run_display():
    console.print("[dim]>> run_display: enter[/dim]")

    info   = pygame.display.Info()
    SW, SH = info.current_w, info.current_h
    console.print(f"[dim]>> Display info: {SW}x{SH}[/dim]")

    # Borderless windowed fullscreen — avoids SDL's FULLSCREEN mode which
    # crashes at the C level on some Windows/driver configurations.
    os.environ["SDL_VIDEO_WINDOW_POS"] = "0,0"
    screen = pygame.display.set_mode((SW, SH), pygame.NOFRAME)
    console.print("[dim]>> Borderless window created[/dim]")

    pygame.display.set_caption("DREAM")
    pygame.mouse.set_visible(False)

    if not CV2_AVAILABLE:
        console.print("[red]opencv-python required for video playback — exiting.[/red]")
        _state["running"] = False
        return

    vsm   = VideoStateManager(SW, SH)
    clock = pygame.time.Clock()

    console.print(f"[dim]>> Entering display loop (running={_state['running']})[/dim]")

    # Drain any stale events (e.g. SDL_QUIT that Windows fires when a new
    # fullscreen window is created and immediately loses focus)
    pygame.event.clear()

    while _state["running"]:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                console.print("[dim]>> pygame.QUIT event — exiting[/dim]")
                _state["running"] = False
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    console.print(f"[dim]>> Key exit: {event.key}[/dim]")
                    _state["running"] = False
                elif event.key == pygame.K_t:
                    _state["show_thoughts"] = not _state["show_thoughts"]
                    console.print(f"[dim]Show thoughts: {'on' if _state['show_thoughts'] else 'off'}[/dim]")
                elif event.key == pygame.K_SPACE:
                    _state["show_ui"] = not _state["show_ui"]
                    console.print(f"[dim]Controls: {'shown' if _state['show_ui'] else 'hidden'}[/dim]")

        state  = _state["value"]
        now_ms = pygame.time.get_ticks()

        frame = vsm.get_frame(now_ms, state)
        screen.blit(frame, (0, 0))
        if _state["show_ui"]:
            _draw_ui(screen, SW, SH)
        if _state["show_thoughts"]:
            _draw_thoughts(screen, SW, SH)
        pygame.display.flip()
        clock.tick(30)

    console.print(f"[dim]>> Display loop exited (running={_state['running']})[/dim]")
    vsm.release()
    pygame.quit()

# ==================== MAIN ====================

def main():
    startup_banner()

    piper_sr = get_piper_sample_rate()
    console.print(f"[dim]Mixer init: {piper_sr} Hz, 16-bit mono, buffer=4096[/dim]")
    pygame.mixer.pre_init(frequency=piper_sr, size=-16, channels=1, buffer=4096)

    init_ok, init_fail = pygame.init()
    console.print(f"[dim]pygame.init(): {init_ok} OK, {init_fail} failed[/dim]")

    try:
        pygame.mixer.init()
    except Exception as e:
        console.print(f"[yellow]Mixer init warning: {e} — continuing without audio[/yellow]")

    mixer_info = pygame.mixer.get_init()
    if mixer_info:
        console.print(f"[green]OK[/green] Mixer: {mixer_info[0]} Hz / {mixer_info[1]}-bit / {mixer_info[2]} ch")
    else:
        console.print("[yellow]Mixer not available — audio will be silent[/yellow]")

    # Her inner life: needs, mood, memory, dreams, and the urge to speak first.
    if MIND:
        def _mind_speak(text):
            threading.Thread(target=speak, args=(text,), daemon=True).start()   # never block her thinking
            return True

        def _mind_state():
            return {"sleeping": _state["sleeping"], "state": _state["value"], "present": _state["presence_seen"]}

        if MIND.start(host={"speak": _mind_speak, "sleep": enter_sleep, "state": _mind_state, "sensor": send_sensor_command,
                            "prepare_speech": prepare_speech, "lights": _lights_state}):
            console.print("[magenta]Inner life started - mood, needs, memory and dreams are running[/magenta]")
        else:
            console.print("[yellow]Another DREAM already runs the inner life - this one stays passive[/yellow]")

    # Background watchers
    ft = threading.Thread(target=flirt_watcher, daemon=True)
    ft.start()

    st = threading.Thread(target=sleep_watcher, daemon=True)
    st.start()

    sensor_t = threading.Thread(target=serial_watcher, daemon=True)
    sensor_t.start()

    vt = threading.Thread(target=voice_loop, daemon=True)
    vt.start()

    try:
        run_display()
    except Exception:
        import traceback as _tb
        console.print("[red]Display crashed — see below[/red]")
        _tb.print_exc()

    vt.join(timeout=2)
    if MIND:
        MIND.stop()

if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback as _tb
        _tb.print_exc()
        input("Press Enter to exit...")
