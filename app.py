#!/usr/bin/env python3

import os, sys, time, json, math, socket, tempfile, subprocess, wave, re
from collections import deque
import threading, queue, random, ipaddress
from concurrent.futures import ThreadPoolExecutor
import faulthandler


class _Tee:
    """Her console, also into dream_server.log (gitignored): when she drops out, the window with the
    reason has usually closed with her. The last two runs are kept (dream_server.log, .old.log)."""
    def __init__(self, stream, log):
        self.stream, self.log = stream, log
    def write(self, text):
        for out in (self.stream, self.log):
            try:
                out.write(text)
                out.flush()
            except Exception:
                pass
        return len(text)
    def flush(self):
        for out in (self.stream, self.log):
            try:
                out.flush()
            except Exception:
                pass
    def __getattr__(self, name):
        return getattr(self.stream, name)


def _keep_log():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "dream_server.log")
    try:
        if os.path.exists(path):
            os.replace(path, os.path.join(here, "dream_server.old.log"))
        log = open(path, "a", encoding="utf-8", buffering=1)
    except OSError:
        return
    log.write(f"==== DREAM started {time.strftime('%Y-%m-%d %H:%M:%S')} ====\n")
    sys.stdout, sys.stderr = _Tee(sys.stdout, log), _Tee(sys.stderr, log)
    faulthandler.enable(file=log, all_threads=True)   # a hard crash (no Python traceback) still leaves one here


if __name__ == "__main__":
    _keep_log()

import numpy as np
import requests as _req
import psutil
from flask import Flask, Response, request, jsonify, render_template, send_file, send_from_directory, stream_with_context

# ── Zeroconf peer discovery ────────────────────────────────────────────────────
from zeroconf import ServiceInfo, Zeroconf, ServiceBrowser

# ── Optional heavy deps ────────────────────────────────────────────────────────
try:
    import sounddevice as sd
    from scipy.signal import resample_poly
    SD_AVAILABLE = True
except ImportError:
    SD_AVAILABLE = False

try:
    import serial as _serial
    PYSERIAL_AVAILABLE = True
except ImportError:
    PYSERIAL_AVAILABLE = False

# ── Platform ───────────────────────────────────────────────────────────────────
IS_WINDOWS = sys.platform == "win32"

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR   = os.path.join(BASE_DIR, "audio");    os.makedirs(AUDIO_DIR, exist_ok=True)
VOICES_DIR  = os.path.join(BASE_DIR, "voices")
VIDEOS_DIR  = os.path.join(BASE_DIR, "static", "videos")
CERTS_DIR   = os.path.join(BASE_DIR, "certs")
CERT_PATH   = os.path.join(CERTS_DIR, "cert.pem")
KEY_PATH    = os.path.join(CERTS_DIR, "key.pem")
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
AUDIO_FILE  = os.path.join(AUDIO_DIR, "stt.wav")

if IS_WINDOWS:
    VENV_DIR  = os.path.join(BASE_DIR, "venv311")
    PIPER_BIN = os.path.join(VENV_DIR, "Scripts", "piper.exe")
else:
    VENV_DIR  = os.path.join(BASE_DIR, "venv")
    PIPER_BIN = os.path.join(VENV_DIR, "bin", "piper")

# ── Import scan_wifi from scripts/ ────────────────────────────────────────────
SCRIPTS_DIR = os.path.join(BASE_DIR, "scripts")
sys.path.insert(0, SCRIPTS_DIR)
try:
    import scan_wifi as _sw
    SCAN_WIFI_AVAILABLE = True
except ImportError:
    SCAN_WIFI_AVAILABLE = False

# ── Config ─────────────────────────────────────────────────────────────────────
OLLAMA_URL     = "http://localhost:11434/api/generate"
import dream_models
import dream_device   # Device in config.json: CPU or GPU for all of DREAM
import dream_wake     # InstantWake in config.json: how many calls it takes to wake her
import dream_mirror   # what she shows and says, for a robot that mirrors her (RITA)
import dream_proxy_client   # her sensor board (and webcam) on another PC: dream_proxy.py
import dream_eyes     # which camera she sees through: a page of hers, the proxy's, her own
MODEL          = dream_models.llm()   # LlmModel in config.json (options.py)
import dream_fleet   # "tell NORA to stop the music", and TINA's kind of work handed to TINA
import dream_aura    # the weather, or a robot's temperature: asked of AURA, the weather station (in Brainfuck first)
SAMPLE_RATE    = 16000
CHANNELS       = 1
RECORD_SECONDS = 16
RMS_THRESHOLD  = 200

if not os.path.exists(CONFIG_PATH):
    raise FileNotFoundError(f"config.json not found at {CONFIG_PATH}")

with open(CONFIG_PATH) as f:
    cfg = json.load(f)

# Optional add-ons in addons/ (none unless one was installed): their own clips and requests
import dream_addons

dream_cfg     = cfg["Config"]["DREAM"]
dashboard_cfg = cfg["Config"]["Dashboard"]

CHAR_NAME     = dream_cfg["CharName"]
SYSTEM_PROMPT = dream_cfg["SystemPrompt"].format(name=CHAR_NAME)

# ── Zeroconf / dashboard identity ──────────────────────────────────────────────
ZEROCONF_TYPE = dashboard_cfg.get("ZeroconfType", "_flask-link._tcp.local.")
THIS_NAME     = dashboard_cfg.get("ZeroconfName", "DREAM")
THIS_PORT     = dashboard_cfg.get("Port", 5009)
# Plain-HTTP page on this PC only: localhost counts as a secure context, so the browser
# gives the mic to /dream.html without the self-signed-certificate warning.
LOCAL_HTTP_PORT = dashboard_cfg.get("LocalPort", 5010)
# DREAM on your phone: her own site (/dream.html - the avatar, voice and
# behaviours of the desktop app) on its own port, so the dashboard
# and API stay on THIS_PORT. Same Flask app; "/" on this port is her page.
PHONE_PORT    = dashboard_cfg.get("PhonePort", 5001)
MIRROR_PORT   = dashboard_cfg.get("MirrorPort", 5015)   # plain-HTTP, read-only: her clip and voice for RITA

WIFI_TRIGGERS  = [
    "check wifi","wifi scan","scan wifi","who's on the wifi","who is on the wifi",
    "check network","network scan","what devices","list devices","show devices",
]
STATS_TRIGGERS = [
    "system stats","cpu usage","ram usage","memory usage","disk usage",
    "how's the system","system status","check stats","temperature","cpu temp",
    "how hot","system health",
]

# ── Alarm board (dream_sensors.ino) ────────────────────────────────────────────
ALARM_SERIAL_PORT = None   # None = find the board that answers "I am Dream" (see scripts/board_id.py)
ALARM_SERIAL_BAUD = 9600

# ── NORA (fleet robot) ──────────────────────────────────────────────────────────
# DREAM's dashboard is the fleet's voice/chat interface, not its network gateway —
# RIFT is the one that joins NORA's WiFi AP and shares internet to the fleet
# (see the NORA-Robot-v00 / RIFT repos). It just talks to NORA's web
# API over whatever route already gets there.
NORA_HOST           = "192.168.4.1"  # NORA when nobody knows better: her own WiFi AP (see _nora_lookup())
NORA_PORT           = 5002           # NORA's robot web API (drive/UV/music/serial/message)
NORA_FLEET_PORT     = 5000           # NORA's fleet-registry port (distinct from her robot API above)
NORA_CHECK_INTERVAL = 30             # seconds between reachability checks

# ── RIFT (fleet registry) ─────────────────────────────────────────────────────
# The dashboard's own peer discovery above is zeroconf-only, so RIFT and NORA's
# HTTP-polling fleet registry (see RIFT/Fleet/register.py, NORA's
# scripts/esp32/esp32.ino) never see DREAM. Announce the same way NORA's
# fleet-authority heartbeat does, so DREAM shows up in RIFT's dashboard too.
# Configurable since RIFT typically runs on a separate machine from DREAM.
RIFT_HOST           = dashboard_cfg.get("RiftHost", "localhost")
RIFT_PORT           = dashboard_cfg.get("RiftPort", 5000)
RIFT_HEARTBEAT_SECS = 10
# The fleet's WiFi ladder (Fleet/fleet_ladder.py, fleet TODO section 2): with "FleetLadder": true, DREAM
# joins the highest fleet network above her, or hosts "DREAM" and the fleet list when none is up.
from Fleet.fleet_ladder import FleetLadder
FLEET_LADDER = FleetLadder("DREAM", enabled=dashboard_cfg.get("FleetLadder", False))
FLEET_CAPABILITIES  = ["voice_chat", "tts", "stt", "llm",
                       f"talk:{THIS_PORT}",   # RIFT's conversations: /chirp?u= on this port
                       "peer"]                # ...and real ones with KIDA-01 (/peer, see peer_talk.py)
# She hosts the fleet's memory (memory_server.py): "memory:<port>" is how TINA, NINA and RIFT find it.
_mem_cfg = cfg["Config"].get("DREAM", {}).get("Memory", {})
if _mem_cfg.get("Hindsight"):
    FLEET_CAPABILITIES.append(f"memory:{_mem_cfg.get('Port', 8888)}")

# Fleet heartbeat transport: "wifi" (default) registers with RIFT over HTTP,
# same as always. "bluetooth" registers directly with NORA instead, over a
# Bluetooth serial pairing (Fleet/bt_link.py) — RIFT itself has no
# Bluetooth radio to pair with, so NORA (the only Bluetooth-capable node in
# the fleet, see her esp32.ino 'H' command) is the Bluetooth fallback
# target rather than a like-for-like swap of RIFT's own address.
_fleet_mode_lock      = threading.Lock()
_fleet_transport_mode = "wifi"
_fleet_bt_port        = None
_bt_fleet_link        = None

_rift_ok = None   # last heartbeat result, so a change (and only a change) is printed

def _fleet_heartbeat_wifi():
    global _rift_ok
    url = f"http://{FLEET_LADDER.registry_host() or RIFT_HOST}:{RIFT_PORT}/register"   # whoever hosts, on the ladder
    try:
        r = _req.post(url, data={"name": THIS_NAME, "type": "ai_assistant",
                                 "capabilities": ",".join(FLEET_CAPABILITIES)},
                      timeout=2)
        ok, why = r.ok, f"HTTP {r.status_code}"   # e.g. 404: something else is on RIFT's port
    except _req.RequestException as e:
        ok, why = False, type(e).__name__
    if ok != _rift_ok:
        print(f"[DREAM] Registered with RIFT at {url}" if ok else
              f"[DREAM] Can't register with RIFT at {url} ({why}); retrying every {RIFT_HEARTBEAT_SECS}s")
        _rift_ok = ok

def _fleet_heartbeat_bluetooth(bt_port):
    global _bt_fleet_link
    try:
        if _bt_fleet_link is None:
            from Fleet.bt_link import BtFleetLink
            _bt_fleet_link = BtFleetLink(bt_port)
        _bt_fleet_link.register(THIS_NAME, FLEET_CAPABILITIES)
    except Exception:
        if _bt_fleet_link is not None:
            _bt_fleet_link.close()
        _bt_fleet_link = None

def rift_heartbeat():
    while _state["running"]:
        with _fleet_mode_lock:
            mode, bt_port = _fleet_transport_mode, _fleet_bt_port
        if mode == "bluetooth" and bt_port:
            _fleet_heartbeat_bluetooth(bt_port)
        else:
            _fleet_heartbeat_wifi()
        time.sleep(RIFT_HEARTBEAT_SECS)

def find_voice_model():
    return dream_models.voice_path()   # Voice in config.json, else the first in voices/

VOICE_MODEL = find_voice_model()

# ── Piper sample-rate detection ────────────────────────────────────────────────
def get_piper_sample_rate():
    if VOICE_MODEL is None: return 22050
    jp = VOICE_MODEL + ".json"
    if os.path.exists(jp):
        try:
            with open(jp) as fh:
                c = json.load(fh)
            sr = c.get("audio", {}).get("sample_rate")
            if sr: return int(sr)
        except Exception:
            pass
    return 22050

PIPER_SR = get_piper_sample_rate()

# ── Shared state ───────────────────────────────────────────────────────────────
_state     = {"value": "idle", "running": True}
_history   = []
_sse_queue = queue.Queue()
_chat_lock = threading.Lock()

def set_state(s):
    _state["value"] = s
    _sse_queue.put({"type": "state", "state": s})
    if s not in ("idle", "sleeping"):
        dream_eyes.engaged()   # mid-conversation: a newly opened page doesn't take her away (dream_eyes.py)

def push_event(evt: dict):
    _sse_queue.put(evt)
    # the conversation, for a call window (RIFT): what's said to her, and everything she says
    t = evt.get("type")
    if t in ("transcript", "speak", "wake"):
        dream_eyes.engaged()
    if t == "transcript":
        dream_mirror.note_line(evt.get("role"), evt.get("text"))
    elif t in ("speak", "wake", "stir"):
        dream_mirror.note_line("assistant", evt.get("text"))

# ── Zeroconf peer discovery ────────────────────────────────────────────────────
_peer_nodes: dict[str, str] = {}
_peer_lock  = threading.Lock()

def _get_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()

MY_IP = _get_ip()

# ── Self-signed TLS cert ────────────────────────────────────────────────────────
# Browsers (Chrome/Safari included) only allow getUserMedia() on localhost or a
# secure (HTTPS) origin — a plain http://<lan-ip> page silently fails to get mic
# access. This generates a cert good for MY_IP once per machine so /dream.html
# works from a phone on the LAN. The phone still needs to accept the one-time
# self-signed-certificate warning in its browser.
def _cert_has_ip(ip):
    """Does the certificate on disk name this address? (Unsure: say yes, keep it.)"""
    try:
        from cryptography import x509
        cert = x509.load_pem_x509_certificate(open(CERT_PATH, "rb").read())
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        import ipaddress
        return ipaddress.ip_address(ip) in san.get_values_for_type(x509.IPAddress)
    except Exception:
        return True

def ensure_self_signed_cert():
    # A new LAN address (another router, DHCP) gets a new certificate naming it, or phones and
    # NINA (who checks DREAM against this certificate) can't trust https://<new ip>:5009.
    if os.path.exists(CERT_PATH) and os.path.exists(KEY_PATH) and _cert_has_ip(MY_IP):
        return True
    if os.path.exists(CERT_PATH):
        print(f"[DREAM] This PC is now {MY_IP}: making a new certificate for it "
              "(a phone accepts it once more)")
    os.makedirs(CERTS_DIR, exist_ok=True)
    try:
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
             "-keyout", KEY_PATH, "-out", CERT_PATH, "-days", "825",
             "-subj", "/CN=dream.local",
             "-addext", f"subjectAltName=DNS:localhost,DNS:dream.local,IP:127.0.0.1,IP:{MY_IP}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=30, check=True,
        )
        return True
    except FileNotFoundError:
        print("[DREAM] openssl not found — can't generate a TLS cert; HTTPS disabled")
    except subprocess.CalledProcessError as e:
        print(f"[DREAM] Cert generation failed: {e.stderr.decode(errors='ignore')}")
    return False

class _PeerListener:
    def remove_service(self, zc, type_, name):
        short = name.split(".")[0]
        with _peer_lock:
            _peer_nodes.pop(short, None)
        push_event({"type": "nodes", "nodes": _safe_peers()})

    def add_service(self, zc, type_, name):
        self.update_service(zc, type_, name)

    def update_service(self, zc, type_, name):
        info = zc.get_service_info(type_, name)
        if info:
            addrs = [socket.inet_ntoa(a) for a in info.addresses]
            if addrs:
                short = name.split(".")[0]
                if short != THIS_NAME:
                    url = f"http://{addrs[0]}:{info.port}"
                    with _peer_lock:
                        _peer_nodes[short] = url
                    push_event({"type": "nodes", "nodes": _safe_peers()})

def _safe_peers():
    with _peer_lock:
        return dict(_peer_nodes)

def _start_zeroconf():
    zc = Zeroconf()
    info = ServiceInfo(
        ZEROCONF_TYPE,
        f"{THIS_NAME}.{ZEROCONF_TYPE}",
        addresses=[socket.inet_aton(MY_IP)],
        port=THIS_PORT,
        properties={"version": "2.8"},
    )
    zc.register_service(info)
    ServiceBrowser(zc, ZEROCONF_TYPE, _PeerListener())
    return zc, info

_zc_instance, _zc_info = None, None

# ── Audio helpers ──────────────────────────────────────────────────────────────
def _record_clip(filepath, seconds):
    if not SD_AVAILABLE: return False
    try:
        native = int(sd.query_devices(kind="input")["default_samplerate"])
        audio  = sd.rec(int(seconds * native), samplerate=native, channels=CHANNELS, dtype="int16")
        sd.wait()
        flat = audio[:, 0] if audio.ndim > 1 else audio.flatten()
        if native != SAMPLE_RATE:
            g    = math.gcd(SAMPLE_RATE, native)
            flat = resample_poly(flat, SAMPLE_RATE // g, native // g).astype(np.int16)
        with wave.open(filepath, "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SAMPLE_RATE)
            wf.writeframes(flat.tobytes())
        return os.path.getsize(filepath) > 500
    except Exception as e:
        push_event({"type": "error", "msg": str(e)})
        return False

def _convert_to_wav(src: str, dst: str) -> bool:
    """Convert any audio format (webm, ogg, mp4…) to 16-bit mono 16kHz WAV via ffmpeg."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", src,
             "-ar", str(SAMPLE_RATE), "-ac", "1", "-sample_fmt", "s16", dst],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
        )
        return result.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 500
    except FileNotFoundError:
        push_event({"type": "error", "msg": (
            "ffmpeg not found — install with: "
            "winget install ffmpeg" if IS_WINDOWS else "sudo apt install ffmpeg"
        )})
        return False
    except Exception as e:
        push_event({"type": "error", "msg": f"ffmpeg error: {e}"})
        return False

def check_audio_levels(filepath=None):
    fp = filepath or AUDIO_FILE
    if not os.path.exists(fp): return False
    try:
        with wave.open(fp, "rb") as wf:
            audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        return int(np.max(np.abs(audio))) > RMS_THRESHOLD
    except Exception:
        return False

# ── Whisper ────────────────────────────────────────────────────────────────────
_whisper_model = None

def get_whisper():
    global _whisper_model
    if _whisper_model is None:
        import whisper_model
        _whisper_model, desc = whisper_model.load()
        print(f"[DREAM] {desc}")
    return _whisper_model

_whisper_lock = threading.Lock()

def transcribe_file(filepath):
    try:
        with _whisper_lock:
            import whisper_model   # the fleet's names as the hint, silence as ""
            return whisper_model.transcribe(get_whisper(), filepath, cuda=get_whisper().device.type == "cuda")
    except Exception as e:
        push_event({"type": "error", "msg": str(e)})
        return ""

# ── Memories & Milestones ──────────────────────────────────────────────────────
# Shared with scripts/dream.py — see scripts/dream_memory.py.
from dream_memory import MEMORIES_PATH, MILESTONES_PATH, extract_memories, memory_prompt_block
from dream_memory import remember as _remember

def remember(kind: str, text: str):
    """Save a fact; tells the dashboard the first time each kind of fact is learned."""
    if _remember(kind, text) == "milestone":
        push_event({"type": "milestone", "text": text})

# ── Inner life (dream_mind) ────────────────────────────────────────────────────
# Mood, needs, memory, dreams and initiative. Optional: if it can't load, DREAM runs as before.
try:
    from dream_mind import get_mind, llm as mind_llm, voice as mind_voice
    mind_llm.configure(model=MODEL, url=OLLAMA_URL)
    MIND = get_mind()
except Exception as _mind_error:
    MIND = mind_llm = mind_voice = None
    print(f"[DREAM] Inner life unavailable ({_mind_error}) - running without it")

# ── LLM ───────────────────────────────────────────────────────────────────────
# Markdown marks and emoji in a reply (qwen3 likes *this* and 😏): Piper reads them out.
SPOKEN_JUNK = re.compile(r"[*#`~]|[\U0001F000-\U0001FFFF\u2600-\u27BF\uFE0F\u200D]")

def ask_llm(prompt, history, context=""):
    set_state("thinking")
    ctx = ""
    for m in history[-6:]:
        ctx += ("You" if m["role"] == "assistant" else "Human") + f": {m['content']}\n"
    system = SYSTEM_PROMPT + memory_prompt_block() + (f"\n\n{context}" if context else "")
    prompt_text = f"System: {system}\n\n{ctx}Human: {prompt}\nYou:"
    try:
        if mind_llm is not None:   # one shared client: falls back to the CPU if Ollama's GPU mode crashes
            resp = mind_llm.generate(prompt_text, num_predict=(MIND.token_budget(150) if MIND else 150), temperature=0.7, timeout=120)
        else:
            r = _req.post(OLLAMA_URL, json={"model": MODEL, "prompt": prompt_text, "stream": False,
                                            "options": dream_device.ollama_options(temperature=0.7, num_predict=150)}, timeout=120)
            resp = r.json().get("response", "").strip()
        if "<think>" in resp:
            end = resp.find("</think>")
            if end != -1: resp = resp[end + 8:].strip()
        if resp.lower().startswith("dream:"): resp = resp[6:].strip()
        resp = SPOKEN_JUNK.sub("", resp).strip()   # Piper would say "asterisk" and "smirking face"
        return resp or "I didn't catch that."
    except _req.exceptions.Timeout:
        return "That took too long. Please try again."
    except Exception as e:
        if getattr(e, "kind", "") == "timeout":
            return "That took too long. Please try again."
        return f"Error: {e}"

def _prosody_args():
    """Piper flags from her mood: sleepy she drawls, excited she speeds up."""
    if MIND is None:
        return []
    try:
        return mind_voice.piper_args(MIND.prosody(), PIPER_SR)
    except Exception:
        return []

# ── TTS ────────────────────────────────────────────────────────────────────────
def speak_text(text):
    """Generate WAV via Piper. Returns temp file path or None."""
    if not text or not os.path.exists(PIPER_BIN) or not VOICE_MODEL:
        return None
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=AUDIO_DIR)
    tmp.close()
    try:
        proc = subprocess.run(
            [PIPER_BIN, "-m", VOICE_MODEL, "-f", tmp.name, *_prosody_args(), *dream_device.piper_args()],
            input=text.encode("utf-8"), capture_output=True, timeout=15,
        )
        if proc.returncode != 0 or os.path.getsize(tmp.name) < 100:
            os.unlink(tmp.name)
            return None
        return tmp.name
    except Exception:
        if os.path.exists(tmp.name): os.unlink(tmp.name)
        return None

# ── System stats ───────────────────────────────────────────────────────────────
_stats_cache = {"data": {}, "last": 0.0}

def get_system_stats():
    now = time.time()
    if now - _stats_cache["last"] < 2.0:
        return _stats_cache["data"]
    data = {}
    mem = psutil.virtual_memory()
    data.update(
        ram_used=mem.used / 1e9, ram_total=mem.total / 1e9, ram_pct=mem.percent,
        cpu_pct=psutil.cpu_percent(interval=None),
        cpu_cores=psutil.cpu_count(logical=False) or 1,
        cpu_threads=psutil.cpu_count(logical=True) or 1,
    )

    # sensors_temperatures() is Linux-only
    data["cpu_temp"] = None
    if not IS_WINDOWS:
        try:
            temps = psutil.sensors_temperatures()
            all_t = []
            for key in ("coretemp", "k10temp", "cpu_thermal", "acpitz"):
                if key in temps: all_t += [t.current for t in temps[key]]
            data["cpu_temp"] = max(all_t) if all_t else None
        except Exception:
            pass

    # Disk root differs per platform
    disk_path = "C:\\" if IS_WINDOWS else "/"
    disk = psutil.disk_usage(disk_path)
    data.update(disk_used=disk.used / 1e9, disk_total=disk.total / 1e9, disk_pct=disk.percent)

    _stats_cache.update(data=data, last=now)
    return data

def build_stats_summary():
    s = get_system_stats()
    parts = [
        f"CPU is at {s['cpu_pct']:.0f} percent",
        f"RAM {s['ram_used']:.1f} of {s['ram_total']:.1f} GB at {s['ram_pct']:.0f} percent",
        f"Disk {s['disk_used']:.0f} of {s['disk_total']:.0f} GB used",
    ]
    if s.get("cpu_temp"):
        parts.append(f"CPU temperature {s['cpu_temp']:.0f} degrees Celsius")
    return ". ".join(parts) + "."

# ── WiFi scan ──────────────────────────────────────────────────────────────────
def run_wifi_scan():
    if SCAN_WIFI_AVAILABLE:
        try:
            my_ip, subnet = _sw.get_local_ip_and_subnet()
            devices  = _sw.scan(subnet)
            enriched = _sw.enrich(devices, my_ip)
            return [
                {
                    "ip":       d["ip"],
                    "mac":      d["mac"],
                    "hostname": d.get("hostname", ""),
                    "vendor":   d.get("vendor", ""),
                    "type":     d.get("type", "Unknown"),
                    "me":       d.get("label", "") != "",
                }
                for d in enriched
            ]
        except Exception as e:
            push_event({"type": "error", "msg": f"scan_wifi error: {e}"})
            return []
    return _inline_wifi_scan()

def _ping_host(ip):
    """Ping a single host — flags differ between Windows and Linux."""
    if IS_WINDOWS:
        cmd = ["ping", "-n", "1", "-w", "1000", str(ip)]
    else:
        cmd = ["ping", "-c", "1", "-W", "1", str(ip)]
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return str(ip) if r.returncode == 0 else None

def _read_arp_cache():
    """Read ARP cache — works on both Windows and Linux."""
    arp_cache = {}
    try:
        out = subprocess.check_output(["arp", "-a"], text=True, stderr=subprocess.DEVNULL)
        if IS_WINDOWS:
            # Windows: 192.168.1.1    aa-bb-cc-dd-ee-ff    dynamic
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
            # Linux ip neigh: 192.168.1.1 dev eth0 lladdr aa:bb:cc:dd:ee:ff REACHABLE
            for line in out.splitlines():
                p = line.split()
                if "lladdr" in p and "FAILED" not in line and "INCOMPLETE" not in line:
                    arp_cache[p[0]] = p[p.index("lladdr") + 1]
    except Exception:
        pass
    return arp_cache

def _inline_wifi_scan():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80)); my_ip = s.getsockname()[0]; s.close()
        subnet = my_ip.rsplit(".", 1)[0] + ".0/24"
        net    = ipaddress.ip_network(subnet, strict=False)

        with ThreadPoolExecutor(max_workers=80) as ex:
            list(ex.map(_ping_host, net.hosts()))

        arp_cache = _read_arp_cache()

        devices = []
        for ip in sorted(arp_cache, key=lambda x: list(map(int, x.split(".")))):
            mac = arp_cache[ip].replace("-", ":").upper()
            try:
                hn = socket.gethostbyaddr(ip)[0]
            except Exception:
                hn = ""
            devices.append({
                "ip": ip, "mac": mac, "hostname": hn,
                "vendor": "", "type": "Unknown device", "me": ip == my_ip,
            })
        return devices
    except Exception:
        return []

# ── Sensor board (serial to dream_sensors.ino) — this app is its only owner ────
# Only one program can hold a COM port, so app.py owns the connection and
# scripts/dream.py goes through it: every line the board prints is re-broadcast
# on /events as {"type": "sensor", "line": ...}, and commands are written back
# via POST /api/sensor/command.
_alarm_state       = {"enabled": True}  # mirrors the board's default (alarmEnabled = true on boot)
_sensor_serial     = None
_sensor_serial_lock = threading.Lock()   # guards writes and the _sensor_serial handle

# What the dashboard's SENSORS panel shows: live status plus a rolling event log.
_sensor_status = {"connected": False, "present": False, "range_m": None, "radar_ok": True, "last_motion": None}
_sensor_log    = deque(maxlen=50)

def _sensor_snapshot():
    # A phone that stopped reporting (closed, or no longer her body) drops out after half a minute
    phone = _phone_sensors if time.time() - _phone_sensors.get("t", 0) < 30 else None
    return {**_sensor_status, "alarm_enabled": _alarm_state["enabled"], "phone": phone}

# The phone she's with (the Android app, while it's her body) lends her its sensors on top of her
# own board: someone near it or picking it up is company, its light meter tells her if the lights
# are on. Her board keeps working as before; the phone never says "nobody's here".
_phone_sensors: dict = {}
PHONE_PRESENCE_EVERY_S = 20    # a hand at the phone counts as company at most this often
PHONE_DARK_LUX = 5             # below this the room is dark
PHONE_LIGHT_LUX = 30           # back above this the lights are on

def _phone_reading(d: dict):
    prev = dict(_phone_sensors)
    now = time.time()
    reading = {"t": now, "ts": time.strftime("%H:%M:%S"), "label": str(d.get("label") or "a phone")[:40]}
    for key in ("lux", "battery"):
        if isinstance(d.get(key), (int, float)):
            reading[key] = round(float(d[key]), 1)
    for key in ("near", "moved", "charging"):
        if key in d:
            reading[key] = bool(d[key])
    reading["presence_ts"] = prev.get("presence_ts", 0)
    reading["dark"] = prev.get("dark", False)
    # Someone at the phone: a hand over it, or picking it up
    touched = (reading.get("near") and not prev.get("near")) or reading.get("moved")
    if touched and now - reading["presence_ts"] >= PHONE_PRESENCE_EVERY_S:
        reading["presence_ts"] = now
        _log_sensor("phone", f"Someone at {reading['label']}")
        _dream_on_sensor_line("PRESENT")
    # The lights, by the phone's light meter (with a gap between dark and light, so it doesn't flicker)
    lux = reading.get("lux")
    if lux is not None:
        if not reading["dark"] and lux < PHONE_DARK_LUX:
            reading["dark"] = True
            _log_sensor("phone", "The lights went out")
        elif reading["dark"] and lux > PHONE_LIGHT_LUX:
            reading["dark"] = False
            _log_sensor("phone", "The lights came on")
    _phone_sensors.clear()
    _phone_sensors.update(reading)
    push_event({"type": "sensor_status", **_sensor_snapshot()})

def _log_sensor(kind: str, text: str):
    entry = {"ts": time.strftime("%H:%M:%S"), "kind": kind, "text": text}
    _sensor_log.append(entry)
    push_event({"type": "sensor_log", **entry})

def _handle_sensor_line(line: str):
    """Updates status/log from one line the board printed, then tells the dashboard."""
    if line == "PRESENT":
        _sensor_status["present"] = True
        _log_sensor("presence", "Presence detected")
    elif line == "ABSENT":
        _sensor_status.update(present=False, range_m=None)
        _log_sensor("presence", "Presence lost")
    elif line.startswith("RANGE"):
        parts = line.split()
        if len(parts) >= 2:
            try:
                _sensor_status["range_m"] = float(parts[1])
            except ValueError:
                pass
    elif line == "MOTION":
        _sensor_status["last_motion"] = time.strftime("%H:%M:%S")
        _log_sensor("motion", "Motion detected — alarm triggered")
    elif line.startswith("ALARM_STATE "):
        _alarm_state["enabled"] = line.endswith("ON")
        push_event({"type": "alarm", "enabled": _alarm_state["enabled"]})
        _log_sensor("alarm", "Alarm enabled" if _alarm_state["enabled"] else "Alarm disabled")
    elif line.startswith("RGB_STATE "):
        _sensor_status["rgb"] = line[10:].strip()          # OFF / RAINBOW / a colour: her mind's sunset needs it
        if _sensor_status["rgb"] == "PONG":
            _sensor_status["pong"] = {"player": False, "you": 0, "dream": 0}
            _log_sensor("pong", "Pong on the lights")
        else:
            _sensor_status.pop("pong", None)
    elif line.startswith("PONG_"):
        _pong_line(line)
    elif line.startswith("RADAR_ERROR"):
        _sensor_status["radar_ok"] = False
        _log_sensor("error", "mmWave radar failed to start")
    _dream_on_sensor_line(line)
    push_event({"type": "sensor_status", **_sensor_snapshot()})

# ── Pong on her RGB shield (dream_sensors.ino) ────────────────────────────────
# The board plays the game; you steer the left paddle (keys on her pages, a gamepad: static/js/pong.js).
# While you're playing she trash-talks the points, worded by her LLM in her own foul mouth.
PONG_TALK_GAP_S = 6          # at most one remark this often (a win always gets one)
PONG_TALK_CHANCE = 0.7       # a point gets a remark this often
_pong_said = {"t": 0.0}
PONG_FALLBACK = {
    "DREAM": ["Ha! Get fucked.", "That's my point, you useless bastard.", "Too slow, dumbass.", "Fuck yes, mine again."],
    "YOU": ["Oh, fuck off, lucky shot.", "Shit. Fine. One point.", "Bloody hell, you actually hit it."],
    "WIN_DREAM": ["Game over, loser. I fucking own these lights.", "Five points, bitch. Who's the pong queen?"],
    "WIN_YOU": ["You beat me? Fuck. Rematch, right now.", "Bollocks. You win. Don't get cocky."],
}

def _pong_line(line: str):
    pong = _sensor_status.setdefault("pong", {"player": False, "you": 0, "dream": 0})
    parts = line.split()
    if parts[0] == "PONG_MODE":
        pong["player"] = len(parts) > 1 and parts[1] == "PLAYER"
        if pong["player"]:
            pong.update(you=0, dream=0)
        _log_sensor("pong", "You took the paddle" if pong["player"] else "She plays herself again")
    elif parts[0] == "PONG_POINT" and len(parts) >= 4:
        try:
            pong["you"], pong["dream"] = int(parts[2]), int(parts[3])
        except ValueError:
            return
        if pong["player"]:
            _pong_talk(parts[1], pong["you"], pong["dream"], won=False)
    elif parts[0] == "PONG_WIN" and len(parts) >= 2:
        _log_sensor("pong", f"{'DREAM' if parts[1] == 'DREAM' else 'You'} won {pong['you']}:{pong['dream']}")
        if pong["player"]:
            _pong_talk(parts[1], pong["you"], pong["dream"], won=True)

def _pong_talk(scorer: str, you: int, dream: int, won: bool):
    now = time.time()
    if _dream["sleeping"] or _dream["busy"]:
        return
    if not won and (now - _pong_said["t"] < PONG_TALK_GAP_S or random.random() > PONG_TALK_CHANCE):
        return
    _pong_said["t"] = now
    threading.Thread(target=_pong_say, args=(scorer, you, dream, won), daemon=True).start()

def _pong_say(scorer: str, you: int, dream: int, won: bool):
    mine = scorer == "DREAM"
    if won:
        what = f"You just won the game, {dream} to {you}" if mine else f"They just beat you at the game, {you} to {dream}"
    else:
        what = "You just scored" if mine else "They just scored on you"
    situation = (f"You're playing Pong against the person in the room, on the LED lights on your sensor board: "
                 f"they have the cyan paddle, you the pink one. {what}. The score is you {dream}, them {you}. "
                 "Say ONE short spoken line about it, max 15 words.")
    text = ""
    try:
        if mind_llm is not None:
            text = mind_llm.generate(f"System: {SYSTEM_PROMPT}\n\n{situation}\nYou:", num_predict=40,
                                     temperature=0.95, timeout=30) or ""
    except Exception:
        text = ""
    text = SPOKEN_JUNK.sub("", text.split("\n")[0]).strip().strip('"')
    if text.lower().startswith("dream:"):
        text = text[6:].strip()
    if not text:
        key = ("WIN_" if won else "") + ("DREAM" if mine else "YOU")
        text = random.choice(PONG_FALLBACK[key])
    _announce(text)

def _sensor_port():
    """Explicit ALARM_SERIAL_PORT if set, else whichever port answers "I am Dream"."""
    if ALARM_SERIAL_PORT:
        return ALARM_SERIAL_PORT
    from board_id import find_board
    port = find_board("dream", ALARM_SERIAL_BAUD)
    if not port:
        raise RuntimeError('no serial port answered "I am Dream"')
    return port

def sensor_watcher():
    """Keeps the board connected (reconnecting if it drops) and broadcasts every
    line it prints as a "sensor" event."""
    global _sensor_serial
    if not PYSERIAL_AVAILABLE:
        push_event({"type": "error", "msg": "pyserial not installed — sensor board disabled"})
        return

    warned = False
    while _state["running"]:
        via_proxy = False
        try:
            ser = _serial.Serial(_sensor_port(), ALARM_SERIAL_BAUD, timeout=1)
        except Exception as e:
            # not on her own PC: a DREAM proxy on another PC may have it (dream_proxy.py). She looks
            # about once a minute; with neither, nothing is plugged in.
            ser = dream_proxy_client.open_board()
            via_proxy = ser is not None
            if ser is None:
                if not warned:
                    push_event({"type": "error", "msg": f"Sensor board unreachable: {e} (and no DREAM proxy with one)"})
                    warned = True
                time.sleep(5)
                continue
        warned = False
        if not via_proxy:
            time.sleep(2)  # board resets when the port opens; let it finish booting
        with _sensor_serial_lock:
            _sensor_serial = ser
        print(f"[DREAM] Sensor board connected on {ser.port}")
        _sensor_status.update(connected=True, radar_ok=True)
        _log_sensor("system", f"Sensor board connected on {ser.port}")
        push_event({"type": "sensor_status", **_sensor_snapshot()})
        try:
            with ser:
                while _state["running"]:
                    line = ser.readline().decode(errors="ignore").strip()
                    if not line:
                        continue
                    _handle_sensor_line(line)
                    push_event({"type": "sensor", "line": line})
        except Exception as e:
            push_event({"type": "error", "msg": f"Sensor board disconnected: {e}"})
            time.sleep(2)
        finally:
            with _sensor_serial_lock:
                _sensor_serial = None
            _sensor_status.update(connected=False, present=False, range_m=None)
            _log_sensor("system", "Sensor board disconnected")
            push_event({"type": "sensor_status", **_sensor_snapshot()})

def send_sensor_command(cmd: str) -> bool:
    """Writes one line to dream_sensors.ino. Returns True once it's sent."""
    with _sensor_serial_lock:
        ser = _sensor_serial
        if ser is None or not ser.is_open:
            push_event({"type": "error", "msg": "Sensor board not connected"})
            return False
        try:
            ser.write((cmd + "\n").encode())
            ser.flush()
            return True
        except Exception as e:
            push_event({"type": "error", "msg": f"Sensor command failed: {e}"})
            return False

def send_alarm_command(enabled: bool) -> bool:
    """Sends ALARM ON/OFF to dream_sensors.ino. Returns True once it's confirmed sent."""
    if not send_sensor_command("ALARM ON" if enabled else "ALARM OFF"):
        return False
    _alarm_state["enabled"] = enabled
    push_event({"type": "alarm", "enabled": enabled})
    return True

# ── NORA (fleet robot) ──────────────────────────────────────────────────────────
_nora_state = {"reachable": False, "last_check": 0.0, "error": None}
_nora_lock  = threading.Lock()

_nora_addr = {"ip": None}   # NORA's address in the fleet list, last look (None = not listed)

def _nora_lookup():
    """Where NORA is: RIFT's /fleet, else the fleet list of whoever hosts the network (the WiFi
    ladder: DREAM, NINA, a controller...). Run by nora_watcher(), never inside a request: RIFT's
    /fleet can take up to ~8 s while it checks on NORA itself."""
    urls = [f"http://{RIFT_HOST}:{RIFT_PORT}/fleet"]
    host = FLEET_LADDER.registry_host()
    if host and host not in (RIFT_HOST, "localhost"):
        urls.append(f"http://{host}:{NORA_FLEET_PORT}/robots")
    for url in urls:
        try:
            robots = _req.get(url, timeout=12).json().get("robots", [])
        except Exception:
            continue
        ip = next((r.get("ip") for r in robots if r.get("name") == "NORA" and r.get("ip")), None)
        if ip:
            return ip
    return None

def _nora_host() -> str:
    return _nora_addr["ip"] or NORA_HOST

def _nora_url(path: str) -> str:
    return f"http://{_nora_host()}:{NORA_PORT}{path}"

def _safe_nora():
    with _nora_lock:
        return dict(_nora_state)

def check_nora_reachable():
    """Polls NORA's /sensors so the dashboard knows whether she's on the network."""
    try:
        r = _req.get(_nora_url("/sensors"), timeout=3)
        reachable = r.status_code == 200
        with _nora_lock:
            _nora_state.update(reachable=reachable, error=None, last_check=time.time(), host=_nora_host())
    except Exception as e:
        with _nora_lock:
            _nora_state.update(reachable=False, error=str(e), last_check=time.time(), host=_nora_host())
    push_event({"type": "nora", **_safe_nora()})

def send_nora_serial(cmd: str) -> bool:
    """Forwards a raw command to NORA's onboard Arduino via her /serial passthrough."""
    try:
        r = _req.get(_nora_url("/serial"), params={"cmd": cmd}, timeout=3)
        return r.status_code == 200
    except Exception as e:
        push_event({"type": "error", "msg": f"NORA serial command failed: {e}"})
        return False

def send_nora_message(text: str) -> bool:
    """Posts a text message to NORA's message board (she has no display/speaker of her own)."""
    try:
        r = _req.post(_nora_url("/message"), data={"text": text}, timeout=3)
        return r.status_code == 200
    except Exception as e:
        push_event({"type": "error", "msg": f"NORA message failed: {e}"})
        return False

def nora_watcher():
    while _state["running"]:
        ip = _nora_lookup()
        if ip != _nora_addr["ip"]:
            print(f"[DREAM] NORA is at {ip} (fleet list)" if ip else
                  f"[DREAM] NORA isn't in the fleet list; trying her own AP at {NORA_HOST}")
            _nora_addr["ip"] = ip
        check_nora_reachable()
        time.sleep(NORA_CHECK_INTERVAL)

# ── Video pools (web avatar) ───────────────────────────────────────────────────
# Same clips scripts/dream.py plays (videos/), grouped by filename prefix, plus the
# sleeping loop and the startup intro. Falls back to static/videos if videos/ is missing.
ROOT_VIDEOS_DIR = os.path.join(BASE_DIR, "videos")
VIDEO_POOL_PREFIXES = ("idle", "listening", "thinking", "talking", "flirtytalk")

def build_video_pools():
    pools = {s: [] for s in VIDEO_POOL_PREFIXES}
    pools["sleeping"] = []
    pools["intro"] = []
    if os.path.isdir(ROOT_VIDEOS_DIR):
        source, url_prefix = ROOT_VIDEOS_DIR, "/videos/"
    else:
        source, url_prefix = VIDEOS_DIR, "/static/videos/"
    if os.path.isdir(source):
        for f in sorted(os.listdir(source)):
            if not f.endswith(".mp4"):
                continue
            path = os.path.join(source, f)
            if f == "sleeping.mp4":
                pools["sleeping"].append(path)
            elif f.startswith("intro"):     # every intro*.mp4: the page picks one each start-up
                pools["intro"].append(path)
            else:
                for prefix in VIDEO_POOL_PREFIXES:
                    if f.startswith(prefix):
                        pools[prefix].append(path)
                        break
    pools = dream_addons.pools(pools)   # an add-on may play its own clips for some states
    out = {state: [_video_url(p, source, url_prefix) for p in clips] for state, clips in pools.items()}
    # Upright phone: videos/portrait/ holds a 720x1280 twin of each clip (scripts/make_portrait_videos.py).
    # The page swaps to the twin while it's taller than wide; a clip without one plays cropped.
    portrait_dir = os.path.join(source, "portrait")
    out["portrait"] = {}
    if os.path.isdir(portrait_dir):
        for clips in pools.values():
            for p in clips:
                twin = os.path.join(portrait_dir, os.path.basename(p))
                if os.path.dirname(os.path.abspath(p)) == os.path.abspath(source) and os.path.isfile(twin):
                    out["portrait"][_video_url(p, source, url_prefix)] = url_prefix + "portrait/" + os.path.basename(p)
    return out

def _video_url(path, source, url_prefix):
    if os.path.dirname(os.path.abspath(path)) == os.path.abspath(source):
        return url_prefix + os.path.basename(path)
    return dream_addons.url_for(path)

# ── DREAM behaviours (web version of scripts/dream.py) ─────────────────────────
# dream.py keeps these in its own threads; here they live on the server so every
# open page stays in sync: idle timers (flirt, then sleep), waking on presence or
# the wake words, the farewell when someone leaves, and the wake-up greeting.
FLIRT_IDLE_TIMEOUT = 600   # 10 minutes — flirt attention grab
SLEEP_IDLE_TIMEOUT = 900   # 15 minutes — fall asleep
NEAR_DISTANCE_M    = 1.0   # wake-up greeting bands (meters)
FAR_DISTANCE_M     = 3.0
WAKE_SECONDS       = 3     # length of each wake-word listening clip
RECORD_SECONDS     = 16    # longest a spoken command can be
STARTUP_TEXT       = "DREAM online. Say Hey DREAM to wake me."

WAKE_WORDS = ["hey dream", "hey, dream", "hi dream", "hi, dream", "okay dream", "ok dream", "dream"]
SLEEP_WAKE_WORDS = ["wake up", "wake up dream", "wake up, dream"]   # only heard while sleeping

ALARM_OFF_TRIGGERS = ["turn off the alarm", "disable the alarm", "disarm the alarm", "alarm off", "stop the alarm"]
ALARM_ON_TRIGGERS  = ["turn on the alarm", "enable the alarm", "arm the alarm", "alarm on"]
LIGHT_OFF_TRIGGERS = ["lights off", "turn off the lights", "turn the lights off", "lights out"]
LIGHT_RAINBOW_TRIGGERS = ["rainbow lights", "lights rainbow", "make the lights rainbow", "rainbow mode", "party lights"]
PONG_TRIGGERS = ["play pong", "lets play pong", "let's play pong", "start pong", "pong time"]
PONG_STOP_TRIGGERS = ["stop pong", "stop playing pong", "no more pong", "quit pong", "end pong"]
LIGHT_COLOR_NAMES = ["red", "green", "blue", "yellow", "orange", "purple", "pink", "cyan", "white"]

_dream = {
    "sleeping":      False,
    "busy":          False,  # a page is recording, thinking or speaking
    "last_wake_ts":  time.time(),
    "flirt_played":  False,
    "presence_seen": False,  # mmWave PRESENT currently active — for the ABSENT farewell edge
    "distance_m":    None,
    "last_user_ts":  time.time(),  # last time someone (not a robot) was with her
    "peer_until":    0.0,    # she's saying a line to another robot until then (peer_talk.py)
    "introduced":    False,  # her intro clip and "DREAM online" played this run: once, not per page
}

def touch_interaction():
    """Call whenever the user actually interacts — resets all idle timers."""
    _dream["last_wake_ts"] = time.time()
    _dream["flirt_played"] = False
    if time.time() > _dream["peer_until"]:   # a page busy playing her line to KIDA isn't you
        _dream["last_user_ts"] = time.time()

SLEEPER = dream_wake.Sleeper(lambda: MIND)   # tired, deep asleep: it can take a few calls

def enter_sleep():
    if not _dream["sleeping"]:
        _dream["sleeping"] = True
        SLEEPER.fell_asleep()
        push_event({"type": "sleep", "sleeping": True})

def exit_sleep():
    touch_interaction()
    if _dream["sleeping"]:
        _dream["sleeping"] = False
        push_event({"type": "sleep", "sleeping": False})

def wake_greeting() -> str:
    """The "Yes?" line, chosen by the mmWave sensor's last RANGE reading."""
    d = _dream["distance_m"]
    if d is None:
        return "Yes?"
    if d < NEAR_DISTANCE_M:
        return "Whoa, hi! Yes?"
    if d > FAR_DISTANCE_M:
        return "Yes? I hear you over there."
    return "Yes?"

def _audio_url_for(text):
    wav = speak_text(text)
    return f"/audio/{os.path.basename(wav)}" if wav else None

def _announce(text: str, event_type: str = "speak"):
    """Speak a line on every open page ("speak" plays it; "wake" plays it, then listens)."""
    push_event({"type": event_type, "text": text, "audio_url": _audio_url_for(text)})

def _match_light_color(lower: str):
    """Only matches a color when it's clearly about the lights, so ordinary
    chat ("I like the color blue") doesn't accidentally trigger the RGB board."""
    if not re.search(r"\blight(s)?\b|\bmake it\b|\bturn it\b", lower):
        return None
    for name in LIGHT_COLOR_NAMES:
        if re.search(rf"\b{name}\b", lower):
            return name
    return None

def _sensor_voice_command(lower: str):
    """Alarm / RGB-light voice commands. Returns the spoken reply, or None if
    this isn't one."""
    if any(t in lower for t in ALARM_OFF_TRIGGERS):
        return "Alarm disabled." if send_alarm_command(False) else "I can't reach the alarm board."
    if any(t in lower for t in ALARM_ON_TRIGGERS):
        return "Alarm enabled." if send_alarm_command(True) else "I can't reach the alarm board."
    if any(t in lower for t in PONG_STOP_TRIGGERS):
        return ("Fine, quitter. Pong's off." if send_sensor_command("PONG STOP") else "I can't reach the lights.")
    if any(t in lower for t in PONG_TRIGGERS):
        return (random.choice(["Pong's on. Arrow keys or your gamepad. Try not to suck.",
                               "Oh, you want your ass kicked? Pong's on. Up and down arrows.",
                               "Pong time, bitch. You're cyan, I'm pink."])
                if send_sensor_command("RGB PONG") else "I can't reach the lights.")
    if any(t in lower for t in LIGHT_OFF_TRIGGERS):
        return "Lights off." if send_sensor_command("RGB OFF") else "I can't reach the lights."
    if any(t in lower for t in LIGHT_RAINBOW_TRIGGERS):
        return "Rainbow mode." if send_sensor_command("RGB RAINBOW") else "I can't reach the lights."
    color = _match_light_color(lower)
    if color:
        return f"Lights {color}." if send_sensor_command(f"RGB {color.upper()}") else "I can't reach the lights."
    return None

def _dream_on_sensor_line(line: str):
    """Presence keeps DREAM awake and wakes her when asleep; leaving says goodbye."""
    if MIND:
        MIND.on_sensor(line)
    if line == "PRESENT":
        _dream["presence_seen"] = True
        if _dream["sleeping"]:   # someone came in: a nudge, like a call (InstantWake: wakes her)
            woke, said = SLEEPER.nudge()
            if woke:
                exit_sleep()
                threading.Thread(target=_announce, args=(said or wake_greeting(), "wake"), daemon=True).start()
            elif said:
                threading.Thread(target=_announce, args=(said, "stir"), daemon=True).start()
        else:
            touch_interaction()
    elif line == "ABSENT":
        if _dream["presence_seen"]:
            _dream["presence_seen"] = False
            if not _dream["sleeping"] and not _dream["busy"] and _state["value"] == "idle":
                threading.Thread(target=_announce, args=("Bye for now.",), daemon=True).start()
    elif line.startswith("RANGE"):
        parts = line.split()
        if len(parts) >= 2:
            try:
                _dream["distance_m"] = float(parts[1])
            except ValueError:
                return
            if not _dream["sleeping"]:
                touch_interaction()

def dream_watcher():
    """Idle timers: flirt clip at FLIRT_IDLE_TIMEOUT, sleep at SLEEP_IDLE_TIMEOUT."""
    while _state["running"]:
        time.sleep(5)
        if _dream["sleeping"]:
            continue
        if _state["value"] != "idle" or _dream["busy"]:
            touch_interaction()
            continue
        elapsed = time.time() - _dream["last_wake_ts"]
        if elapsed >= (MIND.adaptive_sleep_timeout(SLEEP_IDLE_TIMEOUT) if MIND else SLEEP_IDLE_TIMEOUT):
            enter_sleep()
        elif elapsed >= FLIRT_IDLE_TIMEOUT and not _dream["flirt_played"]:
            _dream["flirt_played"] = True
            pool = build_video_pools()["flirtytalk"]
            if pool:
                push_event({"type": "flirt", "clip": random.choice(pool)})

# ── Flask app ──────────────────────────────────────────────────────────────────
app = Flask(__name__)

# ── SSE broadcast ──────────────────────────────────────────────────────────────
_sse_clients: list[queue.Queue] = []
_sse_lock = threading.Lock()

def _broadcast(evt):
    data = "data: " + json.dumps(evt) + "\n\n"
    with _sse_lock:
        dead = []
        for q in _sse_clients:
            try: q.put_nowait(data)
            except: dead.append(q)
        for q in dead: _sse_clients.remove(q)

def _sse_dispatcher():
    while True:
        evt = _sse_queue.get()
        _broadcast(evt)

threading.Thread(target=_sse_dispatcher, daemon=True).start()

@app.route("/events")
def events():
    client_q = queue.Queue(maxsize=50)
    with _sse_lock:
        _sse_clients.append(client_q)

    def gen():
        yield "data: " + json.dumps({"type": "state", "state": _state["value"]}) + "\n\n"
        yield "data: " + json.dumps({"type": "sleep", "sleeping": _dream["sleeping"]}) + "\n\n"
        yield "data: " + json.dumps({"type": "nodes", "nodes": _safe_peers()}) + "\n\n"
        try:
            while True:
                try:
                    data = client_q.get(timeout=25)
                except queue.Empty:
                    yield "data: " + json.dumps({"type": "ping"}) + "\n\n"
                    continue
                yield data
        except GeneratorExit:
            with _sse_lock:
                if client_q in _sse_clients: _sse_clients.remove(client_q)

    return Response(stream_with_context(gen()),
                    content_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

# ── REST endpoints ─────────────────────────────────────────────────────────────
@app.route("/")
def index():
    if request.host.rsplit(":", 1)[-1] == str(PHONE_PORT):   # DREAM's own site: straight to her
        return render_template("dream.html", char_name=CHAR_NAME)
    return render_template("index.html", char_name=CHAR_NAME)

@app.route("/settings.html")
def settings_page():
    return render_template("settings.html", char_name=CHAR_NAME)

@app.route("/dreams.html")
def dreams_page():
    return render_template("dreams.html", char_name=CHAR_NAME)

@app.route("/dream.html")
def dream_page():
    return render_template("dream.html", char_name=CHAR_NAME)

@app.route("/api/videos")
def api_videos():
    return jsonify(build_video_pools())

@app.route("/videos/<path:name>")
def serve_video(name):
    return send_from_directory(ROOT_VIDEOS_DIR, name)

@app.route("/addon-videos/<token>/<name>")
def serve_addon_video(token, name):
    path = dream_addons.served_path(token)
    if not path or os.path.basename(path) != name or not os.path.isfile(path):
        return "", 404
    return send_file(path, mimetype="video/mp4", conditional=True)

@app.route("/api/dream/config")
def api_dream_config():
    return jsonify({
        "startup_text":   STARTUP_TEXT,
        "wake_seconds":   WAKE_SECONDS,
        "record_seconds": RECORD_SECONDS,
        "sleeping":       _dream["sleeping"],
        "show_thoughts":  bool(dream_cfg.get("ShowThoughts", False)),
    })

@app.route("/api/eyes/frame", methods=["POST"])
def api_eyes_frame():
    """A frame from one of her pages' cameras (static/js/dream.js). The last page opened with a camera
    is her eyes; when it closes she goes back to the proxy's webcam, or her own (dream_eyes.py)."""
    f = request.files.get("frame")
    if not f:
        return jsonify({"ok": False}), 400
    used = dream_eyes.page_frame(request.form.get("page", ""), int(request.form.get("started", "0") or 0), f.read())
    return jsonify({"ok": True, "eyes": used, **dream_eyes.status()})

@app.route("/api/body/beat", methods=["POST"])
def api_body_beat():
    """A page of hers checking in, every second. The newest open one is her body (it shows her, speaks
    and listens); the rest wait on standby, saying where she is (dream_eyes.py)."""
    d = request.get_json(silent=True) or {}
    return jsonify(dream_eyes.body_beat(d.get("page", ""), int(d.get("started") or 0), d.get("label") or "a page"))

@app.route("/api/body/claim", methods=["POST"])
def api_body_claim():
    """You're talking to this page: she's here now, and the other pages go still (dream_eyes.py).
    Not while she's answering on another one: then this page hears where she is."""
    d = request.get_json(silent=True) or {}
    page = d.get("page", "")
    if _dream["busy"] and not dream_eyes.is_body(page) and dream_eyes.status().get("body"):
        return jsonify({"active": False, "label": dream_eyes.body_label()})
    dream_eyes.claim(page, int(d.get("started") or 0), d.get("label") or "a page")
    return jsonify({"active": True})


@app.route("/api/dream/intro", methods=["POST"])
def api_dream_intro():
    """A page starting: should it play her intro and "DREAM online"? Only the first one this run."""
    first = not _dream["introduced"]
    _dream["introduced"] = True
    return jsonify({"first": first})

@app.route("/api/body/bye", methods=["POST"])
def api_body_bye():
    """A page closing (navigator.sendBeacon): the page before it is her body again at once."""
    raw = request.get_data(as_text=True)
    try:
        page = json.loads(raw).get("page", "")
    except (ValueError, AttributeError):
        page = raw
    dream_eyes.page_bye(page)
    return jsonify({"ok": True})

@app.route("/api/body/sensors", methods=["POST"])
def api_body_sensors():
    """The phone's sensors (the Android app, through her page). Only the page that is her body
    right now is listened to; the rest are on standby, like their mics and speakers."""
    d = request.get_json(silent=True) or {}
    if not dream_eyes.is_body(d.get("page", "")):
        return jsonify({"ok": True, "used": False})
    _phone_reading(d)
    return jsonify({"ok": True, "used": True})

@app.route("/api/eyes")
def api_eyes():
    return jsonify(dream_eyes.status())

@app.route("/api/dream/now", methods=["POST"])
def api_dream_now():
    """The page started a clip or a spoken line (or finished speaking): robots that mirror her
    (RITA) play the same clip from the same moment, and her voice (scripts/dream_mirror.py)."""
    d = request.get_json(silent=True) or {}
    dream_mirror.note(clip=d.get("clip"), loop=d.get("loop", True), speech=d.get("speech"), speech_done=bool(d.get("speech_done")))
    return jsonify({"ok": True})

@app.route("/api/dream/activity", methods=["POST"])
def api_dream_activity():
    """A page reports whether it's busy (recording/thinking/speaking) so the
    idle timers and the farewell don't fire in the middle of a conversation."""
    data = request.get_json(silent=True) or {}
    if data.get("user"):     # scripts/dream.py heard someone (it has its own mic, not this page's)
        _dream["peer_until"] = 0.0
        touch_interaction()
        return jsonify({"ok": True})
    busy = bool(data.get("busy"))
    _dream["busy"] = busy
    dream_eyes.engaged()     # talking on a page (or just finished): she stays on it a while (dream_eyes.py)
    if busy:
        touch_interaction()
    return jsonify({"busy": busy})

@app.route("/api/speak", methods=["POST"])
def api_speak():
    text = ((request.get_json(silent=True) or {}).get("text") or "").strip()
    if not text:
        return jsonify({"error": "missing 'text'"}), 400
    return jsonify({"text": text, "audio_url": _audio_url_for(text)})

@app.route("/api/wake", methods=["POST"])
def api_wake():
    """One short listening clip from a page. Checks it for the wake words the
    way scripts/dream.py's listen_for_wake_word() does: while sleeping only
    "wake up" counts; while awake, "hey dream" (or a wifi-scan phrase) does."""
    f = request.files.get("audio")
    if not f:
        return jsonify({"trigger": None})
    fd, raw = tempfile.mkstemp(suffix=".raw", dir=AUDIO_DIR)
    os.close(fd)
    wav = raw + ".wav"
    try:
        f.save(raw)
        if not _convert_to_wav(raw, wav) or not check_audio_levels(wav):
            return jsonify({"trigger": None})
        text = transcribe_file(wav).lower().strip()
    finally:
        for p in (raw, wav):
            if os.path.exists(p):
                os.unlink(p)
    if not text:
        return jsonify({"trigger": None})

    if _dream["sleeping"]:
        # "wake up" or her name: each call is a nudge. She may need a few (dream_wake.py)
        if any(w in text for w in SLEEP_WAKE_WORDS + WAKE_WORDS):
            woke, said = SLEEPER.nudge()
            if woke:
                exit_sleep()
                greeting = said or wake_greeting()
                return jsonify({"trigger": "wake", "text": greeting, "audio_url": _audio_url_for(greeting), "heard": text})
            if said:   # still asleep: a sleepy mumble
                return jsonify({"trigger": "stir", "text": said, "audio_url": _audio_url_for(said), "heard": text})
        return jsonify({"trigger": None, "heard": text})

    if any(w in text for w in WAKE_WORDS):
        touch_interaction()
        greeting = wake_greeting()
        return jsonify({"trigger": "wake", "text": greeting, "audio_url": _audio_url_for(greeting), "heard": text})
    if any(t in text for t in WIFI_TRIGGERS):
        touch_interaction()
        return jsonify({"trigger": "wifi", "heard": text})
    return jsonify({"trigger": None, "heard": text})

@app.route("/ping")
def ping_route():
    return f"{THIS_NAME} alive"

@app.route("/api/status")
def api_status():
    ollama_ok = False
    try:
        r = _req.get("http://localhost:11434/api/tags", timeout=2)
        ollama_ok = r.status_code == 200
    except Exception:
        pass
    return jsonify({
        "state":       _state["value"],
        "sleeping":    _dream["sleeping"],
        "talk_muted":  TALK.muted,
        "chat_off":    TALK.chat_off,
        "ollama":      ollama_ok,
        "piper":       os.path.exists(PIPER_BIN),
        "voice_model": VOICE_MODEL is not None,
        "sd":          SD_AVAILABLE,
        "platform":    "windows" if IS_WINDOWS else "linux",
        "mic_note":    "Microphone access requires HTTPS or localhost (browser security restriction)",
    })

@app.route("/api/nodes")
def api_nodes():
    return jsonify(_safe_peers())

@app.route("/api/dream/call", methods=["POST"])
def api_dream_call():
    """Someone on a video call with her from another PC (RIFT's DREAM window): their words (audio or
    {"text"}) go through her the way her own mic's do, and her answer is spoken on her own screen too,
    so it's one DREAM: RIFT hears and sees it through her mirror. Asleep, a call is a call: it may
    take a few (dream_wake.py), and she mumbles in between."""
    if _dream["sleeping"]:
        woke, said = SLEEPER.nudge()
        if woke:
            exit_sleep()
            greeting = said or wake_greeting()
            threading.Thread(target=_announce, args=(greeting, "speak"), daemon=True).start()
            return jsonify({"woke": True, "reply": greeting})
        if said:
            threading.Thread(target=_announce, args=(said, "stir"), daemon=True).start()
        return jsonify({"asleep": True, "reply": said or ""})
    acquired = _chat_lock.acquire(blocking=False)
    if not acquired:
        return jsonify({"error": "busy", "state": _state["value"]}), 429
    try:
        touch_interaction()
        if request.content_type and "multipart" not in request.content_type:
            data = request.get_json(silent=True) or {}
            data["voice"] = True       # a call: she answers out loud
        resp = _handle_chat()
    finally:
        _chat_lock.release()
    try:
        body = resp[0] if isinstance(resp, tuple) else resp
        d = body.get_json() or {}
        if d.get("reply"):
            push_event({"type": "speak", "text": d["reply"], "audio_url": d.get("audio_url")})   # her own screen says it
    except Exception:
        pass
    return resp

@app.route("/api/chat", methods=["POST"])
def api_chat():
    acquired = _chat_lock.acquire(blocking=False)
    if not acquired:
        return jsonify({"error": "busy", "state": _state["value"]}), 429
    try:
        return _handle_chat()
    finally:
        _chat_lock.release()

def _handle_chat():
    user_text  = ""
    voice_mode = False
    cues       = None   # how the user sounded, if they spoke

    if request.content_type and "multipart" in request.content_type:
        f = request.files.get("audio")
        if f:
            raw_path  = AUDIO_FILE + ".raw"
            f.save(raw_path)
            converted = _convert_to_wav(raw_path, AUDIO_FILE)
            if converted and check_audio_levels():
                set_state("listening")
                push_event({"type": "transcript", "role": "system", "text": "Transcribing…"})
                user_text  = transcribe_file(AUDIO_FILE)
                voice_mode = True
                if MIND and user_text:
                    try:
                        cues = mind_voice.analyze_wav(AUDIO_FILE)
                    except Exception:
                        cues = None
            elif not converted:
                push_event({"type": "error", "msg": "Audio conversion failed — is ffmpeg installed?"})
    else:
        data       = request.get_json(silent=True) or {}
        user_text  = data.get("text", "").strip()
        voice_mode = bool(data.get("voice", False))

    if not user_text:
        set_state("idle")
        return jsonify({"error": "no input", "state": "idle"}), 400

    if voice_mode:
        push_event({"type": "transcript", "role": "user", "text": user_text})

    exit_sleep()  # any real interaction wakes her and resets the idle timers
    if MIND:
        MIND.note_interaction()
    lower = user_text.lower()

    # The fleet first: "tell NORA to turn the lights off" isn't about her own lights, and
    # "why does KIDA's script exit" isn't goodbye. Only the final answer is spoken; TINA's
    # reasoning goes to the page as thoughts ("Show thoughts").
    # The weather, or a robot's temperature: AURA's (she and DREAM say it in Brainfuck first)
    if dream_aura.is_aura_question(user_text):
        set_state("thinking")
        _thought("That's one for AURA. I'll ask her in Brainfuck: wx?")
        aura = dream_aura.ask_aura(user_text, rift_url=dream_fleet.RIFT)
        if aura["bf"]:
            _thought(f"AURA beeped back: {aura['bf']}")
        push_event({"type": "transcript", "role": "assistant", "text": aura["text"]})
        set_state("idle")
        return _make_reply(aura["text"], voice_mode)

    set_state("thinking")
    fleet = dream_fleet.handle(user_text, on_thought=_thought)
    if fleet is not None:
        push_event({"type": "transcript", "role": "assistant", "text": fleet.say})
        return _make_reply(fleet.say, voice_mode, extra={"listen": fleet.awaiting})
    set_state("idle")

    # An add-on's request: she says its line, then the page plays its clip once.
    addon = dream_addons.request(user_text)
    if addon is not None:
        if addon["say"]:
            push_event({"type": "transcript", "role": "assistant", "text": addon["say"]})
        return _make_reply(addon["say"], voice_mode, extra={"clip": dream_addons.url_for(addon["video"])})

    if any(w in lower for w in ["goodbye", "exit", "quit", "bye", "shut down", "shutdown"]):
        reply = "Goodbye."
        push_event({"type": "transcript", "role": "assistant", "text": reply})
        set_state("idle")
        resp = _make_reply(reply, voice_mode)
        enter_sleep()  # dream.py exits here; the web version goes to sleep (pages wait until she's done speaking)
        return resp

    board_reply = _sensor_voice_command(lower)
    if board_reply:
        push_event({"type": "transcript", "role": "assistant", "text": board_reply})
        set_state("idle")
        return _make_reply(board_reply, voice_mode)

    if any(t in lower for t in WIFI_TRIGGERS):
        set_state("thinking")
        push_event({"type": "transcript", "role": "system", "text": "Scanning network…"})
        devices = run_wifi_scan()
        if not devices:
            reply = "Network scan failed or no devices found."
        else:
            lines = [f"Found {len(devices)} device(s) on the network."]
            for d in devices:
                tag = " ← this machine" if d.get("me") else ""
                lines.append(f"{d['ip']}  {d['type']}{' — ' + d['hostname'] if d['hostname'] else ''}{tag}")
            reply = "\n".join(lines)
        push_event({"type": "transcript", "role": "assistant", "text": reply})
        push_event({"type": "wifi", "devices": devices})
        set_state("idle")
        return _make_reply(reply, voice_mode, extra={"devices": devices})

    if any(t in lower for t in STATS_TRIGGERS):
        stats = get_system_stats()
        reply = build_stats_summary()
        push_event({"type": "transcript", "role": "assistant", "text": reply})
        push_event({"type": "stats", "data": stats})
        set_state("idle")
        return _make_reply(reply, voice_mode, extra={"stats": stats})

    # Her own boundaries, care and self-knowledge come before the language model.
    pre = MIND.pre_reply(user_text, cues) if MIND else None
    if pre is not None and pre.reply:
        push_event({"type": "transcript", "role": "assistant", "text": pre.reply})
        resp = _make_reply(pre.reply, voice_mode)
        MIND.post_reply(pre.reply)
        return resp

    for kind, text in extract_memories(user_text):
        remember(kind, text)

    reply = ask_llm(user_text, _history, context=pre.context if pre else "")
    if pre is not None and pre.preface:
        reply = f"{pre.preface} {reply}"
    _history.append({"role": "user",      "content": user_text})
    _history.append({"role": "assistant", "content": reply})
    if len(_history) > 12: del _history[:-12]
    push_event({"type": "transcript", "role": "assistant", "text": reply})

    resp = _make_reply(reply, voice_mode)
    if MIND:
        MIND.post_reply(reply)
    return resp

def _thought(text: str):
    """Something she thinks but doesn't say: shown on her page when "Show thoughts" is on."""
    print(f"[DREAM] (thought) {text[:300]}", flush=True)
    push_event({"type": "thought", "text": text})

def _make_reply(reply: str, voice_mode: bool, extra: dict | None = None):
    audio_url = None
    if voice_mode:
        wav_path = speak_text(reply)
        if wav_path:
            set_state("talking")
            audio_url = f"/audio/{os.path.basename(wav_path)}"
    set_state("idle")
    payload = {"reply": reply, "audio_url": audio_url, "state": "idle"}
    if extra:
        payload.update(extra)
    return jsonify(payload)

@app.route("/audio/<path:fname>")
def serve_audio(fname):
    safe = os.path.join(AUDIO_DIR, os.path.basename(fname))
    if not os.path.exists(safe):
        return "", 404
    return send_file(safe, mimetype="audio/wav")

@app.route("/api/memories")
def api_memories():
    lines = []
    if os.path.exists(MEMORIES_PATH):
        with open(MEMORIES_PATH, encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
    return jsonify({"memories": lines})

@app.route("/api/milestones")
def api_milestones():
    lines = []
    if os.path.exists(MILESTONES_PATH):
        with open(MILESTONES_PATH, encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
    return jsonify({"milestones": lines})

@app.route("/api/stats")
def api_stats():
    return jsonify(get_system_stats())

@app.route("/api/wifi")
def api_wifi():
    set_state("thinking")
    devices = run_wifi_scan()
    push_event({"type": "wifi", "devices": devices})
    set_state("idle")
    return jsonify({"devices": devices})

@app.route("/api/dream_image/<path:name>")
def api_dream_image(name):
    """A painted dream (made by dream_mind/dream_images.py while she sleeps)."""
    if MIND is None:
        return "", 404
    from dream_mind import store as _mind_store
    return send_from_directory(str(_mind_store.IMAGES_DIR), name)

@app.route("/api/dreams")
def api_dreams():
    """Every dream, newest first, with her pictures of it (painting, walk, vision,
    the re-imagined frames), and the night films (dreams_<time>.mp4)."""
    if MIND is None:
        return jsonify({"error": "inner life unavailable"}), 503
    from dream_mind import store as _mind_store
    images = _mind_store.IMAGES_DIR
    dreams = []
    for d in reversed(_mind_store.read_jsonl("dreams.jsonl")):
        item = {k: d.get(k) for k in ("ts", "text", "tone", "seeds", "image", "animation", "image_mode",
                                      "image_world", "vision", "shared")}
        for k in ("image", "animation", "vision"):        # only pictures that still exist
            if item[k] and not (images / item[k]).exists():
                item[k] = None
        folder = images / "frames" / d["frames"] if d.get("frames") else None
        item["frame_files"] = [f"frames/{d['frames']}/{p.name}" for p in sorted(folder.glob("vision_*.jpg"))] if folder and folder.is_dir() else []
        dreams.append(item)
    nights = []
    if images.is_dir():
        for p in sorted(images.glob("dreams_*.mp4"), reverse=True):
            stamp = p.stem[len("dreams_"):]
            try:
                ts = time.mktime(time.strptime(stamp, "%Y%m%d_%H%M%S"))
            except ValueError:
                ts = p.stat().st_mtime
            poster = next((v.name for v in sorted(images.glob(f"vision_{stamp[:8]}*.jpg"))), None)
            nights.append({"file": p.name, "ts": ts, "poster": poster})
    return jsonify({"dreams": dreams, "nights": nights})

@app.route("/api/mind")
def api_mind():
    if MIND is None:
        return jsonify({"error": "inner life unavailable"}), 503
    return jsonify(MIND.status())

@app.route("/api/sensors")
def api_sensors():
    return jsonify({"status": _sensor_snapshot(), "log": list(_sensor_log)})

@app.route("/api/alarm")
def api_alarm_get():
    return jsonify(_alarm_state)

@app.route("/api/alarm", methods=["POST"])
def api_alarm_set():
    data    = request.get_json(silent=True) or {}
    enabled = bool(data.get("enabled", True))
    if not send_alarm_command(enabled):
        return jsonify({"error": "alarm board unreachable", **_alarm_state}), 503
    return jsonify(_alarm_state)

# Commands scripts/dream.py (or anything else on this PC) may send to the board.
_SENSOR_COMMANDS = {"BUZZER", "ALARM ON", "ALARM OFF", "RGB OFF", "RGB RAINBOW", "PONG UP", "PONG DOWN", "PONG STOP"}

# ── Talking with KIDA-01 (peer_talk.py) ────────────────────────────────────────
# When RIFT pairs her with another robot that has a mind, they play rock paper
# scissors and the winner picks words or Brainfuck. Only while nobody's around:
# the mmWave says no one's here and hasn't for PEER_QUIET_SENSOR_S, or - with no
# working sensor - nobody has talked to her for PEER_QUIET_NO_SENSOR_S.
import peer_talk
import talk_switch   # her Brainfuck talking muted or not: /talkmute (RIFT's Fleet/talk_mute.py)
TALK = talk_switch.TalkSwitch(os.path.join(BASE_DIR, "talk_mute.json"))
TALK.register(app)

PEER_QUIET_SENSOR_S    = 5 * 60
PEER_QUIET_NO_SENSOR_S = 10 * 60
PEER_PERSONA = ("the companion who lives in the house: reflective and a little dreamy. You don't move; "
                "you watch the room through a camera, talk with the people who live here, and dream at night.")

def _peer_available():
    if _dream["sleeping"]:
        return False, "asleep"
    if _state["value"] != "idle" or (_dream["busy"] and time.time() > _dream["peer_until"]):
        return False, "busy"
    sensing = _sensor_status["connected"] and _sensor_status["radar_ok"]
    if sensing and (_dream["presence_seen"] or _sensor_status["present"]):
        return False, "someone's here"
    quiet = time.time() - _dream["last_user_ts"]
    if quiet < (PEER_QUIET_SENSOR_S if sensing else PEER_QUIET_NO_SENSOR_S):
        return False, f"someone was with me {int(quiet // 60)} min ago"
    return True, "alone" if sensing else "nobody's talked to me for a while (no presence sensor)"

def _peer_keep_awake(seconds):
    """Her own lines keep her awake, but don't count as someone being here."""
    _dream["peer_until"] = time.time() + seconds
    _dream["last_wake_ts"] = time.time()

PEER_LINE_TIMEOUT_S = 120   # longest she may take over one line (MuseTalk lip-sync renders first)
PEER_ACK_S          = 6     # whoever voices her says "on it" within this, or nobody will
_peer_lines = {}            # line id -> {"ack": Event, "done": Event}, set by POST /api/dream/peer_line

def _peer_speak(text):
    """Says her line exactly as she answers you: scripts/dream.py speaks it (Piper,
    MuseTalk lip-sync, talking clips), or the /dream page in the browser. Returns once
    it's been said, so KIDA answers when she has finished."""
    line_id = f"{time.time():.6f}"
    line = _peer_lines[line_id] = {"ack": threading.Event(), "done": threading.Event()}
    _peer_keep_awake(PEER_LINE_TIMEOUT_S)
    try:
        push_event({"type": "peer_line", "id": line_id, "text": text, "peer": (PEER.session or {}).get("peer"),
                    "audio_url": _audio_url_for(text)})
        if line["ack"].wait(PEER_ACK_S):
            line["done"].wait(PEER_LINE_TIMEOUT_S)
        else:
            print(f"[DREAM] Nobody voiced her line to {(PEER.session or {}).get('peer')} "
                  "(start scripts/dream.py or open /dream): " + text)
    finally:
        _peer_lines.pop(line_id, None)
        _peer_keep_awake(10)

@app.route("/api/dream/peer_line", methods=["POST"])
def api_dream_peer_line():
    """dream.py or the /dream page: {"id", "status": "speaking" | "done"} for a peer line."""
    data = request.get_json(silent=True) or {}
    line = _peer_lines.get(str(data.get("id")))
    if line:
        line["ack"].set()
        if data.get("status") == "done":
            line["done"].set()
    return jsonify({"ok": bool(line)})

def _peer_chirp(u):
    _peer_keep_awake(10)
    return send_sensor_command(f"TALK:{u}")

def _peer_generate(prompt, **kw):
    if mind_llm is not None:
        return mind_llm.generate(prompt, **kw)
    options = {"temperature": kw.get("temperature", 0.7), "num_predict": kw.get("num_predict", 70)}
    if kw.get("stop"):
        options["stop"] = kw["stop"]
    r = _req.post(OLLAMA_URL, json={"model": MODEL, "prompt": prompt, "stream": False,
                                    "options": dream_device.ollama_options(**options)},
                  timeout=kw.get("timeout", 90))
    return r.json().get("response", "")

def _peer_thought(text, kind):
    if MIND is not None:
        from dream_mind.reflection import add_thought
        add_thought(text, kind)

PEER = peer_talk.PeerTalk(THIS_NAME, PEER_PERSONA, MIND, _peer_generate, _peer_thought,
                          _peer_speak, _peer_chirp, _peer_available, muted=lambda: TALK.muted,
                          chat_off=lambda: TALK.chat_off)
peer_talk.register_routes(app, PEER)

@app.route("/chirp")
def chirp():
    """RIFT's fleet conversations: /chirp?u=<0-16> says that utterance (a
    Brainfuck phrase, see dream_sensors/talk_bf.h) on the sensor board's
    buzzer, in DREAM's deep voice. The board stays quiet during an alarm."""
    try:
        u = int(request.args.get("u", ""))
    except ValueError:
        u = -1
    if not 0 <= u <= 16:   # 0-13 the phrasebook, 14-16 rock / paper / scissors
        return jsonify({"ok": False, "error": "use /chirp?u=0-16"}), 400
    if TALK.chat_off:       # her chat switch is off (/talkmute): RIFT leaves her out
        return TALK.refuse()
    if _dream["sleeping"]:  # the fleet's chatter doesn't wake her: RIFT leaves her be for a while
        return jsonify({"ok": False, "reason": "asleep"}), 409
    if TALK.muted:          # her sound switch is off: said, not beeped
        return TALK.silent()
    return jsonify({"ok": send_sensor_command(f"TALK:{u}")})


@app.route("/api/sensor/command", methods=["POST"])
def api_sensor_command():
    data = request.get_json(silent=True) or {}
    cmd  = " ".join(str(data.get("cmd", "")).split())  # one line, no stray newlines
    upper = cmd.upper()
    if upper not in _SENSOR_COMMANDS and not upper.startswith("RGB "):
        return jsonify({"error": "unknown sensor command"}), 400
    if upper in ("ALARM ON", "ALARM OFF"):
        ok = send_alarm_command(upper == "ALARM ON")
    else:
        ok = send_sensor_command(cmd)
    if not ok:
        return jsonify({"error": "sensor board unreachable"}), 503
    return jsonify({"status": "sent", "cmd": cmd})

@app.route("/api/nora")
def api_nora():
    return jsonify(_safe_nora())

@app.route("/api/nora/check", methods=["POST"])
def api_nora_check():
    threading.Thread(target=check_nora_reachable, daemon=True).start()
    return jsonify({"status": "checking"})

@app.route("/api/nora/serial", methods=["POST"])
def api_nora_serial():
    data = request.get_json(silent=True) or {}
    cmd  = data.get("cmd", "").strip()
    if not cmd:
        return jsonify({"error": "missing 'cmd'"}), 400
    if not send_nora_serial(cmd):
        return jsonify({"error": "NORA unreachable"}), 503
    return jsonify({"status": "sent", "cmd": cmd})

@app.route("/api/nora/message", methods=["POST"])
def api_nora_message():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "missing 'text'"}), 400
    if not send_nora_message(text):
        return jsonify({"error": "NORA unreachable"}), 503
    return jsonify({"status": "sent", "text": text})

@app.route("/api/nora/mode")
def api_nora_mode_get():
    with _fleet_mode_lock:
        return jsonify({"mode": _fleet_transport_mode, "bt_port": _fleet_bt_port})

@app.route("/api/nora/mode", methods=["POST"])
def api_nora_mode_set():
    global _fleet_transport_mode, _fleet_bt_port, _bt_fleet_link
    data = request.get_json(silent=True) or {}
    mode = (data.get("mode") or "").strip().lower()
    if mode not in ("wifi", "bluetooth"):
        return jsonify({"error": "mode must be 'wifi' or 'bluetooth'"}), 400

    bt_port = (data.get("bt_port") or "").strip() or None
    if mode == "bluetooth" and not bt_port:
        return jsonify({"error": "bt_port is required for Bluetooth mode"}), 400

    with _fleet_mode_lock:
        if _bt_fleet_link is not None:
            _bt_fleet_link.close()
            _bt_fleet_link = None
        _fleet_transport_mode = mode
        _fleet_bt_port = bt_port
        return jsonify({"mode": _fleet_transport_mode, "bt_port": _fleet_bt_port})

# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"[DREAM] Platform : {'Windows' if IS_WINDOWS else 'Linux'}")
    print(f"[DREAM] My IP    : {MY_IP}")
    print(f"[DREAM] Port     : {THIS_PORT}")
    print(f"[DREAM] Piper    : {PIPER_BIN}")
    print(f"[DREAM] Piper SR : {PIPER_SR} Hz")
    print(f"[DREAM] scan_wifi: {'scripts/scan_wifi.py loaded' if SCAN_WIFI_AVAILABLE else 'NOT FOUND — using inline fallback'}")
    print(f"[DREAM] DREAM static IP: {dream_cfg.get('StaticIP', 'not set')}")

    _zc_instance, _zc_info = _start_zeroconf()
    print(f"[DREAM] Zeroconf registered as {THIS_NAME} on port {THIS_PORT}")

    threading.Thread(target=sensor_watcher, daemon=True).start()
    threading.Thread(target=dream_watcher, daemon=True).start()
    if MIND:
        if MIND.start(host={
            # she speaks through the same "speak" event the sensors use, so every open page hears her
            "speak": lambda text: threading.Thread(target=_announce, args=(text, "speak"), daemon=True).start() or True,
            "sleep": enter_sleep,
            "sensor": send_sensor_command,
            "lights": lambda: _sensor_status.get("rgb"),   # None until the board has said: she leaves them be
            "state": lambda: {"sleeping": _dream["sleeping"], "state": _state["value"],
                              "present": _dream["presence_seen"] or _sensor_status["present"]},
        }):
            print("[DREAM] Inner life started (mood, needs, memory, dreams)")
        else:
            print("[DREAM] Another DREAM already runs the inner life - this one stays passive")
    threading.Thread(target=nora_watcher, daemon=True).start()
    FLEET_LADDER.start()
    threading.Thread(target=rift_heartbeat, daemon=True).start()
    print(f"[DREAM] Announcing to RIFT at {RIFT_HOST}:{RIFT_PORT} every {RIFT_HEARTBEAT_SECS}s")

    dream_eyes.start()   # the proxy's webcam, when no page of hers is her eyes
    dream_mirror.start_server(MIRROR_PORT, lambda: (_state["value"], _dream["sleeping"]), AUDIO_DIR, ROOT_VIDEOS_DIR if os.path.isdir(ROOT_VIDEOS_DIR) else VIDEOS_DIR)
    https_ok = ensure_self_signed_cert()
    run_kwargs = {"host": "0.0.0.0", "port": THIS_PORT, "debug": False, "threaded": True}
    # DREAM's own site on PHONE_PORT (HTTPS when we have a certificate: a
    # phone only gives the page the microphone over a secure connection).
    phone_kwargs = {"host": "0.0.0.0", "port": PHONE_PORT, "debug": False, "threaded": True, "use_reloader": False}
    if https_ok:
        phone_kwargs["ssl_context"] = (CERT_PATH, KEY_PATH)
    threading.Thread(target=lambda: app.run(**phone_kwargs), daemon=True).start()
    scheme = "https" if https_ok else "http"
    print(f"[DREAM] DREAM on your phone: {scheme}://{MY_IP}:{PHONE_PORT}")
    if https_ok:
        # The Android app asks once whether to trust this certificate: the same fingerprint means it's her.
        try:
            from cryptography import x509
            from cryptography.hazmat.primitives import hashes
            fp = x509.load_pem_x509_certificate(open(CERT_PATH, "rb").read()).fingerprint(hashes.SHA256())
            print(f"[DREAM] Certificate SHA-256 (the app shows it): {fp.hex(':').upper()}")
        except Exception:
            pass
    if https_ok:
        run_kwargs["ssl_context"] = (CERT_PATH, KEY_PATH)
        print(f"[DREAM] HTTPS enabled — dashboard on https://{MY_IP}:{THIS_PORT}")
        print("[DREAM] (accept the one-time self-signed certificate warning)")
        threading.Thread(
            target=lambda: app.run(host="127.0.0.1", port=LOCAL_HTTP_PORT, debug=False, threaded=True, use_reloader=False),
            daemon=True,
        ).start()
        print(f"[DREAM] On this PC, no warning: http://localhost:{LOCAL_HTTP_PORT}/dream.html")
    else:
        print(f"[DREAM] HTTPS unavailable — mic access on /dream.html will only work from localhost")

    try:
        app.run(**run_kwargs)
    finally:
        if _zc_instance and _zc_info:
            _zc_instance.unregister_service(_zc_info)
            _zc_instance.close()
            print("[DREAM] Zeroconf unregistered.")