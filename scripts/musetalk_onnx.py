"""
MuseTalk's three networks on any GPU: ONNX Runtime with DirectML (NVIDIA, AMD, Intel on Windows),
CUDA, ROCm/MIGraphX, or the CPU - whichever this ONNX Runtime has, best first.

Lip-sync per spoken line runs three networks; everything else (face detection, face parsing, the
avatar's cached latents, blending) is done once per avatar or is plain OpenCV:
    whisper_encoder.onnx   mel [1, 80, 3000]            -> all 5 hidden states [1, 1500, 5, 384]
    unet.onnx              latents [B, 8, 32, 32], audio [B, 50, 384] (positional encoding inside)
                                                         -> mouth latents [B, 4, 32, 32]
    vae_decoder.onnx       latents [B, 4, 32, 32] (1/scaling inside) -> image [B, 3, 256, 256] in [-1, 1]
All FP16, as DREAM runs them in PyTorch.

    python scripts/musetalk_onnx.py --export      make models/musetalk_onnx/ from models/musetalkV15 (needs CUDA PyTorch)
    python scripts/musetalk_onnx.py --reference   PyTorch's answers for fixed inputs, and its time (needs CUDA)
    python scripts/musetalk_onnx.py --check       ONNX Runtime against them, and its time (no PyTorch needed)
"""

import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "models", "musetalk_onnx")
# MuseTalk v1.5: what dream.py's lip-sync runs
UNET_CONFIG = os.path.join(ROOT, "models", "musetalkV15", "musetalk.json")
UNET_WEIGHTS = os.path.join(ROOT, "models", "musetalkV15", "unet.pth")
WHISPER_DIR = os.path.join(ROOT, "models", "whisper")
VAE_DIR = os.path.join(ROOT, "models", "sd-vae")
FILES = ("whisper_encoder.onnx", "unet.onnx", "vae_decoder.onnx")

# best first; ONNX Runtime keeps the ones this build has
PROVIDERS = ["DmlExecutionProvider", "CUDAExecutionProvider", "MIGraphXExecutionProvider",
             "ROCMExecutionProvider", "CPUExecutionProvider"]


GPU_PROVIDERS = ("DmlExecutionProvider", "CUDAExecutionProvider", "MIGraphXExecutionProvider", "ROCMExecutionProvider")


def available():
    return all(os.path.isfile(os.path.join(OUT, f)) for f in FILES)


def gpu_provider():
    """The GPU this ONNX Runtime can use ("" when only the CPU)."""
    try:
        import onnxruntime as ort
    except ImportError:
        return ""
    return next((p for p in GPU_PROVIDERS if p in ort.get_available_providers()), "")


class MuseTalkOnnx:
    """The three networks, loaded once. .provider says where they run."""

    def __init__(self, folder=OUT, cpu=False):
        import onnxruntime as ort
        have = ort.get_available_providers()
        wanted = ["CPUExecutionProvider"] if cpu else [p for p in PROVIDERS if p in have]
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # DirectML wants these two (and no memory pattern) - as Mimic and Changeling set them
        if "DmlExecutionProvider" in wanted:
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        def session(name):
            return ort.InferenceSession(os.path.join(folder, name), so, providers=wanted)

        self.whisper = session(FILES[0])
        self.unet = session(FILES[1])
        self.vae = session(FILES[2])
        self.provider = self.unet.get_providers()[0]

    def audio_features(self, mel):
        """mel [1, 80, 3000] (float) -> [1, 1500, 5, 384] float16, like whisper.encoder(...).hidden_states stacked."""
        return self.whisper.run(None, {"mel": mel.astype(np.float16)})[0]

    def mouth(self, latents, audio):
        """latents [B, 8, 32, 32], audio [B, 50, 384] -> [B, 4, 32, 32]."""
        return self.unet.run(None, {"latents": latents.astype(np.float16), "audio": audio.astype(np.float16)})[0]

    def frames(self, latents, audio):
        """A batch straight through: latents [B, 8, 32, 32], audio [B, 50, 384] -> uint8 BGR faces [B, 256, 256, 3]."""
        return self.decode(self.mouth(latents, audio))

    def decode(self, latents):
        """[B, 4, 32, 32] -> uint8 frames [B, 256, 256, 3] in BGR, like VAE.decode_latents."""
        image = self.vae.run(None, {"latents": latents.astype(np.float16)})[0].astype(np.float32)
        image = np.clip(image / 2 + 0.5, 0, 1).transpose(0, 2, 3, 1)
        return (image * 255).round().astype(np.uint8)[..., ::-1]


class WhisperShim:
    """Stands in for transformers' WhisperModel in MuseTalk's AudioProcessor.get_whisper_chunk: .encoder(mel,
    output_hidden_states=True).hidden_states, from whisper_encoder.onnx."""

    def __init__(self, onnx_model):
        self._m = onnx_model
        self.encoder = self._encode

    def _encode(self, mel, output_hidden_states=True, **_):
        import torch
        out = self._m.audio_features(mel.detach().float().cpu().numpy())           # [1, 1500, 5, 384]
        states = tuple(torch.from_numpy(out[:, :, i, :].astype(np.float32)) for i in range(out.shape[2]))
        return type("Out", (), {"hidden_states": states})()


# ---------------------------------------------------------------- export (PyTorch side)
def _torch_models(device):
    import json
    import torch
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import WhisperModel
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from musetalk.models.unet import PositionalEncoding

    with open(UNET_CONFIG, encoding="utf-8") as f:
        unet = UNet2DConditionModel(**json.load(f))
    unet.load_state_dict(torch.load(UNET_WEIGHTS, map_location="cpu"))
    unet = unet.half().to(device).eval()
    vae = AutoencoderKL.from_pretrained(VAE_DIR).half().to(device).eval()
    whisper = WhisperModel.from_pretrained(WHISPER_DIR).half().to(device).eval()
    pe = PositionalEncoding(d_model=384).half().to(device)
    for m in (whisper, unet, vae, pe):
        m.requires_grad_(False)   # inference only (tracing for ONNX refuses weights that want gradients)
    return whisper, unet, vae, pe


def _wrappers(whisper, unet, vae, pe):
    import torch

    class WhisperEnc(torch.nn.Module):
        def forward(self, mel):
            return torch.stack(whisper.encoder(mel, output_hidden_states=True).hidden_states, dim=2)

    class Unet(torch.nn.Module):
        def forward(self, latents, audio):
            t = torch.zeros(1, dtype=torch.long, device=latents.device)
            return unet(latents, t, encoder_hidden_states=pe(audio)).sample

    class VaeDec(torch.nn.Module):
        def forward(self, latents):
            return vae.decode(latents / vae.config.scaling_factor).sample

    return WhisperEnc().eval(), Unet().eval(), VaeDec().eval()


def export():
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("FP16 export wants a CUDA GPU (PyTorch has no FP16 convolutions on the CPU)")
        return 1
    os.makedirs(OUT, exist_ok=True)
    w, u, v = _wrappers(*_torch_models(device))
    h = torch.float16
    with torch.no_grad():
        jobs = [
            (w, (torch.randn(1, 80, 3000, dtype=h, device=device),), ["mel"], {}, FILES[0]),
            (u, (torch.randn(2, 8, 32, 32, dtype=h, device=device), torch.randn(2, 50, 384, dtype=h, device=device)),
             ["latents", "audio"], {"latents": {0: "batch"}, "audio": {0: "batch"}, "out": {0: "batch"}}, FILES[1]),
            (v, (torch.randn(2, 4, 32, 32, dtype=h, device=device),), ["latents"],
             {"latents": {0: "batch"}, "out": {0: "batch"}}, FILES[2]),
        ]
        for model, args, names, dyn, name in jobs:
            t = time.time()
            torch.onnx.export(model, args, os.path.join(OUT, name), input_names=names, output_names=["out"],
                              dynamic_axes=dyn or None, opset_version=17, do_constant_folding=True)
            print(f"  {name}: {os.path.getsize(os.path.join(OUT, name)) / 2**20:.0f} MB ({time.time() - t:.0f} s)")
    pack(os.path.join(OUT, FILES[1]))
    return 0


def pack(path):
    """The exporter writes a big model's weights as hundreds of loose files beside it: put them back in one."""
    import onnx
    folder = os.path.dirname(path)
    loose = [f for f in os.listdir(folder) if f.startswith(("_Constant", "Constant_", "onnx__"))]
    if not loose:
        return
    model = onnx.load(path)
    os.remove(path)
    onnx.save_model(model, path)   # fits in one file (FP16 UNet: 1.6 GB)
    for f in loose:
        os.remove(os.path.join(folder, f))


REF = os.path.join(OUT, "check_reference.npz")


def reference(batch=8, runs=5):
    """PyTorch's answers (and time) for fixed inputs, saved for --check (which needs no PyTorch)."""
    import torch
    rng = np.random.default_rng(0)
    mel = rng.standard_normal((1, 80, 3000)).astype(np.float16)
    lat = rng.standard_normal((batch, 8, 32, 32)).astype(np.float16)
    aud = rng.standard_normal((batch, 50, 384)).astype(np.float16)
    w, u, v = _wrappers(*_torch_models("cuda"))
    with torch.no_grad():
        a = w(torch.from_numpy(mel).cuda()).float().cpu().numpy()
        m = u(torch.from_numpy(lat).cuda(), torch.from_numpy(aud).cuda())
        i = v(m).float().cpu().numpy()
        m = m.float().cpu().numpy()

        def once():
            torch.cuda.synchronize(); t = time.time()
            v(u(torch.from_numpy(lat).cuda(), torch.from_numpy(aud).cuda()))
            torch.cuda.synchronize(); return time.time() - t
        once()
        tt = min(once() for _ in range(runs))
    np.savez(REF, mel=mel, lat=lat, aud=aud, a=a, m=m, i=i, t=tt)
    print(f"PyTorch CUDA: {batch} frames (UNet + VAE) in {tt * 1000:.0f} ms; saved {REF}")
    return 0


def check(runs=5, cpu=False):
    """ONNX Runtime against PyTorch's saved answers: how far apart, and how fast."""
    r = np.load(REF)
    m = MuseTalkOnnx(cpu=cpu)
    a = m.audio_features(r["mel"]).astype(np.float32)
    mo = m.mouth(r["lat"], r["aud"]).astype(np.float32)
    im = m.vae.run(None, {"latents": r["m"].astype(np.float16)})[0].astype(np.float32)

    def once():
        t = time.time(); m.decode(m.mouth(r["lat"], r["aud"])); return time.time() - t
    once()
    ot = min(once() for _ in range(runs))
    batch = r["lat"].shape[0]
    print(f"ONNX Runtime on {m.provider}")
    for name, x, ref in (("audio features", a, r["a"]), ("mouth latents", mo, r["m"]), ("face image", im, r["i"])):
        print(f"  {name:15} max diff {np.abs(x - ref).max():.4f}   mean {np.abs(x - ref).mean():.5f}   (values up to {np.abs(ref).max():.2f})")
    print(f"  {batch} frames (UNet + VAE): PyTorch CUDA {float(r['t']) * 1000:.0f} ms, ONNX {ot * 1000:.0f} ms "
          f"= {batch / ot:.0f} frames/s")
    return 0


if __name__ == "__main__":
    if "--export" in sys.argv:
        sys.exit(export())
    if "--reference" in sys.argv:
        sys.exit(reference())
    if "--check" in sys.argv:
        sys.exit(check(cpu="--cpu" in sys.argv))
    print(__doc__)
