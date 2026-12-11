"""Compatibility metadata and download URLs for Roformer models missing from audio-separator 0.18."""

import os

CUSTOM_ROFORMER_MODELS = {
    "Roformer Model: MelBand Roformer | Vocals by becruily": {
        "mel_band_roformer_vocals_becruily.ckpt": "config_mel_band_roformer_vocals_becruily.yaml",
    },
    "Roformer Model: MelBand Roformer | Instrumental by becruily": {
        "mel_band_roformer_instrumental_becruily.ckpt": "config_mel_band_roformer_instrumental_becruily.yaml",
    },
    "Roformer Model: Mel-Roformer-Karaoke-Aufr33-Viperx": {
        "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt": "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml",
    },
    "Roformer Model: MelBand Roformer | De-Reverb by anvuew": {
        "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt": "dereverb_mel_band_roformer_anvuew.yaml",
    },
    "Roformer Model: MelBand Roformer | Vocals by Kimberley Jensen": {
        "vocals_mel_band_roformer.ckpt": "vocals_mel_band_roformer.yaml",
    },
    "Roformer Model: MelBand Roformer | Karaoke by Gabox": {
        "mel_band_roformer_karaoke_gabox.ckpt": "config_mel_band_roformer_karaoke_gabox.yaml",
    },
    "Roformer Model: BS-Roformer-De-Reverb": {
        "deverb_bs_roformer_8_384dim_10depth.ckpt": "deverb_bs_roformer_8_384dim_10depth_config.yaml",
    },
    "Roformer Model: BS-Roformer-Revive3e by Unwa": {
        "bs_roformer_revive3e.ckpt": "bs_roformer_revive_config.yaml",
    },
    "Roformer Model: MelBand Roformer Big Beta 6X by Unwa": {
        "big_beta6x.ckpt": "big_beta6x.yaml",
    },
    "Roformer Model: MelBand Roformer Karaoke by Becruily": {
        "mel_band_roformer_karaoke_becruily.ckpt": "config_karaoke_becruily.yaml",
    },
}

CUSTOM_ROFORMER_DOWNLOAD_URLS = {
    "vocals_mel_band_roformer.ckpt": "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/vocals_mel_band_roformer.ckpt",
    "vocals_mel_band_roformer.yaml": "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/vocals_mel_band_roformer.yaml",
    "mel_band_roformer_karaoke_gabox.ckpt": "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/mel_band_roformer_karaoke_gabox.ckpt",
    "config_mel_band_roformer_karaoke_gabox.yaml": "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/config_mel_band_roformer_karaoke_gabox.yaml",
    "deverb_bs_roformer_8_384dim_10depth.ckpt": "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/deverb_bs_roformer_8_384dim_10depth.ckpt",
    "deverb_bs_roformer_8_384dim_10depth_config.yaml": "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/deverb_bs_roformer_8_384dim_10depth_config.yaml",
    "bs_roformer_revive3e.ckpt": "https://huggingface.co/pcunwa/BS-Roformer-Revive/resolve/main/bs_roformer_revive3e.ckpt",
    "bs_roformer_revive_config.yaml": "https://huggingface.co/pcunwa/BS-Roformer-Revive/resolve/main/config.yaml",
    "big_beta6x.ckpt": "https://huggingface.co/pcunwa/Mel-Band-Roformer-big/resolve/main/big_beta6x.ckpt",
    "big_beta6x.yaml": "https://huggingface.co/pcunwa/Mel-Band-Roformer-big/resolve/main/big_beta6x.yaml",
    "mel_band_roformer_karaoke_becruily.ckpt": "https://huggingface.co/becruily/mel-band-roformer-karaoke/resolve/main/mel_band_roformer_karaoke_becruily.ckpt",
    "config_karaoke_becruily.yaml": "https://huggingface.co/becruily/mel-band-roformer-karaoke/resolve/main/config_karaoke_becruily.yaml",
}

CUSTOM_CONFIG_TO_CHECKPOINT = {
    config: checkpoint
    for model_files in CUSTOM_ROFORMER_MODELS.values()
    for checkpoint, config in model_files.items()
}


def _atomic_verified_download(url: str, output_path: str):
    """
    Downloads url into output_path via a .part temp file and verifies Content-Length
    when available so interrupted downloads never leave broken partial checkpoints.
    """
    import requests

    expected_len = None
    try:
        h = requests.head(url, allow_redirects=True, timeout=15)
        if h.ok and h.headers.get("Content-Length"):
            expected_len = int(h.headers["Content-Length"])
    except Exception:
        expected_len = None

    if os.path.exists(output_path):
        cur_sz = os.path.getsize(output_path)
        if expected_len is not None and cur_sz != expected_len:
            print(f"[Model İndirici] Yarım/bozuk dosya tespit edildi ({os.path.basename(output_path)}: {cur_sz}/{expected_len} B), yeniden indiriliyor...")
            try:
                os.remove(output_path)
            except Exception:
                pass
        elif cur_sz > 1024:
            return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    part_path = output_path + ".part"
    with requests.get(url, stream=True, allow_redirects=True, timeout=(20, 120)) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length") or expected_len or 0)
        downloaded = 0
        last_pct = -10
        with open(part_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int((downloaded / total) * 100)
                        if pct >= last_pct + 15:
                            last_pct = pct
                            print(f"   -> İndiriliyor {os.path.basename(output_path)}: %{pct} ({downloaded / (1024*1024):.0f}/{total / (1024*1024):.0f} MB)")
        if total > 0 and downloaded != total:
            try:
                os.remove(part_path)
            except Exception:
                pass
            raise RuntimeError(f"İndirme eksik tamamlandı: {downloaded}/{total} bayt")
    os.replace(part_path, output_path)


def patch_model_catalog(Separator):
    """Add current public Roformer models to older audio-separator registries."""
    if not getattr(Separator, "_ripleytia_roformer_catalog_patched", False):
        original_list_supported_model_files = Separator.list_supported_model_files

        def list_supported_model_files(self):
            model_files = original_list_supported_model_files(self)
            mdxc_models = model_files.setdefault("MDXC", {})
            for friendly_name, model_files_by_name in CUSTOM_ROFORMER_MODELS.items():
                mdxc_models.setdefault(friendly_name, dict(model_files_by_name))
            return model_files

        Separator.list_supported_model_files = list_supported_model_files
        Separator._ripleytia_roformer_catalog_patched = True

    if not getattr(Separator, "_ripleytia_roformer_downloads_patched", False):
        original_download_model_files = Separator.download_model_files

        def download_model_files(self, model_filename):
            checkpoint = CUSTOM_CONFIG_TO_CHECKPOINT.get(model_filename, model_filename)
            config_filename = None
            for model_files in CUSTOM_ROFORMER_MODELS.values():
                if checkpoint in model_files:
                    config_filename = model_files[checkpoint]
                    break

            if checkpoint in CUSTOM_ROFORMER_DOWNLOAD_URLS and config_filename:
                for filename in (checkpoint, config_filename):
                    url = CUSTOM_ROFORMER_DOWNLOAD_URLS.get(filename)
                    if url:
                        output_path = os.path.join(self.model_file_dir, filename)
                        _atomic_verified_download(url, output_path)

            return original_download_model_files(self, model_filename)

        Separator.download_model_files = download_model_files
        Separator._ripleytia_roformer_downloads_patched = True

    try:
        from audio_separator.separator.architectures.mdxc_separator import MDXCSeparator
        if not getattr(MDXCSeparator, "_ripleytia_case_patched", False):
            orig_mdxc_init = MDXCSeparator.__init__

            def patched_mdxc_init(self, common_config, arch_config):
                md = common_config.get("model_data") if isinstance(common_config, dict) else None
                if isinstance(md, dict) and isinstance(md.get("training"), dict):
                    ti = md["training"].get("target_instrument")
                    if isinstance(ti, str) and ti.lower() == "vocals":
                        md["training"]["target_instrument"] = "Vocals"
                    if isinstance(md["training"].get("instruments"), list):
                        md["training"]["instruments"] = [
                            "Vocals" if str(x).lower() == "vocals" else ("Instrumental" if str(x).lower() == "instrumental" else x)
                            for x in md["training"]["instruments"]
                        ]
                return orig_mdxc_init(self, common_config, arch_config)

            MDXCSeparator.__init__ = patched_mdxc_init
            MDXCSeparator._ripleytia_case_patched = True
    except Exception:
        pass


def run_demucs_6stem_py39(
    input_wav: str,
    stems_dir: str,
    models_dir: str,
    device: str = None,
    shifts: int = 1,
    overlap: float = 0.25,
) -> dict:
    """
    Python 3.9-compatible 6-Stem Demucs v4 (htdemucs_6s) runner using
    audio-separator's bundled uvr_lib_v5.demucs backend directly
    (avoids demucs_separator.py's Python 3.10 match/case syntax check).
    Returns dict mapping stem keys ('drums', 'bass', 'guitar', 'piano', 'other') to WAV paths.
    """
    import sys
    from pathlib import Path
    from math import gcd
    import numpy as np
    import torch
    import scipy.signal
    import soundfile as sf
    import audio_separator.separator.uvr_lib_v5 as uvr5

    uvr5_path = os.path.dirname(uvr5.__file__)
    if uvr5_path not in sys.path:
        sys.path.insert(0, uvr5_path)

    from audio_separator.separator import Separator
    from audio_separator.separator.uvr_lib_v5.demucs.apply import apply_model, demucs_segments
    from audio_separator.separator.uvr_lib_v5.demucs.pretrained import get_model as get_demucs_model

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(stems_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    yaml_path = os.path.join(models_dir, "htdemucs_6s.yaml")
    ckpt_path = os.path.join(models_dir, "5c90dfd2-34c22ccb.th")
    if not os.path.exists(yaml_path) or not os.path.exists(ckpt_path):
        sep_dl = Separator(log_level=30, model_file_dir=models_dir)
        sep_dl.download_model_files("htdemucs_6s.yaml")

    model = get_demucs_model(name="htdemucs_6s", repo=Path(models_dir))
    model = demucs_segments("Default", model)
    model.to(device)
    model.eval()

    mix_np, sr = sf.read(input_wav, dtype="float32")
    if mix_np.ndim == 1:
        mix_np = np.stack([mix_np, mix_np], axis=0)
    else:
        mix_np = mix_np.T  # (2, N)

    target_sr = int(getattr(model, "samplerate", 44100))
    if sr != target_sr:
        g = gcd(target_sr, sr)
        c0 = scipy.signal.resample_poly(mix_np[0], target_sr // g, sr // g)
        c1 = scipy.signal.resample_poly(mix_np[1], target_sr // g, sr // g)
        mix_np = np.stack([c0, c1], axis=0).astype(np.float32)

    mix_t = torch.tensor(mix_np, dtype=torch.float32)
    ref = mix_t.mean(0)
    ref_mean = ref.mean()
    ref_std = ref.std() + 1e-8
    mix_norm = (mix_t - ref_mean) / ref_std

    with torch.no_grad():
        sources = apply_model(
            model=model,
            mix=mix_norm[None],
            shifts=shifts,
            split=True,
            overlap=overlap,
            set_progress_bar=None,
            device=device,
            progress=False,
        )[0]

    sources_np = (sources * ref_std + ref_mean).cpu().numpy()
    source_names = list(getattr(model, "sources", ["drums", "bass", "other", "vocals", "guitar", "piano"]))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_name = os.path.splitext(os.path.basename(input_wav))[0]
    out_map = {}
    for idx, stem_name in enumerate(source_names):
        key = stem_name.lower()
        if key not in ("drums", "bass", "guitar", "piano", "other"):
            continue
        out_wav = os.path.join(stems_dir, f"{base_name}_({key})_htdemucs_6s.wav")
        stem_data = np.ascontiguousarray(sources_np[idx].T.astype(np.float32))
        peak = float(np.max(np.abs(stem_data)))
        if peak > 0.999:
            stem_data *= 0.999 / peak
        sf.write(out_wav, stem_data, target_sr)
        out_map[key] = out_wav

    return out_map


def run_demucs_4stem_py39(
    input_wav: str,
    out_dir: str,
    models_dir: str,
    model_name: str = "htdemucs_ft",
    device: str = None,
    shifts: int = 1,
    overlap: float = 0.25,
) -> dict:
    """
    Python 3.9-compatible Demucs v4 (htdemucs_ft) 4-stem runner returning both a
    phase-rich time-domain Instrumental (drums+bass+other) and Vocals stem WAV.
    """
    import sys
    from pathlib import Path
    from math import gcd
    import numpy as np
    import torch
    import scipy.signal
    import soundfile as sf
    import audio_separator.separator.uvr_lib_v5 as uvr5

    uvr5_path = os.path.dirname(uvr5.__file__)
    if uvr5_path not in sys.path:
        sys.path.insert(0, uvr5_path)

    from audio_separator.separator import Separator
    from audio_separator.separator.uvr_lib_v5.demucs.apply import apply_model, demucs_segments
    from audio_separator.separator.uvr_lib_v5.demucs.pretrained import get_model as get_demucs_model

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    yaml_path = os.path.join(models_dir, f"{model_name}.yaml")
    req_weights = (
        "f7e0c4bc-ba3fe64a.th",
        "d12395a8-e57c48e6.th",
        "92cfc3b6-ef3bcb9c.th",
        "04573f0d-f3cf25b2.th",
    ) if model_name == "htdemucs_ft" else ()
    if not os.path.exists(yaml_path) or any(not os.path.exists(os.path.join(models_dir, w)) for w in req_weights):
        sep_dl = Separator(log_level=30, model_file_dir=models_dir)
        sep_dl.download_model_files(f"{model_name}.yaml")

    model = get_demucs_model(name=model_name, repo=Path(models_dir))
    model = demucs_segments("Default", model)
    model.to(device)
    model.eval()

    mix_np, sr = sf.read(input_wav, dtype="float32")
    if mix_np.ndim == 1:
        mix_np = np.stack([mix_np, mix_np], axis=0)
    else:
        mix_np = mix_np.T

    target_sr = int(getattr(model, "samplerate", 44100))
    if sr != target_sr:
        g = gcd(target_sr, sr)
        c0 = scipy.signal.resample_poly(mix_np[0], target_sr // g, sr // g)
        c1 = scipy.signal.resample_poly(mix_np[1], target_sr // g, sr // g)
        mix_np = np.stack([c0, c1], axis=0).astype(np.float32)

    mix_t = torch.tensor(mix_np, dtype=torch.float32)
    ref = mix_t.mean(0)
    ref_mean = ref.mean()
    ref_std = ref.std() + 1e-8
    mix_norm = (mix_t - ref_mean) / ref_std

    with torch.no_grad():
        sources = apply_model(
            model=model,
            mix=mix_norm[None],
            shifts=shifts,
            split=True,
            overlap=overlap,
            set_progress_bar=None,
            device=device,
            progress=False,
        )[0]

    sources_np = (sources * ref_std + ref_mean).cpu().numpy()
    source_names = [s.lower() for s in getattr(model, "sources", ["drums", "bass", "other", "vocals"])]

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_name = os.path.splitext(os.path.basename(input_wav))[0]
    inst_sum = None
    vocals_np = None
    for idx, sname in enumerate(source_names):
        if sname == "vocals":
            vocals_np = np.ascontiguousarray(sources_np[idx].T.astype(np.float32))
        else:
            stem_arr = sources_np[idx].T.astype(np.float32)
            inst_sum = stem_arr if inst_sum is None else (inst_sum + stem_arr)

    out_map = {}
    if inst_sum is not None:
        inst_sum = np.ascontiguousarray(inst_sum)
        pk = float(np.max(np.abs(inst_sum)))
        if pk > 0.999:
            inst_sum *= 0.999 / pk
        inst_wav = os.path.join(out_dir, f"{base_name}_(Instrumental)_{model_name}.wav")
        sf.write(inst_wav, inst_sum, target_sr)
        out_map["instrumental"] = inst_wav

    if vocals_np is not None:
        pk_v = float(np.max(np.abs(vocals_np)))
        if pk_v > 0.999:
            vocals_np *= 0.999 / pk_v
        voc_wav = os.path.join(out_dir, f"{base_name}_(Vocals)_{model_name}.wav")
        sf.write(voc_wav, vocals_np, target_sr)
        out_map["vocals"] = voc_wav

    return out_map
