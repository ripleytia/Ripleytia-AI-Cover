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
}

CUSTOM_ROFORMER_DOWNLOAD_URLS = {
    "vocals_mel_band_roformer.ckpt": "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/vocals_mel_band_roformer.ckpt",
    "vocals_mel_band_roformer.yaml": "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/vocals_mel_band_roformer.yaml",
    "mel_band_roformer_karaoke_gabox.ckpt": "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/mel_band_roformer_karaoke_gabox.ckpt",
    "config_mel_band_roformer_karaoke_gabox.yaml": "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/config_mel_band_roformer_karaoke_gabox.yaml",
    "deverb_bs_roformer_8_384dim_10depth.ckpt": "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/deverb_bs_roformer_8_384dim_10depth.ckpt",
    "deverb_bs_roformer_8_384dim_10depth_config.yaml": "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/deverb_bs_roformer_8_384dim_10depth_config.yaml",
}

CUSTOM_CONFIG_TO_CHECKPOINT = {
    config: checkpoint
    for model_files in CUSTOM_ROFORMER_MODELS.values()
    for checkpoint, config in model_files.items()
}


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
                        self.download_file_if_not_exists(url, output_path)

            return original_download_model_files(self, model_filename)

        Separator.download_model_files = download_model_files
        Separator._ripleytia_roformer_downloads_patched = True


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
