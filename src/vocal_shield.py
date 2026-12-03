"""
Vocal Rescue & Spectral Ensemble Shield (V3) for Ripleytia AI Studio.
Provides:
- Time-domain vocal rescue shield (legacy/fast)
- STFT Frequency & Phase-Aware Spectral Shield V3 (eliminates comb filtering & hollow dereverb)
- Multi-Model Complex STFT Spectral Ensemble (fuses BS-Roformer, MelBand, MDX23C & Demucs cleanly)
"""

import os
from math import gcd
from typing import List, Optional
import numpy as np
import soundfile as sf
import scipy.signal


def _align_audio_pair(ref_data: np.ndarray, ref_sr: int, proc_data: np.ndarray, proc_sr: int):
    """Match sample rates, channel count, and frame length between two waveforms."""
    if ref_sr != proc_sr:
        g = gcd(ref_sr, proc_sr)
        proc_data = scipy.signal.resample_poly(proc_data, ref_sr // g, proc_sr // g, axis=0)
        proc_sr = ref_sr

    if ref_data.ndim == 1 and proc_data.ndim == 2:
        ref_data = np.stack([ref_data, ref_data], axis=-1)
    elif ref_data.ndim == 2 and proc_data.ndim == 1:
        proc_data = np.stack([proc_data, proc_data], axis=-1)
    elif ref_data.ndim == 1 and proc_data.ndim == 1:
        ref_data = np.stack([ref_data, ref_data], axis=-1)
        proc_data = np.stack([proc_data, proc_data], axis=-1)

    min_len = min(len(ref_data), len(proc_data))
    return ref_data[:min_len].astype(np.float32), proc_data[:min_len].astype(np.float32), ref_sr


def apply_spectral_shield_v3(
    ref_path: str,
    proc_path: str,
    output_path: Optional[str] = None,
    stem_label: str = "Vokal",
    mode: str = "vocal",
    progress_cb=None,
) -> str:
    """
    STFT Frequency & Phase-Aware Shield V3:
    Instead of mixing waveforms in the time domain (which blurs transients and causes
    comb filtering), compares complex STFT spectrograms bin-by-bin:
    - 'vocal' / 'dereverb':
        * Core harmonic body (120Hz - 4.5kHz): protects vocal fullness if dereverb thinned it.
        * High air/bleed zone (> 6kHz): leans toward cleaner/less-bleedy magnitude (reduces cymbal/guitar bleed).
    - 'instrumental':
        * Protects acoustic/guitar/piano body across mids where vocal extraction may cause pumping.
    """
    if not os.path.exists(ref_path) or not os.path.exists(proc_path):
        return proc_path

    if output_path is None:
        output_path = proc_path

    try:
        ref_raw, ref_sr = sf.read(ref_path, dtype="float32")
        proc_raw, proc_sr = sf.read(proc_path, dtype="float32")
    except Exception as e:
        if progress_cb:
            progress_cb(f"[{stem_label} Shield V3 Uyarısı] Okuma hatası: {e}")
        return proc_path

    if min(len(ref_raw), len(proc_raw)) < 2048:
        return proc_path

    ref_data, proc_data, sr = _align_audio_pair(ref_raw, ref_sr, proc_raw, proc_sr)
    n_samples = len(ref_data)

    n_fft = 4096
    hop = 1024
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    core_mask = (freqs >= 110.0) & (freqs <= 4500.0)
    high_mask = freqs > 6000.0

    out_channels = []
    rescued_bins_total = 0.0

    for ch in range(ref_data.shape[1]):
        _, _, Z_ref = scipy.signal.stft(ref_data[:, ch], fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        _, _, Z_proc = scipy.signal.stft(proc_data[:, ch], fs=sr, nperseg=n_fft, noverlap=n_fft - hop)

        mag_ref = np.abs(Z_ref)
        mag_proc = np.abs(Z_proc)

        # Phase-coherent unit direction from the primary processed stem (or ref when proc collapses)
        eps = 1e-7
        unit_proc = Z_proc / (mag_proc + eps)
        unit_ref = Z_ref / (mag_ref + eps)

        # Base blend weight: 0 => keep proc, 1 => restore ref
        w = np.zeros_like(mag_proc, dtype=np.float32)

        # 1. Core harmonic vocal/instrument body protection against dropouts & hollow dereverb
        ratio = mag_proc / (mag_ref + eps)
        active = mag_ref > np.percentile(mag_ref, 25) * 0.5

        if mode in ("vocal", "dereverb"):
            # Rescue severely thinned core harmonic bins (110Hz - 4.5kHz)
            dropout = (ratio < 0.35) & active & core_mask[:, None]
            partial = (ratio >= 0.35) & (ratio < 0.65) & active & core_mask[:, None]
            w[dropout] = 0.80
            w[partial] = (0.65 - ratio[partial]) / (0.65 - 0.35) * 0.65

            # Suppress reverb tail / residual bleed in highs (>6kHz): take cleaner lower magnitude
            bleed_high = (mag_proc > mag_ref * 1.15) & high_mask[:, None]
            w[bleed_high] = 0.70

            # Smooth transitions across frequency and time
            target_mag = (1.0 - w) * mag_proc + w * mag_ref
            # Subtle harmonic core floor (6%) keeps natural dry warmth without re-adding long echo tails
            target_mag[core_mask, :] = np.maximum(
                target_mag[core_mask, :],
                0.94 * mag_proc[core_mask, :] + 0.06 * mag_ref[core_mask, :]
            )
        else:
            # Instrumental mode: eliminate vocal-gap pumping & restore muffled guitar/piano mids
            pumping = (ratio < 0.55) & active
            w[pumping] = np.clip((0.55 - ratio[pumping]) / 0.45, 0.0, 0.85)
            # In highs, protect against stray hi-hat bleed by leaning slightly conservative
            excess_high = (mag_proc > mag_ref * 1.35) & high_mask[:, None]
            w[excess_high] = 0.60
            target_mag = (1.0 - w) * mag_proc + w * mag_ref

        rescued_bins_total += float(np.mean(w > 0.15)) * 100.0

        # Use phase of whichever source dominates that bin
        use_ref_phase = w > 0.55
        phase_unit = np.where(use_ref_phase, unit_ref, unit_proc)
        Z_out = target_mag * phase_unit

        _, ch_rec = scipy.signal.istft(Z_out, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        ch_rec = ch_rec[:n_samples]
        if len(ch_rec) < n_samples:
            ch_rec = np.pad(ch_rec, (0, n_samples - len(ch_rec)))
        out_channels.append(ch_rec)

    rescued_audio = np.stack(out_channels, axis=-1).astype(np.float32)

    max_peak = float(np.max(np.abs(rescued_audio)))
    if max_peak > 0.999:
        rescued_audio = rescued_audio * (0.999 / max_peak)

    avg_pct = rescued_bins_total / max(1, ref_data.shape[1])
    if progress_cb:
        progress_cb(f"   [{stem_label} Shield V3 STFT] %{avg_pct:.1f} frekans-faz hücresi spektral olarak korundu.")

    tmp_out = output_path + ".tmp.wav"
    sf.write(tmp_out, rescued_audio, sr)
    if os.path.exists(output_path):
        os.remove(output_path)
    os.replace(tmp_out, output_path)
    return output_path


def compute_multi_model_spectral_ensemble(
    stem_paths: List[str],
    output_path: str,
    mode: str = "vocal",
    weights_low: Optional[List[float]] = None,
    weights_high: Optional[List[float]] = None,
    progress_cb=None,
) -> str:
    """
    Fuses 2-4 independent neural network separations (e.g., BS-Roformer, MelBand, MDX23C, Demucs)
    in the complex STFT frequency domain:
    - Low/Mid frequencies use weighted harmonic consensus (preserves body/tone).
    - High frequencies (>5.5kHz) blend weighted mean + conservative min envelope to suppress bleed.
    """
    valid_paths = [p for p in stem_paths if p and os.path.exists(p)]
    if not valid_paths:
        raise FileNotFoundError("Spektral ensemble için geçerli stem dosyası bulunamadı.")
    if len(valid_paths) == 1:
        return valid_paths[0]

    loaded = []
    base_sr = None
    for p in valid_paths:
        data, sr = sf.read(p, dtype="float32")
        if data.ndim == 1:
            data = np.stack([data, data], axis=-1)
        if base_sr is None:
            base_sr = sr
        elif sr != base_sr:
            g = gcd(base_sr, sr)
            data = scipy.signal.resample_poly(data, base_sr // g, sr // g, axis=0)
        loaded.append(data)

    min_len = min(len(d) for d in loaded)
    loaded = [d[:min_len] for d in loaded]
    n_models = len(loaded)

    if not weights_low or len(weights_low) != n_models:
        weights_low = [1.0 / n_models] * n_models
    if not weights_high or len(weights_high) != n_models:
        weights_high = [1.0 / n_models] * n_models

    w_low = np.array(weights_low, dtype=np.float32)
    w_low /= np.sum(w_low)
    w_high = np.array(weights_high, dtype=np.float32)
    w_high /= np.sum(w_high)

    n_fft = 4096
    hop = 1024
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / base_sr)
    # Smooth sigmoid frequency transition around 5.5 kHz
    alpha_high = 1.0 / (1.0 + np.exp(-(freqs - 5500.0) / 800.0))
    alpha_high = alpha_high.astype(np.float32)[:, None]

    out_channels = []
    eps = 1e-7

    for ch in range(loaded[0].shape[1]):
        Z_list = []
        mag_list = []
        for d in loaded:
            _, _, Z = scipy.signal.stft(d[:, ch], fs=base_sr, nperseg=n_fft, noverlap=n_fft - hop)
            Z_list.append(Z)
            mag_list.append(np.abs(Z))

        # Weighted low/mid magnitude + high magnitude
        mag_stack = np.stack(mag_list, axis=0)  # (M, F, T)
        mag_low = np.tensordot(w_low, mag_stack, axes=(0, 0))
        mag_high_mean = np.tensordot(w_high, mag_stack, axes=(0, 0))

        if mode == "vocal":
            # In highs (>5.5kHz), blend mean with conservative min-median to eradicate hi-hat/guitar bleed
            mag_high_clean = 0.65 * mag_high_mean + 0.35 * np.median(mag_stack, axis=0)
            target_mag = (1.0 - alpha_high) * mag_low + alpha_high * mag_high_clean
        else:
            # For instrumentals, slightly favor energetic richness without clipping
            mag_high_rich = 0.75 * mag_high_mean + 0.25 * np.max(mag_stack, axis=0)
            target_mag = (1.0 - alpha_high) * mag_low + alpha_high * mag_high_rich

        # Phase: complex weighted sum direction (avoids phase glitches while respecting consensus)
        Z_complex_sum = np.zeros_like(Z_list[0])
        for idx, Z in enumerate(Z_list):
            Z_complex_sum += w_low[idx] * Z
        phase_unit = Z_complex_sum / (np.abs(Z_complex_sum) + eps)

        Z_fused = target_mag * phase_unit
        _, ch_rec = scipy.signal.istft(Z_fused, fs=base_sr, nperseg=n_fft, noverlap=n_fft - hop)
        ch_rec = ch_rec[:min_len]
        if len(ch_rec) < min_len:
            ch_rec = np.pad(ch_rec, (0, min_len - len(ch_rec)))
        out_channels.append(ch_rec)

    fused_audio = np.stack(out_channels, axis=-1).astype(np.float32)
    max_peak = float(np.max(np.abs(fused_audio)))
    if max_peak > 0.999:
        fused_audio *= 0.999 / max_peak

    if progress_cb:
        progress_cb(f"   [Spektral Ensemble V3] {n_models} farklı yapay zeka mimarisi frekans alanında birleştirildi.")

    tmp_out = output_path + ".tmp.wav"
    sf.write(tmp_out, fused_audio, base_sr)
    if os.path.exists(output_path):
        os.remove(output_path)
    os.replace(tmp_out, output_path)
    return output_path


def apply_vocal_rescue_shield(
    ref_path: str,
    proc_path: str,
    output_path: Optional[str] = None,
    min_energy_ratio: float = 0.40,
    silence_threshold_db: float = -48.0,
    progress_cb=None,
    stem_label: str = "Vokal",
    use_spectral: bool = True,
) -> str:
    """
    Compare a processed stem with an independent reference and gently restore
    windows/bins where processing removed too much signal.
    Defaults to STFT Spectral Shield V3 for zero phase comb filtering.
    """
    if use_spectral:
        mode = "instrumental" if "enstr" in stem_label.lower() else "vocal"
        return apply_spectral_shield_v3(
            ref_path=ref_path,
            proc_path=proc_path,
            output_path=output_path,
            stem_label=stem_label,
            mode=mode,
            progress_cb=progress_cb,
        )

    if not os.path.exists(ref_path) or not os.path.exists(proc_path):
        return proc_path

    if output_path is None:
        output_path = proc_path

    try:
        ref_data, ref_sr = sf.read(ref_path, dtype='float32')
        proc_data, proc_sr = sf.read(proc_path, dtype='float32')
    except Exception as e:
        if progress_cb:
            progress_cb(f"[{stem_label} Shield Uyarısı] Ses okunamadı, işlem atlandı: {e}")
        return proc_path

    ref_aligned, proc_aligned, ref_sr = _align_audio_pair(ref_data, ref_sr, proc_data, proc_sr)
    min_len = len(ref_aligned)
    if min_len < 1000:
        return proc_path

    is_2d = ref_aligned.ndim > 1
    ref_mono = np.mean(ref_aligned, axis=1) if is_2d else ref_aligned
    proc_mono = np.mean(proc_aligned, axis=1) if is_2d else proc_aligned

    win_size = int(ref_sr * 0.050)
    hop_size = int(ref_sr * 0.025)
    silence_thres = 10.0 ** (silence_threshold_db / 20.0)

    num_frames = max(1, (min_len - win_size) // hop_size + 1)
    frame_centers = []
    w_ref = []

    dropout_ratio = 0.15
    keep_ratio = float(min_energy_ratio)

    for i in range(num_frames):
        s = i * hop_size
        e = s + win_size
        frame_centers.append(s + win_size // 2)

        r_rms = float(np.sqrt(np.mean(ref_mono[s:e] ** 2)))
        p_rms = float(np.sqrt(np.mean(proc_mono[s:e] ** 2)))

        if r_rms > silence_thres:
            ratio = p_rms / (r_rms + 1e-7)
            if ratio < dropout_ratio:
                w = 1.0
            elif ratio < keep_ratio:
                w = (keep_ratio - ratio) / (keep_ratio - dropout_ratio)
            else:
                w = 0.0
        else:
            w = 0.0

        w_ref.append(w)

    frame_centers = np.array(frame_centers)
    w_ref = np.array(w_ref)

    if len(frame_centers) < 2:
        return proc_path

    w_samples = np.interp(np.arange(min_len), frame_centers, w_ref)
    w_samples = np.clip(w_samples, 0.0, 1.0)
    w_samples = np.maximum(w_samples, 0.05)

    if is_2d:
        w_samples = w_samples[:, np.newaxis]

    rescued_audio = (1.0 - w_samples) * proc_aligned + w_samples * ref_aligned

    max_peak = float(np.max(np.abs(rescued_audio)))
    if max_peak > 0.999:
        rescued_audio = rescued_audio * (0.999 / max_peak)

    rescued_pct = float(np.mean(w_samples > 0.15)) * 100.0
    if progress_cb:
        if rescued_pct > 0.5:
            progress_cb(f"   [{stem_label} Shield] %{rescued_pct:.1f} oranında zayıflayan bölüm referanstan korundu.")
        else:
            progress_cb(f"   [{stem_label} Shield] Sinyal dengeli; belirgin bir kayıp tespit edilmedi.")

    tmp_out = output_path + ".tmp.wav"
    sf.write(tmp_out, rescued_audio, ref_sr)
    if os.path.exists(output_path):
        os.remove(output_path)
    os.replace(tmp_out, output_path)
    return output_path
