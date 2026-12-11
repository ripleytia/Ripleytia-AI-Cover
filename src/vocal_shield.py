"""
Vocal Rescue & Spectral Ensemble Shield (V3) for Ripleytia AI Studio.
Provides:
- Time-domain vocal rescue shield (legacy/fast)
- STFT Frequency & Phase-Aware Spectral Shield V3 (eliminates comb filtering & hollow dereverb)
- Multi-Model Complex STFT Spectral Ensemble (fuses BS-Roformer, MelBand, MDX23C & Demucs cleanly)
"""

import os
from math import gcd
from typing import List, Optional, Tuple
import numpy as np
import soundfile as sf
import scipy.signal
import scipy.ndimage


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


def apply_ms_debleed_v5(
    vocal_path: str,
    inst_path: str,
    output_path: Optional[str] = None,
    progress_cb=None,
) -> str:
    """
    Mid-Side (M/S) Stereo De-Bleed V5:
    Protects 100% of the center (Mid) vocal body while suppressing residual high-frequency
    stereo (Side) bleed (e.g. wide acoustic guitars, cymbals, pads) where the instrumental
    Side spectrum strongly dominates. Safely no-ops on mono tracks.
    """
    if not os.path.exists(vocal_path) or not os.path.exists(inst_path):
        return vocal_path

    if output_path is None:
        output_path = vocal_path

    try:
        voc_raw, voc_sr = sf.read(vocal_path, dtype="float32")
        inst_raw, inst_sr = sf.read(inst_path, dtype="float32")
    except Exception as e:
        if progress_cb:
            progress_cb(f"   [M/S De-Bleed Uyarısı] {e}")
        return vocal_path

    voc, inst, sr = _align_audio_pair(voc_raw, voc_sr, inst_raw, inst_sr)
    if voc.ndim != 2 or voc.shape[1] != 2 or len(voc) < 4096:
        return vocal_path

    v_mid = 0.5 * (voc[:, 0] + voc[:, 1])
    v_side = 0.5 * (voc[:, 0] - voc[:, 1])
    i_side = 0.5 * (inst[:, 0] - inst[:, 1])

    v_mid_rms = float(np.sqrt(np.mean(v_mid ** 2))) + 1e-8
    v_side_rms = float(np.sqrt(np.mean(v_side ** 2)))
    # Skip if track is essentially mono (no meaningful stereo side spread)
    if (v_side_rms / v_mid_rms) < 0.03:
        if progress_cb:
            progress_cb("   [M/S De-Bleed V5] Mono/merkez ağırlıklı kayıt: ana vokal çekirdeği dokunulmadan korundu.")
        return vocal_path

    n_fft = 4096
    hop = 1024
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    high_band = 1.0 / (1.0 + np.exp(-(freqs - 1500.0) / 400.0))
    high_band = high_band.astype(np.float32)[:, None]

    _, _, Zv_side = scipy.signal.stft(v_side, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    _, _, Zi_side = scipy.signal.stft(i_side, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)

    mag_vs = np.abs(Zv_side) + 1e-7
    mag_is = np.abs(Zi_side)
    # Ratio of instrumental side energy vs vocal side energy
    bleed_ratio = mag_is / mag_vs
    # Suppress where instrumental side > 1.8x vocal side above ~1.5kHz
    atten = np.clip(1.0 - 0.72 * np.clip((bleed_ratio - 1.6) / 3.0, 0.0, 1.0), 0.28, 1.0)
    atten = scipy.ndimage.gaussian_filter(atten.astype(np.float32), sigma=(1.2, 1.5))
    gain_side = (1.0 - high_band) + high_band * atten

    _, v_side_clean = scipy.signal.istft(Zv_side * gain_side, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    min_len = len(v_mid)
    v_side_clean = v_side_clean[:min_len]
    if len(v_side_clean) < min_len:
        v_side_clean = np.pad(v_side_clean, (0, min_len - len(v_side_clean)))

    out_L = v_mid + v_side_clean
    out_R = v_mid - v_side_clean
    out_audio = np.stack([out_L, out_R], axis=-1).astype(np.float32)

    peak = float(np.max(np.abs(out_audio)))
    if peak > 0.999:
        out_audio *= 0.999 / peak

    removed_side_pct = max(0.0, (1.0 - float(np.mean(gain_side))) * 100.0)
    if progress_cb:
        progress_cb(f"   [M/S De-Bleed V5] Stereo yan kanaldaki %{removed_side_pct:.1f} gitar/zil sızıntısı temizlendi (Mid vokal %100 korundu).")

    tmp_out = output_path + ".tmp.wav"
    sf.write(tmp_out, out_audio, sr)
    if os.path.exists(output_path):
        os.remove(output_path)
    os.replace(tmp_out, output_path)
    return output_path


def measure_track_reverb_ratio(audio_path: str) -> float:
    """
    Estimates diffuse reverb intensity in [0.0, 1.0] from an isolated vocal track
    using mid-high Side/Mid decorrelation and active vocal tail decay.
    """
    if not audio_path or not os.path.exists(audio_path):
        return 0.4
    try:
        info = sf.info(audio_path)
        max_frames = int(info.samplerate * 45)
        y, sr = sf.read(audio_path, frames=min(info.frames, max_frames), dtype="float32")
        if len(y) < sr * 2:
            return 0.3
        if y.ndim == 2:
            mid = 0.5 * (y[:, 0] + y[:, 1])
            side = 0.5 * (y[:, 0] - y[:, 1])
            _, _, Zm = scipy.signal.stft(mid, fs=sr, nperseg=2048, noverlap=1536)
            _, _, Zs = scipy.signal.stft(side, fs=sr, nperseg=2048, noverlap=1536)
            freqs = np.fft.rfftfreq(2048, d=1.0 / sr)
            band = (freqs >= 1200.0) & (freqs <= 7000.0)
            side_ratio = float(np.mean(np.abs(Zs[band])) / (np.mean(np.abs(Zm[band])) + 1e-7))
        else:
            mid = y
            side_ratio = 0.15

        hop_f = int(sr * 0.05)
        trimmed = mid[: (len(mid) // hop_f) * hop_f].reshape(-1, hop_f)
        frm_rms = np.sqrt(np.mean(trimmed ** 2, axis=1))
        # Ignore dead-silent intro/outro (>5% of peak) to check inter-phrase reverb decay
        voiced_floor = float(np.max(frm_rms)) * 0.03
        non_dead = frm_rms[frm_rms > voiced_floor]
        if len(non_dead) > 10 and (float(np.min(frm_rms)) < float(np.percentile(frm_rms, 90)) * 0.5):
            tail_ratio = float(np.percentile(non_dead, 15) / (np.percentile(non_dead, 85) + 1e-7))
        else:
            # Sustained/unpaused vocal: rely primarily on stereo decorrelated diffuse tail ratio
            tail_ratio = 0.0

        score = float(np.clip(0.65 * min(1.0, max(0.0, side_ratio - 0.05) / 0.45) + 0.35 * min(1.0, tail_ratio / 0.35), 0.0, 1.0))
        return round(score, 3)
    except Exception:
        return 0.4


def fuse_karaoke_consensus_v5(
    karaoke_lead_paths: List[str],
    ref_vocal_path: str,
    out_lead_path: str,
    out_backup_path: str,
    progress_cb=None,
) -> Tuple[str, str]:
    """
    Fuses multiple Karaoke Roformer lead extractions via complex STFT consensus,
    derives phase-clean backing vocals by subtraction from the vocal mix, and applies
    Acoustic Solo Guard if no meaningful backing vocals are present.
    """
    valid_leads = [p for p in karaoke_lead_paths if p and os.path.exists(p)]
    if not valid_leads:
        return ref_vocal_path, out_backup_path

    if len(valid_leads) == 1:
        shutil_copy_src = valid_leads[0]
        y_l, sr_l = sf.read(shutil_copy_src, dtype="float32")
        sf.write(out_lead_path, y_l, sr_l)
    else:
        out_lead_path = compute_multi_model_spectral_ensemble(
            valid_leads, out_lead_path, mode="vocal", progress_cb=progress_cb
        )

    # Derive residual backing vocals cleanly
    ref_raw, ref_sr = sf.read(ref_vocal_path, dtype="float32")
    lead_raw, lead_sr = sf.read(out_lead_path, dtype="float32")
    ref_al, lead_al, sr = _align_audio_pair(ref_raw, ref_sr, lead_raw, lead_sr)
    backup_al = (ref_al - lead_al).astype(np.float32)

    lead_rms = float(np.sqrt(np.mean(lead_al ** 2))) + 1e-7
    back_rms = float(np.sqrt(np.mean(backup_al ** 2)))
    back_ratio = back_rms / lead_rms

    # Solo / Acoustic Guitar Guard: when negligible backing energy exists, restore any thinned core vocal body
    if back_ratio < 0.09:
        if progress_cb:
            progress_cb(
                f"   [Karaoke Konsensüs V5] Solo vokal / akustik yapı algılandı (Geri vokal oranı %{back_ratio * 100:.1f}): ana heceler tam korunuyor."
            )
        out_lead_path = apply_spectral_shield_v3(
            ref_path=ref_vocal_path,
            proc_path=out_lead_path,
            output_path=out_lead_path,
            stem_label="Karaoke Koruması",
            mode="vocal",
            progress_cb=progress_cb,
        )
    else:
        if progress_cb:
            progress_cb(
                f"   [Karaoke Konsensüs V5] {len(valid_leads)} Karaoke Roformer birleştirildi (Geri vokal oranı %{back_ratio * 100:.1f})."
            )

    pk_b = float(np.max(np.abs(backup_al)))
    if pk_b > 0.999:
        backup_al *= 0.999 / pk_b
    tmp_b = out_backup_path + ".tmp.wav"
    sf.write(tmp_b, backup_al, sr)
    if os.path.exists(out_backup_path):
        os.remove(out_backup_path)
    os.replace(tmp_b, out_backup_path)

    return out_lead_path, out_backup_path
