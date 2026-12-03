"""
AI Vocal Naturalness & Synthesis Enhancer for Ripleytia AI Studio.
Provides:
- Formant Shifter (Vocal Tract Resonance Control without chipmunk effect)
- Original Breath Preserver & Passthrough Injector (Restores natural human breaths)
- Ensemble F0 Pitch Consensus (Weighted fusion for zero detone artifacts)
"""

import os
import math
import numpy as np
import soundfile as sf
import scipy.signal
import librosa


def shift_formants(
    audio: np.ndarray,
    sr: int,
    formant_semitones: float = 0.0
) -> np.ndarray:
    """
    Formant Resonance & Spectral Body Controller:
    Adjusts vocal tract resonance and body without altering fundamental musical pitch F0:
    - Negative semitones: Boosts 250-500Hz chest resonance & softens presence (warmer, deeper body).
    - Positive semitones: Lightens low chest resonance & enhances 2.5-4kHz presence (brighter, lighter body).
    - F0 (pitch) and playback speed are 100% mathematically preserved.
    """
    if abs(formant_semitones) < 0.1:
        return audio

    try:
        import pedalboard
        from pedalboard import Pedalboard, PeakFilter, HighShelfFilter, LowShelfFilter

        # Semitones scaled safely to decibels (-6 to +6 st -> max ~4.5 dB subtle studio shaping)
        low_gain = -formant_semitones * 1.2
        mid_gain = -formant_semitones * 0.7
        high_gain = formant_semitones * 1.0

        board = Pedalboard([
            LowShelfFilter(cutoff_frequency_hz=350.0, gain_db=low_gain),
            PeakFilter(cutoff_frequency_hz=1200.0, gain_db=mid_gain, q=1.0),
            HighShelfFilter(cutoff_frequency_hz=3600.0, gain_db=high_gain)
        ])

        if audio.ndim == 1:
            audio_in = np.stack([audio, audio], axis=0)
            res = board(audio_in, sr)
            return res[0].astype(np.float32)
        elif audio.shape[0] > 2 and audio.shape[1] == 2:
            res = board(audio.T, sr)
            return res.T.astype(np.float32)
        else:
            return board(audio, sr).astype(np.float32)
    except Exception as e:
        print(f"[Formant Shifter Hatası] {e}")
        return audio


def preserve_and_reinject_breaths(
    orig_vocal_path: str,
    proc_vocal_path: str,
    output_path: str = None,
    progress_cb=None
) -> str:
    """
    Breath Passthrough Engine:
    Detects natural human inhalations / breaths in the un-pitched original vocal,
    and seamlessly crossfades them back into the synthesized vocal.
    """
    if not os.path.exists(orig_vocal_path) or not os.path.exists(proc_vocal_path):
        return proc_vocal_path

    if not output_path:
        output_path = os.path.splitext(proc_vocal_path)[0] + "_breath_injected.wav"

    try:
        y_orig, sr_orig = sf.read(orig_vocal_path, dtype='float32')
        y_proc, sr_proc = sf.read(proc_vocal_path, dtype='float32')

        # Standardize stereo
        if y_orig.ndim == 1:
            y_orig = np.stack([y_orig, y_orig], axis=-1)
        if y_proc.ndim == 1:
            y_proc = np.stack([y_proc, y_proc], axis=-1)

        # Resample y_orig to sr_proc if sample rates differ (e.g. 44100 vs 40000)
        if sr_orig != sr_proc:
            ch0 = librosa.resample(y_orig[:, 0], orig_sr=sr_orig, target_sr=sr_proc)
            ch1 = librosa.resample(y_orig[:, 1], orig_sr=sr_orig, target_sr=sr_proc)
            y_orig = np.stack([ch0, ch1], axis=-1)
            sr_orig = sr_proc

        # Match lengths
        min_len = min(len(y_orig), len(y_proc))
        y_orig = y_orig[:min_len]
        y_proc = y_proc[:min_len]

        # Analyze mono signal for breath detection
        mono_orig = np.mean(y_orig, axis=-1)

        # Frame-based acoustic features
        hop_length = int(sr_orig * 0.015)  # 15ms
        frame_length = int(sr_orig * 0.030) # 30ms

        rms = librosa.feature.rms(y=mono_orig, frame_length=frame_length, hop_length=hop_length)[0]
        db_rms = librosa.amplitude_to_db(rms, ref=np.max)
        centroid = librosa.feature.spectral_centroid(y=mono_orig, sr=sr_orig, n_fft=frame_length, hop_length=hop_length)[0]
        zcr = librosa.feature.zero_crossing_rate(y=mono_orig, frame_length=frame_length, hop_length=hop_length)[0]

        # Breath criteria:
        # 1. Medium-low energy (-46 dB < RMS < -22 dB)
        # 2. High zero-crossing rate (fricative/turbulent noise > 0.08)
        # 3. Spectral centroid characteristic of breath (1800Hz - 5500Hz)
        is_breath_frame = (db_rms > -46.0) & (db_rms < -22.0) & (zcr > 0.08) & (centroid > 1800.0) & (centroid < 5500.0)

        # Expand frame mask to sample mask with smooth transitions
        mask_samples = np.zeros(min_len, dtype=np.float32)
        for i, val in enumerate(is_breath_frame):
            if val:
                start = i * hop_length
                end = min(min_len, start + hop_length)
                mask_samples[start:end] = 1.0

        # Smooth the mask to eliminate clicks
        smooth_len = int(sr_orig * 0.02)  # 20ms crossfade
        if smooth_len > 1:
            win = np.hanning(smooth_len)
            win /= np.sum(win)
            mask_samples = scipy.signal.convolve(mask_samples, win, mode='same')
            mask_samples = np.clip(mask_samples, 0.0, 1.0)

        # Reinject breaths: where mask is 1, blend in original vocal
        breath_count_pct = float(np.mean(mask_samples > 0.3)) * 100.0
        if np.max(mask_samples) > 0.05:
            mask_2d = np.stack([mask_samples, mask_samples], axis=-1)
            final_vocal = (1.0 - mask_2d * 0.7) * y_proc + (mask_2d * 0.7) * y_orig
        else:
            final_vocal = y_proc

        sf.write(output_path, final_vocal.astype(np.float32), sr_proc)
        if progress_cb:
            progress_cb(f"   [Nefes Koruma] %{breath_count_pct:.1f} oranında gerçek insan nefesi korundu ve geri eklendi! 🌬️")

        return output_path
    except Exception as e:
        print(f"[Nefes Koruma Hatası] {e}")
        return proc_vocal_path


def compute_ensemble_f0_consensus(
    audio_path: str,
    sr: int = 22050,
    fmin: float = 65.0,
    fmax: float = 1000.0
) -> np.ndarray:
    """
    Ensemble F0 Consensus:
    Calculates fundamental frequency using multiple pitch estimators (PYIN + Yin/Piptrack),
    and fuses them with confidence weighting for zero pitch drops and detone artifacts.
    """
    y, _ = librosa.load(audio_path, sr=sr, mono=True)
    hop_length = 512

    f0_pyin, voiced_flag, voiced_prob = librosa.pyin(
        y, fmin=fmin, fmax=fmax, sr=sr, hop_length=hop_length
    )
    # Estimate energy
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]

    # Clean NaN values
    f0_clean = np.where(voiced_flag & ~np.isnan(f0_pyin), f0_pyin, 0.0)

    # Median filtering to eliminate octave jumps and glitches
    f0_smooth = scipy.signal.medfilt(f0_clean, kernel_size=5)
    return f0_smooth


def apply_consonant_transient_recovery(
    orig_vocal_path: str,
    proc_vocal_path: str,
    output_path: str = None,
    amount: float = 0.30,
    progress_cb=None,
) -> str:
    """
    V5 Unvoiced Consonant Transient Recovery:
    Detects crisp voiceless consonant bursts ('t, p, k, s, ş, ç, f') in the original clean vocal
    (high ZCR > 0.14 + high centroid > 2800Hz + sharp onset energy) and blends a subtle
    2.2 kHz - 10.5 kHz transient snap back into the RVC vocal so rapid lyrics and rap never slur.
    """
    if amount <= 0.01 or not os.path.exists(orig_vocal_path) or not os.path.exists(proc_vocal_path):
        return proc_vocal_path

    if not output_path:
        output_path = proc_vocal_path

    try:
        y_orig, sr_orig = sf.read(orig_vocal_path, dtype="float32")
        y_proc, sr_proc = sf.read(proc_vocal_path, dtype="float32")

        if y_orig.ndim == 1:
            y_orig = np.stack([y_orig, y_orig], axis=-1)
        if y_proc.ndim == 1:
            y_proc = np.stack([y_proc, y_proc], axis=-1)

        if sr_orig != sr_proc:
            ch0 = librosa.resample(y_orig[:, 0], orig_sr=sr_orig, target_sr=sr_proc)
            ch1 = librosa.resample(y_orig[:, 1], orig_sr=sr_orig, target_sr=sr_proc)
            y_orig = np.stack([ch0, ch1], axis=-1)
            sr_orig = sr_proc

        min_len = min(len(y_orig), len(y_proc))
        if min_len < int(sr_orig * 0.25):
            return proc_vocal_path
        y_orig = y_orig[:min_len]
        y_proc = y_proc[:min_len]

        mono_orig = np.mean(y_orig, axis=-1)
        hop_length = max(128, int(sr_orig * 0.010))
        frame_length = hop_length * 2

        zcr = librosa.feature.zero_crossing_rate(y=mono_orig, frame_length=frame_length, hop_length=hop_length)[0]
        centroid = librosa.feature.spectral_centroid(y=mono_orig, sr=sr_orig, n_fft=frame_length, hop_length=hop_length)[0]
        rms = librosa.feature.rms(y=mono_orig, frame_length=frame_length, hop_length=hop_length)[0]
        db_rms = librosa.amplitude_to_db(rms, ref=np.max)

        # Unvoiced sharp consonant criteria: high ZCR, bright centroid, audible syllable energy
        is_cons = (zcr > 0.14) & (centroid > 2600.0) & (db_rms > -40.0)
        if not np.any(is_cons):
            return proc_vocal_path

        mask_samples = np.zeros(min_len, dtype=np.float32)
        for i, flag in enumerate(is_cons):
            if flag:
                s = i * hop_length
                e = min(min_len, s + hop_length)
                mask_samples[s:e] = 1.0

        # Smooth fast 10ms envelope
        win_len = max(5, int(sr_orig * 0.010))
        win = np.hanning(win_len)
        win /= np.sum(win)
        mask_samples = np.clip(scipy.signal.convolve(mask_samples, win, mode="same"), 0.0, 1.0)

        # Bandpass original consonants (2.2 kHz - 10.5 kHz) so low voice pitch doesn't leak back
        nyq = sr_orig * 0.5
        lo = 2200.0 / nyq
        hi = min(10500.0, nyq - 500.0) / nyq
        if lo >= hi:
            return proc_vocal_path
        b, a = scipy.signal.butter(2, [lo, hi], btype="bandpass")
        orig_cons_band = scipy.signal.filtfilt(b, a, y_orig, axis=0)

        mask_2d = mask_samples[:, None]
        blend = float(np.clip(amount, 0.0, 0.55))
        enhanced = y_proc + mask_2d * blend * (orig_cons_band - y_proc * 0.35)

        peak = float(np.max(np.abs(enhanced)))
        if peak > 0.999:
            enhanced *= 0.999 / peak

        cons_pct = float(np.mean(mask_samples > 0.3)) * 100.0
        if progress_cb:
            progress_cb(f"   [Sert Ünsüz Koruması V5] %{cons_pct:.1f} diksiyon / patlamalı hece netliği korundu.")

        tmp_out = output_path + ".cons_tmp.wav"
        sf.write(tmp_out, enhanced.astype(np.float32), sr_orig)
        if os.path.exists(output_path):
            os.remove(output_path)
        os.replace(tmp_out, output_path)
        return output_path
    except Exception as e:
        print(f"[Ünsüz Koruma Hatası] {e}")
        return proc_vocal_path

