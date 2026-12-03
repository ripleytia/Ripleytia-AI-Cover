"""
Multi-Singer Duet Timeline & Regional Vocal Punch-In Repair Engine (V5.0).
Provides:
- parse_duet_rules(): Parses rules like '00:00-01:10: modelA (+0); 01:10-02:20: modelB (-2); 02:20-03:10: DUET(modelA+modelB)'
- run_multi_singer_duet_pipeline(): Renders different RVC models across time segments & blends duets seamlessly.
- rerender_vocal_punch_in(): Re-renders ONLY a broken 2-15s region with custom pitch/index_rate/protect and stitches it back with smooth crossfades.
"""

import os
import re
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import soundfile as sf


def _time_str_to_seconds(t_str: str) -> float:
    parts = [p.strip() for p in t_str.strip().split(":")]
    if len(parts) == 2:
        return float(parts[0]) * 60.0 + float(parts[1])
    if len(parts) == 3:
        return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
    return float(parts[0])


def parse_duet_rules(rules_str: str, default_model: str, default_pitch: float = 0.0) -> List[Dict]:
    """
    Parses multi-singer rules:
    Example: '00:00-01:10: modelA (0); 01:10-02:15: modelB (-2); 02:15-03:30: DUET(modelA+modelB, +1)'
    Also accepts simpler forms like '00:00-01:10: modelA; 01:10-02:15: DUET(modelA+modelB)'
    """
    rules: List[Dict] = []
    if not rules_str or not rules_str.strip():
        return rules

    pattern = re.compile(
        r"(\d+(?::\d+)*(?:\.\d+)?)\s*-\s*(\d+(?::\d+)*(?:\.\d+)?)\s*:\s*(.+)$"
    )
    for raw_part in rules_str.split(";"):
        part = raw_part.strip()
        if not part:
            continue
        m = pattern.match(part)
        if not m:
            continue
        t_start = _time_str_to_seconds(m.group(1))
        t_end = _time_str_to_seconds(m.group(2))
        if t_end <= t_start:
            continue
        spec = m.group(3).strip()

        pitch_val = float(default_pitch)
        p_match = re.search(r"\(([+-]?\d+(?:\.\d+)?)\)\s*$", spec)
        if p_match and not spec.upper().startswith("DUET"):
            pitch_val = float(p_match.group(1))
            spec = spec[:p_match.start()].strip()

        models: List[str] = []
        is_duet = False
        duet_m = re.match(r"DUET\s*\(([^)]+)\)", spec, flags=re.IGNORECASE)
        if duet_m:
            is_duet = True
            inner = duet_m.group(1)
            if "," in inner:
                m_part, p_part = inner.rsplit(",", 1)
                try:
                    pitch_val = float(p_part.strip())
                    inner = m_part
                except ValueError:
                    pass
            models = [x.strip() for x in inner.split("+") if x.strip()]
        else:
            models = [spec.strip() or default_model]

        rules.append({
            "start": t_start,
            "end": t_end,
            "models": models,
            "is_duet": is_duet or len(models) > 1,
            "pitch": pitch_val,
        })
    return rules


def _load_stereo_matched(path: str, target_sr: int, target_len: int) -> np.ndarray:
    data, sr = sf.read(path, dtype="float32")
    if data.ndim == 1:
        data = np.stack([data, data], axis=-1)
    if sr != target_sr:
        import scipy.signal
        from math import gcd
        g = gcd(target_sr, sr)
        c0 = scipy.signal.resample_poly(data[:, 0], target_sr // g, sr // g)
        c1 = scipy.signal.resample_poly(data[:, 1], target_sr // g, sr // g)
        data = np.stack([c0, c1], axis=-1)
    if len(data) < target_len:
        data = np.pad(data, ((0, target_len - len(data)), (0, 0)))
    return data[:target_len].astype(np.float32)


def run_multi_singer_duet_pipeline(
    voice_change_fn: Callable,
    song_dir: str,
    safe_song_name: str,
    dry_lead_vocal_path: str,
    base_voice_model: str,
    base_pitch_semitones: float,
    duet_rules_str: str,
    f0_method: str,
    index_rate: float,
    filter_radius: int,
    rms_mix_rate: float,
    protect: float,
    crepe_hop_length: int,
    is_webui: int = 0,
    available_models: Optional[List[str]] = None,
    progress_cb=None,
) -> Optional[str]:
    """
    Executes RVC across multiple voice models and blends time segments with smooth 60ms crossfades.
    """
    rules = parse_duet_rules(duet_rules_str, base_voice_model, default_pitch=0.0)
    if not rules:
        return None

    # Validate model names
    unique_jobs: Dict[Tuple[str, float], str] = {}
    needed_pairs: List[Tuple[str, float]] = [(base_voice_model, float(base_pitch_semitones))]
    for r in rules:
        for mod in r["models"]:
            resolved = mod
            if available_models:
                matches = [am for am in available_models if am.lower() == mod.lower() or mod.lower() in am.lower()]
                if matches:
                    resolved = matches[0]
                else:
                    print(f"[Düet Uyarısı] '{mod}' modeli bulunamadı, varsayılan '{base_voice_model}' kullanılacak.")
                    resolved = base_voice_model
            r.setdefault("resolved_models", []).append(resolved)
            pair = (resolved, float(base_pitch_semitones) + float(r["pitch"]))
            if pair not in needed_pairs:
                needed_pairs.append(pair)

    for idx, (mod_name, seg_pitch) in enumerate(needed_pairs, start=1):
        tag = re.sub(r"[^a-zA-Z0-9_-]", "_", f"{mod_name}_p{seg_pitch:.2f}")
        out_wav = os.path.join(song_dir, f"{safe_song_name}_duet_{tag}.wav")
        if not os.path.exists(out_wav):
            if progress_cb:
                progress_cb(f"   [Düet V5 - {idx}/{len(needed_pairs)}] '{mod_name}' ({seg_pitch:+.2f} st) sentezleniyor...")
            voice_change_fn(
                mod_name,
                dry_lead_vocal_path,
                out_wav,
                seg_pitch,
                f0_method,
                index_rate,
                filter_radius,
                rms_mix_rate,
                protect,
                crepe_hop_length,
                is_webui,
            )
        unique_jobs[(mod_name, seg_pitch)] = out_wav

    base_wav_path = unique_jobs[(base_voice_model, float(base_pitch_semitones))]
    base_data, base_sr = sf.read(base_wav_path, dtype="float32")
    if base_data.ndim == 1:
        base_data = np.stack([base_data, base_data], axis=-1)
    n_samples = len(base_data)

    loaded_tracks = {
        k: _load_stereo_matched(v, base_sr, n_samples)
        for k, v in unique_jobs.items()
    }

    result = base_data.copy()
    fade_len = max(64, int(base_sr * 0.060))  # 60ms smooth crossfade

    for r in rules:
        s_idx = max(0, min(n_samples, int(r["start"] * base_sr)))
        e_idx = max(s_idx, min(n_samples, int(r["end"] * base_sr)))
        seg_len = e_idx - s_idx
        if seg_len < 128:
            continue

        seg_pitch_total = float(base_pitch_semitones) + float(r["pitch"])
        r_models = r.get("resolved_models", [base_voice_model])

        if len(r_models) == 1:
            seg_audio = loaded_tracks[(r_models[0], seg_pitch_total)][s_idx:e_idx].copy()
        else:
            # Blend multiple models cleanly for DUET chorus (-2.5 dB pan-balanced sum)
            seg_audio = np.zeros((seg_len, 2), dtype=np.float32)
            weight = 1.0 / (len(r_models) ** 0.6)
            for m_idx, mod_name in enumerate(r_models):
                tr = loaded_tracks[(mod_name, seg_pitch_total)][s_idx:e_idx].copy()
                # Subtle L/R spread when 2 singers duet
                if len(r_models) == 2:
                    pan_l = 1.08 if m_idx == 0 else 0.88
                    pan_r = 0.88 if m_idx == 0 else 1.08
                    tr[:, 0] *= pan_l
                    tr[:, 1] *= pan_r
                seg_audio += tr * weight

        # Smooth fade-in and fade-out mask for glitch-free boundaries
        alpha = np.ones((seg_len, 1), dtype=np.float32)
        f = min(fade_len, seg_len // 3)
        if f > 1:
            alpha[:f, 0] = np.linspace(0.0, 1.0, f, dtype=np.float32)
            alpha[-f:, 0] = np.linspace(1.0, 0.0, f, dtype=np.float32)

        result[s_idx:e_idx] = (1.0 - alpha) * result[s_idx:e_idx] + alpha * seg_audio

    final_duet_path = os.path.join(song_dir, f"{safe_song_name}_duet_final.wav")
    sf.write(final_duet_path, result.astype(np.float32), base_sr)
    if progress_cb:
        progress_cb(f"   [Düet V5] {len(rules)} zaman bölgesi başarıyla harmanlandı!")
    return final_duet_path


def rerender_vocal_punch_in(
    voice_change_fn: Callable,
    dry_lead_vocal_path: str,
    target_ai_vocal_path: str,
    start_sec: float,
    end_sec: float,
    voice_model: str,
    pitch_change: float,
    f0_method: str = "fcpe",
    index_rate: float = 0.75,
    filter_radius: int = 3,
    rms_mix_rate: float = 0.25,
    protect: float = 0.33,
    crepe_hop_length: int = 128,
    progress_cb=None,
) -> str:
    """
    Regional Vocal Punch-In / Inpainting (V5):
    Re-synthesizes ONLY [start_sec - pad, end_sec + pad] using updated RVC parameters
    and stitches it cleanly into target_ai_vocal_path with 80ms crossfades.
    """
    if not os.path.exists(dry_lead_vocal_path) or not os.path.exists(target_ai_vocal_path):
        raise FileNotFoundError("Punch-In onarımı için kuru vokal veya mevcut AI vokal dosyası bulunamadı.")
    if end_sec <= start_sec:
        raise ValueError("Bitiş zamanı başlangıç zamanından büyük olmalıdır.")

    src_data, src_sr = sf.read(dry_lead_vocal_path, dtype="float32")
    tgt_data, tgt_sr = sf.read(target_ai_vocal_path, dtype="float32")
    if src_data.ndim == 1:
        src_data = np.stack([src_data, src_data], axis=-1)
    if tgt_data.ndim == 1:
        tgt_data = np.stack([tgt_data, tgt_data], axis=-1)

    pad_sec = 0.5  # context window so HuBERT / F0 edges are clean
    s_src = max(0, int((start_sec - pad_sec) * src_sr))
    e_src = min(len(src_data), int((end_sec + pad_sec) * src_sr))
    if e_src <= s_src + src_sr // 4:
        raise ValueError("Seçilen zaman aralığı çok kısa.")

    work_dir = os.path.dirname(target_ai_vocal_path)
    slice_in = os.path.join(work_dir, "_punchin_slice_in.wav")
    slice_out = os.path.join(work_dir, "_punchin_slice_out.wav")
    sf.write(slice_in, src_data[s_src:e_src], src_sr)

    if progress_cb:
        progress_cb(f"[Punch-In V5] {start_sec:.1f}s - {end_sec:.1f}s aralığı yeniden sentezleniyor ({voice_model}, {f0_method})...")

    voice_change_fn(
        voice_model,
        slice_in,
        slice_out,
        pitch_change,
        f0_method,
        index_rate,
        filter_radius,
        rms_mix_rate,
        protect,
        crepe_hop_length,
        0,
    )

    patch_audio, patch_sr = sf.read(slice_out, dtype="float32")
    if patch_audio.ndim == 1:
        patch_audio = np.stack([patch_audio, patch_audio], axis=-1)

    if patch_sr != tgt_sr:
        import scipy.signal
        from math import gcd
        g = gcd(tgt_sr, patch_sr)
        c0 = scipy.signal.resample_poly(patch_audio[:, 0], tgt_sr // g, patch_sr // g)
        c1 = scipy.signal.resample_poly(patch_audio[:, 1], tgt_sr // g, patch_sr // g)
        patch_audio = np.stack([c0, c1], axis=-1)

    # Trim context padding from patch
    actual_pad_before = start_sec - (s_src / src_sr)
    trim_start = int(actual_pad_before * tgt_sr)
    core_len_target = max(128, int((end_sec - start_sec) * tgt_sr))

    patch_core = patch_audio[trim_start:trim_start + core_len_target]
    s_tgt = max(0, int(start_sec * tgt_sr))
    e_tgt = min(len(tgt_data), s_tgt + len(patch_core))
    seg_len = e_tgt - s_tgt
    if seg_len < 128:
        raise RuntimeError("Punch-In hedef sesle hizalanamadı.")

    patch_core = patch_core[:seg_len]

    # Match local RMS loudness gently so volume doesn't dip/jump at boundary
    orig_rms = float(np.sqrt(np.mean(tgt_data[s_tgt:e_tgt] ** 2)) + 1e-6)
    new_rms = float(np.sqrt(np.mean(patch_core ** 2)) + 1e-6)
    rms_ratio = float(np.clip(orig_rms / new_rms, 0.5, 2.0))
    patch_core *= rms_ratio

    fade = min(int(tgt_sr * 0.080), seg_len // 3)
    alpha = np.ones((seg_len, 1), dtype=np.float32)
    if fade > 1:
        alpha[:fade, 0] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        alpha[-fade:, 0] = np.linspace(1.0, 0.0, fade, dtype=np.float32)

    result = tgt_data.copy()
    result[s_tgt:e_tgt] = (1.0 - alpha) * result[s_tgt:e_tgt] + alpha * patch_core

    sf.write(target_ai_vocal_path, result.astype(np.float32), tgt_sr)
    for tmp in (slice_in, slice_out):
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass

    if progress_cb:
        progress_cb(f"[Punch-In V5] {start_sec:.1f}s - {end_sec:.1f}s bölümü pürüzsüz şekilde onarıldı!")
    return target_ai_vocal_path
