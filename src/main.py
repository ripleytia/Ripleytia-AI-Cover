import argparse
import gc
import hashlib
import json
import os
import sys

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# Ensure ONNX Runtime CUDA dependencies are loaded
_capi_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'venv', 'lib', 'site-packages', 'onnxruntime', 'capi')
if os.path.exists(_capi_dir):
    try:
        os.add_dll_directory(_capi_dir)
        os.environ['PATH'] = _capi_dir + ';' + os.environ.get('PATH', '')
    except Exception:
        pass
import shlex
import subprocess
from contextlib import suppress
from urllib.parse import urlparse, parse_qs
import re
import unicodedata
import gradio as gr
import librosa
import numpy as np
import soundfile as sf
import yt_dlp
from pedalboard import Pedalboard, Reverb, Compressor, HighpassFilter
from pedalboard.io import AudioFile
from pydub import AudioSegment

from mdx import run_mdx
from rvc import Config, load_hubert, get_vc, rvc_infer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

mdxnet_models_dir = os.path.join(BASE_DIR, 'mdxnet_models')
rvc_models_dir = os.path.join(BASE_DIR, 'rvc_models')
output_dir = os.path.join(BASE_DIR, 'song_output')


def safe_filename(name):
    tr_map = str.maketrans('çÇğĞıİöÖşŞüÜ', 'cCgGiIoOsSuU')
    name = name.translate(tr_map)
    name = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode('ascii')
    name = re.sub(r'[^\w\s-]', '', name).strip()
    return name or 'song'


def get_youtube_video_id(url, ignore_playlist=True):
    """
    Examples:
    http://youtu.be/SA2iWivDJiE
    http://www.youtube.com/watch?v=_oPAwA_Udwc&feature=feedu
    http://www.youtube.com/embed/SA2iWivDJiE
    http://www.youtube.com/v/SA2iWivDJiE?version=3&amp;hl=en_US
    """
    query = urlparse(url)
    if query.hostname == 'youtu.be':
        if query.path[1:] == 'watch':
            return query.query[2:]
        return query.path[1:]

    if query.hostname in {'www.youtube.com', 'youtube.com', 'music.youtube.com'}:
        if not ignore_playlist:
            # use case: get playlist id not current video in playlist
            with suppress(KeyError):
                return parse_qs(query.query)['list'][0]
        if query.path == '/watch':
            return parse_qs(query.query)['v'][0]
        if query.path[:7] == '/watch/':
            return query.path.split('/')[1]
        if query.path[:7] == '/embed/':
            return query.path.split('/')[2]
        if query.path[:3] == '/v/':
            return query.path.split('/')[2]

    # returns None for invalid YouTube url
    return None


def yt_download(link):
    from dataset_builder import get_modern_ytdlp_cmd
    vid_id = get_youtube_video_id(link) or "yt_song"
    out_dir = os.path.join(output_dir, vid_id)
    os.makedirs(out_dir, exist_ok=True)
    out_template = os.path.join(out_dir, f"{vid_id}_orig.%(ext)s")
    target_mp3 = os.path.join(out_dir, f"{vid_id}_orig.mp3")

    cmd = get_modern_ytdlp_cmd() + [
        "--no-playlist",
        "--no-check-certificate",
        "--no-warnings",
        "-f",
        "bestaudio/best",
        "-x",
        "--audio-format",
        "mp3",
        "-o",
        out_template,
        link,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    if os.path.exists(target_mp3):
        return target_mp3
    for f in os.listdir(out_dir):
        if f.startswith(f"{vid_id}_orig.") and f.lower().endswith((".mp3", ".wav", ".m4a", ".webm")):
            return os.path.join(out_dir, f)
    raise RuntimeError(f"YouTube indirme hatası: {(res.stdout or '').strip()}")


def raise_exception(error_msg, is_webui):
    if is_webui:
        raise gr.Error(error_msg)
    else:
        raise Exception(error_msg)


def get_rvc_model(voice_model, is_webui):
    rvc_model_filename, rvc_index_filename = None, None
    model_dir = os.path.join(rvc_models_dir, voice_model)
    for file in os.listdir(model_dir):
        ext = os.path.splitext(file)[1]
        if ext == '.pth':
            rvc_model_filename = file
        if ext == '.index':
            rvc_index_filename = file

    if rvc_model_filename is None:
        error_msg = f'No model file exists in {model_dir}.'
        raise_exception(error_msg, is_webui)

    return os.path.join(model_dir, rvc_model_filename), os.path.join(model_dir, rvc_index_filename) if rvc_index_filename else ''


def _is_audible_wav(path, min_peak=0.002):
    if not path or not os.path.isfile(path):
        return False
    try:
        if os.path.getsize(path) <= 4096:
            return False
        import soundfile as sf
        info = sf.info(path)
        if info.frames < 100:
            return False
        data, _ = sf.read(path, dtype='float32')
        return float(np.max(np.abs(data))) > min_peak
    except Exception:
        return False


def get_audio_paths(song_dir, uvr_model=None, v5_flags=None):
    manifest_path = os.path.join(song_dir, 'cache_manifest.json')
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, 'r', encoding='utf-8') as f:
                manifest = json.load(f)
            if uvr_model is not None and manifest.get('uvr_model') and manifest.get('uvr_model') != uvr_model:
                return None, None, None, None
            if v5_flags is not None and uvr_model in ("UVR5 Special 4", "UVR5 Special 5"):
                if manifest.get('v5_flags') != v5_flags:
                    return None, None, None, None
            paths = (
                manifest.get('orig_song_path'),
                manifest.get('instrumentals_path'),
                manifest.get('main_vocals_dereverb_path'),
                manifest.get('backup_vocals_path'),
            )
            if all(p and os.path.exists(p) for p in paths):
                # Guard against corrupt/silent cached vocal or instrumental
                if _is_audible_wav(paths[1]) and _is_audible_wav(paths[2]):
                    return paths
                print("[Önbellek Uyarısı] Önbellekteki vokal veya enstrümantal sessiz/bozuk göründü, yeniden işleniyor...")
                return None, None, None, None
        except Exception:
            pass

    orig_song_path = None
    instrumentals_path = None
    main_vocals_dereverb_path = None
    backup_vocals_path = None

    for file in os.listdir(song_dir):
        # 1) Instrumental Matching
        if file.endswith('_Instrumental.wav'):
            instrumentals_path = os.path.join(song_dir, file)
            orig_song_path = instrumentals_path.replace('_Instrumental.wav', '')
        elif '_(Instrumental)_' in file and ('melband_roformer' in file or 'mel_band_roformer_instrumental' in file):
            instrumentals_path = os.path.join(song_dir, file)
            orig_song_path = instrumentals_path.split('_(Instrumental)_')[0]

        # 2) Vocal Matching
        if file.endswith('_Vocals_Main_DeReverb.wav') or file.endswith('_DeReverb_Aggressive.wav') or file.endswith('_DeReverb.wav'):
            main_vocals_dereverb_path = os.path.join(song_dir, file)
        elif '_(Vocals)_' in file and ('bs_roformer' in file or 'dereverb_mel_band_roformer' in file or 'mel_band_roformer_vocals_becruily' in file):
            main_vocals_dereverb_path = os.path.join(song_dir, file)

        # 3) Backup Vocals
        if file.endswith('_Vocals_Backup.wav') or file.endswith('empty_backup.wav'):
            backup_vocals_path = os.path.join(song_dir, file)

    return orig_song_path, instrumentals_path, main_vocals_dereverb_path, backup_vocals_path


def convert_to_stereo(audio_path):
    wave, sr = librosa.load(audio_path, mono=False, sr=44100)

    # check if mono
    if type(wave[0]) != np.ndarray:
        stereo_path = f'{os.path.splitext(audio_path)[0]}_stereo.wav'
        command = ['ffmpeg', '-y', '-loglevel', 'error', '-i', audio_path, '-ac', '2', '-f', 'wav', stereo_path]
        subprocess.run(command)
        return stereo_path
    else:
        return audio_path


def pitch_shift(audio_path, pitch_change):
    output_path = f'{os.path.splitext(audio_path)[0]}_p{pitch_change}.wav'
    if not os.path.exists(output_path):
        y, sr = sf.read(audio_path)
        is_multichannel = y.ndim > 1
        audio = y.T if is_multichannel else y
        y_shifted = librosa.effects.pitch_shift(audio, sr=sr, n_steps=float(pitch_change))
        if is_multichannel:
            y_shifted = y_shifted.T
        sf.write(output_path, y_shifted, sr)

    return output_path


def get_hash(filepath):
    with open(filepath, 'rb') as f:
        file_hash = hashlib.blake2b()
        while chunk := f.read(8192):
            file_hash.update(chunk)

    return file_hash.hexdigest()[:11]


def display_progress(message, percent, is_webui, progress=None):
    if is_webui:
        progress(percent, desc=message)
    else:
        print(message)


def preprocess_song(song_input, mdx_model_params, song_id, is_webui, input_type, aggressive_dereverb=False, uvr_model="Default RVC", progress=None,
                    enable_pre_restore=True, enable_crowd_removal=False, enable_tta=False, enable_6stem=False, force_reprocess=False):
    keep_orig = False
    if input_type == 'yt':
        display_progress('[~] Downloading song...', 0, is_webui, progress)
        song_link = song_input.split('&')[0]
        orig_song_path = yt_download(song_link)
    elif input_type == 'local':
        orig_song_path = song_input
        keep_orig = True
    else:
        orig_song_path = None

    song_output_dir = os.path.join(output_dir, song_id)
    orig_song_path = convert_to_stereo(orig_song_path)

    # V5 Pre-UVR Audio Restoration (De-Clipper & MP3 Artifact Smoothing)
    clean_input_for_uvr = orig_song_path
    if enable_pre_restore:
        try:
            from audio_restorer_v5 import restore_input_audio_v5
            restored_wav = os.path.join(song_output_dir, f"{song_id}_pre_restored.wav")
            if not force_reprocess and _is_audible_wav(restored_wav):
                clean_input_for_uvr = restored_wav
            else:
                clean_input_for_uvr = restore_input_audio_v5(
                    orig_song_path, restored_wav, enable_declip=True, enable_deartifact=True,
                    progress_cb=lambda msg: display_progress(msg, 0.04, is_webui, progress)
                )
        except Exception as pre_err:
            print(f"[Pre-Restore Uyarisi] {pre_err}")

    uvr5_models_dir = mdxnet_models_dir

    def _ensure_mdxc_patched():
        try:
            from audio_separator.separator import Separator
            from uvr_model_support import patch_model_catalog
            patch_model_catalog(Separator)
            try:
                from audio_separator.separator.architectures.mdxc_separator import MDXCSeparator
                if not hasattr(MDXCSeparator, '_patched_by_ripleytia'):
                    original_demix = MDXCSeparator.demix
                    def patched_demix(self, mix):
                        res = original_demix(self, mix)
                        if isinstance(res, dict):
                            return res
                        return {self.primary_stem_name: res, self.secondary_stem_name: res}
                    MDXCSeparator.demix = patched_demix
                    MDXCSeparator._patched_by_ripleytia = True
            except Exception as e:
                print(f'Patch warning: {e}')
            return Separator
        except ImportError:
            raise_exception("Gerekli kutuphaneler eksik. Lutfen 'pip install audio-separator' komutunu calistirin.", is_webui)

    def _clear_cuda():
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    stems_6_paths = {}

    def _find_stem_path(output_files, stem_name, base_dir=song_output_dir):
        needle = f"({stem_name.lower()})"
        matches = [os.path.join(base_dir, name) for name in output_files if needle in os.path.basename(name).lower()]
        if not matches:
            raise RuntimeError(f"{uvr_model} output stem not found: {stem_name}; files={output_files}")
        return matches[0]

    def _find_cached_stem(base_input, stem_tag, model_key):
        if force_reprocess:
            return None
        base_stem = os.path.splitext(os.path.basename(base_input))[0]
        model_prefix = os.path.splitext(model_key)[0].lower()
        target_tag = f"({stem_tag.lower()})"
        for fn in os.listdir(song_output_dir):
            fl = fn.lower()
            if fl.endswith('.wav') and fn.startswith(base_stem) and target_tag in fl and model_prefix[:18] in fl:
                cand = os.path.join(song_output_dir, fn)
                if _is_audible_wav(cand):
                    return cand
        return None

    def _run_crowd_and_denoise(SeparatorCls, cur_vocals, cur_inst, label_prefix):
        if not enable_crowd_removal:
            return cur_vocals, cur_inst
        display_progress(f'[~] [{label_prefix}] Konser & Seyirci Alkış İmhası (Crowd HQ + DeNoise) çalışıyor...', 0.31, is_webui, progress)
        try:
            sep_cr_v = SeparatorCls(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, output_single_stem='No Crowd')
            sep_cr_v.load_model(model_filename='UVR-MDX-NET_Crowd_HQ_1.onnx')
            res_cr_v = sep_cr_v.separate(cur_vocals)
            clean_v_cand = [
                os.path.join(song_output_dir, f) for f in res_cr_v
                if '(no crowd)' in os.path.basename(f).lower() and _is_audible_wav(os.path.join(song_output_dir, f))
            ]
            if clean_v_cand:
                cur_vocals = clean_v_cand[0]
            res_cr_i = sep_cr_v.separate(cur_inst)
            clean_i_cand = [
                os.path.join(song_output_dir, f) for f in res_cr_i
                if '(no crowd)' in os.path.basename(f).lower() and _is_audible_wav(os.path.join(song_output_dir, f))
            ]
            if clean_i_cand:
                cur_inst = clean_i_cand[0]
            del sep_cr_v
            _clear_cuda()
        except Exception as cr_err:
            print(f"[Crowd HQ Uyarisi] {cr_err}")

        try:
            sep_dn = SeparatorCls(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir)
            sep_dn.load_model(model_filename='UVR-DeNoise.pth')
            res_dn = sep_dn.separate(cur_vocals)
            # UVR-DeNoise emits '(Noise)' (pure noise hiss!) and '(No Noise)' or '(Instrumental)' (clean vocal!)
            dn_cand = [
                os.path.join(song_output_dir, f) for f in res_dn
                if '(noise)' not in os.path.basename(f).lower()
                and ('(no noise)' in os.path.basename(f).lower() or '(instrumental)' in os.path.basename(f).lower())
                and _is_audible_wav(os.path.join(song_output_dir, f))
            ]
            if dn_cand:
                cur_vocals = dn_cand[0]
            del sep_dn
            _clear_cuda()
        except Exception as dn_err:
            print(f"[DeNoise Uyarisi] {dn_err}")
        return cur_vocals, cur_inst

    def _run_dereverb_and_shield(SeparatorCls, lead_wav, use_double_pass, shield_out_name):
        from vocal_shield import apply_spectral_shield_v3
        dereverb_in = lead_wav
        if use_double_pass:
            try:
                sep_de = SeparatorCls(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir)
                sep_de.load_model(model_filename='UVR-De-Echo-Normal.pth')
                res_de = sep_de.separate(dereverb_in)
                no_echo = [os.path.join(song_output_dir, f) for f in res_de if 'no echo' in os.path.basename(f).lower()]
                if no_echo:
                    dereverb_in = no_echo[0]
                del sep_de
                _clear_cuda()
            except Exception as de_err:
                print(f"[De-Echo Uyarisi] {de_err}")

        sep5 = SeparatorCls(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, output_single_stem='noreverb', mdxc_params={"segment_size": 256, "batch_size": 1, "overlap": 4, "override_model_segment_size": False})
        sep5.load_model(model_filename='dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt')
        sep5.model_instance.primary_stem_name = 'noreverb'
        sep5.model_instance.secondary_stem_name = 'reverb'
        res5 = sep5.separate(dereverb_in)
        try:
            dereverb_stage1 = _find_stem_path(res5, 'noreverb')
        except Exception:
            dereverb_stage1 = os.path.join(song_output_dir, res5[0])
        del sep5
        _clear_cuda()

        dereverb_stage2 = dereverb_stage1
        if use_double_pass:
            try:
                sep5b = SeparatorCls(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, output_single_stem='noreverb', mdxc_params={"segment_size": 256, "batch_size": 1, "overlap": 2, "override_model_segment_size": False})
                sep5b.load_model(model_filename='deverb_bs_roformer_8_384dim_10depth.ckpt')
                sep5b.model_instance.primary_stem_name = 'noreverb'
                sep5b.model_instance.secondary_stem_name = 'reverb'
                res5b = sep5b.separate(dereverb_stage1)
                dereverb_stage2 = _find_stem_path(res5b, 'noreverb')
                del sep5b
                _clear_cuda()
            except Exception:
                pass

        out_protected = os.path.join(song_output_dir, shield_out_name)
        return apply_spectral_shield_v3(
            ref_path=lead_wav,
            proc_path=dereverb_stage2,
            output_path=out_protected,
            stem_label='Lead Vokal',
            mode='dereverb',
            progress_cb=lambda msg: display_progress(msg, 0.39, is_webui, progress),
        )

    def _run_optional_6stem(inst_wav, label_prefix):
        if not enable_6stem:
            return {}
        display_progress(f'[~] [{label_prefix}] Davul, Bas, Gitar, Piyano ve Yaylılar ayrıştırılıyor...', 0.41, is_webui, progress)
        try:
            from uvr_model_support import run_demucs_6stem_py39
            stems_dir = os.path.join(song_output_dir, 'stems_6')
            res_6 = run_demucs_6stem_py39(
                input_wav=inst_wav,
                stems_dir=stems_dir,
                models_dir=uvr5_models_dir,
            )
            print(f"[+] [6-Stem Demucs] {len(res_6)} bağımsız enstrüman kanalı hazır!")
            _clear_cuda()
            return res_6
        except Exception as st6_err:
            print(f"[6-Stem Demucs Uyarisi] {st6_err}")
            return {}

    if uvr_model == "UVR5 Special 5":
        Separator = _ensure_mdxc_patched()
        v5_overlap = 8 if enable_tta else 4
        s5_params = {"segment_size": 256, "batch_size": 1, "overlap": v5_overlap, "override_model_segment_size": False}
        ro_std = {"segment_size": 256, "batch_size": 1, "overlap": 4, "override_model_segment_size": False}

        from vocal_shield import (
            compute_multi_model_spectral_ensemble,
            apply_ms_debleed_v5,
            measure_track_reverb_ratio,
            fuse_karaoke_consensus_v5,
        )

        s5_vocals_fused = os.path.join(song_output_dir, f"{song_id}_UVR5Special5_VocalEnsemble.wav")
        s5_inst_fused = os.path.join(song_output_dir, f"{song_id}_UVR5Special5_InstEnsemble.wav")
        s5_vocals_ms = os.path.join(song_output_dir, f"{song_id}_UVR5Special5_VocalMSClean.wav")
        s5_stage_meta_p = os.path.join(song_output_dir, f"{song_id}_s5_stage4.json")
        s5_stage4_key = {"tta": bool(enable_tta), "pre_restore": bool(enable_pre_restore)}

        stage4_cached = False
        if not force_reprocess and os.path.exists(s5_stage_meta_p) and _is_audible_wav(s5_vocals_ms) and _is_audible_wav(s5_inst_fused):
            try:
                with open(s5_stage_meta_p, 'r', encoding='utf-8') as smf:
                    if json.load(smf) == s5_stage4_key:
                        stage4_cached = True
            except Exception:
                stage4_cached = False

        if stage4_cached:
            display_progress('[~] [UVR5 Special 5] Aşama 1-4 önbellekten yüklendi (Roformer + Ensemble atlandı ⚡)!', 0.29, is_webui, progress)
            vocals_path = s5_vocals_ms
            instrumentals_path = s5_inst_fused
        else:
            vocal_candidates = []
            inst_candidates = []

            # Stage 1/7: BS-Roformer Revive3e by Unwa (fallback: BS-Roformer 1297)
            c_v1 = _find_cached_stem(clean_input_for_uvr, 'Vocals', 'bs_roformer_revive3e')
            c_i1 = _find_cached_stem(clean_input_for_uvr, 'Instrumental', 'bs_roformer_revive3e')
            tta_cached = os.path.join(song_output_dir, f"{os.path.splitext(os.path.basename(clean_input_for_uvr))[0]}_TTA_Vocals.wav")
            if not force_reprocess and c_v1 and c_i1 and (not enable_tta or _is_audible_wav(tta_cached)):
                display_progress('[~] [UVR5 Special 5 - 1/7] BS-Roformer Revive3e önbellekten alındı!', 0.08, is_webui, progress)
                s5_v1 = tta_cached if (enable_tta and _is_audible_wav(tta_cached)) else c_v1
                s5_i1 = c_i1
            else:
                display_progress('[~] [UVR5 Special 5 - 1/7] BS-Roformer Revive3e (Bleedless SOTA) çalıştırılıyor...', 0.05, is_webui, progress)
                sep1 = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, mdxc_params=s5_params)
                try:
                    sep1.load_model(model_filename='bs_roformer_revive3e.ckpt')
                except Exception as rev_err:
                    print(f"[BS-Roformer Revive3e Fallback -> 1297] {rev_err}")
                    sep1.load_model(model_filename='model_bs_roformer_ep_317_sdr_12.9755.ckpt')
                res1 = sep1.separate(clean_input_for_uvr)
                s5_v1 = _find_stem_path(res1, 'Vocals')
                s5_i1 = _find_stem_path(res1, 'Instrumental')
                if enable_tta:
                    try:
                        from audio_restorer_v5 import apply_tta_pitch_separation
                        display_progress('[~] [UVR5 Special 5 - TTA ±2st] Frekans maskelemesi kırılıyor...', 0.08, is_webui, progress)
                        tta_v = apply_tta_pitch_separation(sep1, clean_input_for_uvr, song_output_dir, stem_target='Vocals', progress_cb=lambda m: display_progress(m, 0.09, is_webui, progress))
                        if tta_v and _is_audible_wav(tta_v):
                            s5_v1 = tta_v
                    except Exception as tta_err:
                        print(f"[TTA Uyarisi] {tta_err}")
                del sep1
                _clear_cuda()
            vocal_candidates.append(s5_v1)
            inst_candidates.append(s5_i1)

            # Stage 2/7: Unwa MelBand Big Beta 6X (Fullness) + Becruily Vocals & Inst
            c_v2 = _find_cached_stem(clean_input_for_uvr, 'Vocals', 'big_beta6x') or _find_cached_stem(clean_input_for_uvr, 'Vocals', 'melband_roformer_instvox_duality_v2')
            c_i2 = _find_cached_stem(clean_input_for_uvr, 'Instrumental', 'big_beta6x') or _find_cached_stem(clean_input_for_uvr, 'Instrumental', 'melband_roformer_instvox_duality_v2')
            if not force_reprocess and c_v2 and c_i2:
                display_progress('[~] [UVR5 Special 5 - 2/7] Unwa Big Beta 6X önbellekten alındı!', 0.13, is_webui, progress)
                vocal_candidates.append(c_v2)
                inst_candidates.append(c_i2)
            else:
                display_progress('[~] [UVR5 Special 5 - 2/7] Unwa Big Beta 6X & Becruily (Fullness + Netlik) çalıştırılıyor...', 0.13, is_webui, progress)
                sep2 = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, mdxc_params=ro_std)
                try:
                    sep2.load_model(model_filename='big_beta6x.ckpt')
                except Exception as bb_err:
                    print(f"[Big Beta 6X Fallback -> Duality V2] {bb_err}")
                    sep2.load_model(model_filename='melband_roformer_instvox_duality_v2.ckpt')
                res2 = sep2.separate(clean_input_for_uvr)
                vocal_candidates.append(_find_stem_path(res2, 'Vocals'))
                inst_candidates.append(_find_stem_path(res2, 'Instrumental'))
                del sep2
                _clear_cuda()

            for model_fn, stem_key, target_list in (
                ('mel_band_roformer_vocals_becruily.ckpt', 'Vocals', vocal_candidates),
                ('mel_band_roformer_instrumental_becruily.ckpt', 'Instrumental', inst_candidates),
                ('melband_roformer_inst_v2.ckpt', 'Instrumental', inst_candidates),
            ):
                cached_b = _find_cached_stem(clean_input_for_uvr, stem_key, model_fn)
                if not force_reprocess and cached_b:
                    target_list.append(cached_b)
                    continue
                try:
                    sep_b = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, output_single_stem=stem_key, mdxc_params=ro_std)
                    sep_b.load_model(model_filename=model_fn)
                    res_b = sep_b.separate(clean_input_for_uvr)
                    target_list.append(_find_stem_path(res_b, stem_key))
                    del sep_b
                    _clear_cuda()
                except Exception as b_err:
                    print(f"[Special 5 - {model_fn} atlandı] {b_err}")

            # Stage 3/7: Cross-Architecture MDX23C 8KFFT HQ 2 + Demucs v4 htdemucs_ft (Time-Domain Richness)
            c_v3 = _find_cached_stem(clean_input_for_uvr, 'Vocals', 'MDX23C-8KFFT-InstVoc_HQ_2')
            c_i3 = _find_cached_stem(clean_input_for_uvr, 'Instrumental', 'MDX23C-8KFFT-InstVoc_HQ_2')
            if not force_reprocess and c_v3 and c_i3:
                vocal_candidates.append(c_v3)
                inst_candidates.append(c_i3)
            else:
                display_progress('[~] [UVR5 Special 5 - 3/7] Çapraz Mimari: MDX23C 8KFFT + HTDemucs_ft çalışıyor...', 0.20, is_webui, progress)
                try:
                    sep3 = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, mdxc_params=ro_std)
                    sep3.load_model(model_filename='MDX23C-8KFFT-InstVoc_HQ_2.ckpt')
                    res3 = sep3.separate(clean_input_for_uvr)
                    vocal_candidates.append(_find_stem_path(res3, 'Vocals'))
                    inst_candidates.append(_find_stem_path(res3, 'Instrumental'))
                    del sep3
                    _clear_cuda()
                except Exception as mdx23_err:
                    print(f"[MDX23C Uyarisi] {mdx23_err}")

            c_dm = _find_cached_stem(clean_input_for_uvr, 'Instrumental', 'htdemucs_ft')
            if not force_reprocess and c_dm:
                inst_candidates.append(c_dm)
            else:
                try:
                    from uvr_model_support import run_demucs_4stem_py39
                    dm4 = run_demucs_4stem_py39(clean_input_for_uvr, song_output_dir, uvr5_models_dir, model_name='htdemucs_ft')
                    if dm4.get('instrumental'):
                        inst_candidates.append(dm4['instrumental'])
                except Exception as dm_err:
                    print(f"[HTDemucs_ft Uyarisi] {dm_err}")

            # Stage 4/7: Complex STFT Cross-Architecture Consensus + Mid-Side Stereo De-Bleed V5
            display_progress('[~] [UVR5 Special 5 - 4/7] STFT Konsensüs & Mid-Side (M/S) Stereo De-Bleed...', 0.26, is_webui, progress)
            w_v_low = [0.34, 0.32, 0.20, 0.14][:len(vocal_candidates)]
            w_v_high = [0.30, 0.24, 0.22, 0.24][:len(vocal_candidates)]
            vocals_path = compute_multi_model_spectral_ensemble(
                vocal_candidates, s5_vocals_fused, mode='vocal', weights_low=w_v_low, weights_high=w_v_high,
                progress_cb=lambda m: display_progress(m, 0.27, is_webui, progress)
            )

            w_i_low = [0.28, 0.24, 0.18, 0.14, 0.08, 0.08][:len(inst_candidates)]
            w_i_high = [0.28, 0.24, 0.20, 0.14, 0.10, 0.04][:len(inst_candidates)]
            instrumentals_path = compute_multi_model_spectral_ensemble(
                inst_candidates, s5_inst_fused, mode='instrumental', weights_low=w_i_low, weights_high=w_i_high,
                progress_cb=lambda m: display_progress(m, 0.28, is_webui, progress)
            )

            vocals_path = apply_ms_debleed_v5(
                vocals_path, instrumentals_path, output_path=s5_vocals_ms,
                progress_cb=lambda m: display_progress(m, 0.29, is_webui, progress)
            )
            try:
                with open(s5_stage_meta_p, 'w', encoding='utf-8') as smf:
                    json.dump(s5_stage4_key, smf)
            except Exception:
                pass

        # Stage 5/7: Conditional Concert / Crowd & Applause Removal + DeNoise
        vocals_path, instrumentals_path = _run_crowd_and_denoise(Separator, vocals_path, instrumentals_path, "UVR5 Special 5 - 5/7")

        # Stage 6/7: Multi-Karaoke Consensus (Gabox + Aufr33-Viperx + Becruily Karaoke) + Acoustic Guard
        display_progress('[~] [UVR5 Special 5 - 6/7] Üçlü Karaoke Konsensüsü & Akustik Koruma...', 0.34, is_webui, progress)
        karaoke_leads = []
        for k_fn in (
            'mel_band_roformer_karaoke_gabox.ckpt',
            'mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt',
            'mel_band_roformer_karaoke_becruily.ckpt',
        ):
            try:
                sep_k = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, output_single_stem='Vocals', mdxc_params=ro_std)
                sep_k.load_model(model_filename=k_fn)
                res_k = sep_k.separate(vocals_path)
                karaoke_leads.append(_find_stem_path(res_k, 'Vocals'))
                del sep_k
                _clear_cuda()
            except Exception as k_err:
                print(f"[Special 5 Karaoke - {k_fn} atlandı] {k_err}")

        main_vocals_path = os.path.join(song_output_dir, f"{song_id}_UVR5Special5_LeadConsensus.wav")
        backup_vocals_path = os.path.join(song_output_dir, f"{song_id}_Vocals_Backup.wav")
        main_vocals_path, backup_vocals_path = fuse_karaoke_consensus_v5(
            karaoke_leads, vocals_path, main_vocals_path, backup_vocals_path,
            progress_cb=lambda m: display_progress(m, 0.36, is_webui, progress)
        )

        # Stage 7/7: Adaptive De-Reverb + Shield V3 + Optional 6-Stem Demucs
        reverb_score = measure_track_reverb_ratio(main_vocals_path)
        use_double = bool(enable_crowd_removal or aggressive_dereverb or reverb_score >= 0.35)
        mode_desc = "Çift Geçişli Ağır" if use_double else "Nazik Nefes Korumalı Tek Geçiş"
        display_progress(f'[~] [UVR5 Special 5 - 7/7] Adaptif De-Reverb (Yankı Skoru: {reverb_score:.2f} -> {mode_desc})...', 0.38, is_webui, progress)
        main_vocals_dereverb_path = _run_dereverb_and_shield(Separator, main_vocals_path, use_double, f"{song_id}_UVR5Special5_LeadDryProtected.wav")
        stems_6_paths = _run_optional_6stem(instrumentals_path, "UVR5 Special 5 - 6-Stem")

    elif uvr_model == "UVR5 Special 4":
        Separator = _ensure_mdxc_patched()
        v5_overlap = 8 if enable_tta else 4
        special4_params = {"segment_size": 256, "batch_size": 1, "overlap": v5_overlap, "override_model_segment_size": False}

        def _s4_stem_path(output_files, stem_name, base_dir=song_output_dir):
            return _find_stem_path(output_files, stem_name, base_dir=base_dir)

        vocal_candidates = []
        inst_candidates = []

        # Stage 1: BS-Roformer 1297 (Ultra High-SDR Base Architecture)
        display_progress('[~] [UVR5 Special 4 - 1/6] BS-Roformer 1297 (SDR 12.97) ile ana vokal/enstrüman ayrımı...', 0.06, is_webui, progress)
        sep1 = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, mdxc_params=special4_params)
        sep1.load_model(model_filename='model_bs_roformer_ep_317_sdr_12.9755.ckpt')
        res1 = sep1.separate(clean_input_for_uvr)
        bs_vocals = _s4_stem_path(res1, 'Vocals')
        bs_inst = _s4_stem_path(res1, 'Instrumental')
        if enable_tta:
            try:
                from audio_restorer_v5 import apply_tta_pitch_separation
                display_progress('[~] [UVR5 Special 4 - TTA ±2st] İnatçı frekans maskeleme kırılıyor...', 0.09, is_webui, progress)
                tta_v = apply_tta_pitch_separation(sep1, clean_input_for_uvr, song_output_dir, stem_target='Vocals', progress_cb=lambda m: display_progress(m, 0.10, is_webui, progress))
                if tta_v:
                    bs_vocals = tta_v
            except Exception as tta_err:
                print(f"[TTA Uyarisi] {tta_err}")
        vocal_candidates.append(bs_vocals)
        inst_candidates.append(bs_inst)
        del sep1
        _clear_cuda()

        # Stage 2: MelBand InstVoc Duality V2 + MelBand Inst V2 (Complementary Roformer Architecture)
        display_progress('[~] [UVR5 Special 4 - 2/6] InstVoc Duality V2 & Inst V2 ile faz/enstrüman referansı...', 0.14, is_webui, progress)
        sep2 = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, mdxc_params={"segment_size": 256, "batch_size": 1, "overlap": 4, "override_model_segment_size": False})
        sep2.load_model(model_filename='melband_roformer_instvox_duality_v2.ckpt')
        res2 = sep2.separate(clean_input_for_uvr)
        vocal_candidates.append(_s4_stem_path(res2, 'Vocals'))
        inst_candidates.append(_s4_stem_path(res2, 'Instrumental'))
        del sep2
        _clear_cuda()

        if os.path.exists(os.path.join(uvr5_models_dir, 'melband_roformer_inst_v2.ckpt')):
            try:
                sep2b = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, output_single_stem='Instrumental', mdxc_params={"segment_size": 256, "batch_size": 1, "overlap": 4, "override_model_segment_size": False})
                sep2b.load_model(model_filename='melband_roformer_inst_v2.ckpt')
                res2b = sep2b.separate(clean_input_for_uvr)
                inst_candidates.append(_s4_stem_path(res2b, 'Instrumental'))
                del sep2b
                _clear_cuda()
            except Exception as iv2_e:
                print(f"[InstV2 Uyarisi] {iv2_e}")

        # Stage 3: Cross-Architecture MDX23C-8KFFT-InstVoc HQ 2 (Breaks guitar/cymbal bleed)
        display_progress('[~] [UVR5 Special 4 - 3/6] MDX23C 8KFFT HQ 2 (Çapraz Sinir Ağı) çalıştırılıyor...', 0.20, is_webui, progress)
        try:
            sep3 = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, output_single_stem='Vocals', mdxc_params={"segment_size": 256, "batch_size": 1, "overlap": 4, "override_model_segment_size": False})
            sep3.load_model(model_filename='MDX23C-8KFFT-InstVoc_HQ_2.ckpt')
            res3 = sep3.separate(clean_input_for_uvr)
            vocal_candidates.append(_s4_stem_path(res3, 'Vocals'))
            del sep3
            _clear_cuda()
        except Exception as mdx23_err:
            print(f"[MDX23C Fallback] Kimberley MelBand kullaniliyor: {mdx23_err}")
            try:
                sep3f = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, output_single_stem='Vocals', mdxc_params={"segment_size": 256, "batch_size": 1, "overlap": 4, "override_model_segment_size": False})
                sep3f.load_model(model_filename='vocals_mel_band_roformer.ckpt')
                res3f = sep3f.separate(clean_input_for_uvr)
                vocal_candidates.append(_s4_stem_path(res3f, 'Vocals'))
                del sep3f
                _clear_cuda()
            except Exception as kim_err:
                print(f"[Kimberley Fallback Uyarisi] {kim_err}")

        # Stage 4: STFT Complex Frequency-Domain Ensemble Merging (Vocal Shield V3)
        display_progress('[~] [UVR5 Special 4 - 4/6] STFT Spektral & Faz Bazlı Çapraz Mimari Konsensüsü (Shield V3)...', 0.26, is_webui, progress)
        from vocal_shield import compute_multi_model_spectral_ensemble
        s4_vocals_fused = os.path.join(song_output_dir, f"{song_id}_UVR5Special4_VocalSpectralEnsemble.wav")
        w_v_low = [0.45, 0.35, 0.20][:len(vocal_candidates)]
        w_v_high = [0.35, 0.25, 0.40][:len(vocal_candidates)]
        vocals_path = compute_multi_model_spectral_ensemble(
            vocal_candidates, s4_vocals_fused, mode='vocal', weights_low=w_v_low, weights_high=w_v_high,
            progress_cb=lambda m: display_progress(m, 0.27, is_webui, progress)
        )

        s4_inst_fused = os.path.join(song_output_dir, f"{song_id}_UVR5Special4_InstSpectralEnsemble.wav")
        instrumentals_path = compute_multi_model_spectral_ensemble(
            inst_candidates, s4_inst_fused, mode='instrumental',
            progress_cb=lambda m: display_progress(m, 0.28, is_webui, progress)
        )

        # Stage 5: Conditional Concert / Crowd & Applause Removal + DeNoise
        vocals_path, instrumentals_path = _run_crowd_and_denoise(Separator, vocals_path, instrumentals_path, "UVR5 Special 4 - 5/6")

        # Stage 6: Karaoke Lead/Backup + Dry-Core Dual-Stage De-Echo / De-Reverb
        display_progress('[~] [UVR5 Special 4 - 6/6] Lead/Back Vokal Ayrımı & Kuru Çekirdek Korumalı Çift De-Reverb...', 0.35, is_webui, progress)
        sep4 = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, mdxc_params={"segment_size": 256, "batch_size": 1, "overlap": 4, "override_model_segment_size": False})
        sep4.load_model(model_filename='mel_band_roformer_karaoke_gabox.ckpt')
        res4 = sep4.separate(vocals_path)
        main_vocals_path = _s4_stem_path(res4, 'Vocals')
        backup_vocals_path = _s4_stem_path(res4, 'Instrumental')
        del sep4
        _clear_cuda()

        main_vocals_dereverb_path = _run_dereverb_and_shield(
            Separator, main_vocals_path, bool(aggressive_dereverb or enable_crowd_removal), f"{song_id}_UVR5Special4_LeadDryProtected.wav"
        )
        stems_6_paths = _run_optional_6stem(instrumentals_path, "UVR5 Special 4 - 6-Stem")

    elif uvr_model == "UVR5 Special 3":
        Separator = _ensure_mdxc_patched()
        special3_params = {"segment_size": 256, "batch_size": 1, "overlap": 4, "override_model_segment_size": False}

        def _special3_stem_path(output_files, stem_name):
            needle = f"({stem_name.lower()})"
            matches = [os.path.join(song_output_dir, name) for name in output_files if needle in os.path.basename(name).lower()]
            if not matches:
                raise RuntimeError(f"UVR5 Special 3 output stem not found: {stem_name}; files={output_files}")
            return matches[0]

        display_progress('[~] [UVR5 Special 3 - 1/5] BS-Roformer 1296 ile yüksek kaliteli temel vokal/enstrüman ayrımı...', 0.08, is_webui, progress)
        sep1 = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, mdxc_params=special3_params)
        sep1.load_model(model_filename='model_bs_roformer_ep_368_sdr_12.9628.ckpt')
        res1 = sep1.separate(orig_song_path)
        vocals_reference_path = _special3_stem_path(res1, 'Vocals')
        instrumentals_path = _special3_stem_path(res1, 'Instrumental')
        del sep1
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        display_progress('[~] [UVR5 Special 3 - 2/5] InstVoc Duality V2 ile bağımsız enstrüman/vokal referansı...', 0.16, is_webui, progress)
        sep2 = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, mdxc_params=special3_params)
        sep2.load_model(model_filename='melband_roformer_instvox_duality_v2.ckpt')
        res2 = sep2.separate(orig_song_path)
        duality_vocals_path = _special3_stem_path(res2, 'Vocals')
        duality_instrumentals_path = _special3_stem_path(res2, 'Instrumental')
        del sep2
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        display_progress('[~] [UVR5 Special 3 - 3/5] Kimberley MelBand Vocals ile ayrıntılı ana vokal çıkarımı...', 0.24, is_webui, progress)
        sep3 = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, output_single_stem='Vocals', mdxc_params=special3_params)
        sep3.load_model(model_filename='vocals_mel_band_roformer.ckpt')
        res3 = sep3.separate(orig_song_path)
        vocals_candidate_path = _special3_stem_path(res3, 'Vocals')
        del sep3
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        display_progress('[~] [UVR5 Special 3] İki bağımsız referansla vokal ve enstrüman kayıpları korunuyor...', 0.30, is_webui, progress)
        from vocal_shield import apply_vocal_rescue_shield
        consensus_vocals_path = os.path.join(song_output_dir, f"{song_id}_UVR5Special3_VocalConsensus.wav")
        vocals_path = apply_vocal_rescue_shield(
            ref_path=vocals_reference_path,
            proc_path=vocals_candidate_path,
            output_path=consensus_vocals_path,
            stem_label='Vokal',
            progress_cb=lambda msg: display_progress(msg, 0.31, is_webui, progress),
        )
        rescued_instrumentals_path = os.path.join(song_output_dir, f"{song_id}_UVR5Special3_InstrumentalRescued.wav")
        instrumentals_path = apply_vocal_rescue_shield(
            ref_path=duality_instrumentals_path,
            proc_path=instrumentals_path,
            output_path=rescued_instrumentals_path,
            stem_label='Enstrüman',
            progress_cb=lambda msg: display_progress(msg, 0.32, is_webui, progress),
        )

        display_progress('[~] [UVR5 Special 3 - 4/5] Gabox Karaoke ile ana ve yedek vokal ayrımı...', 0.34, is_webui, progress)
        sep4 = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, mdxc_params=special3_params)
        sep4.load_model(model_filename='mel_band_roformer_karaoke_gabox.ckpt')
        res4 = sep4.separate(vocals_path)
        main_vocals_path = _special3_stem_path(res4, 'Vocals')
        backup_vocals_path = _special3_stem_path(res4, 'Instrumental')
        del sep4
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        display_progress('[~] [UVR5 Special 3 - 5/5] BS-Roformer De-Reverb ile oda yankısı temizleniyor...', 0.38, is_webui, progress)
        sep5 = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, output_single_stem='noreverb', mdxc_params=special3_params)
        sep5.load_model(model_filename='deverb_bs_roformer_8_384dim_10depth.ckpt')
        # This model's stems are named noreverb/reverb; audio-separator 0.18 defaults to Vocals/Instrumental.
        sep5.model_instance.primary_stem_name = 'noreverb'
        sep5.model_instance.secondary_stem_name = 'reverb'
        res5 = sep5.separate(main_vocals_path)
        dereverb_path = _special3_stem_path(res5, 'noreverb')
        del sep5
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        main_vocals_dereverb_path = os.path.join(song_output_dir, f"{song_id}_UVR5Special3_LeadProtected.wav")
        try:
            main_vocals_dereverb_path = apply_vocal_rescue_shield(
                ref_path=main_vocals_path,
                proc_path=dereverb_path,
                output_path=main_vocals_dereverb_path,
                stem_label='Lead Vokal',
                progress_cb=lambda msg: display_progress(msg, 0.40, is_webui, progress),
            )
        except Exception as shield_err:
            print(f'[UVR5 Special 3 Kalkan Hatası] {shield_err}')

    elif uvr_model == "UVR5 Special 2":
        Separator = _ensure_mdxc_patched()

        # Stage 1: SOTA Vocal Isolation (Becruily Mel-Band Roformer Vocals)
        display_progress('[~] [UVR5 Special 2 - 1/4] Separating Vocals using MelBand-Roformer-Vocals-Becruily...', 0.08, is_webui, progress)
        sep1 = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, output_single_stem="Vocals", mdxc_params={"segment_size": 256, "batch_size": 1, "overlap": 4, "override_model_segment_size": False})
        sep1.load_model(model_filename='mel_band_roformer_vocals_becruily.ckpt')
        res1 = sep1.separate(orig_song_path)
        vocals_path = [os.path.join(song_output_dir, f) for f in res1 if 'Vocals' in f][0]

        # Stage 2: SOTA Instrumental Isolation (Becruily Mel-Band Roformer Instrumental)
        display_progress('[~] [UVR5 Special 2 - 2/4] Separating Instrumentals using MelBand-Roformer-Inst-Becruily...', 0.18, is_webui, progress)
        sep2 = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, output_single_stem="Instrumental", mdxc_params={"segment_size": 256, "batch_size": 1, "overlap": 4, "override_model_segment_size": False})
        sep2.load_model(model_filename='mel_band_roformer_instrumental_becruily.ckpt')
        res2 = sep2.separate(orig_song_path)
        instrumentals_path = [os.path.join(song_output_dir, f) for f in res2 if 'Instrumental' in f][0]

        # Stage 3: SOTA Karaoke / Lead vs Backing Vocal Separation (Aufr33 & Viperx Mel-Band Roformer Karaoke)
        display_progress('[~] [UVR5 Special 2 - 3/4] Separating Lead & Backing Vocals using Mel-Roformer-Karaoke-Aufr33-Viperx...', 0.28, is_webui, progress)
        sep3 = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, mdxc_params={"segment_size": 256, "batch_size": 1, "overlap": 4, "override_model_segment_size": False})
        sep3.load_model(model_filename='mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt')
        res3 = sep3.separate(vocals_path)
        main_vocals_path = [os.path.join(song_output_dir, f) for f in res3 if '_(Vocals)_mel_band_roformer_karaoke' in f][0]
        raw_backup_path = [os.path.join(song_output_dir, f) for f in res3 if '_(Instrumental)_mel_band_roformer_karaoke' in f][0]
        backup_vocals_path = os.path.join(song_output_dir, f"{song_id}_Vocals_Backup.wav")
        if os.path.abspath(raw_backup_path) != os.path.abspath(backup_vocals_path):
            if os.path.exists(backup_vocals_path):
                os.remove(backup_vocals_path)
            os.replace(raw_backup_path, backup_vocals_path)

        # Stage 4: SOTA Roformer De-Reverb (Anvuew Mel-Band Roformer De-Reverb SDR 19.17)
        display_progress('[~] [UVR5 Special 2 - 4/4] Applying Studio De-Reverb using MelBand-Roformer-DeReverb-Anvuew (SDR 19.17)...', 0.36, is_webui, progress)
        sep4 = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, output_single_stem="Vocals", mdxc_params={"segment_size": 256, "batch_size": 1, "overlap": 2, "override_model_segment_size": False})
        sep4.load_model(model_filename='dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt')
        res4 = sep4.separate(main_vocals_path)
        main_vocals_dereverb_path = [os.path.join(song_output_dir, f) for f in res4 if 'dereverb_mel_band_roformer' in f][0]

        # Stage 5: Intelligent Vocal Rescue Shield (Restores swallowed words, dropouts, and lost vocal body)
        display_progress('[~] [UVR5 Special 2 - Kalkan] Akilli Vokal Kurtarma Kalkani uygulaniyor...', 0.38, is_webui, progress)
        try:
            from vocal_shield import apply_vocal_rescue_shield
            main_vocals_dereverb_path = apply_vocal_rescue_shield(
                ref_path=vocals_path,
                proc_path=main_vocals_dereverb_path,
                progress_cb=lambda msg: display_progress(f'[~] {msg}', 0.38, is_webui, progress)
            )
        except Exception as shield_err:
            print(f'[UVR5 Shield Hatasi] {shield_err}')

    elif uvr_model != "Default RVC":
        if uvr_model == "UVR5 Special":
            Separator = _ensure_mdxc_patched()
            display_progress('[~] Separating Vocals using BS-Roformer-Viperx-1297...', 0.1, is_webui, progress)
            sep1 = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, mdxc_params={"segment_size": 256, "batch_size": 1, "overlap": 4, "override_model_segment_size": False})
            sep1.load_model(model_filename='model_bs_roformer_ep_317_sdr_12.9755.ckpt')
            res1 = sep1.separate(orig_song_path)
            vocals_path = [os.path.join(song_output_dir, f) for f in res1 if 'Vocals' in f][0]

            display_progress('[~] Separating Instrumentals using MB-Roformer-Inst-v2...', 0.2, is_webui, progress)
            sep2 = Separator(log_level=30, output_dir=song_output_dir, model_file_dir=uvr5_models_dir, mdxc_params={"segment_size": 256, "batch_size": 1, "overlap": 4, "override_model_segment_size": False})
            sep2.load_model(model_filename='melband_roformer_inst_v2.ckpt')
            res2 = sep2.separate(orig_song_path)
            instrumentals_path = [os.path.join(song_output_dir, f) for f in res2 if 'Instrumental' in f][0]
            
            main_vocals_path = vocals_path
        else:
            display_progress(f'[~] Separating Vocals using {uvr_model}...', 0.1, is_webui, progress)
            vocals_path, instrumentals_path = run_mdx(mdx_model_params, song_output_dir, os.path.join(mdxnet_models_dir, uvr_model), orig_song_path, denoise=True, keep_orig=keep_orig)
            main_vocals_path = vocals_path
        
        if aggressive_dereverb:
            display_progress('[~] Applying DeReverb to Vocals...', 0.3, is_webui, progress)
            _, main_vocals_dereverb_path = run_mdx(mdx_model_params, song_output_dir, os.path.join(mdxnet_models_dir, 'Reverb_HQ_By_FoxJoy.onnx'), main_vocals_path, invert_suffix='DeReverb', exclude_main=True, denoise=True)
            display_progress('[~] Applying AGGRESSIVE DeReverb to Vocals (Pass 2)...', 0.35, is_webui, progress)
            _, main_vocals_dereverb_path = run_mdx(mdx_model_params, song_output_dir, os.path.join(mdxnet_models_dir, 'Reverb_HQ_By_FoxJoy.onnx'), main_vocals_dereverb_path, invert_suffix='DeReverb_Aggressive', exclude_main=True, denoise=True)
        else:
            main_vocals_dereverb_path = vocals_path
            
        # Create an empty backup vocals track so we don't crash when mixing later
        backup_vocals_path = os.path.join(song_output_dir, f"{song_id}_empty_backup.wav")
        if not os.path.exists(backup_vocals_path):
            import soundfile as sf
            import numpy as np
            sf.write(backup_vocals_path, np.zeros((100, 2)), 44100)
    else:
        display_progress('[~] Separating Vocals from Instrumental...', 0.1, is_webui, progress)
        vocals_path, instrumentals_path = run_mdx(mdx_model_params, song_output_dir, os.path.join(mdxnet_models_dir, 'UVR-MDX-NET-Voc_FT.onnx'), orig_song_path, denoise=True, keep_orig=keep_orig)

        display_progress('[~] Separating Main Vocals from Backup Vocals...', 0.2, is_webui, progress)
        backup_vocals_path, main_vocals_path = run_mdx(mdx_model_params, song_output_dir, os.path.join(mdxnet_models_dir, 'UVR_MDXNET_KARA_2.onnx'), vocals_path, suffix='Backup', invert_suffix='Main', denoise=True)

        display_progress('[~] Applying DeReverb to Vocals...', 0.3, is_webui, progress)
        _, main_vocals_dereverb_path = run_mdx(mdx_model_params, song_output_dir, os.path.join(mdxnet_models_dir, 'Reverb_HQ_By_FoxJoy.onnx'), main_vocals_path, invert_suffix='DeReverb', exclude_main=True, denoise=True)

        if aggressive_dereverb:
            display_progress('[~] Applying AGGRESSIVE DeReverb to Vocals (Pass 2)...', 0.35, is_webui, progress)
            _, main_vocals_dereverb_path = run_mdx(mdx_model_params, song_output_dir, os.path.join(mdxnet_models_dir, 'Reverb_HQ_By_FoxJoy.onnx'), main_vocals_dereverb_path, invert_suffix='DeReverb_Aggressive', exclude_main=True, denoise=True)

    try:
        manifest_path = os.path.join(song_output_dir, 'cache_manifest.json')
        with open(manifest_path, 'w', encoding='utf-8') as f:
            json.dump({
                'uvr_model': uvr_model,
                'aggressive_dereverb': aggressive_dereverb,
                'v5_flags': {
                    'pre_restore': bool(enable_pre_restore),
                    'crowd': bool(enable_crowd_removal),
                    'tta': bool(enable_tta),
                    'stem6': bool(enable_6stem),
                },
                'orig_song_path': orig_song_path,
                'instrumentals_path': instrumentals_path,
                'main_vocals_dereverb_path': main_vocals_dereverb_path,
                'backup_vocals_path': backup_vocals_path,
                'stems_6_paths': stems_6_paths,
            }, f, indent=2)
    except Exception:
        pass

    return orig_song_path, vocals_path, instrumentals_path, main_vocals_path, backup_vocals_path, main_vocals_dereverb_path


def voice_change(voice_model, vocals_path, output_path, pitch_change, f0_method, index_rate, filter_radius, rms_mix_rate, protect, crepe_hop_length, is_webui):
    rvc_model_path, rvc_index_path = get_rvc_model(voice_model, is_webui)
    device = 'cuda:0'
    config = Config(device, True)
    hubert_model = load_hubert(device, config.is_half, os.path.join(rvc_models_dir, 'hubert_base.pt'))
    cpt, version, net_g, tgt_sr, vc = get_vc(device, config.is_half, config, rvc_model_path)

    # V5 supports native 'fcpe' and true RMVPE+FCPE 'ensemble_consensus' inside vc_infer_pipeline
    if f0_method == 'ensemble_consensus':
        print('[~] Ensemble F0 Consensus V5 devrede: RMVPE + FCPE hibrit ton haritasi cikariliyor...')
    elif f0_method == 'fcpe':
        print('[~] FCPE V5 devrede: Ultra hizli & catlamasiz kontekst pitch cikariliyor...')

    # convert main vocals
    rvc_infer(rvc_index_path, index_rate, vocals_path, output_path, pitch_change, f0_method, cpt, version, net_g, filter_radius, tgt_sr, rms_mix_rate, protect, crepe_hop_length, vc, hubert_model)
    del hubert_model, cpt
    gc.collect()


def add_audio_effects(audio_path, reverb_rm_size, reverb_wet, reverb_dry, reverb_damping):
    output_path = f'{os.path.splitext(audio_path)[0]}_mixed.wav'

    # Initialize audio effects plugins
    board = Pedalboard(
        [
            HighpassFilter(),
            Compressor(ratio=4, threshold_db=-15),
            Reverb(room_size=reverb_rm_size, dry_level=reverb_dry, wet_level=reverb_wet, damping=reverb_damping)
         ]
    )

    with AudioFile(audio_path) as f:
        with AudioFile(output_path, 'w', f.samplerate, f.num_channels) as o:
            # Read one second of audio at a time, until the file is empty:
            while f.tell() < f.frames:
                chunk = f.read(int(f.samplerate))
                effected = board(chunk, f.samplerate, reset=False)
                o.write(effected)

    return output_path


def combine_audio(audio_paths, output_path, main_gain, backup_gain, inst_gain, output_format):
    main_vocal_audio = AudioSegment.from_wav(audio_paths[0]) - 4 + main_gain
    backup_vocal_audio = AudioSegment.from_wav(audio_paths[1]) - 6 + backup_gain
    instrumental_audio = AudioSegment.from_wav(audio_paths[2]) - 7 + inst_gain
    combined = main_vocal_audio.overlay(backup_vocal_audio).overlay(instrumental_audio)

    # Windows file locking protection
    try:
        if os.path.exists(output_path):
            try:
                os.remove(output_path)
            except Exception:
                pass
        combined.export(output_path, format=output_format)
        return output_path
    except PermissionError:
        import time
        base, ext = os.path.splitext(output_path)
        fallback_path = f"{base}_{int(time.time())}{ext}"
        print(f"[Dosya Kilidi Korumasi] '{output_path}' baska bir uygulama tarafindan acik! Guvenle suraya kaydedildi: {fallback_path}")
        combined.export(fallback_path, format=output_format)
        return fallback_path


def to_float(val, default=0.0):
    try:
        if isinstance(val, (int, float)):
            return float(val)
        return float(str(val).replace(',', '.'))
    except (ValueError, TypeError):
        return default


def to_int(val, default=0):
    try:
        return int(to_float(val, default))
    except (ValueError, TypeError):
        return default


def song_cover_pipeline(song_input, voice_model, pitch_change, keep_files=False,
                        is_webui=0, main_gain=0, backup_gain=0, inst_gain=0, index_rate=0.5, filter_radius=3,
                        rms_mix_rate=0.25, f0_method='rmvpe', crepe_hop_length=128, protect=0.33, pitch_change_all=0,
                        reverb_rm_size=0.15, reverb_wet=0.2, reverb_dry=0.8, reverb_damping=0.7, output_format='mp3',
                        aggressive_dereverb=False, uvr_model="Default RVC", vocal_noise_gate=False, noise_gate_threshold=-35,
                        force_reprocess=False, auto_mode=False, auto_mode_callback=None, progress=gr.Progress(),
                        enable_deesser=True, enable_studio_eq=True, enable_doubler=False, enable_sidechain=True,
                        enable_lufs_mastering=True, enable_breath_passthrough=True, formant_shift=0.0,
                        generate_harmonies=False, harmony_mode="3rd_and_5th", dynamic_pitch_rules="",
                        # --- V5.0 New Parameters ---
                        enable_pre_restore=True, enable_crowd_removal=False, enable_tta=False, enable_6stem=False,
                        enable_auto_eq_match=True, enable_analog_air=True, enable_ms_stereo=False,
                        enable_consonant_recovery=True, convert_backup_vocals=False, duet_rules=""):
    try:
        pitch_change = to_float(pitch_change, 0)
        pitch_change_all = to_float(pitch_change_all, 0)
        index_rate = to_float(index_rate, 0.5)
        filter_radius = to_int(filter_radius, 3)
        rms_mix_rate = to_float(rms_mix_rate, 0.25)
        protect = to_float(protect, 0.33)
        crepe_hop_length = to_int(crepe_hop_length, 128)
        main_gain = to_float(main_gain, 0)
        backup_gain = to_float(backup_gain, 0)
        inst_gain = to_float(inst_gain, 0)
        reverb_rm_size = to_float(reverb_rm_size, 0.15)
        reverb_wet = to_float(reverb_wet, 0.2)
        reverb_dry = to_float(reverb_dry, 0.8)
        reverb_damping = to_float(reverb_damping, 0.7)

        if not song_input or not voice_model:
            raise_exception('Lutfen bir sarki girisi ve ses modeli secin (Ensure song input and voice model are selected).', is_webui)

        display_progress('[~] Starting AI Cover Generation Pipeline...', 0, is_webui, progress)

        with open(os.path.join(mdxnet_models_dir, 'model_data.json')) as infile:
            mdx_model_params = json.load(infile)

        # if youtube url
        if urlparse(song_input).scheme == 'https':
            input_type = 'yt'
            song_id = get_youtube_video_id(song_input)
            if song_id is None:
                error_msg = 'Invalid YouTube url.'
                raise_exception(error_msg, is_webui)

        # local audio file
        else:
            input_type = 'local'
            song_input = song_input.strip('\"')
            if os.path.exists(song_input):
                song_id = get_hash(song_input)
            else:
                error_msg = f'{song_input} does not exist.'
                song_id = None
                raise_exception(error_msg, is_webui)

        song_dir = os.path.join(output_dir, song_id)
        v5_flags = {
            'pre_restore': bool(enable_pre_restore),
            'crowd': bool(enable_crowd_removal),
            'tta': bool(enable_tta),
            'stem6': bool(enable_6stem),
        }

        if not os.path.exists(song_dir):
            os.makedirs(song_dir)
            orig_song_path, vocals_path, instrumentals_path, main_vocals_path, backup_vocals_path, main_vocals_dereverb_path = preprocess_song(
                song_input, mdx_model_params, song_id, is_webui, input_type,
                aggressive_dereverb=aggressive_dereverb, uvr_model=uvr_model, progress=progress,
                enable_pre_restore=enable_pre_restore, enable_crowd_removal=enable_crowd_removal,
                enable_tta=enable_tta, enable_6stem=enable_6stem, force_reprocess=force_reprocess,
            )

        else:
            vocals_path, main_vocals_path = None, None
            paths = get_audio_paths(song_dir, uvr_model=uvr_model, v5_flags=v5_flags)

            # if any of the audio files aren't available or force_reprocess requested, rerun preprocess (reuses valid cached stage stems!)
            if force_reprocess or any(path is None for path in paths):
                orig_song_path, vocals_path, instrumentals_path, main_vocals_path, backup_vocals_path, main_vocals_dereverb_path = preprocess_song(
                    song_input, mdx_model_params, song_id, is_webui, input_type,
                    aggressive_dereverb=aggressive_dereverb, uvr_model=uvr_model, progress=progress,
                    enable_pre_restore=enable_pre_restore, enable_crowd_removal=enable_crowd_removal,
                    enable_tta=enable_tta, enable_6stem=enable_6stem, force_reprocess=force_reprocess,
                )
            else:
                display_progress(f'[~] [Önbellek Tam İsabet] {uvr_model} ayrılmış sesleri önbellekten yüklendi! ⚡', 0.42, is_webui, progress)
                orig_song_path, instrumentals_path, main_vocals_dereverb_path, backup_vocals_path = paths

        if auto_mode:
            display_progress('[~] Analyzing audio for Auto Mode...', 0.45, is_webui, progress)
            try:
                from audio_analyzer import AudioAnalyzer
                new_settings = AudioAnalyzer.analyze_audio(orig_song_path, main_vocals_dereverb_path, instrumentals_path)
                
                # Apply new settings
                if 'rms_mix_rate' in new_settings: rms_mix_rate = new_settings['rms_mix_rate']
                if 'protect' in new_settings: protect = new_settings['protect']
                if 'index_rate' in new_settings: index_rate = new_settings['index_rate']
                if 'filter_radius' in new_settings: filter_radius = new_settings['filter_radius']
                if 'reverb_rm_size' in new_settings: reverb_rm_size = new_settings['reverb_rm_size']
                if 'reverb_wet' in new_settings: reverb_wet = new_settings['reverb_wet']
                if 'reverb_dry' in new_settings: reverb_dry = new_settings['reverb_dry']
                
                # Call callback to update GUI
                if auto_mode_callback:
                    auto_mode_callback(new_settings)
            except Exception as e:
                print(f"[Error] Auto Mode analysis failed: {e}")

        if vocal_noise_gate:
            display_progress(f'[~] Applying Vocal Rescue Chain (Highpass + Noise Gate {noise_gate_threshold}dB + Compressor) to clean vocals...', 0.4, is_webui, progress)
            import soundfile as sf
            from pedalboard import Pedalboard, NoiseGate, HighpassFilter, Compressor
            gate_audio, sr = sf.read(main_vocals_dereverb_path)
            # Create a professional vocal cleanup chain
            board = Pedalboard([
                HighpassFilter(cutoff_frequency_hz=85.0), # Remove muddy sub-bass reverb
                NoiseGate(threshold_db=noise_gate_threshold, ratio=10, attack_ms=2.0, release_ms=100.0), # Cut tails
                Compressor(threshold_db=-20.0, ratio=3.0, attack_ms=5.0, release_ms=50.0) # Even out syllables
            ])
            gate_audio = board(gate_audio, sr)
            gated_path = main_vocals_dereverb_path.replace('.wav', '_gated.wav')
            sf.write(gated_path, gate_audio, sr)
            main_vocals_dereverb_path = gated_path

        # Dynamic Pitch per Segment (Verse vs Chorus Router)
        if dynamic_pitch_rules and str(dynamic_pitch_rules).strip():
            display_progress('[~] Applying Verse vs Chorus dynamic pitch shifts...', 0.48, is_webui, progress)
            try:
                from harmony_and_pitch_router import apply_verse_chorus_dynamic_pitch
                main_vocals_dereverb_path = apply_verse_chorus_dynamic_pitch(main_vocals_dereverb_path, str(dynamic_pitch_rules).strip())
            except Exception as dyn_err:
                print(f"[Dynamic Pitch Hatasi] {dyn_err}")

        safe_song_name = safe_filename(os.path.splitext(os.path.basename(orig_song_path))[0])
        pitch_change = pitch_change * 12 + pitch_change_all
        ai_vocals_path = os.path.join(song_dir, f'{safe_song_name}_{voice_model}_{safe_filename(uvr_model).replace(" ", "")}_p{pitch_change}_i{index_rate}_fr{filter_radius}_rms{rms_mix_rate}_pro{protect}_{f0_method}{"" if f0_method != "mangio-crepe" else f"_{crepe_hop_length}"}.wav')
        ai_cover_path = os.path.join(song_dir, f'{safe_song_name} ({voice_model} Ver).{output_format}')

        # V5 Multi-Singer Duet Timeline OR Single Model Inference
        used_duet = False
        if duet_rules and str(duet_rules).strip():
            try:
                from multi_singer_duet import run_multi_singer_duet_pipeline
                avail_mods = [d for d in os.listdir(rvc_models_dir) if os.path.isdir(os.path.join(rvc_models_dir, d))]
                duet_res = run_multi_singer_duet_pipeline(
                    voice_change_fn=voice_change,
                    song_dir=song_dir,
                    safe_song_name=safe_song_name,
                    dry_lead_vocal_path=main_vocals_dereverb_path,
                    base_voice_model=voice_model,
                    base_pitch_semitones=pitch_change,
                    duet_rules_str=str(duet_rules).strip(),
                    f0_method=f0_method,
                    index_rate=index_rate,
                    filter_radius=filter_radius,
                    rms_mix_rate=rms_mix_rate,
                    protect=protect,
                    crepe_hop_length=crepe_hop_length,
                    is_webui=is_webui,
                    available_models=avail_mods,
                    progress_cb=lambda m: display_progress(m, 0.58, is_webui, progress),
                )
                if duet_res and os.path.exists(duet_res):
                    import shutil
                    shutil.copyfile(duet_res, ai_vocals_path)
                    used_duet = True
            except Exception as duet_err:
                print(f"[Duet V5 Hatasi] Tekli modele donuluyor: {duet_err}")

        if not used_duet and (force_reprocess or (vocals_path is not None) or not os.path.exists(ai_vocals_path)):
            display_progress('[~] Converting voice using RVC...', 0.5, is_webui, progress)
            voice_change(voice_model, main_vocals_dereverb_path, ai_vocals_path, pitch_change, f0_method, index_rate, filter_radius, rms_mix_rate, protect, crepe_hop_length, is_webui)

        # V5 Backup Vocal AI Timbre Conversion (optional)
        backup_to_mix = backup_vocals_path
        if convert_backup_vocals and backup_vocals_path and os.path.exists(backup_vocals_path) and os.path.getsize(backup_vocals_path) > 10000:
            display_progress('[~] Converting Backup Vocals to match AI voice timbre...', 0.64, is_webui, progress)
            try:
                ai_backup_path = os.path.join(song_dir, f'{safe_song_name}_{voice_model}_backup_ai.wav')
                voice_change(voice_model, backup_vocals_path, ai_backup_path, pitch_change, f0_method, max(0.25, index_rate * 0.78), filter_radius, rms_mix_rate, protect, crepe_hop_length, is_webui)
                if os.path.exists(ai_backup_path):
                    backup_to_mix = ai_backup_path
            except Exception as bke:
                print(f"[Backup AI Uyarisi] {bke}")

        # Working copy for post-processing chain (Keeps raw ai_vocals_path completely pristine and unpolluted!)
        import shutil
        ai_vocals_working_path = os.path.join(song_dir, f'{safe_song_name}_{voice_model}_working.wav')
        shutil.copyfile(ai_vocals_path, ai_vocals_working_path)

        # 1. Formant Resonance Shifter (Vocal Tract Resonance Scaling without shifting F0 pitch)
        f_shift = to_float(formant_shift, 0.0)
        if abs(f_shift) >= 0.1 and os.path.exists(ai_vocals_working_path):
            display_progress(f'[~] Applying Formant Resonance Shifter ({f_shift:+.1f} st)...', 0.68, is_webui, progress)
            try:
                import soundfile as sf
                from vocal_enhancer import shift_formants
                v_data, v_sr = sf.read(ai_vocals_working_path, dtype='float32')
                v_shifted = shift_formants(v_data, v_sr, formant_semitones=f_shift)
                sf.write(ai_vocals_working_path, v_shifted.T if v_shifted.ndim > 1 and v_shifted.shape[0] == 2 else v_shifted, v_sr)
            except Exception as fe:
                print(f"[Formant Shifter Hatasi] {fe}")

        # 2. Human Breath Passthrough Engine (Preserve & Reinject original breaths)
        if enable_breath_passthrough and os.path.exists(ai_vocals_working_path):
            display_progress('[~] Restoring natural human breaths (Breath Passthrough)...', 0.71, is_webui, progress)
            try:
                from vocal_enhancer import preserve_and_reinject_breaths
                ref_vocal = main_vocals_path if (main_vocals_path and os.path.exists(main_vocals_path)) else main_vocals_dereverb_path
                ai_vocals_working_path = preserve_and_reinject_breaths(ref_vocal, ai_vocals_working_path, progress_cb=lambda msg: display_progress(msg, 0.72, is_webui, progress))
            except Exception as bpe:
                print(f"[Breath Passthrough Hatasi] {bpe}")

        # 3. Smart De-Esser (5kHz - 9kHz harsh sibilance control)
        if enable_deesser and os.path.exists(ai_vocals_working_path):
            display_progress('[~] Applying Smart De-Esser (5kHz-9kHz Sibilance Control)...', 0.74, is_webui, progress)
            try:
                import soundfile as sf
                from vocal_chain import apply_deesser
                v_data, v_sr = sf.read(ai_vocals_working_path, dtype='float32')
                v_deessed = apply_deesser(v_data, v_sr)
                sf.write(ai_vocals_working_path, v_deessed.T if v_deessed.ndim > 1 and v_deessed.shape[0] == 2 else v_deessed, v_sr)
            except Exception as de:
                print(f"[De-Esser Hatasi] {de}")

        # 4. 4-Band Studio Parametric EQ (80Hz LowCut, 250Hz Warmth, 450Hz MudCut, 12kHz Air)
        if enable_studio_eq and os.path.exists(ai_vocals_working_path):
            display_progress('[~] Applying 4-Band Studio Parametric EQ (LowCut/Warmth/MudCut/Air)...', 0.76, is_webui, progress)
            try:
                import soundfile as sf
                from vocal_chain import apply_studio_parametric_eq
                v_data, v_sr = sf.read(ai_vocals_working_path, dtype='float32')
                v_eqed = apply_studio_parametric_eq(v_data, v_sr)
                sf.write(ai_vocals_working_path, v_eqed.T if v_eqed.ndim > 1 and v_eqed.shape[0] == 2 else v_eqed, v_sr)
            except Exception as eqe:
                print(f"[Studio EQ Hatasi] {eqe}")

        # 5. Stereo Vocal Doubler & Widener
        # 4b. V5 Unvoiced Consonant Transient Recovery (Crisp Diction)
        if enable_consonant_recovery and os.path.exists(ai_vocals_working_path):
            display_progress('[~] Applying V5 Consonant Transient Recovery (Diction Sharpness)...', 0.77, is_webui, progress)
            try:
                from vocal_enhancer import apply_consonant_transient_recovery
                ref_cons = main_vocals_dereverb_path
                ai_vocals_working_path = apply_consonant_transient_recovery(
                    ref_cons, ai_vocals_working_path, amount=0.28,
                    progress_cb=lambda m: display_progress(m, 0.77, is_webui, progress)
                )
            except Exception as ce:
                print(f"[Consonant Recovery Hatasi] {ce}")

        # 4c. V5 Original Vocal Reference Auto-EQ Matching
        if enable_auto_eq_match and os.path.exists(ai_vocals_working_path):
            display_progress('[~] Applying V5 Reference Mic & Studio Auto-EQ Matching...', 0.775, is_webui, progress)
            try:
                import soundfile as sf
                from audio_restorer_v5 import apply_spectral_auto_eq_match
                v_data, v_sr = sf.read(ai_vocals_working_path, dtype='float32')
                v_matched = apply_spectral_auto_eq_match(main_vocals_dereverb_path, v_data, v_sr, strength=0.60)
                sf.write(ai_vocals_working_path, v_matched.T if v_matched.ndim > 1 and v_matched.shape[0] == 2 else v_matched, v_sr)
            except Exception as eqm_e:
                print(f"[Auto-EQ Match Hatasi] {eqm_e}")

        # 4d. V5 16kHz -> 48kHz Analog Air Exciter & RVC Anti-Buzz
        if enable_analog_air and os.path.exists(ai_vocals_working_path):
            display_progress('[~] Applying V5 Hi-Res Analog Air Exciter & Anti-Buzz...', 0.78, is_webui, progress)
            try:
                import soundfile as sf
                from audio_restorer_v5 import apply_analog_air_and_antibuzz_v5
                v_data, v_sr = sf.read(ai_vocals_working_path, dtype='float32')
                v_air = apply_analog_air_and_antibuzz_v5(v_data, v_sr, air_amount=0.40, antibuzz=True)
                sf.write(ai_vocals_working_path, v_air.T if v_air.ndim > 1 and v_air.shape[0] == 2 else v_air, v_sr)
            except Exception as aire:
                print(f"[Analog Air Hatasi] {aire}")

        # 5. Stereo Vocal Widener (M/S Reverb-Free OR Legacy Doubler)
        if enable_ms_stereo and os.path.exists(ai_vocals_working_path):
            display_progress('[~] Applying V5 Natural M/S Stereo Width (Zero Echo)...', 0.79, is_webui, progress)
            try:
                import soundfile as sf
                from audio_restorer_v5 import apply_ms_stereo_widener_v5
                v_data, v_sr = sf.read(ai_vocals_working_path, dtype='float32')
                v_ms = apply_ms_stereo_widener_v5(v_data, v_sr, side_width=0.38)
                sf.write(ai_vocals_working_path, v_ms.T if v_ms.ndim > 1 and v_ms.shape[0] == 2 else v_ms, v_sr)
            except Exception as mse:
                print(f"[M/S Stereo Hatasi] {mse}")

        if enable_doubler and os.path.exists(ai_vocals_working_path):
            display_progress('[~] Applying Stereo Vocal Doubler & Widener...', 0.795, is_webui, progress)
            try:
                import soundfile as sf
                from vocal_chain import apply_vocal_doubler_widener
                v_data, v_sr = sf.read(ai_vocals_working_path, dtype='float32')
                v_doubled = apply_vocal_doubler_widener(v_data, v_sr)
                sf.write(ai_vocals_working_path, v_doubled.T if v_doubled.ndim > 1 and v_doubled.shape[0] == 2 else v_doubled, v_sr)
            except Exception as dbe:
                print(f"[Doubler Hatasi] {dbe}")

        # 6. AI Backing Vocals & Harmony Generator
        if generate_harmonies and os.path.exists(ai_vocals_working_path):
            display_progress(f'[~] Generating AI Harmonies ({harmony_mode})...', 0.81, is_webui, progress)
            try:
                import soundfile as sf
                from harmony_and_pitch_router import generate_backing_harmonies
                v_data, v_sr = sf.read(ai_vocals_working_path, dtype='float32')
                v_harm = generate_backing_harmonies(v_data, v_sr, harmony_mode=harmony_mode)
                sf.write(ai_vocals_working_path, v_harm.T if v_harm.ndim > 1 and v_harm.shape[0] == 2 else v_harm, v_sr)
            except Exception as he:
                print(f"[Harmonies Hatasi] {he}")

        display_progress('[~] Applying audio effects to Vocals...', 0.84, is_webui, progress)
        ai_vocals_mixed_path = add_audio_effects(ai_vocals_working_path, reverb_rm_size, reverb_wet, reverb_dry, reverb_damping)

        # Save persistent DAW stems manifest so Mini DAW Mixer & Punch-In can access stems anytime
        daw_lead_path = os.path.join(song_dir, f"{song_id}_daw_lead.wav")
        try:
            import shutil
            shutil.copyfile(ai_vocals_mixed_path, daw_lead_path)
            stems_6_map = {}
            manifest_file = os.path.join(song_dir, 'cache_manifest.json')
            if os.path.exists(manifest_file):
                with open(manifest_file, 'r', encoding='utf-8') as mf:
                    stems_6_map = json.load(mf).get('stems_6_paths', {}) or {}
            with open(os.path.join(song_dir, 'daw_stems_manifest.json'), 'w', encoding='utf-8') as df:
                json.dump({
                    'song_name': safe_song_name,
                    'voice_model': voice_model,
                    'lead_vocal': daw_lead_path,
                    'dry_lead_vocal': main_vocals_dereverb_path,
                    'raw_ai_vocal': ai_vocals_path,
                    'backup_vocal': backup_to_mix,
                    'instrumental': instrumentals_path,
                    'stems_6': stems_6_map,
                }, df, indent=2)
        except Exception:
            pass

        # 7. Dynamic Sidechain Pocket Ducking (1kHz - 3.5kHz) with Sample-Rate Alignment
        instrumentals_to_mix = instrumentals_path
        if enable_sidechain and instrumentals_path and os.path.exists(instrumentals_path) and os.path.exists(ai_vocals_mixed_path):
            display_progress('[~] Applying Dynamic Sidechain Ducking (1kHz-3.5kHz pocket)...', 0.87, is_webui, progress)
            try:
                import soundfile as sf
                import scipy.signal
                from math import gcd
                from vocal_chain import apply_sidechain_ducking
                inst_data, inst_sr = sf.read(instrumentals_path, dtype='float32')
                voc_data, voc_sr = sf.read(ai_vocals_mixed_path, dtype='float32')
                if inst_sr != voc_sr:
                    g = gcd(inst_sr, voc_sr)
                    voc_data = scipy.signal.resample_poly(voc_data, inst_sr // g, voc_sr // g, axis=0)
                ducked = apply_sidechain_ducking(inst_data, voc_data, inst_sr)
                ducked_path = os.path.join(song_dir, f"{song_id}_inst_sidechained.wav")
                sf.write(ducked_path, ducked.T if ducked.ndim > 1 and ducked.shape[0] == 2 else ducked, inst_sr)
                instrumentals_to_mix = ducked_path
            except Exception as sde:
                print(f"[Sidechain Hatasi] {sde}")

        # 8. V5 True 32-Bit Float Mixing + Single-Pass -14 LUFS Mastering & Export (Zero Double Compression!)
        display_progress('[~] 32-Bit Float Stüdyo Miksaj & -14 LUFS Tek Sefer Mastering Uygulanıyor...', 0.92, is_webui, progress)
        try:
            from audio_restorer_v5 import mix_stems_32bit_float_v5
            stem_specs = [
                (ai_vocals_mixed_path, main_gain - 4.0),
                (backup_to_mix, backup_gain - 6.0),
                (instrumentals_to_mix, inst_gain - 7.0),
            ]
            ai_cover_path = mix_stems_32bit_float_v5(
                stem_specs=stem_specs,
                output_path=ai_cover_path,
                output_format=output_format,
                enable_lufs_mastering=enable_lufs_mastering,
                target_lufs=-14.0,
                true_peak_ceiling=-1.0,
                mp3_bitrate="320k",
            )
        except Exception as mix_err:
            print(f"[32-Bit Mixer Fallback -> PyDub] {mix_err}")
            ai_cover_path = combine_audio([ai_vocals_mixed_path, backup_to_mix, instrumentals_to_mix], ai_cover_path, main_gain, backup_gain, inst_gain, output_format)

        if not keep_files:
            display_progress('[~] Removing temporary mixing files (keeping reusable separation cache)...', 0.97, is_webui, progress)
            # Keep reusable UVR5Special4 / UVR5Special5 master vocals so later flag toggles reuse Stages 1-4
            preserve_markers = ('UVR5Special5_VocalMSClean', 'UVR5Special5_VocalEnsemble', 'UVR5Special4_VocalSpectralEnsemble')
            intermediate_files = [ai_vocals_mixed_path, ai_vocals_working_path]
            if vocals_path and not any(mk in os.path.basename(vocals_path) for mk in preserve_markers):
                intermediate_files.append(vocals_path)
            if main_vocals_path and not any(mk in os.path.basename(main_vocals_path) for mk in preserve_markers):
                intermediate_files.append(main_vocals_path)
            if instrumentals_to_mix != instrumentals_path:
                intermediate_files.append(instrumentals_to_mix)

            for file in intermediate_files:
                if file and os.path.exists(file):
                    try:
                        os.remove(file)
                    except Exception:
                        pass

        # Root output copy: ensure direct accessibility in main output folder
        root_cover_copy = os.path.join(output_dir, os.path.basename(ai_cover_path))
        if os.path.abspath(ai_cover_path) != os.path.abspath(root_cover_copy):
            try:
                import shutil
                shutil.copyfile(ai_cover_path, root_cover_copy)
                print(f"[+] Parça ana çıktı klasörüne aktarıldı: {root_cover_copy}")
                ai_cover_path = root_cover_copy
            except PermissionError:
                try:
                    import time, shutil
                    b_name, b_ext = os.path.splitext(os.path.basename(ai_cover_path))
                    root_cover_copy = os.path.join(output_dir, f"{b_name}_{int(time.time())}{b_ext}")
                    shutil.copyfile(ai_cover_path, root_cover_copy)
                    print(f"[+] Parça yeni adla ana çıktı klasörüne kaydedildi: {root_cover_copy}")
                    ai_cover_path = root_cover_copy
                except Exception as pe_inner:
                    print(f"[Uyarı] Ana çıktı klasörüne kopyalama hatası: {pe_inner}")
            except Exception as copy_e:
                print(f"[Uyarı] Ana çıktı klasörüne kopyalama hatası: {copy_e}")

        print("\n" + "=" * 60)
        print("[+] BASARILI! AI Cover sarkisi tamamlandi!")
        print(f"[+] Dosya yolu: {ai_cover_path}")
        print("=" * 60 + "\n")
        return ai_cover_path

    except Exception as e:
        import traceback
        traceback.print_exc()

        raise_exception(str(e), is_webui)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate a AI cover song in the song_output/id directory.', add_help=True)
    parser.add_argument('-i', '--song-input', type=str, required=True, help='Link to a YouTube video or the filepath to a local mp3/wav file to create an AI cover of')
    parser.add_argument('-dir', '--rvc-dirname', type=str, required=True, help='Name of the folder in the rvc_models directory containing the RVC model file and optional index file to use')
    parser.add_argument('-p', '--pitch-change', type=float, required=True, help='Change the pitch of AI Vocals only. Supports decimals e.g. 10.5 (Octaves)')
    parser.add_argument('-k', '--keep-files', action=argparse.BooleanOptionalAction, help='Whether to keep all intermediate audio files generated in the song_output/id directory, e.g. Isolated Vocals/Instrumentals')
    parser.add_argument('-ir', '--index-rate', type=float, default=0.5, help='A decimal number e.g. 0.5, used to reduce/resolve the timbre leakage problem. If set to 1, more biased towards the timbre quality of the training dataset')
    parser.add_argument('-fr', '--filter-radius', type=int, default=3, help='A number between 0 and 7. If >=3: apply median filtering to the harvested pitch results. The value represents the filter radius and can reduce breathiness.')
    parser.add_argument('-rms', '--rms-mix-rate', type=float, default=0.25, help="A decimal number e.g. 0.25. Control how much to use the original vocal's loudness (0) or a fixed loudness (1).")
    parser.add_argument('-palgo', '--pitch-detection-algo', type=str, default='rmvpe', help='Best option is rmvpe (clarity in vocals), then mangio-crepe (smoother vocals).')
    parser.add_argument('-hop', '--crepe-hop-length', type=int, default=128, help='If pitch detection algo is mangio-crepe, controls how often it checks for pitch changes in milliseconds. The higher the value, the faster the conversion and less risk of voice cracks, but there is less pitch accuracy. Recommended: 128.')
    parser.add_argument('-pro', '--protect', type=float, default=0.33, help='A decimal number e.g. 0.33. Protect voiceless consonants and breath sounds to prevent artifacts such as tearing in electronic music. Set to 0.5 to disable. Decrease the value to increase protection, but it may reduce indexing accuracy.')
    parser.add_argument('-mv', '--main-vol', type=int, default=0, help='Volume change for AI main vocals in decibels. Use -3 to decrease by 3 decibels and 3 to increase by 3 decibels')
    parser.add_argument('-bv', '--backup-vol', type=int, default=0, help='Volume change for backup vocals in decibels')
    parser.add_argument('-iv', '--inst-vol', type=int, default=0, help='Volume change for instrumentals in decibels')
    parser.add_argument('-pall', '--pitch-change-all', type=float, default=0, help='Change the pitch/key of AI vocals only (semitones). Supports decimals e.g. 10.5. Does not affect instrumentals.')
    parser.add_argument('-rsize', '--reverb-size', type=float, default=0.15, help='Reverb room size between 0 and 1')
    parser.add_argument('-rwet', '--reverb-wetness', type=float, default=0.2, help='Reverb wet level between 0 and 1')
    parser.add_argument('-rdry', '--reverb-dryness', type=float, default=0.8, help='Reverb dry level between 0 and 1')
    parser.add_argument('-rdamp', '--reverb-damping', type=float, default=0.7, help='Reverb damping between 0 and 1')
    parser.add_argument('-oformat', '--output-format', type=str, default='mp3', help='Output format of audio file. mp3 for smaller file size, wav for best quality')
    args = parser.parse_args()

    rvc_dirname = args.rvc_dirname
    if not os.path.exists(os.path.join(rvc_models_dir, rvc_dirname)):
        raise Exception(f'The folder {os.path.join(rvc_models_dir, rvc_dirname)} does not exist.')

    cover_path = song_cover_pipeline(args.song_input, rvc_dirname, args.pitch_change, args.keep_files,
                                     main_gain=args.main_vol, backup_gain=args.backup_vol, inst_gain=args.inst_vol,
                                     index_rate=args.index_rate, filter_radius=args.filter_radius,
                                     rms_mix_rate=args.rms_mix_rate, f0_method=args.pitch_detection_algo,
                                     crepe_hop_length=args.crepe_hop_length, protect=args.protect,
                                     pitch_change_all=args.pitch_change_all,
                                     reverb_rm_size=args.reverb_size, reverb_wet=args.reverb_wetness,
                                     reverb_dry=args.reverb_dryness, reverb_damping=args.reverb_damping,
                                     output_format=args.output_format)
    print(f'[+] Cover generated at {cover_path}')


















