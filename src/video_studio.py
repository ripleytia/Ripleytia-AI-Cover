"""
AI Music Video, Audio Spectrum & Kinetic Karaoke Studio (V5.0) for Ripleytia AI Sound Studio.
Generates ready-to-upload MP4 videos directly from AI Covers:
- 16:9 YouTube (1920x1080 or 1280x720) & 9:16 TikTok/Reels/Shorts (1080x1920)
- Audio-reactive FFT Spectrum Bars + Beat Pulse
- Blurred Album Cover / Custom Image or Studio Gradient Backdrop
- LRC Synced Kinetic Karaoke Subtitle (.ass) Burn-In via FFmpeg
- NVIDIA RTX h264_nvenc Hardware Acceleration (with libx264 fallback)
"""

import os
import re
import subprocess
from typing import Callable, Optional, Tuple
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def _find_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def lrc_to_ass(lrc_text: str, ass_path: str, width: int, height: int, song_duration: float) -> Optional[str]:
    """
    Converts LRC synced lyrics ('[00:12.34] Line text') into styled ASS karaoke subtitles.
    If no timestamps exist, distributes plain lines cleanly across the track duration.
    """
    if not lrc_text or not lrc_text.strip():
        return None

    pattern = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]\s*(.+)")
    events = []
    for line in lrc_text.splitlines():
        m = pattern.match(line.strip())
        if m:
            mins = int(m.group(1))
            secs = float(m.group(2))
            txt = m.group(3).strip()
            if txt:
                events.append((mins * 60.0 + secs, txt))

    if not events:
        # Fallback: plain text evenly timed across song
        plain_lines = [l.strip() for l in lrc_text.splitlines() if l.strip() and not l.startswith("[")]
        if not plain_lines:
            return None
        step = max(2.5, (song_duration * 0.85) / max(1, len(plain_lines)))
        events = [(3.0 + i * step, txt) for i, txt in enumerate(plain_lines[:80])]

    font_size = 54 if width >= height else 56
    margin_v = int(height * 0.14) if width >= height else int(height * 0.22)

    def _fmt_ts(sec: float) -> str:
        sec = max(0.0, sec)
        h = int(sec // 3600)
        m = int((sec % 3600) // 60)
        s = sec % 60.0
        return f"{h}:{m:02d}:{s:05.2f}"

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Karaoke,Segoe UI,{font_size},&H00FFFFFF,&H00E490A3,&H00180A2E,&H90000000,-1,0,0,0,100,100,0,0,1,3,2,2,60,60,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    rows = []
    for i, (t_start, txt) in enumerate(events):
        t_end = events[i + 1][0] if i + 1 < len(events) else min(song_duration, t_start + 5.0)
        t_end = max(t_start + 0.6, min(t_end, t_start + 9.0))
        safe_txt = txt.replace("{", "(").replace("}", ")")
        rows.append(f"Dialogue: 0,{_fmt_ts(t_start)},{_fmt_ts(t_end)},Karaoke,,0,0,0,,{{\\fad(180,150)}}{safe_txt}")

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(rows) + "\n")
    return ass_path


def _build_static_backdrop(
    width: int,
    height: int,
    cover_image_path: Optional[str],
    title_text: str,
    subtitle_text: str,
    accent_rgb: Tuple[int, int, int] = (123, 104, 238),
) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """Builds high-res studio backdrop + center album card and returns (bg_img, card_bbox)."""
    bg = Image.new("RGB", (width, height), (14, 12, 24))
    draw = ImageDraw.Draw(bg)

    # Vertical gradient backdrop
    for y in range(height):
        t = y / max(1, height - 1)
        r = int(12 + 22 * (1 - t))
        g = int(10 + 12 * (1 - t))
        b = int(22 + 38 * (1 - t))
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    art_img = None
    if cover_image_path and os.path.exists(cover_image_path):
        try:
            art_img = Image.open(cover_image_path).convert("RGB")
        except Exception:
            art_img = None

    if art_img is not None:
        # Full blurred backdrop
        aspect_target = width / height
        aw, ah = art_img.size
        if aw / ah > aspect_target:
            new_w = int(ah * aspect_target)
            left = (aw - new_w) // 2
            cropped = art_img.crop((left, 0, left + new_w, ah))
        else:
            new_h = int(aw / aspect_target)
            top = (ah - new_h) // 2
            cropped = art_img.crop((0, top, aw, top + new_h))
        blurred = cropped.resize((width, height), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=28))
        # Darken blurred image for text readability
        dark = Image.new("RGB", (width, height), (10, 8, 18))
        bg = Image.blend(blurred, dark, alpha=0.58)
        draw = ImageDraw.Draw(bg)

    # Card sizing for 16:9 vs 9:16
    is_vertical = height > width
    card_size = int(min(width, height) * (0.46 if is_vertical else 0.36))
    card_x = (width - card_size) // 2
    card_y = int(height * (0.14 if is_vertical else 0.14))

    # Glow frame behind album card
    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    pad = 14
    gdraw.rounded_rectangle(
        [card_x - pad, card_y - pad, card_x + card_size + pad, card_y + card_size + pad],
        radius=28,
        fill=(accent_rgb[0], accent_rgb[1], accent_rgb[2], 95),
    )
    glow = glow.filter(ImageFilter.GaussianBlur(radius=18))
    bg = Image.alpha_composite(bg.convert("RGBA"), glow).convert("RGB")
    draw = ImageDraw.Draw(bg)

    if art_img is not None:
        sq_side = min(art_img.size)
        lx = (art_img.width - sq_side) // 2
        ty = (art_img.height - sq_side) // 2
        card_art = art_img.crop((lx, ty, lx + sq_side, ty + sq_side)).resize((card_size, card_size), Image.Resampling.LANCZOS)
    else:
        card_art = Image.new("RGB", (card_size, card_size), (26, 20, 44))
        cd = ImageDraw.Draw(card_art)
        for rad in range(card_size // 2, 10, -8):
            c_val = int(40 + 120 * (1 - rad / (card_size / 2)))
            cd.ellipse(
                [card_size // 2 - rad, card_size // 2 - rad, card_size // 2 + rad, card_size // 2 + rad],
                outline=(min(255, accent_rgb[0]), min(255, c_val), 240),
                width=2,
            )

    bg.paste(card_art, (card_x, card_y))
    draw.rounded_rectangle([card_x, card_y, card_x + card_size, card_y + card_size], radius=10, outline=accent_rgb, width=3)

    # Song & Model Title below card
    font_title = _find_font(44 if is_vertical else 42, bold=True)
    font_sub = _find_font(28 if is_vertical else 26, bold=False)

    ty_text = card_y + card_size + 26
    draw.text((width // 2, ty_text), title_text[:48], fill=(255, 255, 255), font=font_title, anchor="mt")
    draw.text((width // 2, ty_text + 54), subtitle_text[:60], fill=(185, 165, 245), font=font_sub, anchor="mt")

    return bg, (card_x, card_y, card_x + card_size, card_y + card_size)


def render_ai_cover_video(
    audio_path: str,
    output_video_path: str,
    title_text: str,
    subtitle_text: str = "Ripleytia AI Sound Studio V5.0",
    aspect_mode: str = "16:9 YouTube (1920x1080)",
    cover_image_path: Optional[str] = None,
    lrc_lyrics: Optional[str] = None,
    fps: int = 30,
    bar_color: Tuple[int, int, int] = (138, 102, 255),
    use_nvenc: bool = True,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> str:
    """
    Pipes audio-reactive spectrum frames directly into FFmpeg (h264_nvenc or libx264)
    and optionally burns synced ASS karaoke lyrics.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Video için ses dosyası bulunamadı: {audio_path}")

    if "9:16" in aspect_mode:
        width, height = 1080, 1920
    elif "720p" in aspect_mode:
        width, height = 1280, 720
    else:
        width, height = 1920, 1080

    if progress_cb:
        progress_cb(f"[Video Stüdyo V5] Ses spektrumu analiz ediliyor ({width}x{height} @ {fps}fps)...")

    y, sr = sf.read(audio_path, dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=-1)
    duration = len(y) / float(sr)
    total_frames = max(1, int(duration * fps))

    # Compute FFT spectrum per video frame cleanly
    n_bars = 56
    win_len = max(512, int(sr / fps))
    hann = np.hanning(win_len).astype(np.float32)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / sr)
    # Log-spaced bins between 50 Hz and 12 kHz
    band_edges = np.geomspace(50.0, min(12000.0, sr * 0.45), n_bars + 1)
    band_masks = [(freqs >= band_edges[b]) & (freqs < band_edges[b + 1]) for b in range(n_bars)]

    spec_frames = np.zeros((total_frames, n_bars), dtype=np.float32)
    step = len(y) / total_frames
    for i in range(total_frames):
        center = int(i * step)
        s = max(0, center - win_len // 2)
        chunk = y[s:s + win_len]
        if len(chunk) < win_len:
            chunk = np.pad(chunk, (0, win_len - len(chunk)))
        mag = np.abs(np.fft.rfft(chunk * hann))
        for b, mask in enumerate(band_masks):
            if np.any(mask):
                spec_frames[i, b] = float(np.sqrt(np.mean(mag[mask] ** 2)))

    # Normalize & temporal smooth bars (smooth attack & decay)
    max_ref = np.percentile(spec_frames, 99.2) + 1e-6
    spec_frames = np.clip(spec_frames / max_ref, 0.0, 1.0) ** 0.72
    for i in range(1, total_frames):
        # Smooth release
        spec_frames[i] = np.maximum(spec_frames[i], spec_frames[i - 1] * 0.74)

    bg_base, _ = _build_static_backdrop(
        width, height, cover_image_path, title_text, subtitle_text, accent_rgb=bar_color
    )

    ass_path = None
    if lrc_lyrics and lrc_lyrics.strip():
        ass_path = os.path.splitext(output_video_path)[0] + "_karaoke.ass"
        ass_path = lrc_to_ass(lrc_lyrics, ass_path, width, height, duration)

    os.makedirs(os.path.dirname(os.path.abspath(output_video_path)), exist_ok=True)
    if not output_video_path.lower().endswith(".mp4"):
        output_video_path = os.path.splitext(output_video_path)[0] + ".mp4"

    codec = "h264_nvenc" if use_nvenc else "libx264"

    def _build_cmd(enc: str):
        vf_filters = []
        if ass_path and os.path.exists(ass_path):
            esc_ass = ass_path.replace("\\", "/").replace(":", "\\:")
            vf_filters.append(f"ass='{esc_ass}'")
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(fps),
            "-i", "-",
            "-i", audio_path,
        ]
        if vf_filters:
            cmd.extend(["-vf", ",".join(vf_filters)])
        cmd.extend(["-c:v", enc])
        if enc == "h264_nvenc":
            cmd.extend(["-preset", "p4", "-cq", "20"])
        else:
            cmd.extend(["-preset", "fast", "-crf", "20"])
        cmd.extend(["-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "320k", "-shortest", output_video_path])
        return cmd

    is_vertical = height > width
    spec_y_base = int(height * (0.72 if is_vertical else 0.85))
    spec_max_h = int(height * (0.14 if is_vertical else 0.22))
    margin_x = int(width * 0.08)
    usable_w = width - 2 * margin_x
    bar_slot = usable_w / n_bars
    bar_w = max(4, int(bar_slot * 0.68))

    if progress_cb:
        progress_cb(f"[Video Stüdyo V5] Kareler çiziliyor ve {codec} ile kodlanıyor ({total_frames} kare)...")

    def _run_pipe(enc: str):
        proc = subprocess.Popen(
            _build_cmd(enc),
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            for f_idx in range(total_frames):
                frame = bg_base.copy()
                fdraw = ImageDraw.Draw(frame)
                bars = spec_frames[f_idx]
                for b_idx in range(n_bars):
                    val = float(bars[b_idx])
                    bh = max(4, int(val * spec_max_h))
                    x0 = int(margin_x + b_idx * bar_slot)
                    x1 = x0 + bar_w
                    y1 = spec_y_base
                    y0 = y1 - bh
                    c_r = min(255, int(bar_color[0] + 60 * val))
                    c_g = min(255, int(bar_color[1] + 90 * val))
                    c_b = min(255, int(bar_color[2]))
                    fdraw.rounded_rectangle([x0, y0, x1, y1], radius=3, fill=(c_r, c_g, c_b))
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            _, err = proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError(err.decode("utf-8", errors="ignore"))
        except Exception:
            if proc.poll() is None:
                proc.kill()
            raise

    try:
        _run_pipe(codec)
    except Exception as nv_err:
        if codec == "h264_nvenc":
            if progress_cb:
                progress_cb(f"[Video Stüdyo] NVENC kullanılamadı ({nv_err}), libx264 ile kodlanıyor...")
            _run_pipe("libx264")
        else:
            raise

    if ass_path and os.path.exists(ass_path):
        try:
            os.remove(ass_path)
        except Exception:
            pass

    if progress_cb:
        progress_cb(f"[Video Stüdyo V5] Başarılı! Video kaydedildi: {output_video_path}")
    return output_video_path
