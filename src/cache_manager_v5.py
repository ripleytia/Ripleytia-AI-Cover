"""
Smart Disk & Cache Manager (V5.0) for Ripleytia AI Sound Studio.
Scans song_output/ subdirectories, measures intermediate .wav cache footprint vs final covers,
and safely cleans intermediate stem/cache files without deleting finished .mp3/.wav/.flac covers.
"""

import os
import json
from typing import Dict, List


FINAL_COVER_MARKERS = (" Ver).", "_cover.", " Ver_mastered.")


def is_final_cover_file(filename: str, is_root: bool = False) -> bool:
    """Distinguishes finished user covers from intermediate UVR/RVC .wav stems."""
    lower = filename.lower()
    if is_root and lower.endswith((".mp3", ".flac", ".wav", ".m4a")):
        return True
    if " ver)." in lower and lower.endswith((".mp3", ".flac", ".wav")):
        return True
    return False


def scan_output_cache(output_root: str, extra_cache_dirs: List[str] = None) -> Dict:
    """
    Returns breakdown of disk usage in song_output/ (and optional extra cache dirs):
    - cache_bytes, cache_files, final_bytes, final_files, folder_count
    """
    stats = {
        "cache_bytes": 0,
        "cache_files": 0,
        "final_bytes": 0,
        "final_files": 0,
        "folder_count": 0,
    }
    if os.path.exists(output_root):
        for entry in os.scandir(output_root):
            if entry.is_file():
                if is_final_cover_file(entry.name, is_root=True):
                    stats["final_bytes"] += entry.stat().st_size
                    stats["final_files"] += 1
            elif entry.is_dir():
                if entry.name.lower() == "youtube_downloads":
                    continue
                stats["folder_count"] += 1
                for root, _, files in os.walk(entry.path):
                    for fname in files:
                        fpath = os.path.join(root, fname)
                        try:
                            sz = os.path.getsize(fpath)
                        except OSError:
                            continue
                        if is_final_cover_file(fname, is_root=False):
                            stats["final_bytes"] += sz
                            stats["final_files"] += 1
                        else:
                            stats["cache_bytes"] += sz
                            stats["cache_files"] += 1

    for extra_dir in (extra_cache_dirs or []):
        if not extra_dir or not os.path.exists(extra_dir):
            continue
        for root, _, files in os.walk(extra_dir):
            for fname in files:
                fpath = os.path.join(root, fname)
                try:
                    stats["cache_bytes"] += os.path.getsize(fpath)
                    stats["cache_files"] += 1
                except OSError:
                    continue
    return stats


def clean_intermediate_cache(output_root: str, keep_manifests: bool = False, extra_cache_dirs: List[str] = None) -> Dict:
    """
    Safely deletes intermediate UVR5/RVC/TTA .wav cache files in song_output/<song_id>/
    (and optional extra cache directories like datasets/_cache)
    while preserving 100% of finished covers and finished datasets.
    """
    removed_bytes = 0
    removed_files = 0
    if os.path.exists(output_root):
        for entry in os.scandir(output_root):
            if not entry.is_dir():
                continue
            if entry.name.lower() == "youtube_downloads":
                continue
            for root, _, files in os.walk(entry.path):
                for fname in files:
                    if is_final_cover_file(fname, is_root=False):
                        continue
                    if keep_manifests and fname == "cache_manifest.json":
                        continue
                    fpath = os.path.join(root, fname)
                    try:
                        sz = os.path.getsize(fpath)
                        os.remove(fpath)
                        removed_bytes += sz
                        removed_files += 1
                    except Exception:
                        pass

            # Prune completely empty subdirs after cleanup
            for root, dirs, files in os.walk(entry.path, topdown=False):
                if not dirs and not files:
                    try:
                        os.rmdir(root)
                    except Exception:
                        pass

    for extra_dir in (extra_cache_dirs or []):
        if not extra_dir or not os.path.exists(extra_dir):
            continue
        for root, dirs, files in os.walk(extra_dir, topdown=False):
            for fname in files:
                fpath = os.path.join(root, fname)
                try:
                    sz = os.path.getsize(fpath)
                    os.remove(fpath)
                    removed_bytes += sz
                    removed_files += 1
                except Exception:
                    pass
            if root != extra_dir and not os.listdir(root):
                try:
                    os.rmdir(root)
                except Exception:
                    pass

    return {"removed_bytes": removed_bytes, "removed_files": removed_files}


def format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 ** 3:
        return f"{num_bytes / (1024 ** 3):.2f} GB"
    if num_bytes >= 1024 ** 2:
        return f"{num_bytes / (1024 ** 2):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.0f} KB"
    return f"{num_bytes} B"
