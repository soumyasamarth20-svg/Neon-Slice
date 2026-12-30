"""Paths, screen constants, and persisted settings for NEON SLICE."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
CONFIG_DIR = ROOT / "config"
MODEL_PATH = ASSETS / "models" / "hand_landmarker.task"
FONT_DIR = ASSETS / "fonts"

SCREEN_W = 1600
SCREEN_H = 900
FPS_CAP = 144

# Kept short: a run is a 60-second score attack.
DEFAULTS = {
    "camera_index": 0,
    "sensitivity": 1.85,
    "y_offset": 0.05,
    "latency_ms": 20.0,
    "volume": 0.75,
    "music": 0.25,
    "fullscreen": False,
    "preview": True,
    "skeleton": True,
    "quality": "high",
    "mirror": True,
}

SETTINGS_PATH = CONFIG_DIR / "settings.json"
BEST_PATH = CONFIG_DIR / "best.json"
PROFILES_PATH = CONFIG_DIR / "profiles.json"
FACES_DIR = CONFIG_DIR / "faces"


def load_settings() -> dict:
    data = dict(DEFAULTS)
    try:
        if SETTINGS_PATH.exists():
            raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key, value in raw.items():
                    if key in data:
                        data[key] = value
    except Exception:
        pass
    return data


def save_settings(settings: dict) -> None:
    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    except Exception:
        pass


def load_best() -> int:
    try:
        raw = json.loads(BEST_PATH.read_text(encoding="utf-8"))
        return int(raw.get("best", 0))
    except Exception:
        return 0


def save_best(score: int) -> None:
    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        BEST_PATH.write_text(json.dumps({"best": int(score)}), encoding="utf-8")
    except Exception:
        pass
