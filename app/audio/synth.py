"""Procedural audio: every sound is synthesised at startup (no asset licensing)."""
from __future__ import annotations

import math

import numpy as np
import pygame

SR = 44100


def _env(n: int, attack: float = 0.004, decay: float = 0.18) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / SR
    a = np.clip(t / max(attack, 1e-4), 0.0, 1.0)
    return a * np.exp(-t / max(decay, 1e-4))


def _sine(freq, n, phase=0.0):
    t = np.arange(n, dtype=np.float64) / SR
    return np.sin(2 * math.pi * freq * t + phase)


def _sweep(f0, f1, n, decay=0.15):
    t = np.arange(n, dtype=np.float64) / SR
    f = f0 + (f1 - f0) * (t / max(t[-1], 1e-4))
    phase = 2 * math.pi * np.cumsum(f) / SR
    return np.sin(phase) * np.exp(-t / max(decay, 1e-4))


def _make(data: np.ndarray) -> pygame.mixer.Sound:
    data = np.nan_to_num(data)
    peak = float(np.max(np.abs(data))) or 1.0
    data = np.clip(data / peak * 0.92, -1.0, 1.0)
    arr = (data * 32767).astype(np.int16)
    stereo = np.repeat(arr[:, None], 2, axis=1)
    return pygame.sndarray.make_sound(np.ascontiguousarray(stereo))


class Audio:
    def __init__(self, volume: float = 0.75, music: float = 0.22):
        self.volume = volume
        self.music_vol = music
        self.ok = False
        self.sounds: dict[str, pygame.mixer.Sound] = {}
        self.music_channel = None
        try:
            pygame.mixer.init(frequency=SR, size=-16, channels=2, buffer=512)
            pygame.mixer.set_num_channels(24)
            self._build()
            self.ok = True
        except Exception as exc:
            print("audio disabled:", exc)
        self.set_volume(volume)

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        rng = np.random.default_rng(7)
        n = int(0.14 * SR)
        hit = _sweep(760, 240, n, 0.045) * 0.9 + rng.normal(0, 0.35, n) * _env(n, 0.001, 0.035)
        self.sounds["hit"] = _make(hit * _env(n, 0.001, 0.09))

        n = int(0.12 * SR)
        nb = rng.normal(0, 0.4, n)
        bounce = _sweep(220, 90, n, 0.07) * 0.7 + nb * _env(n, 0.001, 0.03) * 0.5
        self.sounds["bounce"] = _make(bounce * 0.8)

        n = int(0.30 * SR)
        smash = _sweep(1100, 130, n, 0.11) * 0.8 + rng.normal(0, 0.5, n) * _env(n, 0.001, 0.06)
        self.sounds["smash"] = _make(np.tanh(smash * 2.2) * 0.9)

        n = int(0.26 * SR)
        swoosh = rng.normal(0, 1.0, n)
        k = np.hanning(96)
        swoosh = np.convolve(swoosh, k / k.sum(), mode="same")
        swoosh *= np.sin(np.linspace(0, math.pi, n)) ** 1.4
        self.sounds["serve"] = _make(swoosh * 1.4)

        n = int(0.10 * SR)
        self.sounds["ai_hit"] = _make(_sweep(420, 260, n, 0.05) * _env(n, 0.002, 0.06))

        n = int(0.055 * SR)
        self.sounds["tick"] = _make(_sine(1180, n) * _env(n, 0.001, 0.025) * 0.6)

        n = int(0.35 * SR)
        vib = np.sin(2 * math.pi * 5.5 * np.arange(n) / SR)
        whistle = _sine(880, n) * (1 + 0.01 * vib)
        self.sounds["whistle"] = _make(whistle * _env(n, 0.02, 0.12) * 0.5)

        n = int(0.16 * SR)
        buzz = np.sign(_sine(190, n)) * _env(n, 0.002, 0.05)
        self.sounds["net"] = _make(buzz * 0.35)

        # ascending / descending arpeggio
        def arp(freqs, dur=0.11):
            out = []
            for f in freqs:
                m = int(dur * SR)
                out.append(_sine(f, m) * _env(m, 0.002, 0.10))
            return np.concatenate(out)
        self.sounds["point_win"] = _make(arp([523.25, 659.25, 783.99, 1046.5]))
        self.sounds["point_lose"] = _make(arp([392.0, 311.1, 261.6, 196.0], 0.13))
        self.sounds["ui"] = _make(_sine(960, int(0.04 * SR)) * _env(int(0.04 * SR), 0.001, 0.02) * 0.5)
        self.sounds["start"] = _make(arp([392, 523, 659, 784], 0.09))

        self.music = self._build_music()

    # ------------------------------------------------------------------ music
    def _build_music(self):
        bpm = 96
        beat = 60.0 / bpm
        bars = 8
        total = int(bars * 4 * beat * SR)
        mix = np.zeros(total, dtype=np.float64)
        chords = [
            [220.0, 261.63, 329.63],   # Am
            [174.61, 220.0, 261.63],   # F
            [196.0, 246.94, 293.66],   # G
            [164.81, 207.65, 246.94],  # Em
        ]
        t_all = np.arange(total) / SR
        # pad
        for bar in range(bars):
            chord = chords[bar % 4]
            t0 = bar * 4 * beat
            dur = 4 * beat
            m = int(dur * SR)
            tt = np.arange(m) / SR
            env = np.minimum(tt / 0.55, 1.0) * np.minimum((dur - tt) / 0.9, 1.0)
            env = np.clip(env, 0, 1)
            seg = np.zeros(m)
            for f in chord:
                for det in (-0.004, 0.0, 0.005):
                    seg += 0.16 * np.sin(2 * math.pi * f * (1 + det) * tt)
                    seg += 0.05 * np.sin(2 * math.pi * f * 2 * (1 + det) * tt)
            trem = 0.85 + 0.15 * np.sin(2 * math.pi * 0.7 * tt)
            start = int(t0 * SR)
            end = min(start + m, total)
            mix[start:end] += (seg * env * trem)[:end - start]
        # bass
        for bar in range(bars):
            root = chords[bar % 4][0] / 2.0
            for b in range(4):
                t0 = (bar * 4 + b) * beat
                m = int(beat * 0.9 * SR)
                tt = np.arange(m) / SR
                seg = np.sin(2 * math.pi * root * tt) * np.exp(-tt / 0.35)
                start = int(t0 * SR)
                end = min(start + m, total)
                mix[start:end] += 0.30 * seg[:end - start]
        # hats
        rng = np.random.default_rng(3)
        for i in range(bars * 8):
            t0 = i * beat * 0.5
            m = int(0.035 * SR)
            seg = rng.normal(0, 1, m) * np.exp(-np.arange(m) / (0.010 * SR))
            start = int(t0 * SR)
            end = min(start + m, total)
            mix[start:end] += 0.055 * seg[:end - start]
        # kick
        for i in range(bars * 4):
            t0 = i * beat
            m = int(0.22 * SR)
            tt = np.arange(m) / SR
            f = 105 * np.exp(-tt * 24) + 42
            seg = np.sin(2 * math.pi * np.cumsum(f) / SR) * np.exp(-tt / 0.12)
            start = int(t0 * SR)
            end = min(start + m, total)
            mix[start:end] += 0.34 * seg[:end - start]
        # fade loop edges
        fade = int(0.05 * SR)
        mix[:fade] *= np.linspace(0, 1, fade)
        mix[-fade:] *= np.linspace(1, 0, fade)
        return _make(mix)

    # ------------------------------------------------------------------ play
    def play(self, name: str, gain: float = 1.0) -> None:
        if not self.ok:
            return
        snd = self.sounds.get(name)
        if snd is None:
            return
        try:
            ch = pygame.mixer.find_channel(True)
            if ch is not None:
                ch.set_volume(min(1.0, self.volume * gain))
                ch.play(snd)
        except Exception:
            pass

    def start_music(self) -> None:
        if not self.ok:
            return
        try:
            self.music_channel = pygame.mixer.Channel(0)
            self.music_channel.set_volume(self.music_vol)
            self.music_channel.play(self.music, loops=-1)
        except Exception:
            pass

    def set_volume(self, volume: float) -> None:
        self.volume = float(volume)
        if getattr(self, "music_channel", None) is not None:
            self.music_channel.set_volume(self.music_vol)

    def set_music(self, value: float) -> None:
        self.music_vol = float(value)
        if self.music_channel is not None:
            self.music_channel.set_volume(self.music_vol)
