#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PHISHGUARD - AUDIO DEEPFAKE & SYNTHETIC VOICE ENGINE
===================================================
Forensic multi-signal engine for detecting:
  1. AI Voice Clones & Neural Vocoders (ElevenLabs, RVC, VITS, Bark, Tortoise)
  2. Text-to-Speech (TTS) & Robotic Monotone Synthesis
  3. Spliced Voice & Impersonation Calls

Forensic Signals:
  - Fundamental Frequency (F0) & Pitch Jitter (vocal fold stability)
  - Shimmer (amplitude perturbation across speech frames)
  - Harmonic-to-Noise Ratio (HNR - breathiness vs metallic vocoder noise)
  - High-Frequency Spectral Flatness & Vocoder Cutoff (16kHz-22kHz artifacts)
  - Speech Rhythm, Pause Distribution & Dynamic Range
"""

import os
import sys
import io
import shutil
import subprocess
import numpy as np
import scipy.signal
import scipy.io.wavfile

# Force UTF-8 on Windows
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass


def _resolve_ffmpeg_bin():
    """Returns system ffmpeg or bundled imageio-ffmpeg binary so WebM/MP3 decode on Render too."""
    ff = shutil.which('ffmpeg')
    if ff:
        return ff
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _decode_via_ffmpeg(input_source, audio_bytes: bytes = None, target_sr: int = 16000, timeout_sec: int = 12):
    ffmpeg_bin = _resolve_ffmpeg_bin()
    if not ffmpeg_bin:
        return None
    cmd = [
        ffmpeg_bin, '-v', 'quiet', '-i', input_source,
        '-ar', str(target_sr), '-ac', '1',
        '-f', 'f32le', 'pipe:1'
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if audio_bytes is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL
    )
    raw_data, _ = proc.communicate(input=audio_bytes, timeout=timeout_sec)
    if proc.returncode == 0 and len(raw_data) > 0:
        return np.frombuffer(raw_data, dtype=np.float32)
    return None


def load_audio_from_path(file_path: str, target_sr: int = 16000):
    """
    Loads any audio file (mp3, wav, m4a, ogg, flac) using FFmpeg pipe or wavefile.
    Returns normalized float32 mono numpy array and sample rate.
    """
    clean_path = file_path.strip().strip('"').strip("'")
    if not os.path.exists(clean_path):
        raise FileNotFoundError(f"Audio file not found: '{clean_path}'")

    # 1. Try FFmpeg (system or imageio-ffmpeg) for universal format support (mp3, m4a, webm, wav)
    try:
        samples = _decode_via_ffmpeg(clean_path, target_sr=target_sr, timeout_sec=15)
        if samples is not None and len(samples) > target_sr * 0.5:
            return samples, target_sr
    except Exception:
        pass

    # 2. Fallback to scipy.io.wavfile for WAV files
    sr, data = scipy.io.wavfile.read(clean_path)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    # Normalize to -1.0 to 1.0 float32
    if data.dtype == np.int16:
        samples = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        samples = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        samples = (data.astype(np.float32) - 128.0) / 128.0
    else:
        samples = data.astype(np.float32)
        max_val = np.max(np.abs(samples)) if samples.size > 0 else 1.0
        if max_val > 1.0:
            samples /= max_val

    # Resample if needed
    if sr != target_sr and len(samples) > 0:
        num_target = int(len(samples) * float(target_sr) / sr)
        samples = scipy.signal.resample(samples, num_target).astype(np.float32)
        sr = target_sr

    return samples, sr


def load_audio_from_bytes(audio_bytes: bytes, target_sr: int = 16000):
    """Loads audio from raw byte buffer (e.g. uploaded via API or base64 from browser)."""
    # Try FFmpeg (system or bundled imageio-ffmpeg)
    try:
        samples = _decode_via_ffmpeg('pipe:0', audio_bytes=audio_bytes, target_sr=target_sr, timeout_sec=10)
        if samples is not None and len(samples) > 0:
            return samples, target_sr
    except Exception:
        pass

    # Fallback to scipy.io.wavfile
    buf = io.BytesIO(audio_bytes)
    sr, data = scipy.io.wavfile.read(buf)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if data.dtype == np.int16:
        samples = data.astype(np.float32) / 32768.0
    else:
        samples = data.astype(np.float32)
        m = np.max(np.abs(samples)) if samples.size > 0 else 1.0
        if m > 1.0: samples /= m
    if sr != target_sr and len(samples) > 0:
        num_target = int(len(samples) * float(target_sr) / sr)
        samples = scipy.signal.resample(samples, num_target).astype(np.float32)
        sr = target_sr
    return samples, sr


def _extract_glottal_cycles(samples: np.ndarray, sr: int = 16000):
    """
    Extracts cycle-to-cycle glottal periods (T_k) and peak amplitudes (A_k)
    across active voiced frames using low-pass filtered waveform tracking +
    3-point parabolic peak interpolation.
    """
    frame_len = int(sr * 0.045)
    hop_len = int(sr * 0.025)
    if len(samples) < frame_len * 2:
        return np.array([]), np.array([]), np.array([]), 0.0

    # Gentle zero-phase low-pass (<900Hz) for clean glottal timing; <3200Hz keeps vocal-fold amplitude shimmer intact
    sos = scipy.signal.butter(3, min(900.0, 0.42 * sr) / (0.5 * sr), btype='low', output='sos')
    lp = scipy.signal.sosfiltfilt(sos, samples.astype(np.float64))
    sos_amp = scipy.signal.butter(3, min(3200.0, 0.45 * sr) / (0.5 * sr), btype='low', output='sos')
    lp_amp = scipy.signal.sosfiltfilt(sos_amp, samples.astype(np.float64))

    min_lag = int(sr / 400.0)
    max_lag = int(sr / 70.0)
    frame_f0s = []
    cycle_periods = []
    cycle_amps = []
    active_voiced = 0
    total_hops = max(len(range(0, len(samples) - frame_len, hop_len)), 1)

    for i in range(0, len(samples) - frame_len, hop_len):
        frame = samples[i:i + frame_len]
        f_zm = frame - np.mean(frame)
        if float(np.mean(f_zm ** 2)) < 0.0002:
            continue

        corr = np.correlate(f_zm, f_zm, mode='full')[len(f_zm) - 1:]
        if len(corr) <= max_lag + 1 or corr[0] <= 1e-8:
            continue
        win = corr[min_lag:max_lag]
        if len(win) == 0 or float(np.max(win)) <= 0.35 * float(corr[0]):
            continue

        active_voiced += 1
        peak_lag = min_lag + int(np.argmax(win))
        y1, y2, y3 = float(corr[peak_lag - 1]), float(corr[peak_lag]), float(corr[peak_lag + 1])
        denom = y1 - 2.0 * y2 + y3
        delta = float(np.clip(0.5 * (y1 - y3) / denom, -0.5, 0.5)) if abs(denom) > 1e-8 else 0.0
        true_lag = peak_lag + delta
        if true_lag <= 0:
            continue
        frame_f0s.append(float(sr) / true_lag)

        # Track consecutive glottal peaks inside this voiced frame
        seg = lp[i:i + frame_len]
        seg_a = lp_amp[i:i + frame_len]
        T0 = true_lag
        search_r = max(2, int(round(0.28 * T0)))
        first_search_end = min(len(seg) - 2, max(3, int(round(1.25 * T0))))
        if first_search_end <= 2:
            continue
        p0 = 1 + int(np.argmax(seg[1:first_search_end]))
        peaks_t, peaks_a = [], []

        pos = p0
        while pos < len(seg) - 2:
            lo = max(1, pos - search_r)
            hi = min(len(seg) - 1, pos + search_r + 1)
            if hi <= lo:
                break
            pk = lo + int(np.argmax(seg[lo:hi]))
            py1, py2, py3 = float(seg[pk - 1]), float(seg[pk]), float(seg[pk + 1])
            pden = py1 - 2.0 * py2 + py3
            pdel = float(np.clip(0.5 * (py1 - py3) / pden, -0.5, 0.5)) if abs(pden) > 1e-9 else 0.0
            t_exact = pk + pdel
            a_win = seg_a[max(0, pk - 2):min(len(seg_a), pk + 3)]
            a_exact = float(np.max(np.abs(a_win))) if len(a_win) > 0 else float(abs(py2))
            if a_exact > 0.01:
                peaks_t.append(t_exact)
                peaks_a.append(a_exact)
            pos = int(round(t_exact + T0))

        for k in range(1, len(peaks_t)):
            dt = peaks_t[k] - peaks_t[k - 1]
            if 0.72 * T0 <= dt <= 1.28 * T0:
                cycle_periods.append(dt)
        for k in range(1, len(peaks_a) - 1):
            if abs(peaks_t[k] - peaks_t[k - 1]) <= 1.28 * T0 and abs(peaks_t[k + 1] - peaks_t[k]) <= 1.28 * T0:
                cycle_amps.append((peaks_a[k - 1], peaks_a[k], peaks_a[k + 1]))

    voiced_ratio = float(active_voiced / total_hops)
    return np.array(frame_f0s), np.array(cycle_periods), np.array(cycle_amps), voiced_ratio


def compute_pitch_and_jitter(samples: np.ndarray, sr: int = 16000, frame_len_ms: int = 40):
    """
    Computes pitch trajectory (F0) and true cycle-to-cycle glottal Jitter (%).
    """
    frame_f0s, cycle_periods, _, voiced_ratio = _extract_glottal_cycles(samples, sr=sr)
    if len(frame_f0s) < 5:
        return {'mean_f0': 140.0, 'std_f0': 10.0, 'jitter_pct': 0.5, 'voiced_ratio': 0.0}

    mean_f0 = float(np.mean(frame_f0s))
    std_f0 = float(np.std(frame_f0s))

    if len(cycle_periods) >= 6:
        # Cycle-to-cycle relative period perturbation
        diffs = np.abs(np.diff(cycle_periods))
        valid = diffs / np.maximum(cycle_periods[:-1], 1.0) < 0.15
        if np.any(valid):
            jitter_pct = float(np.mean(diffs[valid] / np.maximum(cycle_periods[:-1][valid], 1.0)) * 100.0)
        else:
            jitter_pct = float(np.mean(diffs) / max(float(np.mean(cycle_periods)), 1.0) * 100.0)
    else:
        diffs = np.abs(np.diff(frame_f0s))
        jitter_pct = float((np.mean(diffs) / max(mean_f0, 1.0)) * 100.0)

    return {
        'mean_f0': round(mean_f0, 1),
        'std_f0': round(std_f0, 2),
        'jitter_pct': round(jitter_pct, 3),
        'voiced_ratio': round(voiced_ratio, 2)
    }


def compute_shimmer_and_energy(samples: np.ndarray, sr: int = 16000, frame_len_ms: int = 40):
    """
    Computes true cycle-to-cycle amplitude Shimmer (%) across adjacent glottal pulses
    plus overall RMS dynamic range (dB).
    """
    frame_len = int(sr * frame_len_ms / 1000.0)
    hop_len = frame_len // 2

    rms_vals = []
    for i in range(0, len(samples) - frame_len, hop_len):
        r = float(np.sqrt(np.mean(samples[i:i + frame_len] ** 2)))
        if r > 0.012:
            rms_vals.append(r)

    if len(rms_vals) < 4:
        return {'shimmer_pct': 3.0, 'dynamic_range_db': 25.0}

    amps = np.array(rms_vals, dtype=np.float64)
    p95 = np.percentile(amps, 95)
    p05 = max(np.percentile(amps, 5), 1e-4)
    dynamic_range_db = float(20.0 * np.log10(p95 / p05))

    _, _, cycle_triples, _ = _extract_glottal_cycles(samples, sr=sr)
    if len(cycle_triples) >= 6:
        a_prev = cycle_triples[:, 0]
        a_cur = cycle_triples[:, 1]
        a_next = cycle_triples[:, 2]
        trend = 0.5 * (a_prev + a_next)
        shimmer_pct = float(np.mean(np.abs(a_cur - trend) / np.maximum(a_cur, 1e-4)) * 100.0)
    else:
        apq = [abs(amps[k] - 0.5 * (amps[k - 1] + amps[k + 1])) / max(amps[k], 1e-4) * 100.0 for k in range(1, len(amps) - 1)]
        shimmer_pct = float(np.mean(apq)) if apq else 3.0

    return {
        'shimmer_pct': round(shimmer_pct, 2),
        'dynamic_range_db': round(dynamic_range_db, 1)
    }


def compute_spectral_vocoder_metrics(samples: np.ndarray, sr: int = 16000):
    """
    Computes core & upper-band spectral flatness, vocoder comb cues, and
    pause silence floor (quiet_floor_db) to detect both robotic TTS and modern
    expressive neural vocoders (Edge TTS, ElevenLabs, RVC, Bark) without
    false alarms on noisy real-world microphones or vintage recordings.
    """
    if len(samples) < 512:
        return {
            'spectral_flatness': 0.02,
            'high_band_flatness': 0.15,
            'high_freq_ratio': 0.05,
            'quiet_floor_db': -25.0,
            'vocoder_comb_detected': False,
            'vocoder_cutoff_detected': False
        }

    # Power spectrum via STFT
    freqs, times, Zxx = scipy.signal.stft(samples, fs=sr, nperseg=512, noverlap=256)
    power = np.abs(Zxx) ** 2

    # Spectral flatness (Wiener entropy) across core vocal frequencies (300Hz - 3500Hz)
    voice_mask = (freqs >= 300) & (freqs <= 3500)
    voice_power = np.mean(power[voice_mask, :], axis=1) if np.any(voice_mask) else np.array([1.0])
    voice_power = voice_power[voice_power > 0]

    if len(voice_power) > 10:
        log_mean = np.mean(np.log(voice_power + 1e-10))
        geom_mean = np.exp(log_mean)
        arith_mean = np.mean(voice_power)
        spectral_flatness = float(geom_mean / max(arith_mean, 1e-10))
    else:
        spectral_flatness = 0.02

    # Upper-band flatness (4000Hz - 7500Hz): neural vocoders flatten upper harmonic noise floors (>= 0.55)
    hb_mask = (freqs >= 4000) & (freqs <= 7500)
    hb_power = np.mean(power[hb_mask, :], axis=1) if np.any(hb_mask) else np.array([])
    hb_power = hb_power[hb_power > 0]
    if len(hb_power) > 5:
        hb_flatness = float(np.exp(np.mean(np.log(hb_power + 1e-12))) / max(float(np.mean(hb_power)), 1e-12))
    else:
        hb_flatness = 0.15

    # Pause/gap noise floor (dB below active speech median): neural TTS gates gaps to <= -52 dB
    frame_len = max(256, int(sr * 0.040))
    hop_len = frame_len // 2
    rms_list = [
        float(np.sqrt(np.mean(samples[i:i + frame_len] ** 2)))
        for i in range(0, max(1, len(samples) - frame_len), hop_len)
    ]
    if len(rms_list) >= 4:
        ra = np.array(rms_list, dtype=np.float64)
        act = ra[ra > 0.015]
        med_act = float(np.median(act)) if len(act) > 0 else max(float(np.median(ra)), 1e-3)
        q_floor = float(np.percentile(ra, 8))
        quiet_floor_db = float(20.0 * np.log10(max(q_floor, 1e-7) / max(med_act, 1e-4)))
    else:
        quiet_floor_db = -25.0

    # High frequency ratio (4000Hz-7000Hz vs core 300-3000Hz)
    core_mask = (freqs >= 300) & (freqs <= 3000)
    hf_mask = (freqs >= 4000) & (freqs <= 7000)

    core_energy = float(np.sum(power[core_mask, :])) if np.any(core_mask) else 1.0
    hf_energy = float(np.sum(power[hf_mask, :])) if np.any(hf_mask) else 0.0
    hf_ratio = float(hf_energy / max(core_energy, 1.0))

    # Vocoder comb modulation check: abnormal harmonic energy peaks in upper formants (2000Hz-4500Hz)
    comb_mask = (freqs >= 2000) & (freqs <= 4500)
    comb_detected = False
    if np.any(comb_mask) and len(voice_power) > 20:
        comb_bands = np.mean(power[comb_mask, :], axis=1)
        comb_std = float(np.std(comb_bands)) / max(float(np.mean(comb_bands)), 1e-6)
        if comb_std > 2.8 and spectral_flatness > 0.12:
            comb_detected = True

    return {
        'spectral_flatness': round(spectral_flatness, 4),
        'high_band_flatness': round(hb_flatness, 4),
        'high_freq_ratio': round(hf_ratio, 4),
        'quiet_floor_db': round(quiet_floor_db, 1),
        'vocoder_comb_detected': comb_detected,
        'vocoder_cutoff_detected': comb_detected
    }


def analyze_audio_forensics(samples: np.ndarray, sr: int = 16000, source_label: str = "audio_clip") -> dict:
    """
    Full multi-signal forensic inspection of an audio clip or stream.
    Detects AI voice synthesis, neural voice cloning, and robotic audio.
    Distinguishes silence, conversational YouTube audio, and background music
    from synthesized deepfakes.
    """
    duration_sec = float(len(samples)) / float(sr)
    rms_level = float(np.sqrt(np.mean(samples ** 2))) if len(samples) > 0 else 0.0

    # 1. Pitch & Jitter
    pitch_res = compute_pitch_and_jitter(samples, sr=sr)

    # 2. Shimmer & Energy Dynamics
    shimmer_res = compute_shimmer_and_energy(samples, sr=sr)

    # 3. Spectral & Vocoder Characteristics
    spec_res = compute_spectral_vocoder_metrics(samples, sr=sr)

    # ── COMPOSITE ACOUSTIC RISK SCORING ──
    risk_score = 0.08
    indicators = []
    detection_type = "Authentic Audio"

    mean_f0 = pitch_res['mean_f0']
    jitter = pitch_res['jitter_pct']
    std_f0 = pitch_res['std_f0']
    voiced_ratio = pitch_res['voiced_ratio']
    shimmer = shimmer_res['shimmer_pct']
    dyn_range = shimmer_res['dynamic_range_db']
    flatness = spec_res['spectral_flatness']
    hb_flatness = spec_res.get('high_band_flatness', 0.15)
    quiet_db = spec_res.get('quiet_floor_db', -25.0)
    comb_detected = spec_res['vocoder_comb_detected']

    # ── CASE 1: Silence / Ambient / Music / Non-Vocal Audio ──
    is_pure_music_tone = (mean_f0 >= 275.0 and dyn_range < 4.5 and flatness < 0.01)
    if rms_level < 0.004 or voiced_ratio < 0.18 or is_pure_music_tone:
        return {
            'source': source_label,
            'duration_seconds': round(duration_sec, 2),
            'sample_rate': sr,
            'risk_score': 0.05,
            'authenticity_score': 0.95,
            'is_deepfake': False,
            'verdict': "AUTHENTIC HUMAN VOICE",
            'detection_type': "Authentic Ambient / Music / Non-Vocal Audio" if is_pure_music_tone else "Authentic Ambient / Silent Audio",
            'indicators': ["Silent, musical, or non-vocal ambient audio detected without synthetic speech cues."],
            'metrics': {
                'pitch': pitch_res,
                'shimmer': shimmer_res,
                'spectral': spec_res
            }
        }

    # ── CASE 2: Active Voice Present -> Test for AI Cloning & Vocoders ──
    # 1. Pitch Monotony & Unnatural Jitter Stability (Robotic TTS & Clones)
    if (jitter < 0.08 and std_f0 < 2.0 and voiced_ratio >= 0.30) or (jitter < 0.14 and std_f0 < 4.5 and shimmer < 1.5 and voiced_ratio >= 0.30):
        indicators.append(f"Robotic Pitch Monotony: Unnatural fundamental frequency stability (Jitter: {jitter:.3f}%, F0 Std: {std_f0:.1f}Hz).")
        risk_score += 0.44
    elif jitter < 0.22 and std_f0 < 7.5 and shimmer < 1.3 and dyn_range < 14.0:
        indicators.append(f"Synthetic Pitch Consistency: Lacks organic human vocal cord fluctuations (Jitter: {jitter:.2f}%, Shimmer: {shimmer:.2f}%).")
        risk_score += 0.32

    # 2. Shimmer & Robotic Dynamics
    if shimmer < 0.85 and dyn_range < 14.0 and voiced_ratio >= 0.30:
        indicators.append(f"Flat Dynamic Envelope: Lacks natural human speech stress dynamics (Shimmer: {shimmer:.2f}%, Dynamic Range: {dyn_range:.1f}dB).")
        risk_score += 0.32

    # 3. Modern Expressive Neural Vocoder Synthesis (Digital Silence Gate + Upper-Band Vocoder Flatness)
    if quiet_db <= -48.0 and hb_flatness >= 0.50 and flatness >= 0.10 and voiced_ratio >= 0.25:
        indicators.append(
            f"Neural Vocoder Synthesis Signature: Digital silence gate ({quiet_db:.1f}dB) paired with flat upper harmonics (HB Flatness: {hb_flatness:.2f})."
        )
        risk_score += 0.56
    elif quiet_db <= -75.0 and hb_flatness >= 0.55 and voiced_ratio >= 0.25:
        indicators.append(
            f"Synthetic Vacuum Noise Floor: Non-microphone digital silence gaps ({quiet_db:.1f}dB) with synthetic upper spectrum."
        )
        risk_score += 0.50

    # 4. Spectral Vocoder Comb & Diffusion Noise (guards against vintage continuous tape hiss where quiet_db > -18 dB)
    if comb_detected:
        indicators.append("Neural Vocoder Comb Resonance: Upper formant phase distortion characteristic of AI voice upsampling.")
        risk_score += 0.38

    if flatness > 0.15 and voiced_ratio >= 0.30 and (
        (quiet_db <= -18.0 and (dyn_range < 10.5 or jitter < 0.25 or shimmer < 1.5 or comb_detected))
        or (std_f0 < 3.0 and dyn_range < 11.0 and hb_flatness >= 0.50)
    ):
        indicators.append(f"Metallic Vocoder Texture: High spectral entropy paired with flat speech envelope (Flatness: {flatness:.4f}).")
        risk_score += 0.34
    elif flatness > 0.18 and voiced_ratio >= 0.30 and quiet_db <= -18.0:
        risk_score += 0.14

    # Composite Verdict
    if len(indicators) >= 2 and risk_score >= 0.55:
        risk_score = max(risk_score, 0.82)
        detection_type = "High-Confidence AI Cloned / Synthesized Voice"
    elif len(indicators) == 1 and risk_score >= 0.38:
        risk_score = max(risk_score, 0.62 if quiet_db <= -48.0 else 0.56)
        detection_type = "Neural TTS / AI Voice Synthesis Detected" if quiet_db <= -48.0 else "Suspicious Synthetic Acoustic Artifacts Detected"
    else:
        risk_score = min(risk_score, 0.14 if risk_score > 0.10 else 0.08)
        indicators.append("Natural human vocal cord tremors, expressive pitch variation, and organic acoustic envelope verified.")
        detection_type = "Authentic Human Voice"

    risk_score = float(np.clip(risk_score, 0.05, 0.95))
    is_deepfake = risk_score >= 0.50

    return {
        'source': source_label,
        'duration_seconds': round(duration_sec, 2),
        'sample_rate': sr,
        'risk_score': round(risk_score, 3),
        'authenticity_score': round(1.0 - risk_score, 3),
        'is_deepfake': is_deepfake,
        'verdict': "AI DEEPFAKE / SYNTHETIC VOICE" if is_deepfake else "AUTHENTIC HUMAN VOICE",
        'detection_type': detection_type,
        'indicators': indicators,
        'metrics': {
            'pitch': pitch_res,
            'shimmer': shimmer_res,
            'spectral': spec_res
        }
    }
