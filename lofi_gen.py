import numpy as np
import wave

SR = 44100
BPM = 75.0
BEAT = 60.0 / BPM
BAR = 4 * BEAT
N_BARS = 32
TOTAL = N_BARS * BAR + 2.0
N = int(TOTAL * SR)
rng = np.random.default_rng(13)

mixL = np.zeros(N)
mixR = np.zeros(N)


def mfreq(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


def add(sig, t0, gain=1.0, pan=0.0):
    i0 = int(t0 * SR)
    if i0 >= N:
        return
    seg = sig[: N - i0]
    gl = gain * min(1.0, 1.0 - pan)
    gr = gain * min(1.0, 1.0 + pan)
    mixL[i0 : i0 + len(seg)] += seg * gl
    mixR[i0 : i0 + len(seg)] += seg * gr


def env_adsr(n, a, d, s_level, r, sr=SR):
    a_n, d_n, r_n = int(a * sr), int(d * sr), int(r * sr)
    s_n = max(0, n - a_n - d_n - r_n)
    e = np.concatenate(
        [
            np.linspace(0, 1, max(a_n, 1)),
            np.linspace(1, s_level, max(d_n, 1)),
            np.full(s_n, s_level),
            np.linspace(s_level, 0, max(r_n, 1)),
        ]
    )
    return e[:n] if len(e) >= n else np.pad(e, (0, n - len(e)))


def rhodes(m, dur, gain=1.0):
    t = np.arange(int(dur * SR)) / SR
    f = mfreq(m)
    sig = (
        np.sin(2 * np.pi * f * t)
        + 0.55 * np.sin(2 * np.pi * 2 * f * t + 0.3)
        + 0.22 * np.sin(2 * np.pi * 3.01 * f * t)
        + 0.10 * np.sin(2 * np.pi * 4.02 * f * t)
    )
    trem = 1.0 + 0.12 * np.sin(2 * np.pi * 4.8 * t)
    e = np.exp(-t * 2.6) * (1 - np.exp(-t * 200)) * trem
    return sig * e * gain


def bass(m, dur, gain=1.0):
    t = np.arange(int(dur * SR)) / SR
    f = mfreq(m)
    sig = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * 2 * f * t)
    e = np.exp(-t * 1.8) * (1 - np.exp(-t * 100))
    e *= np.minimum(1.0, np.linspace(1.0, 0.7, len(t)) + 0.3 * (t < dur * 0.7))
    return sig * e * gain


def kick(gain=1.0):
    t = np.arange(int(0.35 * SR)) / SR
    f = 110 * np.exp(-t * 28) + 42
    ph = 2 * np.pi * np.cumsum(f) / SR
    e = np.exp(-t * 11)
    return (np.sin(ph) + 0.35 * np.exp(-t * 90) * rng.standard_normal(len(t))) * e * gain


def snare(gain=1.0):
    t = np.arange(int(0.22 * SR)) / SR
    noise = rng.standard_normal(len(t))
    for _ in range(2):
        noise = np.convolve(noise, np.ones(6) / 6, mode="same")
    tone = np.sin(2 * np.pi * 195 * t) + 0.5 * np.sin(2 * np.pi * 330 * t)
    e = np.exp(-t * 26)
    return (0.75 * noise + 0.55 * tone) * e * gain


def hat(open_=False, gain=1.0):
    dur = 0.14 if open_ else 0.05
    t = np.arange(int(dur * SR)) / SR
    noise = rng.standard_normal(len(t))
    for _ in range(1):
        noise = noise - np.convolve(noise, np.ones(4) / 4, mode="same")
    e = np.exp(-t * (30 if open_ else 90))
    return noise * e * gain * 0.5


def melody_note(m, dur, gain=1.0):
    t = np.arange(int(dur * SR)) / SR
    f = mfreq(m)
    vib = 1 + 0.004 * np.sin(2 * np.pi * 5.2 * t) * np.minimum(1.0, t * 3)
    ph = 2 * np.pi * f * np.cumsum(vib) / SR
    sig = np.sin(ph) + 0.3 * np.sin(2 * ph) + 0.12 * np.sin(3 * ph)
    e = env_adsr(len(t), 0.02, 0.15, 0.7, min(0.25, dur * 0.4))
    return sig * e * gain


def echo(sig, delay=0.28, fb=0.35, taps=4):
    out = sig.copy()
    n_d = int(delay * SR)
    for i in range(1, taps + 1):
        g = fb ** i
        if i * n_d >= len(out):
            break
        out[i * n_d :] += sig[: len(out) - i * n_d] * g
    return out


# ---------------- chords & bass ----------------
# vi-ii-V-I in C major: Am7 - Dm7 - G7 - Cmaj7
CHORDS = [
    [57, 60, 64, 67],   # Am7
    [53, 57, 60, 64],   # Dm7 (F A C E)
    [53, 59, 62, 65],   # G7 (F B D F)
    [52, 55, 59, 62],   # Cmaj7 (E G B D)
]
ROOTS = [45, 38, 43, 36]  # A2 D2 G2 C2

def chord_for_bar(bar_idx):
    return CHORDS[bar_idx % 4], ROOTS[bar_idx % 4]

for bar in range(N_BARS):
    t_bar = 0.5 + bar * BAR
    ch, root = chord_for_bar(bar)
    # Rhodes hits: on 1 and on the "and" of 3 (anticipation)
    dur = BAR * 0.95
    for m in ch:
        add(echo(rhodes(m, dur, 0.9), 0.26, 0.3, 3), t_bar, 0.16, pan=-0.15)
    st = BEAT * 2.5
    for m in ch:
        add(echo(rhodes(m, BAR - st, 0.8), 0.26, 0.3, 3), t_bar + st, 0.10, pan=0.15)
    # bass
    add(bass(root, BEAT * 1.6, 1.0), t_bar, 0.30)
    add(bass(root + 7, BEAT * 1.2, 0.9), t_bar + BEAT * 2, 0.22)
    add(bass(root, BEAT * 1.4, 0.9), t_bar + BEAT * 3.5, 0.22)

# ---------------- drums ----------------
swing = 0.16 * BEAT  # delay on offbeat 8ths
for bar in range(N_BARS):
    drums_on = 4 <= bar < 30
    t_bar = 0.5 + bar * BAR
    if drums_on:
        add(kick(1.0), t_bar, 0.85)
        add(kick(0.8), t_bar + 2 * BEAT, 0.85)
        if bar % 4 == 3:
            add(kick(0.6), t_bar + 3.5 * BEAT, 0.7)
        add(snare(1.0), t_bar + BEAT, 0.42)
        add(snare(1.0), t_bar + 3 * BEAT, 0.42)
        for i in range(8):
            t_h = t_bar + i * BEAT / 2 + (swing if i % 2 == 1 else 0)
            g = 0.22 if i % 2 == 0 else 0.13
            if bar % 8 == 7 and i == 7:
                add(hat(True), t_h, 0.35)
            else:
                add(hat(False), t_h, g, pan=0.25)

# ---------------- melody (sections B & B') ----------------
# D minor pentatonic: D F G A C
PENT = [74, 77, 79, 81, 84, 86]  # D5 F5 G5 A5 C6 D6

PHRASES = [
    [(0.0, 81, 1.5), (1.5, 79, 0.75), (2.5, 77, 1.5)],
    [(0.0, 84, 1.0), (1.0, 81, 0.5), (1.5, 79, 1.5), (3.5, 77, 0.5)],
    [(0.0, 79, 2.0), (2.5, 81, 0.75), (3.5, 84, 0.5)],
    [(0.0, 86, 1.5), (2.0, 84, 1.0), (3.0, 81, 1.0)],
]

melody_bars = list(range(12, 20)) + list(range(24, 30))
for k, bar in enumerate(melody_bars):
    t_bar = 0.5 + bar * BAR
    ph = PHRASES[(k + bar) % 4]
    for (beat_off, m, dur_b) in ph:
        t_n = t_bar + beat_off * BEAT + (swing if (beat_off * 2) % 2 == 1 else 0)
        dur = dur_b * BEAT * 0.95
        add(echo(melody_note(m, dur, 1.0), 0.30, 0.32, 3), t_n, 0.20, pan=0.12)

# ---------------- vinyl crackle & hiss ----------------
hiss = rng.standard_normal(N) * 0.006
for _ in range(1):
    hiss = hiss - np.convolve(hiss, np.ones(3) / 3, mode="same")
mixL += hiss
mixR += hiss
crackle_n = int(1500 * TOTAL)
positions = rng.integers(0, N - 500, crackle_n)
amps = rng.random(crackle_n) ** 3 * 0.5
for p, a in zip(positions, amps):
    L = rng.integers(30, 160)
    pop = rng.standard_normal(L) * np.exp(-np.arange(L) / (L / 4)) * a * 0.05
    end = min(N, p + L)
    mixL[p:end] += pop[: end - p]
    mixR[p:end] += pop[: end - p] * 0.9

# ---------------- master: fade, lowpass, soft clip ----------------
fade_in = int(1.0 * SR)
fade_out = int(3.0 * SR)
fade = np.ones(N)
fade[:fade_in] = np.linspace(0, 1, fade_in)
fade[-fade_out:] = np.linspace(1, 0, fade_out)
mixL *= fade
mixR *= fade

# gentle FFT lowpass (soft rolloff above 6 kHz) + highpass below 25 Hz
specL = np.fft.rfft(mixL)
specR = np.fft.rfft(mixR)
freqs = np.fft.rfftfreq(N, 1 / SR)
lp = np.ones_like(freqs)
lp[freqs > 6000] = np.exp(-(freqs[freqs > 6000] - 6000) / 2500)
lp[freqs > 12000] = 0.0
hp = np.clip((freqs - 25) / 30, 0, 1)
gain_curve = lp * hp
mixL = np.fft.irfft(specL * gain_curve, n=N)
mixR = np.fft.irfft(specR * gain_curve, n=N)

mixL = np.tanh(mixL * 1.4)
mixR = np.tanh(mixR * 1.4)
peak = max(np.max(np.abs(mixL)), np.max(np.abs(mixR)))
mixL = mixL / peak * 0.85
mixR = mixR / peak * 0.85

stereo = np.empty(N * 2, dtype=np.int16)
stereo[0::2] = (mixL * 32767).astype(np.int16)
stereo[1::2] = (mixR * 32767).astype(np.int16)

out_path = "/workspace/lofi-focus-chill.wav"
with wave.open(out_path, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(stereo.tobytes())

print("written", out_path, "duration", round(N / SR, 1), "s")
