import io
import sys
import tempfile
import subprocess
from pathlib import Path

import streamlit as st
import numpy as np
import soundfile as sf
import librosa

st.set_page_config(
    page_title="ستۆدیۆی ساز و ئۆرگ",
    page_icon="🎵",
    layout="wide"
)

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

SAZ_TUNINGS = {
    "عەیاری کورت (Bağlama Düzeni: D - G - A)": {
        "ژێی خوارەوە (D4 / ڕێ)": 293.66,
        "ژێی ناوەڕاست (G3 / سۆل)": 196.00,
        "ژێی سەرەوە (A3 / لا)": 220.00,
    },
    "عەیاری درێژ (Kara Düzen: A - D - G)": {
        "ژێی خوارەوە (A3 / لا)": 220.00,
        "ژێی ناوەڕاست (D3 / ڕێ)": 146.83,
        "ژێی سەرەوە (G3 / سۆل)": 196.00,
    },
    "عەیاری میسکەت (Misket: F# - D - A)": {
        "ژێی خوارەوە (F#3 / فا دیێز)": 185.00,
        "ژێی ناوەڕاست (D3 / ڕێ)": 146.83,
        "ژێی سەرەوە (A3 / لا)": 220.00,
    },
}

# شێوازی ڕیتمە کوردی و ڕۆژهەڵاتییەکان:
# D = دەم (Düm) | T = تەک (Tek) | k = کا (Ka) | s = شێیکەر | . = بێدەنگ
RHYTHM_PATTERNS = {
    "🔥 هەڵپەڕکێ و چۆپی (2/4 خۆش)": {
        "steps_per_beat": 4,
        "pattern": ["D", "s", "k", "T", "D", "s", "T", "k"],
        "default_bpm": 112,
    },
    "🥁 مەقسوم و ڕۆژهەڵاتی (4/4 کلاسیک)": {
        "steps_per_beat": 4,
        "pattern": ["D", "s", "T", "s", "k", "s", "T", "s", "D", "s", "k", "s", "T", "s", "k", "s"],
        "default_bpm": 100,
    },
    "🌙 گەریان و گۆرانی خاو (4/4 نەرم)": {
        "steps_per_beat": 4,
        "pattern": ["D", ".", "k", "s", "T", ".", "k", "s", "D", ".", "D", "s", "T", ".", "k", "s"],
        "default_bpm": 86,
    },
    "💃 6/8 کوردی و بەندەری (زۆر خۆش)": {
        "steps_per_beat": 2,
        "pattern": ["D", "s", "k", "T", "s", "k", "D", "s", "k", "T", "k", "s"],
        "default_bpm": 135,
    },
    "🏔️ 7/8 هەورامی و باکوور (2+2+3)": {
        "steps_per_beat": 2,
        "pattern": ["D", "s", "k", "s", "T", "s", "k", "s", "D", "s", "T", "s", "k", "s"],
        "default_bpm": 125,
    },
    "🎶 9/8 کوردی (2+2+2+3)": {
        "steps_per_beat": 2,
        "pattern": ["D", "s", "k", "s", "T", "s", "k", "s", "D", "s", "k", "s", "T", "s", "k", "T", "s", "k"],
        "default_bpm": 130,
    },
}


# --- فەنکشنە دەنگییەکان ---

def generate_string_tone(freq: float, duration: float = 3.0, sr: int = 44100) -> bytes:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    wave = (
        0.60 * np.sin(2 * np.pi * freq * t)
        + 0.25 * np.sin(2 * np.pi * 2 * freq * t)
        + 0.10 * np.sin(2 * np.pi * 3 * freq * t)
        + 0.05 * np.sin(2 * np.pi * 4 * freq * t)
    )
    wave = wave * np.exp(-1.1 * t)
    wave = wave / (np.max(np.abs(wave)) + 1e-9) * 0.85

    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV")
    return buf.getvalue()


def detect_pitch_hz(audio_bytes: bytes):
    y, sr = librosa.load(io.BytesIO(audio_bytes), sr=22050, mono=True)
    y, _ = librosa.effects.trim(y, top_db=25)
    if len(y) < 1024:
        return None
    f0 = librosa.yin(y, fmin=70, fmax=1000, sr=sr)
    valid = f0[(f0 > 75) & (f0 < 950)]
    if len(valid) == 0:
        return None
    return float(np.median(valid))


def estimate_bpm_and_key(file_path: str):
    y, sr = librosa.load(file_path, sr=22050, mono=True, duration=60)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0])
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    dominant_note = NOTES[int(np.argmax(np.mean(chroma, axis=1)))]
    return round(bpm, 1), dominant_note


def load_stereo(path: Path):
    data, sr = sf.read(str(path), always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    return data.T.astype(np.float32), sr


def apply_smooth_edges(audio_stereo: np.ndarray, sr: int, fade_ms: int = 15) -> np.ndarray:
    """نەرمکردنی سەرەتا و کۆتایی لووپ بۆ ئەوەی دەنگی چرکەچرک نەدات."""
    fade_len = min(int(sr * fade_ms / 1000), audio_stereo.shape[1] // 4)
    if fade_len > 0:
        fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        audio_stereo[:, :fade_len] *= fade_in
        audio_stereo[:, -fade_len:] *= fade_out
    return audio_stereo


def synth_percussion_hits(sr: int = 44100):
    """دروستکردنی دەنگی نزیک لە دەف و تەپڵە (دەم، تەک، کا، شێیکەر)."""
    rng = np.random.default_rng(42)

    # دەم (Düm) - تەپڵی قووڵ
    t_d = np.linspace(0, 0.28, int(sr * 0.28), endpoint=False)
    freq_sweep = 58.0 + 95.0 * np.exp(-32.0 * t_d)
    phase = 2 * np.pi * np.cumsum(freq_sweep) / sr
    dum = (0.9 * np.sin(phase) + 0.25 * np.sin(2 * phase)) * np.exp(-11.0 * t_d)

    # تەک (Tek) - لێدانی ڕوون و تیژ
    t_t = np.linspace(0, 0.11, int(sr * 0.11), endpoint=False)
    noise_t = np.diff(rng.standard_normal(len(t_t) + 1))
    tek = (
        0.55 * np.sin(2 * np.pi * 780 * t_t)
        + 0.30 * np.sin(2 * np.pi * 1420 * t_t)
        + 0.35 * noise_t
    ) * np.exp(-42.0 * t_t)

    # کا (Ka) - لێدانی نەرم و کورت
    t_k = np.linspace(0, 0.07, int(sr * 0.07), endpoint=False)
    noise_k = np.diff(rng.standard_normal(len(t_k) + 1))
    ka = (0.35 * np.sin(2 * np.pi * 1650 * t_k) + 0.25 * noise_k) * np.exp(-65.0 * t_k)

    # شێیکەر (Shaker)
    t_s = np.linspace(0, 0.045, int(sr * 0.045), endpoint=False)
    noise_s = np.diff(rng.standard_normal(len(t_s) + 1))
    shaker = 0.14 * noise_s * np.exp(-75.0 * t_s)

    return {"D": dum, "T": tek, "k": ka, "s": shaker}


def generate_oriental_loop(
    rhythm_name: str,
    bpm: int,
    bars: int = 4,
    add_drone: bool = False,
    drone_note: str = "D",
    drone_vol: float = 0.22,
    sr: int = 44100
) -> bytes:
    """دروستکردنی لووپێکی ڕیتمی کوردی/ڕۆژهەڵاتی بە کوالێتی بەرز + دەمی پاشبنەما."""
    info = RHYTHM_PATTERNS[rhythm_name]
    pattern = info["pattern"]
    steps_per_beat = info["steps_per_beat"]

    step_dur = (60.0 / bpm) / steps_per_beat
    total_steps = len(pattern) * bars
    total_samples = int(round(total_steps * step_dur * sr))
    track = np.zeros(total_samples, dtype=np.float32)

    hits = synth_percussion_hits(sr)

    for step_idx in range(total_steps):
        symbol = pattern[step_idx % len(pattern)]
        if symbol in hits:
            hit = hits[symbol]
            start = int(round(step_idx * step_dur * sr))
            end = min(start + len(hit), total_samples)
            track[start:end] += hit[: end - start]

    # زیادکردنی دەمی پاشبنەما (Drone) لەسەر نۆتەی هەڵبژێردراو بۆ تەقسیم و ژەنین
    if add_drone:
        t = np.linspace(0, total_samples / sr, total_samples, endpoint=False)
        midi_root = (2 + 1) * 12 + NOTES.index(drone_note)  # ئۆکتاڤی ٢ (دەنگی گەرم و قووڵ)
        f_root = 440.0 * (2.0 ** ((midi_root - 69.0) / 12.0))
        f_fifth = f_root * 1.5
        f_oct = f_root * 2.0

        # شەپۆلێکی گەرمی بەردەوام بە نەرمترین شێوە بۆ ئەوەی بێ پچڕان لووپ بکات
        cycles_mod = max(1, round((total_samples / sr) * 0.5))
        lfo = 0.85 + 0.15 * np.sin(2 * np.pi * cycles_mod * (t / (total_samples / sr)))
        drone = (
            0.55 * np.sin(2 * np.pi * f_root * t)
            + 0.30 * np.sin(2 * np.pi * f_fifth * t)
            + 0.15 * np.sin(2 * np.pi * f_oct * t)
        ) * lfo * drone_vol
        track += drone.astype(np.float32)

    peak = np.max(np.abs(track))
    if peak > 0:
        track = track / peak * 0.90

    buf = io.BytesIO()
    sf.write(buf, track, sr, format="WAV")
    return buf.getvalue()


# --- ڕووکاری سەرەکی بەرنامەکە ---

st.title("🎵 ستۆدیۆی ژەنیاری ساز و ئۆرگ")

tab1, tab2, tab3, tab4 = st.tabs([
    "🎙️ لادانی دەنگ + لووپی گۆرانی",
    "🎸 عەیاری ساز (Tuner)",
    "🎹 نۆتە و چارەکە تۆن",
    "🥁 لووپی ڕیتمی کوردی و دەم"
])

# ==========================================
# تابی ١: لادانی دەنگی گۆرانیبێژ + گۆڕینی تۆن + لووپی A-B
# ==========================================
with tab1:
    st.subheader("جیاکردنەوەی دەنگی گۆرانیبێژ، کۆنترۆڵی تۆن و لووپکردنی کۆپلەکان")
    uploaded = st.file_uploader("گۆرانییەکەت هەڵبژێرە (MP3 یان WAV)", type=["mp3", "wav", "m4a"])

    if uploaded is not None:
        if st.button("🚀 جیاکردنەوەی دەنگ و مۆسیقا (پرۆفیشناڵ)", type="primary"):
            with st.spinner("زیرەکی دەستکرد خەریکی جیاکردنەوەی دەنگ و مۆسیقایە... (١ بۆ ٣ خولەکی دەوێت)"):
                work_dir = tempfile.mkdtemp()
                ext = Path(uploaded.name).suffix or ".mp3"
                input_path = Path(work_dir) / f"input_song{ext}"
                input_path.write_bytes(uploaded.read())

                bpm, key = estimate_bpm_and_key(str(input_path))

                out_dir = Path(work_dir) / "separated"
                cmd = [
                    sys.executable, "-m", "demucs",
                    "-n", "htdemucs",
                    "-o", str(out_dir),
                    str(input_path)
                ]
                result = subprocess.run(cmd, capture_output=True, text=True)

                if result.returncode != 0:
                    st.error("کێشەیەک ڕوویدا لە کاتی جیاکردنەوەدا (دڵنیابە FFmpeg دامەزراوە).")
                    st.code(result.stderr)
                else:
                    stem_folder = out_dir / "htdemucs" / "input_song"
                    st.session_state["stems_dir"] = str(stem_folder)
                    st.session_state["song_info"] = (bpm, key)
                    # زانینی درێژی گۆرانییەکە بۆ لووپی A-B
                    info_wav = sf.info(str(stem_folder / "vocals.wav"))
                    st.session_state["song_duration"] = float(info_wav.duration)
                    st.success("بە سەرکەوتوویی جیاکرایەوە! ئێستا لە خوارەوە کۆنترۆڵی بکە.")

    if "stems_dir" in st.session_state:
        bpm, key = st.session_state["song_info"]
        duration_sec = st.session_state.get("song_duration", 60.0)

        c1, c2, c3 = st.columns(3)
        c1.metric("خێرایی گۆرانی (BPM)", bpm)
        c2.metric("نۆتەی سەرەکی", key)
        c3.metric("درێژی گۆرانی", f"{int(duration_sec // 60)}:{int(duration_sec % 60):02d}")

        st.markdown("---")
        st.markdown("**🎚️ کۆنترۆڵی دەنگەکان (میکسەر):**")
        col1, col2, col3, col4 = st.columns(4)
        vol_vocals = col1.slider("دەنگی گۆرانیبێژ", 0.0, 1.5, 0.0, 0.05)
        vol_drums = col2.slider("تەپڵ و ڕیتم", 0.0, 1.5, 1.0, 0.05)
        vol_bass = col3.slider("بەیس", 0.0, 1.5, 1.0, 0.05)
        vol_other = col4.slider("ئامێرەکانی تر", 0.0, 1.5, 1.0, 0.05)

        st.markdown("**🎼 گۆڕینی تۆن و خێرایی گۆرانییەکە:**")
        p_col, s_col = st.columns(2)
        semitones = p_col.slider("گۆڕینی تۆن (Transpose / نیشانە)", -6, 6, 0, 1)
        speed = s_col.slider("خێرایی لێدان (Tempo)", 0.70, 1.30, 1.00, 0.05)

        st.markdown("**🔁 لووپی کۆپلە و سۆلۆ (A-B Loop):**")
        enable_ab = st.checkbox("بڕین و دووبارەکردنەوەی بەشێکی دیاریکراوی گۆرانییەکە بۆ ڕاهێنان")
        ab_range = (0.0, min(15.0, duration_sec))
        if enable_ab:
            ab_range = st.slider(
                "چرکەی دەستپێک (A) و کۆتایی (B) هەڵبژێرە:",
                min_value=0.0,
                max_value=round(duration_sec, 1),
                value=(0.0, min(15.0, round(duration_sec, 1))),
                step=0.5
            )

        if st.button("🎧 ئامادەکردنی مۆسیقا"):
            with st.spinner("خەریکی میکس و ئامادەکردنم..."):
                stem_dir = Path(st.session_state["stems_dir"])
                v, sr = load_stereo(stem_dir / "vocals.wav")
                d, _ = load_stereo(stem_dir / "drums.wav")
                b, _ = load_stereo(stem_dir / "bass.wav")
                o, _ = load_stereo(stem_dir / "other.wav")

                min_len = min(v.shape[1], d.shape[1], b.shape[1], o.shape[1])
                mix = (
                    v[:, :min_len] * vol_vocals
                    + d[:, :min_len] * vol_drums
                    + b[:, :min_len] * vol_bass
                    + o[:, :min_len] * vol_other
                )

                # ئەگەر لووپی A-B چالاک بێت، سەرەتا ئەو بەشە ببڕە بۆ ئەوەی زۆر خێرا کار بکات
                if enable_ab and ab_range[1] > ab_range[0]:
                    s_idx = int(ab_range[0] * sr)
                    e_idx = min(int(ab_range[1] * sr), mix.shape[1])
                    mix = mix[:, s_idx:e_idx]

                if semitones != 0:
                    mix = librosa.effects.pitch_shift(mix, sr=sr, n_steps=semitones)
                if speed != 1.0:
                    mix = librosa.effects.time_stretch(mix, rate=speed)

                if enable_ab:
                    mix = apply_smooth_edges(mix, sr, fade_ms=20)

                peak = np.max(np.abs(mix))
                if peak > 0.98:
                    mix = mix / peak * 0.95

                out_buf = io.BytesIO()
                sf.write(out_buf, mix.T, sr, format="WAV")
                audio_result = out_buf.getvalue()

                if enable_ab:
                    st.info("🔁 ئەم بەشە بەردەوام دووبارە دەبێتەوە (Loop) تا خۆت ڕایدەگریت.")
                st.audio(audio_result, format="audio/wav", loop=enable_ab)

                st.download_button(
                    label="⬇️ داگرتنی مۆسیقاکە (WAV)",
                    data=audio_result,
                    file_name=f"saz_mix_key{semitones:+d}.wav",
                    mime="audio/wav"
                )

# ==========================================
# تابی ٢: عەیاری ساز (Saz Tuner)
# ==========================================
with tab2:
    st.subheader("عەیارکردنی ساز بە گوێ و بە مایکرۆفۆن")
    tuning_name = st.selectbox("جۆری عەیار هەڵبژێرە:", list(SAZ_TUNINGS.keys()))
    strings = SAZ_TUNINGS[tuning_name]

    st.markdown("**١. گوێگرتن لە دەنگی ڕاستی ژێیەکان:**")
    cols = st.columns(len(strings))
    for idx, (s_name, freq) in enumerate(strings.items()):
        with cols[idx]:
            st.write(f"**{s_name}** ({freq} Hz)")
            st.audio(generate_string_tone(freq, duration=3.5), format="audio/wav")

    st.markdown("---")
    st.markdown("**٢. پشکنینی ژێی سازەکەت بە مایکرۆفۆن:**")
    target_string = st.selectbox("کام ژێیە عەیار دەکەیت؟", list(strings.keys()))
    target_hz = strings[target_string]

    recorded = st.audio_input("مایکرۆفۆنەکە دابگرە و تەنها یەک جار ژێیەکە لێبدە (٢ چرکە)")
    if recorded is not None:
        detected = detect_pitch_hz(recorded.read())
        if detected is None:
            st.warning("دەنگەکە ڕوون نەبوو، تکایە نزیکتر لە مایکرۆفۆن ژێیەکە لێبدە.")
        else:
            cents = 1200 * np.log2(detected / target_hz)
            st.metric("فرێکوێنسی سازەکەت", f"{detected:.1f} Hz", f"{cents:+.1f} cents")
            if abs(cents) <= 7:
                st.success("✅ عەیارەکە ڕێکە و تەواوە!")
            elif cents < -7:
                st.info("⬆️ دەنگەکە نزمە — ژێیەکە کەمێک **توندتر** بکە.")
            else:
                st.warning("⬇️ دەنگەکە بەرزە — ژێیەکە کەمێک **شلتر** بکە.")

# ==========================================
# تابی ٣: دەنگی نۆتەکان و چارەکە تۆنی ڕۆژهەڵاتی
# ==========================================
with tab3:
    st.subheader("بەرهەمهێنەری نۆتە و چارەکە تۆن (بۆ ئۆرگ و پەردەکانی ساز)")
    c1, c2, c3 = st.columns(3)
    note_choice = c1.selectbox("نۆتە:", NOTES, index=4)
    octave = c2.slider("ئۆکتاڤ:", 2, 5, 4)
    micro = c3.selectbox(
        "چارەکە تۆن (Scale Tune):",
        [("ئاسایی (0)", 0.0), ("کۆرۆن / چارەکە تۆن نزم (-50 cents)", -0.5), ("سوری / چارەکە تۆن بەرز (+50 cents)", 0.5)],
        format_func=lambda x: x[0]
    )[1]

    midi_num = (octave + 1) * 12 + NOTES.index(note_choice) + micro
    freq_note = 440.0 * (2.0 ** ((midi_num - 69.0) / 12.0))

    st.write(f"نۆتەی هەڵبژێردراو: **{note_choice}{octave}** | فرێکوێنسی: **{freq_note:.2f} Hz**")
    st.audio(generate_string_tone(freq_note, duration=4.0), format="audio/wav")

# ==========================================
# تابی ٤: لووپی ڕیتمە کوردی و ڕۆژهەڵاتییەکان + دەمی پاشبنەما
# ==========================================
with tab4:
    st.subheader("🥁 ئامێری لووپی ڕیتمی کوردی و ڕۆژهەڵاتی (بۆ ژەنینی ساز و ئۆرگ)")

    r_col1, r_col2 = st.columns(2)
    selected_rhythm = r_col1.selectbox("ڕیتمەکە هەڵبژێرە:", list(RHYTHM_PATTERNS.keys()))
    default_bpm = RHYTHM_PATTERNS[selected_rhythm]["default_bpm"]
    loop_bpm = r_col2.slider("خێرایی ڕیتم (BPM):", 60, 190, default_bpm)

    st.markdown("**🎻 ئاوازی دەم لە پاشبنەما (Drone) — نایابە بۆ تەقسیم و گۆرانی:**")
    d_col1, d_col2, d_col3 = st.columns(3)
    use_drone = d_col1.checkbox("چالاککردنی دەمی پاشبنەما", value=True)
    drone_key = d_col2.selectbox("تۆنی دەم (قەراری سازەکەت):", NOTES, index=2)  # D (ڕێ)
    drone_level = d_col3.slider("بەرزی دەنگی دەم:", 0.05, 0.45, 0.20, 0.05)

    if st.button("▶️ دروستکردنی لووپەکە", type="primary"):
        loop_wav = generate_oriental_loop(
            rhythm_name=selected_rhythm,
            bpm=loop_bpm,
            bars=4,
            add_drone=use_drone,
            drone_note=drone_key,
            drone_vol=drone_level
        )
        st.success(f"لووپی **{selected_rhythm}** بە خێرایی **{loop_bpm} BPM** ئامادەیە (بەردەوام دووبارە دەبێتەوە).")
        st.audio(loop_wav, format="audio/wav", loop=True)
        st.download_button(
            label="⬇️ داگرتنی ئەم لووپە (WAV)",
            data=loop_wav,
            file_name=f"loop_{loop_bpm}bpm_{drone_key}.wav",
            mime="audio/wav"
        )

