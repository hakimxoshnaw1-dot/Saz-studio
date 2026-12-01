import gc
import io
import sys
import tempfile
import subprocess
from pathlib import Path

import streamlit as st
import numpy as np
import soundfile as sf
import librosa
from scipy.signal import butter, lfilter

st.set_page_config(
    page_title="ستۆدیۆی ساز و ئۆرگ | پرۆ",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# دیزاینی ستۆدیۆیی بە نووسینی سپی تۆخ و ڕوون + جووڵە + RTL
# ==========================================
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Vazirmatn', sans-serif !important;
    background: radial-gradient(circle at top right, #1b162c 0%, #0b0e17 55%, #070910 100%) !important;
    color: #ffffff !important;
}

/* تۆخکردن و ڕوونکردنەوەی هەموو نووسین و ناونیشانەکان */
h1, h2, h3, h4, h5, p, span, li, label,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
[data-testid="stMarkdownContainer"] p,
[data-testid="stCaptionContainer"] p,
.stCheckbox label p,
.stRadio label p {
    color: #ffffff !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}

/* ڕێکخستنی نووسین لە ڕاستەوە بۆ چەپ */
.rtl-box, h1, h2, h3, h4, p, label, .stMarkdown, .stAlert, .stCheckbox, .stRadio, [data-testid="stWidgetLabel"] {
    direction: rtl !important;
    text-align: right !important;
}
.stSlider, audio, .stAudio {
    direction: ltr !important;
}

/* ژمارەکانی سەر سلایدەر بە ڕوونی */
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"],
[data-testid="stThumbValue"] {
    color: #ffd27d !important;
    font-weight: 800 !important;
}

/* لیستی هەڵبژاردن (Selectbox) بە ڕەنگی تاریک و نووسینی سپی تۆخ */
[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background-color: #182036 !important;
    border: 1.5px solid rgba(245, 176, 65, 0.55) !important;
    border-radius: 12px !important;
    color: #ffffff !important;
}
[data-testid="stSelectbox"] div[data-baseweb="select"] span,
[data-testid="stSelectbox"] div[data-baseweb="select"] div {
    color: #ffffff !important;
    font-weight: 700 !important;
}
[data-testid="stSelectbox"] svg {
    fill: #ffd27d !important;
}

/* چوارگۆشەی بارکردنی فایل (File Uploader) */
[data-testid="stFileUploader"] section {
    background-color: #161d31 !important;
    border: 1.5px dashed rgba(245, 176, 65, 0.65) !important;
    border-radius: 16px !important;
    color: #ffffff !important;
}
[data-testid="stFileUploader"] section small,
[data-testid="stFileUploader"] section span {
    color: #f5efe6 !important;
    font-weight: 600 !important;
}
[data-testid="stFileUploader"] button {
    background: linear-gradient(135deg, #d35400, #f5b041) !important;
    color: #0b0e17 !important;
    font-weight: 800 !important;
    border: none !important;
    border-radius: 10px !important;
}

/* چوارگۆشەکانی ئاگادارکردنەوە و سەرکەوتن بە نووسینی ڕوون */
[data-testid="stAlert"] {
    background-color: rgba(24, 34, 56, 0.96) !important;
    border: 1.5px solid rgba(245, 176, 65, 0.55) !important;
    border-radius: 14px !important;
}
[data-testid="stAlert"] p, [data-testid="stAlert"] div {
    color: #ffffff !important;
    font-weight: 700 !important;
}

/* بانەری سەرەکی جووڵاو */
.hero-card {
    direction: rtl;
    background: linear-gradient(135deg, rgba(245, 176, 65, 0.18) 0%, rgba(138, 79, 255, 0.16) 50%, rgba(18, 24, 42, 0.95) 100%);
    border: 1.5px solid rgba(245, 176, 65, 0.55);
    border-radius: 22px;
    padding: 20px 18px;
    margin-bottom: 16px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.5), 0 0 24px rgba(245, 176, 65, 0.15);
    text-align: center;
}
.hero-title {
    font-size: 1.8rem;
    font-weight: 800;
    background: linear-gradient(90deg, #ffe09e, #f5b041, #ff9f43, #ffe09e);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: goldShine 4s linear infinite;
    margin: 6px 0 4px 0;
}
.hero-sub {
    color: #ffffff !important;
    font-size: 0.95rem;
    font-weight: 600;
    margin-bottom: 12px;
}

/* ئیکوالایزەری جووڵاو */
.eq-wrap {
    display: flex;
    justify-content: center;
    align-items: flex-end;
    gap: 6px;
    height: 30px;
    margin: 8px auto 10px auto;
}
.eq-bar {
    width: 6px;
    border-radius: 4px;
    background: linear-gradient(to top, #e67e22, #ffd27d);
    animation: eqBounce 1.1s ease-in-out infinite;
    box-shadow: 0 0 8px rgba(245, 176, 65, 0.65);
}
.eq-bar:nth-child(1) { height: 12px; animation-delay: 0.0s; }
.eq-bar:nth-child(2) { height: 26px; animation-delay: 0.15s; }
.eq-bar:nth-child(3) { height: 18px; animation-delay: 0.3s; }
.eq-bar:nth-child(4) { height: 30px; animation-delay: 0.45s; }
.eq-bar:nth-child(5) { height: 16px; animation-delay: 0.2s; }
.eq-bar:nth-child(6) { height: 24px; animation-delay: 0.55s; }
.eq-bar:nth-child(7) { height: 14px; animation-delay: 0.35s; }
.eq-bar:nth-child(8) { height: 28px; animation-delay: 0.1s; }
.eq-bar:nth-child(9) { height: 15px; animation-delay: 0.4s; }

.inst-row {
    display: flex;
    justify-content: center;
    gap: 14px;
    margin-top: 8px;
    flex-wrap: wrap;
}
.inst-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(15, 20, 35, 0.9);
    border: 1.5px solid rgba(245, 176, 65, 0.45);
    padding: 6px 12px;
    border-radius: 14px;
    font-size: 0.88rem;
    font-weight: 700;
    color: #ffe3b3 !important;
    animation: floatY 3.2s ease-in-out infinite;
}
.inst-badge:nth-child(2) { animation-delay: 0.6s; }
.inst-badge:nth-child(3) { animation-delay: 1.2s; }

@keyframes eqBounce {
    0%, 100% { transform: scaleY(0.35); opacity: 0.8; }
    50% { transform: scaleY(1.0); opacity: 1; }
}
@keyframes floatY {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-5px); }
}
@keyframes goldShine {
    0% { background-position: 0% center; }
    100% { background-position: 200% center; }
}

/* کارتی شووشەیی */
.studio-card {
    direction: rtl;
    text-align: right;
    background: rgba(24, 31, 52, 0.92);
    border: 1.5px solid rgba(245, 176, 65, 0.4);
    border-radius: 18px;
    padding: 16px;
    margin: 10px 0 14px 0;
    color: #ffffff !important;
    font-weight: 600;
    line-height: 1.75;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.35);
}
.studio-card h4 {
    color: #ffd27d !important;
    margin-top: 0 !important;
    margin-bottom: 8px !important;
    font-weight: 800 !important;
}

/* تابەکان */
.stTabs [data-baseweb="tab-list"] {
    direction: rtl;
    gap: 8px;
    background: rgba(18, 23, 38, 0.92);
    padding: 8px;
    border-radius: 16px;
    border: 1.5px solid rgba(245, 176, 65, 0.35);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 12px !important;
    padding: 10px 14px !important;
    color: #ffffff !important;
    font-weight: 700 !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #d35400, #f5b041) !important;
    color: #0b0e17 !important;
    font-weight: 800 !important;
    box-shadow: 0 4px 14px rgba(245, 176, 65, 0.4);
}
.stTabs [aria-selected="true"] p {
    color: #0b0e17 !important;
}

/* دوگمە سەرەکییەکان */
.stButton > button {
    width: 100%;
    border-radius: 14px !important;
    font-weight: 800 !important;
    font-size: 1rem !important;
    padding: 0.7rem 1rem !important;
    border: 1.5px solid #ffd27d !important;
    background: linear-gradient(135deg, #c85a00, #f5b041) !important;
    color: #0b0e17 !important;
}
.stButton > button p {
    color: #0b0e17 !important;
    font-weight: 800 !important;
}

/* دوگمەی داگرتن بە ڕوونی و تۆخی */
.stDownloadButton > button {
    width: 100%;
    border-radius: 14px !important;
    font-weight: 800 !important;
    font-size: 1rem !important;
    padding: 0.65rem 1rem !important;
    background: linear-gradient(135deg, #16a085, #2ecc71) !important;
    border: 1.5px solid #a3f7bf !important;
    color: #08120c !important;
}
.stDownloadButton > button p {
    color: #08120c !important;
    font-weight: 800 !important;
}

/* مێتریکەکان */
[data-testid="stMetric"] {
    direction: rtl;
    background: rgba(25, 34, 56, 0.94);
    border: 1.5px solid rgba(245, 176, 65, 0.4);
    border-radius: 14px;
    padding: 12px 14px;
}
[data-testid="stMetricLabel"] p {
    color: #ffd27d !important;
    font-weight: 800 !important;
}
[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-weight: 800 !important;
}

/* پێوەری عەیاری ساز */
.tuner-gauge {
    direction: ltr;
    background: #12182a;
    border: 1.5px solid rgba(245, 176, 65, 0.5);
    border-radius: 16px;
    padding: 16px;
    margin: 12px 0;
}
.tuner-track {
    position: relative;
    height: 20px;
    border-radius: 10px;
    background: linear-gradient(90deg, #3498db 0%, #2ecc71 45%, #2ecc71 55%, #e74c3c 100%);
    margin: 12px 0;
}
.tuner-center {
    position: absolute;
    left: 50%;
    top: -4px;
    width: 3px;
    height: 28px;
    background: #ffffff;
    transform: translateX(-50%);
}
.tuner-needle {
    position: absolute;
    top: -7px;
    width: 14px;
    height: 34px;
    border-radius: 7px;
    background: #ffd27d;
    border: 2px solid #0b0e17;
    transform: translateX(-50%);
    box-shadow: 0 0 12px #ffd27d;
}

/* کیبۆردی ئۆرگی بینراو */
.org-keys {
    direction: ltr;
    display: flex;
    justify-content: center;
    align-items: flex-start;
    gap: 3px;
    padding: 12px 6px;
    background: #0d111e;
    border-radius: 14px;
    border: 1.5px solid rgba(245, 176, 65, 0.45);
    overflow-x: auto;
}
.org-key {
    min-width: 36px;
    height: 92px;
    border-radius: 0 0 8px 8px;
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    align-items: center;
    padding-bottom: 6px;
    font-size: 0.74rem;
    font-weight: 800;
    border: 1px solid #222;
}
.key-white { background: #ffffff; color: #111111 !important; }
.key-white div { color: #111111 !important; }
.key-black { background: #1d2233; color: #ffffff !important; height: 66px; min-width: 30px; }
.key-black div { color: #ffffff !important; }
.key-active { background: linear-gradient(180deg, #ffd27d, #e67e22) !important; box-shadow: 0 0 12px rgba(245, 176, 65, 0.85); }
.key-active div { color: #0b0e17 !important; }
.key-koron { background: linear-gradient(180deg, #a29bfe, #6c5ce7) !important; box-shadow: 0 0 12px rgba(108, 92, 231, 0.9); }
.key-koron div { color: #ffffff !important; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

SVG_SAZ = '<svg width="26" height="26" viewBox="0 0 64 64" fill="none"><ellipse cx="22" cy="42" rx="14" ry="11" transform="rotate(-35 22 42)" fill="#D35400" stroke="#FFD27D" stroke-width="2.5"/><line x1="31" y1="33" x2="57" y2="7" stroke="#FFD27D" stroke-width="4" stroke-linecap="round"/><circle cx="20" cy="43" r="3" fill="#2C1305"/><line x1="12" y1="49" x2="55" y2="9" stroke="#FFF4D6" stroke-width="1"/></svg>'
SVG_ORG = '<svg width="26" height="26" viewBox="0 0 64 64" fill="none"><rect x="6" y="16" width="52" height="34" rx="5" fill="#1F2940" stroke="#FFD27D" stroke-width="2.5"/><rect x="11" y="25" width="7" height="20" rx="1.5" fill="#F8F4EC"/><rect x="20" y="25" width="7" height="20" rx="1.5" fill="#F8F4EC"/><rect x="29" y="25" width="7" height="20" rx="1.5" fill="#F8F4EC"/><rect x="38" y="25" width="7" height="20" rx="1.5" fill="#F8F4EC"/><rect x="47" y="25" width="7" height="20" rx="1.5" fill="#F8F4EC"/><rect x="16" y="25" width="5" height="11" fill="#0B0E17"/><rect x="25" y="25" width="5" height="11" fill="#0B0E17"/><rect x="43" y="25" width="5" height="11" fill="#0B0E17"/></svg>'
SVG_DARBUKA = '<svg width="26" height="26" viewBox="0 0 64 64" fill="none"><path d="M14 14 H50 L43 34 L47 52 H17 L21 34 Z" fill="#8E44AD" stroke="#FFD27D" stroke-width="2.5" stroke-linejoin="round"/><ellipse cx="32" cy="14" rx="18" ry="5" fill="#F8F4EC" stroke="#FFD27D" stroke-width="2"/><path d="M21 34 H43" stroke="#FFD27D" stroke-width="2"/></svg>'

# ==========================================
# داتا مۆسیقییەکان
# ==========================================

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_KURDISH = {
    "C": "دۆ (C)", "C#": "دۆ# (C#)", "D": "ڕێ (D)", "D#": "می♭ (D#)",
    "E": "می (E)", "F": "فا (F)", "F#": "فا# (F#)", "G": "سۆل (G)",
    "G#": "لا♭ (G#)", "A": "لا (A)", "A#": "سی♭ (A#)", "B": "سی (B)"
}
NOTE_SHORT_KU = {
    "C": "دۆ", "C#": "دۆ#", "D": "ڕێ", "D#": "می♭",
    "E": "می", "F": "فا", "F#": "فا#", "G": "سۆل",
    "G#": "لا♭", "A": "لا", "A#": "سی♭", "B": "سی"
}

SAZ_TUNINGS = {
    "عەیاری باغڵەمە / کورت (ڕێ - سۆل - لا | D-G-A)": [
        ("ژێی خوارەوە (ژێی مێلۆدی)", "D4", 293.66, "ناسکترین ژێی خوارەوەیە کە زۆربەی گۆرانییەکەی لەسەر دەژەنرێت."),
        ("ژێی ناوەڕاست (پڕکەرەوە)", "G3", 196.00, "لە ناوەڕاستدایە؛ دەنگی پێنج خوار ژێی خوارەوەیە."),
        ("ژێی سەرەوە (بام / دەم)", "A3", 220.00, "ژێی سەرەوەیە و دەنگی قووڵ و بام دەدات بۆ قەرار."),
    ],
    "عەیاری قەرەدوزەن / درێژ (لا - ڕێ - سۆل | A-D-G)": [
        ("ژێی خوارەوە (ژێی مێلۆدی)", "A3", 220.00, "ژێی خوارەوەی سازە درێژەکانە."),
        ("ژێی ناوەڕاست (پڕکەرەوە)", "D3", 146.83, "ژێی ناوەڕاستی سازە درێژەکانە."),
        ("ژێی سەرەوە (بام / دەم)", "G3", 196.00, "ژێی سەرەوەیە بۆ تۆنی قووڵ و سۆلۆ."),
    ],
    "عەیاری کوردی / دەنگی نزم (دۆ - فا - سۆل | C-F-G)": [
        ("ژێی خوارەوە (ژێی مێلۆدی)", "C4", 261.63, "زۆر گونجاوە بۆ دەنگی گۆرانیبێژی نزم و گۆرانی خەمناک."),
        ("ژێی ناوەڕاست (پڕکەرەوە)", "F3", 174.61, "ژێی ناوەڕاست."),
        ("ژێی سەرەوە (بام / دەم)", "G3", 196.00, "ژێی سەرەوە (بام)."),
    ],
    "عەیاری میسکەت (فا# - ڕێ - لا | F#-D-A)": [
        ("ژێی خوارەوە (ژێی مێلۆدی)", "F#3", 185.00, "بۆ ئاوازی تورکی و کوردی بە شێوازی میسکەت."),
        ("ژێی ناوەڕاست (پڕکەرەوە)", "D3", 146.83, "ژێی ناوەڕاست."),
        ("ژێی سەرەوە (بام / دەم)", "A3", 220.00, "ژێی سەرەوە."),
    ],
}

MAQAMS = {
    "بەیات (Bayat) — ڕەسەنترین مەقامی کوردی": {
        "intervals": [0, 1.5, 3, 5, 7, 8, 10, 12],
        "desc": "بۆ گۆرانی خۆماڵی، حەیران و مەوال. پلەی دووەم چارەکە تۆن نزمە (کۆرۆن -50).",
        "default_root": "D",
    },
    "ڕاست (Rast) — خۆش و شاد و ڕۆژهەڵاتی": {
        "intervals": [0, 2, 3.5, 5, 7, 9, 10.5, 12],
        "desc": "پلەی سێیەم و حەوتەم چارەکە تۆن نزمن (کۆرۆن -50). لەسەر دۆ: می و سی کۆرۆنن.",
        "default_root": "C",
    },
    "حیجاز (Hijaz) — پڕ سۆز و حەماسی": {
        "intervals": [0, 1, 4, 5, 7, 8, 10, 12],
        "desc": "پێویستی بە چارەکە تۆن (سکاڵی ئۆرگ) نییە! تامی ڕۆژهەڵاتی زۆر بەهێزە.",
        "default_root": "D",
    },
    "کورد (Kurd) — نەرم و باوترین بۆ گۆرانی مۆدێرن": {
        "intervals": [0, 1, 3, 5, 7, 8, 10, 12],
        "desc": "بەبێ چارەکە تۆن دەژەنرێت؛ بۆ زۆربەی گۆرانییە کوردی و عەرەبییە نوێیەکان بەکاردێت.",
        "default_root": "D",
    },
    "سەبا (Saba) — زۆر خەمناک و بەسۆز": {
        "intervals": [0, 1.5, 3, 4, 7, 8, 10, 12],
        "desc": "پلەی دووەم کۆرۆن (-50)ـە و پلەی چوارەم نیمچە تۆن نزمە. هەستێکی قووڵی هەیە.",
        "default_root": "D",
    },
    "سێگا (Segah) — کلاسیکی ڕۆژهەڵاتی": {
        "intervals": [0, 1.5, 3.5, 5.5, 7, 8.5, 10.5, 12],
        "desc": "لەسەر پەردەی کۆرۆن دەست پێ دەکات (بۆ نموونە می کۆرۆن).",
        "default_root": "E",
    },
    "نەهاوەند (Nahawand) — ڕۆمانسی و نەرم": {
        "intervals": [0, 2, 3, 5, 7, 8, 11, 12],
        "desc": "پێویستی بە کۆرۆن نییە؛ بۆ گۆرانی هێمن و خۆشەویستی زۆر گونجاوە.",
        "default_root": "C",
    },
    "عەجەم (Ajam) — شاد و هەڵپەڕکێ": {
        "intervals": [0, 2, 4, 5, 7, 9, 11, 12],
        "desc": "بێ چارەکە تۆنە و بۆ ئاوازی شاد و گۆرانی هەڵپەڕکێ بەکاردێت.",
        "default_root": "C",
    },
}

# ==========================================
# ڕیتمە نوێکراوەکان بەپێی ڤیدیۆکانی تەپڵە، ڕیق و دەربوکە
# B=دۆهۆڵا/دەهۆڵ | D=دەمی دەربوکە | T=تەکی ڕاستەقینە | k=کا | S=سەک/شەقڵە | R=فەرکە/ڕۆڵی پەنجە | Z=زەنگوڵەی ڕیق
# ==========================================
ORIENTAL_RHYTHMS = {
    "🔥 6/8ی زیندووی دەربوکە و ڕیق (شێوازی ڤیدیۆی ١ — کوردی و ڕۆژهەڵاتی)": {
        "desc": "ڕیتمی پڕ جۆشی ٦/٨ بە دەنگی ڕیق (دەفی زەنگوڵەدار)، دۆهۆڵا، دەربوکە و فەرکەی پەنجە.",
        "steps_per_beat": 2,
        "default_bpm": 146,
        "pattern": [
            [("B", 0.95), ("D", 0.9), ("Z", 0.7)], [("k", 0.45), ("Z", 0.3)],
            [("T", 0.85), ("Z", 0.45)], [("k", 0.55)],
            [("S", 1.0), ("Z", 0.75)], [("k", 0.5), ("Z", 0.3)],
            [("D", 0.95), ("B", 0.75), ("Z", 0.5)], [("T", 0.65)],
            [("S", 0.92), ("Z", 0.6)], [("k", 0.55)],
            [("D", 0.88), ("Z", 0.65)], [("R", 0.85), ("Z", 0.4)],
        ],
    },
    "⚡ تەپڵە و چۆپی و عێراقی 2/4 (شێوازی ڤیدیۆی ٢ — سەک و فەرکەی خێرا)": {
        "desc": "ڕیتمی تەپڵەی دەستی پڕ سەک (شەقڵە) و ڕۆڵی خێرا بۆ هەڵپەڕکێ، چۆپی و دەبکەی عێراقی/کوردی.",
        "steps_per_beat": 4,
        "default_bpm": 116,
        "pattern": [
            [("B", 0.95), ("D", 1.0), ("Z", 0.5)], [("k", 0.45)], [("S", 1.0), ("Z", 0.5)], [("T", 0.8)],
            [("D", 0.95), ("B", 0.8)], [("k", 0.5)], [("S", 1.0), ("Z", 0.6)], [("k", 0.55)],
            [("B", 0.95), ("D", 1.0), ("Z", 0.5)], [("T", 0.75)], [("S", 1.0), ("Z", 0.55)], [("k", 0.5)],
            [("D", 0.95), ("B", 0.85)], [("D", 0.85), ("k", 0.4)], [("S", 1.0), ("Z", 0.65)], [("R", 0.95)],
        ],
    },
    "🇹🇷 وەحدەی تورکی و کوردی (Vahde 4/4)": {
        "desc": "ڕیتمی وەحدە بە دەربوکەی نەرم، سەکی ساف و زەنگوڵەی ڕیق بۆ عەرەبێسک و گۆرانی خۆماڵی.",
        "steps_per_beat": 4,
        "default_bpm": 88,
        "pattern": [
            [("B", 0.75), ("D", 1.0), ("Z", 0.5)], [("k", 0.35)], [("k", 0.5), ("Z", 0.35)], [("T", 0.88)],
            [("k", 0.4)], [("T", 0.65), ("Z", 0.35)], [("S", 0.95), ("Z", 0.55)], [("k", 0.45)],
            [("D", 0.98), ("B", 0.65), ("Z", 0.45)], [("k", 0.38)], [("D", 0.85)], [("k", 0.45)],
            [("S", 0.92), ("T", 0.5), ("Z", 0.55)], [("k", 0.45)], [("T", 0.78)], [("R", 0.7)],
        ],
    },
    "🇹🇷 چفتەتێلی (Çiftetelli 4/4)": {
        "desc": "چفتەتێلیی تورکی و کوردی بە دەمی جووت و فەرکەی خۆش بۆ سۆلۆی ساز و ئۆرگ.",
        "steps_per_beat": 4,
        "default_bpm": 96,
        "pattern": [
            [("B", 0.75), ("D", 1.0), ("Z", 0.55)], [("k", 0.35)], [("k", 0.48)], [("T", 0.92), ("Z", 0.4)],
            [("k", 0.38)], [("Z", 0.35)], [("T", 0.9), ("S", 0.35)], [("k", 0.48)],
            [("D", 1.0), ("B", 0.7), ("Z", 0.5)], [("k", 0.38)], [("D", 0.92)], [("k", 0.42)],
            [("S", 1.0), ("Z", 0.6)], [("k", 0.48)], [("T", 0.8)], [("R", 0.8)],
        ],
    },
    "🏔️ گەریانی کوردی (4/4 ڕەسەن)": {
        "desc": "ڕیتمی قورس و سەنگینی گەریان بە دەهۆڵ و دەربوکەی تۆکمە.",
        "steps_per_beat": 4,
        "default_bpm": 88,
        "pattern": [
            [("B", 1.0), ("D", 0.85), ("Z", 0.45)], [("k", 0.35)], [("T", 0.75)], [("k", 0.45)],
            [("S", 1.0), ("Z", 0.5)], [("k", 0.42)], [("T", 0.8)], [("k", 0.45)],
            [("B", 0.95), ("D", 0.8)], [("k", 0.38)], [("B", 0.9), ("D", 0.75)], [("k", 0.48)],
            [("S", 1.0), ("Z", 0.55)], [("T", 0.65)], [("k", 0.5)], [("R", 0.75)],
        ],
    },
    "🥁 مەقسوم و بەلەدی (4/4 شەرقی کلاسیک)": {
        "desc": "ڕیتمی ڕەسەنی مەقسوم بە دەمی خڕ و تەکی تیژی دەربوکەی میسری.",
        "steps_per_beat": 4,
        "default_bpm": 106,
        "pattern": [
            [("D", 1.0), ("B", 0.65), ("Z", 0.5)], [("k", 0.35)], [("T", 0.92)], [("k", 0.45)],
            [("Z", 0.4)], [("k", 0.42)], [("T", 0.9), ("S", 0.4)], [("k", 0.48)],
            [("D", 1.0), ("B", 0.6), ("Z", 0.5)], [("k", 0.38)], [("Z", 0.4)], [("k", 0.42)],
            [("S", 1.0), ("Z", 0.55)], [("k", 0.45)], [("T", 0.8)], [("R", 0.75)],
        ],
    },
    "🎶 9/8ی تورکی و کوردی (ئاکساک 2+2+2+3)": {
        "desc": "ڕیتمی ٩/٨ی تورکی و کوردی بە لێدانی سەکی کۆتایی و ڕۆڵی دەربوکە.",
        "steps_per_beat": 2,
        "default_bpm": 136,
        "pattern": [
            [("D", 1.0), ("B", 0.7), ("Z", 0.5)], [("k", 0.4)],
            [("T", 0.88)], [("k", 0.42)],
            [("D", 0.95)], [("k", 0.38)],
            [("S", 0.95), ("Z", 0.5)], [("k", 0.42)],
            [("D", 0.98)], [("k", 0.42)],
            [("T", 0.88)], [("k", 0.42)],
            [("S", 1.0), ("Z", 0.55)], [("k", 0.45)],
            [("T", 0.88)], [("k", 0.48)],
            [("S", 0.92)], [("R", 0.82)],
        ],
    },
    "🦅 7/8ی هەورامی و باکوور (2+2+3)": {
        "desc": "ڕیتمی ٧/٨ بۆ گۆرانی هەورامی و باکووری کوردستان بە دەهۆڵ و دەربوکە.",
        "steps_per_beat": 2,
        "default_bpm": 130,
        "pattern": [
            [("B", 0.95), ("D", 0.95), ("Z", 0.45)], [("k", 0.42)],
            [("T", 0.88)], [("k", 0.42)],
            [("D", 0.95)], [("k", 0.42)],
            [("S", 1.0), ("Z", 0.5)], [("k", 0.42)],
            [("B", 0.9), ("D", 0.92)], [("k", 0.42)],
            [("T", 0.88)], [("k", 0.48)],
            [("S", 1.0), ("Z", 0.5)], [("R", 0.8)],
        ],
    },
}


# ==========================================
# فەنکشنە دەنگییەکان و مەکینەی نوێی تەپڵی ئاکۆستیک
# ==========================================

def bandpass(sig: np.ndarray, low: float, high: float, sr: int, order: int = 2) -> np.ndarray:
    nyq = 0.5 * sr
    b, a = butter(order, [max(20.0, low) / nyq, min(nyq * 0.92, high) / nyq], btype="band")
    return lfilter(b, a, sig).astype(np.float32)


def lowpass(sig: np.ndarray, cutoff: float, sr: int, order: int = 2) -> np.ndarray:
    nyq = 0.5 * sr
    b, a = butter(order, min(nyq * 0.92, cutoff) / nyq, btype="low")
    return lfilter(b, a, sig).astype(np.float32)


def highpass(sig: np.ndarray, cutoff: float, sr: int, order: int = 2) -> np.ndarray:
    nyq = 0.5 * sr
    b, a = butter(order, max(20.0, cutoff) / nyq, btype="high")
    return lfilter(b, a, sig).astype(np.float32)


def add_studio_room(mono: np.ndarray, sr: int = 44100, wet: float = 0.24) -> np.ndarray:
    """دەنگدانەوەی ژووری ستۆدیۆی ڕاستەقینە بە ستێریۆ بۆ ئەوەی تەپڵەکان زیندوو بن."""
    n = len(mono)
    left = mono.copy()
    right = mono.copy()
    taps_l = [(0.011, 0.30), (0.023, 0.21), (0.041, 0.14), (0.067, 0.08)]
    taps_r = [(0.014, 0.28), (0.029, 0.20), (0.049, 0.13), (0.073, 0.07)]

    room_l = np.zeros(n, dtype=np.float32)
    room_r = np.zeros(n, dtype=np.float32)
    for delay_s, gain in taps_l:
        d = int(delay_s * sr)
        if d < n:
            room_l[d:] += mono[: n - d] * gain
    for delay_s, gain in taps_r:
        d = int(delay_s * sr)
        if d < n:
            room_r[d:] += mono[: n - d] * gain

    room_l = lowpass(room_l, 4200.0, sr)
    room_r = lowpass(room_r, 4200.0, sr)
    stereo = np.vstack([left + room_l * wet, right + room_r * wet])
    return stereo.astype(np.float32)


def synth_acoustic_oriental_kit(sr: int = 44100):
    """
    دەنگی پێستی ڕاستەقینەی دۆهۆڵا، دەربوکەی عەرەبی/تورکی و ڕیق
    (بەبێ دەنگی بوقی ئەلیکترۆنی — لەسەر بنەمای شەپۆلی بێسێڵی پێستی تەپڵ و فلتەری نۆیز).
    """
    rng = np.random.default_rng(108)

    # B: دۆهۆڵا / دەهۆڵی کوردی (قووڵ و پڕ گەرمی)
    t_b = np.linspace(0, 0.36, int(sr * 0.36), endpoint=False)
    f_b = 58.0 + 62.0 * np.exp(-38.0 * t_b)
    ph_b = 2 * np.pi * np.cumsum(f_b) / sr
    body_b = (0.95 * np.sin(ph_b) + 0.22 * np.sin(1.59 * ph_b)) * np.exp(-8.5 * t_b)
    thump_b = bandpass(rng.standard_normal(len(t_b)), 110, 420, sr) * np.exp(-55.0 * t_b) * 0.65
    dohol = np.tanh(1.45 * (body_b + thump_b))

    # D: دەمی دەربوکەی ڕاستەقینە (Düm) — پێستی گەرم و خڕ
    t_d = np.linspace(0, 0.28, int(sr * 0.28), endpoint=False)
    f_d = 96.0 + 78.0 * np.exp(-52.0 * t_d)
    ph_d = 2 * np.pi * np.cumsum(f_d) / sr
    skin_d = (
        0.92 * np.sin(ph_d) * np.exp(-12.5 * t_d)
        + 0.24 * np.sin(1.59 * ph_d) * np.exp(-26.0 * t_d)
        + 0.10 * np.sin(2.14 * ph_d) * np.exp(-42.0 * t_d)
    )
    palm_d = bandpass(rng.standard_normal(len(t_d)), 260, 1100, sr) * np.exp(-95.0 * t_d) * 0.45
    dum = np.tanh(1.35 * (skin_d + palm_d))

    # T: تەکی دەربوکە (Tek) — لێواری تیژ و پێستی، زۆر کورت بێ بوق!
    t_t = np.linspace(0, 0.085, int(sr * 0.085), endpoint=False)
    f_t = 390.0 + 210.0 * np.exp(-120.0 * t_t)
    ph_t = 2 * np.pi * np.cumsum(f_t) / sr
    rim_t = (
        0.45 * np.sin(ph_t) * np.exp(-62.0 * t_t)
        + 0.28 * np.sin(1.59 * ph_t) * np.exp(-85.0 * t_t)
        + 0.16 * np.sin(2.14 * ph_t) * np.exp(-115.0 * t_t)
    )
    snap_t = bandpass(rng.standard_normal(len(t_t)), 1700, 6800, sr) * np.exp(-115.0 * t_t) * 1.15
    tek = np.tanh(1.5 * (rim_t + snap_t))

    # k: کای دەستی چەپ (Ka) — نەرم و خێرا بۆ پڕکردنەوەی ناو ڕیتم
    t_k = np.linspace(0, 0.06, int(sr * 0.06), endpoint=False)
    f_k = 470.0 + 180.0 * np.exp(-140.0 * t_k)
    ph_k = 2 * np.pi * np.cumsum(f_k) / sr
    rim_k = (0.35 * np.sin(ph_k) + 0.18 * np.sin(1.62 * ph_k)) * np.exp(-88.0 * t_k)
    snap_k = bandpass(rng.standard_normal(len(t_k)), 2200, 7800, sr) * np.exp(-145.0 * t_k) * 0.95
    ka = np.tanh(1.3 * (rim_k + snap_k))

    # S: سەک / شەقڵەی دەربوکە (Slap) — وەک لێدانە بەهێزەکانی ڤیدیۆی ٢
    t_s = np.linspace(0, 0.11, int(sr * 0.11), endpoint=False)
    f_s = 215.0 + 290.0 * np.exp(-105.0 * t_s)
    ph_s = 2 * np.pi * np.cumsum(f_s) / sr
    pop_s = 0.65 * np.sin(ph_s) * np.exp(-52.0 * t_s)
    crack_s = bandpass(rng.standard_normal(len(t_s)), 950, 5800, sr) * np.exp(-68.0 * t_s) * 1.35
    bite_s = highpass(rng.standard_normal(len(t_s)), 3500, sr) * np.exp(-120.0 * t_s) * 0.65
    slap = np.tanh(1.85 * (pop_s + crack_s + bite_s))

    # R: فەرکە / ڕۆڵی ٣ لێدانی خێرای پەنجە (ترررک!)
    roll_len = int(0.115 * sr)
    roll = np.zeros(roll_len, dtype=np.float32)
    offsets = [(0.0, ka, 0.65), (0.032, tek, 0.85), (0.062, ka, 0.95)]
    for off_s, sample, amp in offsets:
        st_i = int(off_s * sr)
        en_i = min(st_i + len(sample), roll_len)
        roll[st_i:en_i] += sample[: en_i - st_i] * amp

    # Z: زەنگوڵەی ڕیق و دەف (Riqq brass jingles — فلتەری نۆیزی تەواو سروشتی بێ فیکە!)
    t_z = np.linspace(0, 0.125, int(sr * 0.125), endpoint=False)
    raw_z = rng.standard_normal(len(t_z))
    shimmer = (
        bandpass(raw_z, 5200, 9200, sr) * 0.65
        + bandpass(rng.standard_normal(len(t_z)), 8800, 14500, sr) * 0.45
    )
    attack_z = np.minimum(1.0, t_z / 0.004)
    zil = shimmer * attack_z * np.exp(-32.0 * t_z) * 0.72

    return {
        "B": dohol.astype(np.float32),
        "D": dum.astype(np.float32),
        "T": tek.astype(np.float32),
        "k": ka.astype(np.float32),
        "S": slap.astype(np.float32),
        "R": roll.astype(np.float32),
        "Z": zil.astype(np.float32),
    }


def make_drone_signal(total_samples: int, drone_note: str, drone_vol: float, sr: int = 44100) -> np.ndarray:
    t = np.linspace(0, total_samples / sr, total_samples, endpoint=False)
    midi_root = (2 + 1) * 12 + NOTES.index(drone_note)
    f_root = 440.0 * (2.0 ** ((midi_root - 69.0) / 12.0))
    f_fifth = f_root * 1.5
    f_oct = f_root * 2.0
    cycles = max(1, round((total_samples / sr) * 0.45))
    lfo = 0.86 + 0.14 * np.sin(2 * np.pi * cycles * (t / (total_samples / sr)))
    drone = (
        0.52 * np.sin(2 * np.pi * f_root * t)
        + 0.28 * np.sin(2 * np.pi * f_fifth * t)
        + 0.14 * np.sin(2 * np.pi * f_oct * t)
        + 0.06 * np.sin(2 * np.pi * (f_root * 3.0) * t)
    ) * lfo * drone_vol
    return drone.astype(np.float32)


def generate_oriental_loop(
    rhythm_name: str,
    bpm: int,
    bars: int = 4,
    bass_level: float = 1.0,
    darbuka_level: float = 1.0,
    zil_level: float = 0.75,
    add_drone: bool = False,
    drone_note: str = "D",
    drone_vol: float = 0.20,
    sr: int = 44100
) -> bytes:
    info = ORIENTAL_RHYTHMS[rhythm_name]
    pattern = info["pattern"]
    steps_per_beat = info["steps_per_beat"]

    step_dur = (60.0 / bpm) / steps_per_beat
    total_steps = len(pattern) * bars
    total_samples = int(round(total_steps * step_dur * sr))
    track = np.zeros(total_samples, dtype=np.float32)

    kit = synth_acoustic_oriental_kit(sr)
    human_rng = np.random.default_rng(2026)

    for step_idx in range(total_steps):
        hits = pattern[step_idx % len(pattern)]
        # کەمێک جووڵەی سروشتی مرۆڤانە (±3ms) بۆ ئەوەی وەک دەستی ژەنیار بێت
        jitter = int(human_rng.uniform(-0.0025, 0.0025) * sr) if (step_idx % len(pattern) != 0) else 0
        start = max(0, int(round(step_idx * step_dur * sr)) + jitter)

        for symbol, vel in hits:
            if symbol not in kit:
                continue
            vel_h = vel * float(human_rng.uniform(0.93, 1.04))
            if symbol in ("B", "D"):
                gain = vel_h * bass_level
            elif symbol == "Z":
                gain = vel_h * zil_level
            else:
                gain = vel_h * darbuka_level

            if gain <= 0.001:
                continue
            hit = kit[symbol] * gain
            end = min(start + len(hit), total_samples)
            if end > start:
                track[start:end] += hit[: end - start]

    stereo = add_studio_room(track, sr, wet=0.25)

    if add_drone:
        drone = make_drone_signal(total_samples, drone_note, drone_vol, sr)
        stereo[0] += drone
        stereo[1] += drone

    stereo = np.tanh(stereo * 1.12)
    peak = np.max(np.abs(stereo)) + 1e-9
    stereo = (stereo / peak * 0.93).astype(np.float32)
    return wav_bytes(stereo.T, sr)


def convert_media_to_wav(input_path: Path, output_wav: Path):
    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
        str(output_wav)
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def generate_saz_pluck(freq: float, duration: float = 2.6, sr: int = 44100) -> np.ndarray:
    n = int(sr * duration)
    t = np.linspace(0, duration, n, endpoint=False)
    wave = (
        0.52 * np.sin(2 * np.pi * freq * t) * np.exp(-1.1 * t)
        + 0.28 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-1.8 * t)
        + 0.14 * np.sin(2 * np.pi * 3 * freq * t) * np.exp(-2.8 * t)
        + 0.08 * np.sin(2 * np.pi * 4 * freq * t) * np.exp(-4.0 * t)
        + 0.04 * np.sin(2 * np.pi * 5 * freq * t) * np.exp(-5.5 * t)
    )
    attack = min(int(0.008 * sr), n)
    if attack > 0:
        wave[:attack] *= np.linspace(0.0, 1.0, attack)
    peak = np.max(np.abs(wave)) + 1e-9
    return (wave / peak * 0.85).astype(np.float32)


def wav_bytes(signal: np.ndarray, sr: int = 44100) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, signal, sr, format="WAV")
    return buf.getvalue()


def generate_maqam_audio(root_note: str, intervals: list, octave: int = 4, sr: int = 44100) -> bytes:
    root_midi = (octave + 1) * 12 + NOTES.index(root_note)
    seq = intervals + list(reversed(intervals[:-1]))
    step_sec = 0.42
    note_dur = 0.72
    total_len = int((len(seq) * step_sec + 0.6) * sr)
    track = np.zeros(total_len, dtype=np.float32)

    for i, iv in enumerate(seq):
        midi = root_midi + iv
        freq = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
        pluck = generate_saz_pluck(freq, duration=note_dur, sr=sr)
        start = int(i * step_sec * sr)
        end = min(start + len(pluck), total_len)
        track[start:end] += pluck[: end - start]

    peak = np.max(np.abs(track)) + 1e-9
    track = track / peak * 0.88
    return wav_bytes(track, sr)


def detect_pitch_hz(audio_bytes: bytes):
    y, sr = librosa.load(io.BytesIO(audio_bytes), sr=22050, mono=True)
    y, _ = librosa.effects.trim(y, top_db=24)
    if len(y) < 1024:
        return None
    f0 = librosa.yin(y, fmin=70, fmax=1000, sr=sr)
    valid = f0[(f0 > 75) & (f0 < 950)]
    if len(valid) == 0:
        return None
    return float(np.median(valid))


def hz_to_note_label(freq: float) -> str:
    midi = int(round(69 + 12 * np.log2(freq / 440.0)))
    note = NOTES[midi % 12]
    octv = (midi // 12) - 1
    return f"{NOTE_KURDISH[note]} {octv}"


def estimate_bpm_and_key(file_path: str):
    y, sr = librosa.load(file_path, sr=22050, mono=True, duration=60)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0])
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    dominant_note = NOTES[int(np.argmax(np.mean(chroma, axis=1)))]
    return round(bpm, 1), NOTE_KURDISH[dominant_note]


def load_stereo(path: Path):
    data, sr = sf.read(str(path), always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    return data.T.astype(np.float32), sr


def seamless_loop_crossfade(audio_stereo: np.ndarray, sr: int, fade_ms: int = 55) -> np.ndarray:
    """تێکەڵکردنی نەرمی کۆتایی و سەرەتای لووپ بۆ ئەوەی هیچ دەنگێکی بڕان نەدات."""
    fade_len = min(int(sr * fade_ms / 1000), audio_stereo.shape[1] // 6)
    if fade_len <= 10:
        return audio_stereo
    w_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
    w_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    tail = audio_stereo[:, -fade_len:] * w_out
    body = audio_stereo[:, :-fade_len].copy()
    body[:, :fade_len] = body[:, :fade_len] * w_in + tail
    return body


def render_org_keyboard(active_indices: set, koron_indices: set) -> str:
    black_set = {1, 3, 6, 8, 10}
    html = ['<div class="org-keys">']
    for idx, n in enumerate(NOTES):
        base_cls = "key-black" if idx in black_set else "key-white"
        extra = ""
        badge = ""
        if idx in koron_indices:
            extra = " key-koron"
            badge = "<div style='font-size:0.65rem;margin-bottom:2px;'>-50</div>"
        elif idx in active_indices:
            extra = " key-active"
        html.append(
            f'<div class="org-key {base_cls}{extra}">{badge}<div>{NOTE_SHORT_KU[n]}</div><div style="font-size:0.62rem;">{n}</div></div>'
        )
    html.append("</div>")
    return "".join(html)


# ==========================================
# سەرپەڕەی جووڵاو
# ==========================================
st.markdown(f"""
<div class="hero-card">
    <div class="eq-wrap">
        <div class="eq-bar"></div><div class="eq-bar"></div><div class="eq-bar"></div>
        <div class="eq-bar"></div><div class="eq-bar"></div><div class="eq-bar"></div>
        <div class="eq-bar"></div><div class="eq-bar"></div><div class="eq-bar"></div>
    </div>
    <div class="hero-title">ستۆدیۆی پرۆفیشناڵی ساز و ئۆرگ</div>
    <div class="hero-sub">لادانی دەنگی گۆرانیبێژ • عەیاری ساز • مەقامی کوردی • ڕیتمی ڕاستەقینەی دەربوکە و ڕیق</div>
    <div class="inst-row">
        <span class="inst-badge">{SVG_SAZ} <span>سازی کوردی</span></span>
        <span class="inst-badge">{SVG_ORG} <span>ئۆرگ و کۆرۆن</span></span>
        <span class="inst-badge">{SVG_DARBUKA} <span>دەربوکە و ڕیق</span></span>
    </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "🎬 لادانی دەنگ (ڤیدیۆ و MP3)",
    "🎸 عەیاری ساز (Tuner)",
    "🎹 نۆتە، کۆرۆن و مەقام",
    "🥁 لووپ و تەپڵەی شەرقی"
])

# ==========================================
# تابی ١: لادانی دەنگ لە ڤیدیۆ و MP3
# ==========================================
with tab1:
    st.markdown("""
    <div class="studio-card">
        <h4>🎬 لادانی دەنگی گۆرانیبێژ لە ڤیدیۆ و گۆرانی</h4>
        لەسەر ئایفۆن دەست بنێ بە <b>Browse files</b> ← پاشان <b>Photo Library</b> هەڵبژێرە بۆ بارکردنی ڤیدیۆ لە ستۆدیۆکەتەوە (یان MP3 / WAV).
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "ڤیدیۆ یان گۆرانییەکەت هەڵبژێرە (MP4, MOV, MP3, WAV, M4A):",
        type=["mp4", "mov", "m4v", "mkv", "webm", "mp3", "wav", "m4a", "aac", "ogg"],
        key="up_vocal"
    )

    sep_mode = st.radio(
        "شێوازی جیاکردنەوە:",
        [
            "⚡ خێرا و گونجاو بۆ مۆبایل (دەنگی گۆرانیبێژ + مۆسیقای ساف)",
            "🎛️ پرۆفیشناڵ ٤ تراک (گۆرانیبێژ، تەپڵ، بەیس، ئامێرەکان)"
        ]
    )
    is_fast_mode = sep_mode.startswith("⚡")

    if uploaded is not None:
        if st.button("🚀 دەرهێنانی مۆسیقا و لادانی دەنگی گۆرانیبێژ", key="btn_sep"):
            with st.spinner("هەنگاوی ١/٢: دەرهێنانی دەنگ و شیکردنەوەی تۆن و خێرایی..."):
                work_dir = tempfile.mkdtemp()
                ext = Path(uploaded.name).suffix.lower() or ".mp4"
                raw_path = Path(work_dir) / f"raw_media{ext}"
                raw_path.write_bytes(uploaded.read())

                wav_path = Path(work_dir) / "input_song.wav"
                conv = convert_media_to_wav(raw_path, wav_path)
                if conv.returncode != 0 or not wav_path.exists():
                    st.error("نەتوانرا دەنگ لەم فایلە دەربهێنرێت.")
                    st.code(conv.stderr[-500:])
                    st.stop()

                bpm, key = estimate_bpm_and_key(str(wav_path))

            with st.spinner("هەنگاوی ٢/٢: زیرەکی دەستکرد خەریکی لادانی دەنگی گۆرانیبێژە... (١ بۆ ٣ خولەک بوەستە)"):
                out_dir = Path(work_dir) / "separated"
                cmd = [sys.executable, "-m", "demucs", "-n", "htdemucs"]
                if is_fast_mode:
                    cmd.append("--two-stems=vocals")
                cmd.extend(["-o", str(out_dir), str(wav_path)])

                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode != 0:
                    st.error("کێشەیەک ڕوویدا لە کاتی جیاکردنەوەدا (ئەگەر ڤیدیۆکە درێژە، دۆخی خێرا هەڵبژێرە).")
                    st.code(result.stderr[-600:])
                else:
                    stem_folder = out_dir / "htdemucs" / "input_song"
                    st.session_state["stems_dir"] = str(stem_folder)
                    st.session_state["sep_fast"] = is_fast_mode
                    st.session_state["song_info"] = (bpm, key)
                    info_wav = sf.info(str(stem_folder / "vocals.wav"))
                    st.session_state["song_duration"] = float(info_wav.duration)
                    st.success("✅ بە سەرکەوتوویی دەنگی گۆرانیبێژ لابرا و مۆسیقاکە ئامادەیە!")

    if "stems_dir" in st.session_state:
        bpm, key = st.session_state["song_info"]
        duration_sec = st.session_state.get("song_duration", 60.0)
        fast_flag = st.session_state.get("sep_fast", True)

        c1, c2, c3 = st.columns(3)
        c1.metric("خێرایی (BPM)", bpm)
        c2.metric("تۆنی خەمڵێنراو", key)
        c3.metric("درێژی", f"{int(duration_sec // 60)}:{int(duration_sec % 60):02d}")

        st.markdown('<div class="studio-card"><h4>🎚️ میکسەری دەنگەکان و گۆڕینی تۆن</h4></div>', unsafe_allow_html=True)

        if fast_flag:
            col1, col2 = st.columns(2)
            vol_vocals = col1.slider("دەنگی گۆرانیبێژ (سفر = بێدەنگ)", 0.0, 1.5, 0.0, 0.05)
            vol_music = col2.slider("مۆسیقاکە (تەواوی ئامێرەکان)", 0.0, 1.5, 1.0, 0.05)
        else:
            col1, col2, col3, col4 = st.columns(4)
            vol_vocals = col1.slider("دەنگی گۆرانیبێژ", 0.0, 1.5, 0.0, 0.05)
            vol_drums = col2.slider("تەپڵ و ڕیتم", 0.0, 1.5, 1.0, 0.05)
            vol_bass = col3.slider("بەیس", 0.0, 1.5, 1.0, 0.05)
            vol_other = col4.slider("ئامێرەکانی تر", 0.0, 1.5, 1.0, 0.05)

        p_col, s_col = st.columns(2)
        semitones = p_col.slider("گۆڕینی تۆن (Transpose / نیشانە)", -6, 6, 0, 1)
        speed = s_col.slider("خێرایی (Tempo)", 0.70, 1.30, 1.00, 0.05)

        enable_ab = st.checkbox("🔁 بڕین و دووبارەکردنەوەی بەشێکی گۆرانییەکە (A-B Loop) بۆ سۆلۆ")
        ab_range = (0.0, min(15.0, duration_sec))
        if enable_ab:
            ab_range = st.slider(
                "چرکەی دەستپێک و کۆتایی:",
                min_value=0.0,
                max_value=max(1.0, round(duration_sec, 1)),
                value=(0.0, min(15.0, round(duration_sec, 1))),
                step=0.5
            )

        if st.button("🎧 ئامادەکردنی مۆسیقاکە", key="btn_mix"):
            with st.spinner("خەریکی میکس و گۆڕینی تۆنم..."):
                stem_dir = Path(st.session_state["stems_dir"])
                if fast_flag:
                    v, sr = load_stereo(stem_dir / "vocals.wav")
                    m, _ = load_stereo(stem_dir / "no_vocals.wav")
                    min_len = min(v.shape[1], m.shape[1])
                    mix = v[:, :min_len] * vol_vocals + m[:, :min_len] * vol_music
                else:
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

                if enable_ab and ab_range[1] > ab_range[0]:
                    s_idx = int(ab_range[0] * sr)
                    e_idx = min(int(ab_range[1] * sr), mix.shape[1])
                    mix = mix[:, s_idx:e_idx]

                if semitones != 0:
                    mix = librosa.effects.pitch_shift(mix, sr=sr, n_steps=semitones)
                if speed != 1.0:
                    mix = librosa.effects.time_stretch(mix, rate=speed)
                if enable_ab:
                    mix = seamless_loop_crossfade(mix, sr, fade_ms=45)

                peak = np.max(np.abs(mix))
                if peak > 0.98:
                    mix = mix / peak * 0.95

                audio_result = wav_bytes(mix.T, sr)
                gc.collect()

                st.audio(audio_result, format="audio/wav", loop=enable_ab)
                st.download_button(
                    label="⬇️ داگرتنی مۆسیقاکە (WAV)",
                    data=audio_result,
                    file_name=f"hakim_saz_karaoke_key{semitones:+d}.wav",
                    mime="audio/wav"
                )

# ==========================================
# تابی ٢: عەیاری ساز (Tuner)
# ==========================================
with tab2:
    st.markdown("""
    <div class="studio-card">
        <h4>🎸 ڕێبەری عەیارکردنی ساز (هەنگاو بە هەنگاو)</h4>
        ١. جۆری عەیاری سازەکەت هەڵبژێرە (بە سلایدەری گۆڕینی تۆن دەتوانیت هەموو عەیارەکە بەرز یان نزم بکەیتەوە).<br>
        ٢. سەرەتا <b>بە گوێ</b> گوێ لە دەنگی ڕاستی هەر سێ ژێیەکە بگرە.<br>
        ٣. پاشان <b>بە مایکرۆفۆن</b> ژێیەکە لێبدە؛ نیشانەی پێوەرە ڕەنگاوڕەنگەکە دەبێت بکەوێتە سەر هێڵە سپییەکەی ناوەڕاستی سەوزەکە.
    </div>
    """, unsafe_allow_html=True)

    t_col1, t_col2 = st.columns([2, 1])
    tuning_name = t_col1.selectbox("جۆری عەیاری ساز:", list(SAZ_TUNINGS.keys()))
    tune_shift = t_col2.slider("گۆڕینی تۆنی عەیار (نیشانە):", -3, 3, 0, 1)

    raw_strings = SAZ_TUNINGS[tuning_name]
    adjusted_strings = []
    for title, note_en, base_hz, desc in raw_strings:
        adj_hz = round(base_hz * (2.0 ** (tune_shift / 12.0)), 2)
        adj_label = hz_to_note_label(adj_hz)
        adjusted_strings.append((title, adj_label, adj_hz, desc))

    st.markdown("### 🔊 هەنگاوی ١: گوێگرتن لە دەنگی ژێیەکان")
    cols = st.columns(3)
    for idx, (title, adj_label, freq, desc) in enumerate(adjusted_strings):
        with cols[idx]:
            st.markdown(f"""
            <div class="studio-card" style="padding:12px;">
                <h4>{title}</h4>
                <div style="font-size:1.15rem;font-weight:800;color:#ffffff;">{adj_label}</div>
                <div style="font-size:0.88rem;color:#ffd27d;margin-bottom:6px;">{freq} Hz</div>
                <div style="font-size:0.82rem;color:#f0ece4;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)
            st.audio(wav_bytes(generate_saz_pluck(freq, duration=3.5)), format="audio/wav")

    st.markdown("### 🎙️ هەنگاوی ٢: عەیارکردن بە مایکرۆفۆنی مۆبایل")
    string_options = [f"{s[0]} — {s[1]} ({s[2]} Hz)" for s in adjusted_strings]
    selected_idx = st.selectbox("کام ژێیە ئێستا لێدەدەیت؟", range(len(string_options)), format_func=lambda i: string_options[i])
    target_title, target_label, target_hz, _ = adjusted_strings[selected_idx]

    recorded = st.audio_input("مایکرۆفۆنەکە دابگرە و ٢ چرکە تەنها ئەو ژێیە بە تەنیا لێبدە:")
    if recorded is not None:
        detected = detect_pitch_hz(recorded.read())
        if detected is None:
            st.warning("⚠️ دەنگەکە ڕوون نەبوو؛ مۆبایلەکە نزیکتر بکەرەوە لە کاسەی سازەکە و دووبارە لێی بدە.")
        else:
            cents = 1200 * np.log2(detected / target_hz)
            clamped_cents = max(-50.0, min(50.0, cents))
            needle_pct = 50.0 + (clamped_cents / 50.0) * 46.0
            heard_note = hz_to_note_label(detected)

            st.markdown(f"""
            <div class="tuner-gauge">
                <div style="display:flex;justify-content:space-between;font-size:0.86rem;color:#ffffff;font-weight:700;">
                    <span>⬅️ شلە (توندتر بکە)</span>
                    <span style="color:#2ecc71;font-weight:800;">🎯 ڕێکە ({target_label})</span>
                    <span>توندە (شلتر بکە) ➡️</span>
                </div>
                <div class="tuner-track">
                    <div class="tuner-center"></div>
                    <div class="tuner-needle" style="left:{needle_pct:.1f}%;"></div>
                </div>
                <div style="text-align:center;font-size:0.95rem;color:#ffd27d;direction:rtl;font-weight:700;">
                    دەنگی بیستراو: <b>{heard_note}</b> ({detected:.1f} Hz) | جیاوازی: <b>{cents:+.1f} سێنت</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if abs(cents) <= 8:
                st.success("✅ زۆر نایابە! عەیاری ئەم ژێیە ١٠٠٪ ڕێکە و تەواوە.")
            elif cents < -8:
                strength = "زۆر" if cents < -35 else "کەمێک"
                st.info(f"⬆️ دەنگەکە نزمە — کلیلەکەی ئەم ژێیە **{strength} توندتر** بکە.")
            else:
                strength = "زۆر" if cents > 35 else "کەمێک"
                st.warning(f"⬇️ دەنگەکە بەرزە — کلیلەکەی ئەم ژێیە **{strength} شلتر** بکە.")

# ==========================================
# تابی ٣: نۆتە، چارەکە تۆن و مەقامە کوردییەکان
# ==========================================
with tab3:
    st.markdown("""
    <div class="studio-card">
        <h4>🎹 ڕێبەری مەقامە کوردییەکان و سکاڵی ئۆرگ (Scale Tune / کۆرۆن)</h4>
        مەقام و تۆنی دەستپێک (قەرار) هەڵبژێرە؛ پەردە مۆرەکان ئەوانەن کە دەبێت لەسەر ئۆرگ بیانکەیتە <b>-50 (کۆرۆن)</b>.
    </div>
    """, unsafe_allow_html=True)

    mq_c1, mq_c2 = st.columns([2, 1])
    maqam_choice = mq_c1.selectbox("مەقام هەڵبژێرە:", list(MAQAMS.keys()))
    mq_data = MAQAMS[maqam_choice]
    default_root_idx = NOTES.index(mq_data["default_root"])
    root_choice = mq_c2.selectbox(
        "قەرار (تۆنی دەستپێک):",
        NOTES,
        index=default_root_idx,
        format_func=lambda n: NOTE_KURDISH[n]
    )

    root_idx = NOTES.index(root_choice)
    scale_labels = []
    active_keys = set()
    koron_keys = set()
    koron_notes_text = []

    for iv in mq_data["intervals"][:-1]:
        pos = (root_idx + iv) % 12
        if (pos % 1) != 0:
            upper_idx = int(np.ceil(pos)) % 12
            koron_keys.add(upper_idx)
            active_keys.add(upper_idx)
            lbl = f"{NOTE_SHORT_KU[NOTES[upper_idx]]} کۆرۆن ({NOTES[upper_idx]} -50)"
            scale_labels.append(lbl)
            koron_notes_text.append(lbl)
        else:
            idx_int = int(pos) % 12
            active_keys.add(idx_int)
            scale_labels.append(NOTE_SHORT_KU[NOTES[idx_int]])

    st.markdown(render_org_keyboard(active_keys, koron_keys), unsafe_allow_html=True)

    koron_msg = "، ".join(koron_notes_text) if koron_notes_text else "هیچ کۆرۆنێکی ناوێت (هەموو پەردەکان لەسەر 0 دابنێ)."
    st.markdown(f"""
    <div class="studio-card">
        <div><b>📌 شیکردنەوە:</b> {mq_data['desc']}</div>
        <div style="margin-top:6px;"><b>🎼 پەردەکانی مەقامەکە:</b> {' ← '.join(scale_labels)}</div>
        <div style="margin-top:6px;color:#c4b5fd;"><b>🎛️ ڕێکخستنی سکاڵی ئۆرگ (Scale Tune):</b> {koron_msg}</div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("▶️ گوێگرتن لە پلەکانی ئەم مەقامە", key="btn_maqam"):
        st.audio(generate_maqam_audio(root_choice, mq_data["intervals"], octave=4), format="audio/wav")

    st.markdown("---")
    st.markdown("### 🎵 تاقیکردنەوەی یەک نۆتە و چارەکە تۆن (بۆ پەردەکانی ساز)")
    n1, n2, n3 = st.columns(3)
    single_note = n1.selectbox("نۆتە:", NOTES, index=4, format_func=lambda n: NOTE_KURDISH[n], key="sn_note")
    single_oct = n2.slider("ئۆکتاڤ:", 2, 5, 4, key="sn_oct")
    cents_preset = n3.selectbox(
        "جۆری چارەکە تۆن:",
        [
            ("ئاسایی (0 سێنت)", 0),
            ("کۆرۆن / چارەکە تۆن نزم (-50 سێنت — بەیات و ڕاست)", -50),
            ("کۆمای تورکی (-35 سێنت — پەردەی تورکی)", -35),
            ("سوری / چارەکە تۆن بەرز (+50 سێنت)", 50),
        ],
        format_func=lambda x: x[0]
    )[1]

    midi_val = (single_oct + 1) * 12 + NOTES.index(single_note) + (cents_preset / 100.0)
    freq_single = 440.0 * (2.0 ** ((midi_val - 69.0) / 12.0))
    st.markdown(f"**نۆتە:** {NOTE_KURDISH[single_note]} {single_oct} ({cents_preset:+d} cents) | **فرێکوێنسی:** `{freq_single:.2f} Hz`")
    st.audio(wav_bytes(generate_saz_pluck(freq_single, duration=3.5)), format="audio/wav")

# ==========================================
# تابی ٤: لووپی تەپڵە و ڕیتم (دەنگی نوێی ئاکۆستیک + لووپی زیندوو لە ڤیدیۆکانتەوە)
# ==========================================
with tab4:
    loop_mode = st.radio(
        "شێوازی لووپ هەڵبژێرە:",
        [
            "🥁 ئامێری تەپڵە و دەربوکەی ئامادە (دەنگی نوێی دەربوکە، دۆهۆڵا و ڕیق)",
            "🎬 لووپی ١٠٠٪ ڕاستەقینە لە ڤیدیۆکانی خۆتەوە (وەک ڤیدیۆی تەپڵە و ڕیقەکانت)"
        ]
    )

    if loop_mode.startswith("🥁"):
        st.markdown("""
        <div class="studio-card">
            <h4>🥁 ئامێری ڕیتمی شەرقی، کوردی و تورکی (بە دەنگی نوێی پێستی دەربوکە، دۆهۆڵا و ڕیق)</h4>
            ڕیتمەکانی <b>٦/٨ی دەربوکە و ڕیق</b>، <b>چۆپی و عێراقیی تەپڵە</b>، <b>وەحدە</b>، <b>چفتەتێلی</b> و <b>گەریان</b> بە دەنگدانەوەی ستۆدیۆییەوە.
        </div>
        """, unsafe_allow_html=True)

        selected_rhythm = st.selectbox("ڕیتمەکە هەڵبژێرە:", list(ORIENTAL_RHYTHMS.keys()))
        r_info = ORIENTAL_RHYTHMS[selected_rhythm]
        st.info(f"ℹ️ {r_info['desc']}")

        loop_bpm = st.slider("خێرایی ڕیتم (BPM):", 60, 185, r_info["default_bpm"], key=f"bpm_{selected_rhythm}")

        st.markdown("### 🎚️ کۆنترۆڵی دەنگی تەپڵەکان")
        m1, m2, m3 = st.columns(3)
        bass_lvl = m1.slider("دۆهۆڵا و دەمی قووڵ (Düm)", 0.0, 1.5, 1.1, 0.05)
        darbuka_lvl = m2.slider("سەک، تەک و فەرکەی دەربوکە", 0.0, 1.5, 1.05, 0.05)
        zil_lvl = m3.slider("زەنگوڵەی ڕیق و دەف", 0.0, 1.5, 0.85, 0.05)

        st.markdown("### 🎻 ئاوازی دەم لە پاشبنەما (Drone — بۆ ساز و تەقسیم)")
        d1, d2, d3 = st.columns(3)
        use_drone = d1.checkbox("چالاککردنی دەم (Drone)", value=True, key="dr_on_1")
        drone_key = d2.selectbox("قەراری سازەکەت:", NOTES, index=2, format_func=lambda n: NOTE_KURDISH[n], key="dr_key_1")
        drone_vol = d3.slider("بەرزی دەنگی دەم:", 0.05, 0.45, 0.20, 0.05, key="dr_vol_1")

        if st.button("▶️ دروستکردن و لێدانی ڕیتمەکە", key="btn_loop"):
            loop_wav = generate_oriental_loop(
                rhythm_name=selected_rhythm,
                bpm=loop_bpm,
                bars=4,
                bass_level=bass_lvl,
                darbuka_level=darbuka_lvl,
                zil_level=zil_lvl,
                add_drone=use_drone,
                drone_note=drone_key,
                drone_vol=drone_vol
            )
            st.success(f"🔥 ڕیتمی **{selected_rhythm}** بە خێرایی **{loop_bpm} BPM** ئامادەیە (بەردەوام دووبارە دەبێتەوە).")
            st.audio(loop_wav, format="audio/wav", loop=True)
            st.download_button(
                label="⬇️ داگرتنی ئەم لووپە (WAV)",
                data=loop_wav,
                file_name=f"darbuka_loop_{loop_bpm}bpm_{drone_key}.wav",
                mime="audio/wav"
            )
    else:
        st.markdown("""
        <div class="studio-card">
            <h4>🎬 گۆڕینی هەر ڤیدیۆیەکی تەپڵە و دەربوکە بۆ لووپی ١٠٠٪ ڕاستەقینە</h4>
            هەر ڤیدیۆیەکی ڕیتمی تەپڵە، ڕیق یان دەهۆڵ کە لە ستۆدیۆی مۆبایلەکەتدا هەیە (وەک ئەو دوو ڤیدیۆیەی بۆت ناردم) لێرە باربکە؛ خێراییەکەی بگۆڕە، دەمی ساز بخە پشتی و بێ پچڕان لەگەڵ سازەکەت بژەنە!
        </div>
        """, unsafe_allow_html=True)

        vid_loop = st.file_uploader(
            "ڤیدیۆ یان دەنگی تەپڵە و ڕیتمەکە هەڵبژێرە (Photo Library / MP4 / MOV / MP3):",
            type=["mp4", "mov", "m4v", "mp3", "wav", "m4a"],
            key="up_real_loop"
        )

        if vid_loop is not None:
            if st.button("📥 ئامادەکردنی دەنگی ڤیدیۆکە بۆ لووپ", key="btn_prep_loop"):
                with st.spinner("خەریکی دەرهێنانی دەنگی تەپڵەکانم لە ڤیدیۆکەوە..."):
                    tmp_dir = tempfile.mkdtemp()
                    ext = Path(vid_loop.name).suffix.lower() or ".mp4"
                    raw_f = Path(tmp_dir) / f"real_loop{ext}"
                    raw_f.write_bytes(vid_loop.read())
                    wav_f = Path(tmp_dir) / "real_loop.wav"
                    res = convert_media_to_wav(raw_f, wav_f)
                    if res.returncode != 0 or not wav_f.exists():
                        st.error("نەتوانرا دەنگی ئەم ڤیدیۆیە دەربهێنرێت.")
                    else:
                        info_l = sf.info(str(wav_f))
                        st.session_state["real_loop_wav"] = str(wav_f)
                        st.session_state["real_loop_dur"] = float(info_l.duration)
                        st.success("✅ دەنگی تەپڵەکان بە سافی دەرهێنرا! ئێستا لە خوارەوە خێرایی و بڕینەکەی ڕێک بخە.")

        if "real_loop_wav" in st.session_state:
            dur_l = st.session_state["real_loop_dur"]
            trim_range = st.slider(
                "ئەو بەشەی ڕیتمەکە دیاری بکە کە دەتەوێت دووبارە ببێتەوە (چرکە):",
                0.0, max(1.0, round(dur_l, 1)), (0.0, min(16.0, round(dur_l, 1))), step=0.2
            )
            rl_speed = st.slider("خێرایی ڕیتمەکە (کەم یان زیادکردنی سەرعەت):", 0.70, 1.35, 1.00, 0.05)

            rd1, rd2, rd3 = st.columns(3)
            rl_drone = rd1.checkbox("زیادکردنی دەمی ساز لە پشت تەپڵەکان", value=False, key="rl_dr_on")
            rl_key = rd2.selectbox("قەراری سازەکەت:", NOTES, index=2, format_func=lambda n: NOTE_KURDISH[n], key="rl_dr_key")
            rl_vol = rd3.slider("بەرزی دەنگی دەم:", 0.05, 0.40, 0.18, 0.05, key="rl_dr_vol")

            if st.button("🔁 دروستکردنی لووپە ڕاستەقینەکە", key="btn_make_real_loop"):
                with st.spinner("خەریکی ڕێکخستنی خێرایی و لووپی بێ پچڕانم..."):
                    st_audio, sr = load_stereo(Path(st.session_state["real_loop_wav"]))
                    s_i = int(trim_range[0] * sr)
                    e_i = min(int(trim_range[1] * sr), st_audio.shape[1])
                    clip = st_audio[:, s_i:e_i]

                    if rl_speed != 1.0:
                        clip = librosa.effects.time_stretch(clip, rate=rl_speed)

                    clip = seamless_loop_crossfade(clip, sr, fade_ms=60)

                    if rl_drone:
                        dr_sig = make_drone_signal(clip.shape[1], rl_key, rl_vol, sr)
                        clip[0] += dr_sig
                        clip[1] += dr_sig

                    peak = np.max(np.abs(clip)) + 1e-9
                    clip = (clip / peak * 0.94).astype(np.float32)
                    final_loop = wav_bytes(clip.T, sr)

                    st.success("🔥 لووپە ڕاستەقینەکەت ئامادەیە و بەردەوام دووبارە دەبێتەوە!")
                    st.audio(final_loop, format="audio/wav", loop=True)
                    st.download_button(
                        label="⬇️ داگرتنی ئەم لووپە ڕاستەقینەیە (WAV)",
                        data=final_loop,
                        file_name="real_darbuka_loop.wav",
                        mime="audio/wav"
                    )
