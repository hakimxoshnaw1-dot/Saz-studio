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

st.set_page_config(
    page_title="ستۆدیۆی ساز و ئۆرگ | پرۆ",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# دیزاینی ستۆدیۆیی ڕەش و ئاڵتوونی + جووڵە + RTL
# ==========================================
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Vazirmatn', sans-serif !important;
    background: radial-gradient(circle at top right, #1b162c 0%, #0b0e17 55%, #070910 100%) !important;
    color: #f4f1ea !important;
}

/* ڕێکخستنی نووسینەکان لە ڕاستەوە بۆ چەپ بێ تێکدانی سلایدەر و ئۆدیۆ */
.rtl-box, h1, h2, h3, h4, p, label, .stMarkdown, .stAlert, .stCheckbox, .stRadio {
    direction: rtl !important;
    text-align: right !important;
}
.stSlider, audio, .stAudio {
    direction: ltr !important;
}

/* بانەری سەرەکی بە جووڵەی ئیکوالایزەر */
.hero-card {
    direction: rtl;
    background: linear-gradient(135deg, rgba(245, 176, 65, 0.16) 0%, rgba(138, 79, 255, 0.14) 50%, rgba(20, 26, 44, 0.92) 100%);
    border: 1px solid rgba(245, 176, 65, 0.45);
    border-radius: 22px;
    padding: 20px 18px;
    margin-bottom: 16px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45), 0 0 24px rgba(245, 176, 65, 0.12);
    text-align: center;
    position: relative;
    overflow: hidden;
}
.hero-title {
    font-size: 1.75rem;
    font-weight: 800;
    background: linear-gradient(90deg, #ffd27d, #f5b041, #ff9f43, #ffd27d);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: goldShine 4s linear infinite;
    margin: 6px 0 4px 0;
}
.hero-sub {
    color: #d7d2c8;
    font-size: 0.92rem;
    margin-bottom: 12px;
}

/* جووڵەی ئیکوالایزەری مۆسیقا */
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
    box-shadow: 0 0 8px rgba(245, 176, 65, 0.6);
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

/* جووڵەی نەرمی ئامێرەکان */
.inst-row {
    display: flex;
    justify-content: center;
    gap: 18px;
    margin-top: 8px;
    flex-wrap: wrap;
}
.inst-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(15, 20, 35, 0.78);
    border: 1px solid rgba(245, 176, 65, 0.35);
    padding: 6px 12px;
    border-radius: 14px;
    font-size: 0.85rem;
    color: #ffe3b3;
    animation: floatY 3.2s ease-in-out infinite;
}
.inst-badge:nth-child(2) { animation-delay: 0.6s; }
.inst-badge:nth-child(3) { animation-delay: 1.2s; }

@keyframes eqBounce {
    0%, 100% { transform: scaleY(0.35); opacity: 0.75; }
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

/* کارتی شووشەیی بۆ بەشەکان */
.studio-card {
    direction: rtl;
    text-align: right;
    background: rgba(22, 28, 46, 0.78);
    border: 1px solid rgba(245, 176, 65, 0.28);
    border-radius: 18px;
    padding: 16px;
    margin: 10px 0 14px 0;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.3);
}
.studio-card h4 {
    color: #ffd27d !important;
    margin-top: 0 !important;
    margin-bottom: 8px !important;
}

/* ڕێکخستنی تابەکان */
.stTabs [data-baseweb="tab-list"] {
    direction: rtl;
    gap: 8px;
    background: rgba(18, 23, 38, 0.85);
    padding: 8px;
    border-radius: 16px;
    border: 1px solid rgba(245, 176, 65, 0.22);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 12px !important;
    padding: 10px 14px !important;
    color: #cfc9bd !important;
    font-weight: 600 !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #d35400, #f5b041) !important;
    color: #0b0e17 !important;
    font-weight: 800 !important;
    box-shadow: 0 4px 14px rgba(245, 176, 65, 0.35);
}

/* دوگمە سەرەکییەکان */
.stButton > button {
    width: 100%;
    border-radius: 14px !important;
    font-weight: 700 !important;
    padding: 0.65rem 1rem !important;
    border: 1px solid rgba(245, 176, 65, 0.5) !important;
    background: linear-gradient(135deg, #c05600, #f5b041) !important;
    color: #0b0e17 !important;
    transition: transform 0.15s ease, box-shadow 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(245, 176, 65, 0.35) !important;
}

/* مێتریکی جوان */
[data-testid="stMetric"] {
    direction: rtl;
    background: rgba(25, 32, 52, 0.85);
    border: 1px solid rgba(245, 176, 65, 0.28);
    border-radius: 14px;
    padding: 12px 14px;
}
[data-testid="stMetricValue"] {
    color: #ffd27d !important;
}

/* پێوەری عەیاری ساز */
.tuner-gauge {
    direction: ltr;
    background: #101524;
    border: 1px solid rgba(245, 176, 65, 0.35);
    border-radius: 16px;
    padding: 16px;
    margin: 12px 0;
}
.tuner-track {
    position: relative;
    height: 18px;
    border-radius: 10px;
    background: linear-gradient(90deg, #3498db 0%, #2ecc71 45%, #2ecc71 55%, #e74c3c 100%);
    margin: 12px 0;
}
.tuner-center {
    position: absolute;
    left: 50%;
    top: -4px;
    width: 3px;
    height: 26px;
    background: #ffffff;
    transform: translateX(-50%);
}
.tuner-needle {
    position: absolute;
    top: -7px;
    width: 12px;
    height: 32px;
    border-radius: 6px;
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
    border: 1px solid rgba(245, 176, 65, 0.3);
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
    font-size: 0.72rem;
    font-weight: 700;
    border: 1px solid #222;
}
.key-white { background: #f3efe6; color: #111; }
.key-black { background: #1d2233; color: #eee; height: 66px; min-width: 30px; }
.key-active { background: linear-gradient(180deg, #ffd27d, #e67e22) !important; color: #0b0e17 !important; box-shadow: 0 0 12px rgba(245, 176, 65, 0.8); }
.key-koron { background: linear-gradient(180deg, #a29bfe, #6c5ce7) !important; color: #fff !important; box-shadow: 0 0 12px rgba(108, 92, 231, 0.85); }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# وێنەی SVGی ساز، ئۆرگ و دەربوکە (هەمیشە بێ کێشەی ئینتەرنێت دەکرێنەوە)
SVG_SAZ = '<svg width="26" height="26" viewBox="0 0 64 64" fill="none"><ellipse cx="22" cy="42" rx="14" ry="11" transform="rotate(-35 22 42)" fill="#D35400" stroke="#FFD27D" stroke-width="2.5"/><line x1="31" y1="33" x2="57" y2="7" stroke="#FFD27D" stroke-width="4" stroke-linecap="round"/><circle cx="20" cy="43" r="3" fill="#2C1305"/><line x1="12" y1="49" x2="55" y2="9" stroke="#FFF4D6" stroke-width="1"/></svg>'
SVG_ORG = '<svg width="26" height="26" viewBox="0 0 64 64" fill="none"><rect x="6" y="16" width="52" height="34" rx="5" fill="#1F2940" stroke="#FFD27D" stroke-width="2.5"/><rect x="11" y="25" width="7" height="20" rx="1.5" fill="#F8F4EC"/><rect x="20" y="25" width="7" height="20" rx="1.5" fill="#F8F4EC"/><rect x="29" y="25" width="7" height="20" rx="1.5" fill="#F8F4EC"/><rect x="38" y="25" width="7" height="20" rx="1.5" fill="#F8F4EC"/><rect x="47" y="25" width="7" height="20" rx="1.5" fill="#F8F4EC"/><rect x="16" y="25" width="5" height="11" fill="#0B0E17"/><rect x="25" y="25" width="5" height="11" fill="#0B0E17"/><rect x="43" y="25" width="5" height="11" fill="#0B0E17"/></svg>'
SVG_DARBUKA = '<svg width="26" height="26" viewBox="0 0 64 64" fill="none"><path d="M14 14 H50 L43 34 L47 52 H17 L21 34 Z" fill="#8E44AD" stroke="#FFD27D" stroke-width="2.5" stroke-linejoin="round"/><ellipse cx="32" cy="14" rx="18" ry="5" fill="#F8F4EC" stroke="#FFD27D" stroke-width="2"/><path d="M21 34 H43" stroke="#FFD27D" stroke-width="2"/></svg>'

# ==========================================
# داتا مۆسیقییەکان (نۆتەکان، عەیاری ساز، مەقامەکان، ڕیتمە شەرقییەکان)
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

# مەقامە کوردی و ڕۆژهەڵاتییەکان (پێوەری نیوەتۆن؛ .5 واتە چارەکە تۆن/کۆرۆن)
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

# ڕیتمە ڕەسەنە تورکی و کوردی و ڕۆژهەڵاتییەکان
# هەر هەنگاوێک لیستێکە لە (جۆری لێدان، هێزی لێدان 0.0-1.0)
# B=دەهۆڵی کوردی | D=دەمی دەربوکە | T=تەک | k=کا | S=سەک/شەقڵە | Z=زەنگوڵەی دەف/ڕیق
ORIENTAL_RHYTHMS = {
    "🇹🇷 وەحدە (Vahde — 4/4 تورکی و عەرەبی بەناوبانگ)": {
        "desc": "باوترین ڕیتمی گۆرانییە تورکی و کوردییەکان (عەرەبێسک و خۆماڵی).",
        "steps_per_beat": 4,
        "default_bpm": 88,
        "pattern": [
            [("D", 1.0), ("Z", 0.35)], [("k", 0.3)], [("k", 0.45), ("Z", 0.3)], [("T", 0.85)],
            [("k", 0.4)], [("T", 0.55), ("Z", 0.3)], [("S", 0.9)], [("k", 0.45)],
            [("D", 0.95), ("Z", 0.35)], [("k", 0.35)], [("D", 0.8), ("k", 0.3)], [("k", 0.45)],
            [("T", 0.9), ("Z", 0.4)], [("k", 0.45)], [("T", 0.75)], [("k", 0.55)],
        ],
    },
    "🇹🇷 چفتەتێلی (Çiftetelli — 4/4 تورکی و کوردی خۆش)": {
        "desc": "ڕیتمی بەناوبانگی چفتەتێلی بە دەمی جووت و سەکی تیژ بۆ ساز و سۆلۆ.",
        "steps_per_beat": 4,
        "default_bpm": 96,
        "pattern": [
            [("D", 1.0), ("Z", 0.4)], [("k", 0.3)], [("k", 0.45)], [("T", 0.9), ("Z", 0.35)],
            [("k", 0.35)], [("Z", 0.3)], [("T", 0.88)], [("k", 0.45)],
            [("D", 0.95), ("Z", 0.35)], [("k", 0.35)], [("D", 0.9)], [("k", 0.4)],
            [("S", 1.0), ("Z", 0.45)], [("k", 0.45)], [("T", 0.75)], [("k", 0.5)],
        ],
    },
    "🔥 هەڵپەڕکێ و چۆپی (2/4 کوردی بە دەهۆڵ و زەرب)": {
        "desc": "ڕیتمی پڕ جۆشی هەڵپەڕکێی کوردی بە تەپەی قووڵی دەهۆڵ و شەقڵەی خێرا.",
        "steps_per_beat": 4,
        "default_bpm": 116,
        "pattern": [
            [("B", 1.0), ("D", 0.75), ("Z", 0.4)], [("k", 0.4)], [("S", 0.95), ("T", 0.5)], [("T", 0.75)],
            [("B", 0.95), ("D", 0.65)], [("k", 0.45), ("Z", 0.35)], [("S", 0.95)], [("k", 0.5)],
            [("B", 1.0), ("D", 0.75), ("Z", 0.4)], [("T", 0.65)], [("S", 0.95)], [("k", 0.45)],
            [("B", 0.95)], [("B", 0.75), ("k", 0.4)], [("S", 1.0), ("Z", 0.45)], [("T", 0.8)],
        ],
    },
    "🏔️ گەریان (4/4 کوردی ڕەسەن)": {
        "desc": "ڕیتمی قورس و سەنگینی گەریانی کوردی بە دەهۆڵ و دەربوکە.",
        "steps_per_beat": 4,
        "default_bpm": 88,
        "pattern": [
            [("B", 1.0), ("D", 0.7), ("Z", 0.35)], [("k", 0.3)], [("T", 0.7)], [("k", 0.45)],
            [("S", 0.95), ("Z", 0.4)], [("k", 0.4)], [("T", 0.75)], [("k", 0.4)],
            [("B", 0.95), ("D", 0.65)], [("k", 0.35)], [("B", 0.85), ("D", 0.6)], [("k", 0.45)],
            [("S", 0.95), ("Z", 0.4)], [("T", 0.6)], [("k", 0.5)], [("T", 0.75)],
        ],
    },
    "💃 6/8 سێپێ و شەشخانە (6/8 کوردی زۆر خۆش)": {
        "desc": "بۆ گۆرانییە شادەکانی 6/8، سێپێ و هەڵپەڕکێی 6/8.",
        "steps_per_beat": 2,
        "default_bpm": 138,
        "pattern": [
            [("B", 0.85), ("D", 0.95), ("Z", 0.4)], [("k", 0.35)],
            [("T", 0.8)], [("k", 0.45)],
            [("S", 0.95), ("Z", 0.35)], [("k", 0.4)],
            [("D", 0.95), ("B", 0.6)], [("k", 0.4)],
            [("T", 0.85)], [("k", 0.5)],
            [("S", 0.95), ("Z", 0.4)], [("T", 0.7)],
        ],
    },
    "🥁 مەقسوم و بەلەدی (4/4 ڕۆژهەڵاتی کلاسیک)": {
        "desc": "ڕیتمی سەرەکی گۆرانی عەرەبی و ڕۆژهەڵاتی (دەم تەک . تەک دەم . تەک).",
        "steps_per_beat": 4,
        "default_bpm": 104,
        "pattern": [
            [("D", 1.0), ("Z", 0.4)], [("k", 0.3)], [("T", 0.9)], [("k", 0.4)],
            [("Z", 0.35)], [("k", 0.4)], [("T", 0.9)], [("k", 0.45)],
            [("D", 0.98), ("Z", 0.4)], [("k", 0.35)], [("Z", 0.35)], [("k", 0.4)],
            [("S", 0.95), ("Z", 0.4)], [("k", 0.45)], [("T", 0.75)], [("k", 0.5)],
        ],
    },
    "🎶 9/8 ئاکساک و ڕۆمان (9/8 تورکی و کوردی 2+2+2+3)": {
        "desc": "ڕیتمی ٩/٨ی تورکی و کوردی بە شێوازی ٢+٢+٢+٣.",
        "steps_per_beat": 2,
        "default_bpm": 134,
        "pattern": [
            [("D", 1.0), ("Z", 0.35)], [("k", 0.35)],
            [("T", 0.85)], [("k", 0.4)],
            [("D", 0.95)], [("k", 0.35)],
            [("S", 0.9), ("Z", 0.35)], [("k", 0.4)],
            [("D", 0.95)], [("k", 0.4)],
            [("T", 0.85)], [("k", 0.4)],
            [("S", 0.95), ("Z", 0.45)], [("k", 0.45)],
            [("T", 0.85)], [("k", 0.45)],
            [("T", 0.8)], [("k", 0.5)],
        ],
    },
    "🦅 7/8 هەورامی و باکوور (7/8 — 2+2+3)": {
        "desc": "ڕیتمی تایبەتی ناوچەی هەورامان و باکووری کوردستان و قەرەدەنیز.",
        "steps_per_beat": 2,
        "default_bpm": 128,
        "pattern": [
            [("B", 0.9), ("D", 0.9), ("Z", 0.35)], [("k", 0.4)],
            [("T", 0.85)], [("k", 0.4)],
            [("D", 0.95)], [("k", 0.4)],
            [("S", 0.95), ("Z", 0.4)], [("k", 0.4)],
            [("B", 0.85), ("D", 0.9)], [("k", 0.4)],
            [("T", 0.85)], [("k", 0.45)],
            [("S", 0.95), ("Z", 0.4)], [("T", 0.7)],
        ],
    },
}


# ==========================================
# فەنکشنە دەنگییەکان
# ==========================================

def convert_media_to_wav(input_path: Path, output_wav: Path):
    """دەرهێنانی دەنگی ساف لە هەر فایلێکی ڤیدیۆ (MP4/MOV) یان دەنگی."""
    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
        str(output_wav)
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def generate_saz_pluck(freq: float, duration: float = 2.6, sr: int = 44100) -> np.ndarray:
    """دروستکردنی دەنگێکی گەرم و نزیک لە ژێی ساز (پێوەندیی هارمۆنیکی)."""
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
    """لێدانی پلەکانی مەقامەکە بە سەرکەوتن و دابەزین."""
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


def apply_smooth_edges(audio_stereo: np.ndarray, sr: int, fade_ms: int = 20) -> np.ndarray:
    fade_len = min(int(sr * fade_ms / 1000), audio_stereo.shape[1] // 4)
    if fade_len > 0:
        fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        audio_stereo[:, :fade_len] *= fade_in
        audio_stereo[:, -fade_len:] *= fade_out
    return audio_stereo


def synth_oriental_kit(sr: int = 44100):
    """سێتی پرۆفیشناڵی دەنگی دەربوکە، دەهۆڵی کوردی و زەنگوڵەی دەف."""
    rng = np.random.default_rng(77)

    # B: دەهۆڵی کوردی (Davul / Dohol) - تەپەی قووڵ و پڕ هەست
    t_b = np.linspace(0, 0.34, int(sr * 0.34), endpoint=False)
    f_b = 54.0 + 75.0 * np.exp(-28.0 * t_b)
    ph_b = 2 * np.pi * np.cumsum(f_b) / sr
    beater = rng.standard_normal(len(t_b)) * np.exp(-140.0 * t_b) * 0.25
    dohol = np.tanh(1.5 * (0.95 * np.sin(ph_b) + 0.32 * np.sin(1.5 * ph_b) + beater)) * np.exp(-8.5 * t_b)

    # D: دەمی دەربوکە (Darbuka Düm) - گەرم و خڕ
    t_d = np.linspace(0, 0.26, int(sr * 0.26), endpoint=False)
    f_d = 82.0 + 110.0 * np.exp(-42.0 * t_d)
    ph_d = 2 * np.pi * np.cumsum(f_d) / sr
    dum = np.tanh(1.3 * (0.90 * np.sin(ph_d) + 0.30 * np.sin(2.0 * ph_d) + 0.12 * np.sin(2.9 * ph_d))) * np.exp(-12.5 * t_d)

    # T: تەکی دەربوکە (Darbuka Tek) - لێواری تیژ و شەرقی
    t_t = np.linspace(0, 0.12, int(sr * 0.12), endpoint=False)
    n_t = np.diff(rng.standard_normal(len(t_t) + 1))
    tek = (
        0.48 * np.sin(2 * np.pi * 1180 * t_t)
        + 0.32 * np.sin(2 * np.pi * 1940 * t_t)
        + 0.20 * np.sin(2 * np.pi * 2890 * t_t)
        + 0.32 * n_t * np.exp(-90.0 * t_t)
    ) * np.exp(-38.0 * t_t)

    # k: کای دەستی چەپ (Ka) - سووک و خێرا
    t_k = np.linspace(0, 0.08, int(sr * 0.08), endpoint=False)
    n_k = np.diff(rng.standard_normal(len(t_k) + 1))
    ka = (
        0.38 * np.sin(2 * np.pi * 1450 * t_k)
        + 0.24 * np.sin(2 * np.pi * 2420 * t_k)
        + 0.25 * n_k * np.exp(-110.0 * t_k)
    ) * np.exp(-58.0 * t_k)

    # S: سەک / شەقڵە (Darbuka Slap) - پێویست بۆ وەحدە، چفتەتێلی و هەڵپەڕکێ
    t_s = np.linspace(0, 0.095, int(sr * 0.095), endpoint=False)
    n_s = np.diff(rng.standard_normal(len(t_s) + 1))
    pop = np.sin(2 * np.pi * (420 + 680 * np.exp(-95 * t_s)) * t_s)
    slap = np.tanh(1.6 * (0.55 * n_s * np.exp(-52.0 * t_s) + 0.55 * pop * np.exp(-62.0 * t_s) + 0.22 * np.sin(2 * np.pi * 2150 * t_s) * np.exp(-70.0 * t_s)))

    # Z: زەنگوڵەی دەف و ڕیق (Riqq / Zil shimmer)
    t_z = np.linspace(0, 0.11, int(sr * 0.11), endpoint=False)
    n_z = np.diff(np.diff(rng.standard_normal(len(t_z) + 2)))
    zil = (
        0.18 * np.sin(2 * np.pi * 5620 * t_z)
        + 0.16 * np.sin(2 * np.pi * 7180 * t_z)
        + 0.14 * np.sin(2 * np.pi * 8940 * t_z)
        + 0.12 * n_z
    ) * np.exp(-34.0 * t_z)

    return {"B": dohol, "D": dum, "T": tek, "k": ka, "S": slap, "Z": zil}


def generate_oriental_loop(
    rhythm_name: str,
    bpm: int,
    bars: int = 4,
    bass_level: float = 1.0,
    darbuka_level: float = 1.0,
    zil_level: float = 0.7,
    add_drone: bool = False,
    drone_note: str = "D",
    drone_vol: float = 0.22,
    sr: int = 44100
) -> bytes:
    info = ORIENTAL_RHYTHMS[rhythm_name]
    pattern = info["pattern"]
    steps_per_beat = info["steps_per_beat"]

    step_dur = (60.0 / bpm) / steps_per_beat
    total_steps = len(pattern) * bars
    total_samples = int(round(total_steps * step_dur * sr))
    track = np.zeros(total_samples, dtype=np.float32)

    kit = synth_oriental_kit(sr)

    for step_idx in range(total_steps):
        hits = pattern[step_idx % len(pattern)]
        start = int(round(step_idx * step_dur * sr))
        for symbol, vel in hits:
            if symbol not in kit:
                continue
            if symbol in ("B", "D"):
                gain = vel * bass_level
            elif symbol == "Z":
                gain = vel * zil_level
            else:
                gain = vel * darbuka_level

            if gain <= 0.001:
                continue
            hit = kit[symbol] * gain
            end = min(start + len(hit), total_samples)
            track[start:end] += hit[: end - start]

    if add_drone:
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
        track += drone.astype(np.float32)

    # کەمێک گەرمکردنی دەنگی گشتی بۆ ئەوەی پڕ و ستۆدیۆیی بێت
    track = np.tanh(track * 1.15)
    peak = np.max(np.abs(track)) + 1e-9
    track = (track / peak * 0.92).astype(np.float32)
    return wav_bytes(track, sr)


def render_org_keyboard(active_indices: set, koron_indices: set) -> str:
    """دروستکردنی وێنەی کیبۆردی ١ ئۆکتاڤی ئۆرگ بە ڕەنگکردنی نۆتە و کۆرۆنەکان."""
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
            f'<div class="org-key {base_cls}{extra}">{badge}<div>{NOTE_SHORT_KU[n]}</div><div style="font-size:0.62rem;opacity:0.8;">{n}</div></div>'
        )
    html.append("</div>")
    return "".join(html)


# ==========================================
# سەرپەڕەی جووڵاوی بەرنامەکە
# ==========================================
st.markdown(f"""
<div class="hero-card">
    <div class="eq-wrap">
        <div class="eq-bar"></div><div class="eq-bar"></div><div class="eq-bar"></div>
        <div class="eq-bar"></div><div class="eq-bar"></div><div class="eq-bar"></div>
        <div class="eq-bar"></div><div class="eq-bar"></div><div class="eq-bar"></div>
    </div>
    <div class="hero-title">ستۆدیۆی پرۆفیشناڵی ساز و ئۆرگ</div>
    <div class="hero-sub">لادانی دەنگی گۆرانیبێژ لە ڤیدیۆ و دەنگ • عەیاری ساز • مەقامی کوردی • ڕیتمی ڕەسەنی شەرقی</div>
    <div class="inst-row">
        <span class="inst-badge">{SVG_SAZ} <span>سازی کوردی</span></span>
        <span class="inst-badge">{SVG_ORG} <span>ئۆرگ و کۆرۆن</span></span>
        <span class="inst-badge">{SVG_DARBUKA} <span>ڕیتمی شەرقی</span></span>
    </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "🎬 لادانی دەنگ (ڤیدیۆ و MP3)",
    "🎸 عەیاری ساز (Tuner)",
    "🎹 نۆتە، کۆرۆن و مەقام",
    "🥁 ڕیتمی شەرقی، تورکی و کوردی"
])

# ==========================================
# تابی ١: لادانی دەنگ لە ڤیدیۆ (ستۆدیۆی مۆبایل) و دەنگ
# ==========================================
with tab1:
    st.markdown("""
    <div class="studio-card">
        <h4>🎬 لادانی دەنگی گۆرانیبێژ لە ڤیدیۆ و گۆرانی (زیرەکی دەستکرد)</h4>
        لەسەر ئایفۆن دەست بنێ بە <b>Browse files</b> ← پاشان <b>Photo Library</b> هەڵبژێرە بۆ ئەوەی ڕاستەوخۆ ڤیدیۆ لە ستۆدیۆکەتەوە باربکەیت (یان فایلی MP3 / WAV).
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "ڤیدیۆ یان گۆرانییەکەت هەڵبژێرە (MP4, MOV, MP3, WAV, M4A):",
        type=["mp4", "mov", "m4v", "mkv", "webm", "mp3", "wav", "m4a", "aac", "ogg"]
    )

    sep_mode = st.radio(
        "شێوازی جیاکردنەوە:",
        [
            "⚡ خێرا و گونجاو بۆ مۆبایل (دەنگی گۆرانیبێژ لەگەڵ مۆسیقای ساف جیا دەکاتەوە)",
            "🎛️ پرۆفیشناڵ ٤ تراک (گۆرانیبێژ، تەپڵ، بەیس، ئامێرەکان — کاتی زیاتری دەوێت)"
        ]
    )
    is_fast_mode = sep_mode.startswith("⚡")

    if uploaded is not None:
        if st.button("🚀 دەرهێنانی مۆسیقا و لادانی دەنگی گۆرانیبێژ", key="btn_sep"):
            with st.spinner("هەنگاوی ١/٢: دەرهێنانی دەنگ لە فایلەکە و شیکردنەوەی خێرایی و تۆن..."):
                work_dir = tempfile.mkdtemp()
                ext = Path(uploaded.name).suffix.lower() or ".mp4"
                raw_path = Path(work_dir) / f"raw_media{ext}"
                raw_path.write_bytes(uploaded.read())

                wav_path = Path(work_dir) / "input_song.wav"
                conv = convert_media_to_wav(raw_path, wav_path)
                if conv.returncode != 0 or not wav_path.exists():
                    st.error("نەتوانرا دەنگ لەم فایلە دەربهێنرێت. دڵنیابە فایلەکە تێک نەچووە.")
                    st.code(conv.stderr[-600:])
                    st.stop()

                bpm, key = estimate_bpm_and_key(str(wav_path))

            with st.spinner("هەنگاوی ٢/٢: زیرەکی دەستکرد (Demucs) خەریکی لادانی دەنگی گۆرانیبێژە... (١ بۆ ٣ خولەک بوەستە)"):
                out_dir = Path(work_dir) / "separated"
                cmd = [sys.executable, "-m", "demucs", "-n", "htdemucs"]
                if is_fast_mode:
                    cmd.append("--two-stems=vocals")
                cmd.extend(["-o", str(out_dir), str(wav_path)])

                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode != 0:
                    st.error("کێشەیەک ڕوویدا لە کاتی جیاکردنەوەدا (ئەگەر ڤیدیۆکە زۆر درێژە، کورتتری بکەرەوە یان دۆخی خێرا هەڵبژێرە).")
                    st.code(result.stderr[-700:])
                else:
                    stem_folder = out_dir / "htdemucs" / "input_song"
                    st.session_state["stems_dir"] = str(stem_folder)
                    st.session_state["sep_fast"] = is_fast_mode
                    st.session_state["song_info"] = (bpm, key)
                    info_wav = sf.info(str(stem_folder / "vocals.wav"))
                    st.session_state["song_duration"] = float(info_wav.duration)
                    st.success("✅ بە سەرکەوتوویی دەنگی گۆرانیبێژ و مۆسیقاکە جیاکرانەوە!")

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

        enable_ab = st.checkbox("🔁 بڕین و دووبارەکردنەوەی بەشێکی گۆرانییەکە (A-B Loop) بۆ فێربوونی سۆلۆ")
        ab_range = (0.0, min(15.0, duration_sec))
        if enable_ab:
            ab_range = st.slider(
                "چرکەی دەستپێک و کۆتایی:",
                min_value=0.0,
                max_value=max(1.0, round(duration_sec, 1)),
                value=(0.0, min(15.0, round(duration_sec, 1))),
                step=0.5
            )

        if st.button("🎧 ئامادەکردنی مۆسیقاکە بەم ڕێکخستنانە", key="btn_mix"):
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
                    mix = apply_smooth_edges(mix, sr, fade_ms=20)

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
# تابی ٢: عەیاری ساز (Tuner) بە ڕوونکردنەوە و پێوەری جووڵاو
# ==========================================
with tab2:
    st.markdown("""
    <div class="studio-card">
        <h4>🎸 چۆن سازەکەت بە دروستی عەیار دەکەیت؟</h4>
        ١. سەرەتا جۆری عەیاری سازەکەت هەڵبژێرە (ئەگەر سازەکەت تۆزێک بەرزتر یان نزمتر عەیار دەکەیت، سلایدەری <b>تۆنی گشتی</b> بجووڵێنە).<br>
        ٢. دەتوانیت سەرەتا <b>بە گوێ</b> گوێ لە دەنگی ڕاستی هەر ژێیەک بگریت.<br>
        ٣. پاشان لە خوارەوە <b>بە مایکرۆفۆن</b> ژێیەکە لێبدە؛ پێوەرە ڕەنگاوڕەنگەکە ڕێک پێت دەڵێت <b>توندتری بکەیت</b> یان <b>شلتری بکەیت</b> تا نیشانەکە دێتە ناو ناوەڕاستە سەوزەکە.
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

    st.markdown("### 🔊 هەنگاوی ١: گوێگرتن لە دەنگی ڕاستی ژێیەکان")
    cols = st.columns(3)
    for idx, (title, adj_label, freq, desc) in enumerate(adjusted_strings):
        with cols[idx]:
            st.markdown(f"""
            <div class="studio-card" style="padding:12px;">
                <h4>{title}</h4>
                <div style="font-size:1.1rem;font-weight:800;color:#fff;">{adj_label}</div>
                <div style="font-size:0.82rem;color:#ffd27d;margin-bottom:6px;">{freq} Hz</div>
                <div style="font-size:0.78rem;color:#c9c4b8;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)
            st.audio(wav_bytes(generate_saz_pluck(freq, duration=3.5)), format="audio/wav")

    st.markdown("### 🎙️ هەنگاوی ٢: عەیارکردنی ورد بە مایکرۆفۆنی مۆبایل")
    string_options = [f"{s[0]} — {s[1]} ({s[2]} Hz)" for s in adjusted_strings]
    selected_idx = st.selectbox("کام ژێیە ئێستا لێدەدەیت؟", range(len(string_options)), format_func=lambda i: string_options[i])
    target_title, target_label, target_hz, _ = adjusted_strings[selected_idx]

    recorded = st.audio_input("مایکرۆفۆنەکە دابگرە، ٢ چرکە تەنها ئەو ژێیە بە تەنیا و بە هێمنی لێبدە:")
    if recorded is not None:
        detected = detect_pitch_hz(recorded.read())
        if detected is None:
            st.warning("⚠️ دەنگەکە زۆر کز بوو یان ژاوەژاو هەبوو؛ مۆبایلەکە نزیکتر بکەرەوە لە کاسەی سازەکە و دووبارە لێی بدە.")
        else:
            cents = 1200 * np.log2(detected / target_hz)
            clamped_cents = max(-50.0, min(50.0, cents))
            needle_pct = 50.0 + (clamped_cents / 50.0) * 46.0
            heard_note = hz_to_note_label(detected)

            st.markdown(f"""
            <div class="tuner-gauge">
                <div style="display:flex;justify-content:space-between;font-size:0.82rem;color:#d7d2c8;">
                    <span>⬅️ شلە (توندتر بکە)</span>
                    <span style="color:#2ecc71;font-weight:800;">🎯 ڕێکە ({target_label})</span>
                    <span>توندە (شلتر بکە) ➡️</span>
                </div>
                <div class="tuner-track">
                    <div class="tuner-center"></div>
                    <div class="tuner-needle" style="left:{needle_pct:.1f}%;"></div>
                </div>
                <div style="text-align:center;font-size:0.9rem;color:#ffd27d;direction:rtl;">
                    دەنگی بیستراو: <b>{heard_note}</b> ({detected:.1f} Hz) | جیاوازی: <b>{cents:+.1f} سێنت</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if abs(cents) <= 8:
                st.success("✅ زۆر نایابە! عەیاری ئەم ژێیە ١٠٠٪ ڕێکە و تەواوە.")
            elif cents < -8:
                strength = "زۆر" if cents < -35 else "کەمێک"
                st.info(f"⬆️ دەنگەکە نزمە — کلیلەکەی ئەم ژێیە **{strength} توندتر** بکە و دووبارە تاقیبکەرەوە.")
            else:
                strength = "زۆر" if cents > 35 else "کەمێک"
                st.warning(f"⬇️ دەنگەکە بەرزە — کلیلەکەی ئەم ژێیە **{strength} شلتر** بکە و دووبارە تاقیبکەرەوە.")

# ==========================================
# تابی ٣: نۆتە، چارەکە تۆن و ڕێبەری مەقامە کوردییەکان
# ==========================================
with tab3:
    st.markdown("""
    <div class="studio-card">
        <h4>🎹 ڕێبەری مەقامە کوردییەکان و سکاڵی ئۆرگ (Scale Tune / کۆرۆن)</h4>
        هەر مەقامێک و هەر تۆنێک هەڵبژێریت، لێرە ڕێک پێت دەڵێت کام پەردانەی ئۆرگ (وەک کۆرگ PA) بکەیتە <b>-50 (کۆرۆن)</b>، لەسەر کیبۆردەکە بە ڕەنگی مۆر نیشانی دەدات و دەتوانیت گوێ لە پلەکانی مەقامەکە بگریت.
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
        is_quarter = (pos % 1) != 0
        if is_quarter:
            # بۆ نموونە 3.5 واتە نۆتەی 4 (E) بە کۆرۆن (-50 cents)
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
        <div style="margin-top:6px;color:#a29bfe;"><b>🎛️ ڕێکخستنی سکاڵی ئۆرگ (Scale Tune):</b> {koron_msg}</div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("▶️ گوێگرتن لە پلەکانی ئەم مەقامە (سەرکەوتن و دابەزین)", key="btn_maqam"):
        st.audio(generate_maqam_audio(root_choice, mq_data["intervals"], octave=4), format="audio/wav")

    st.markdown("---")
    st.markdown("### 🎵 تاقیکردنەوەی یەک نۆتە و چارەکە تۆنی ورد (بۆ عەیاری پەردەکانی ساز)")
    n1, n2, n3 = st.columns(3)
    single_note = n1.selectbox("نۆتە:", NOTES, index=4, format_func=lambda n: NOTE_KURDISH[n], key="sn_note")
    single_oct = n2.slider("ئۆکتاڤ (بەرزی و نزمی):", 2, 5, 4, key="sn_oct")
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
# تابی ٤: لووپی ڕیتمە ڕەسەنە شەرقی، تورکی و کوردییەکان
# ==========================================
with tab4:
    st.markdown("""
    <div class="studio-card">
        <h4>🥁 ئامێری ڕیتمی شەرقی، تورکی و کوردی (دەربوکە، دەهۆڵ، زەنگوڵە و دەم)</h4>
        ڕیتمەکە و خێراییەکەی هەڵبژێرە، دەنگی دەهۆڵ و دەربوکەکە بە دڵی خۆت ڕێک بخە و سازەکەت یان ئۆرگەکەت لەگەڵدا بژەنە — لووپەکە بێ پچڕان بەردەوام دووبارە دەبێتەوە.
    </div>
    """, unsafe_allow_html=True)

    selected_rhythm = st.selectbox("ڕیتمە شەرقی و کوردییەکە هەڵبژێرە:", list(ORIENTAL_RHYTHMS.keys()))
    r_info = ORIENTAL_RHYTHMS[selected_rhythm]
    st.caption(f"ℹ️ {r_info['desc']}")

    loop_bpm = st.slider("خێرایی ڕیتم (BPM):", 60, 185, r_info["default_bpm"], key=f"bpm_{selected_rhythm}")

    st.markdown("**🎚️ کۆنترۆڵی دەنگی ئامێرەکانی ڕیتم:**")
    m1, m2, m3 = st.columns(3)
    bass_lvl = m1.slider("دەهۆڵ و دەمی قووڵ", 0.0, 1.5, 1.1, 0.05)
    darbuka_lvl = m2.slider("تەک و شەقڵەی دەربوکە", 0.0, 1.5, 1.0, 0.05)
    zil_lvl = m3.slider("زەنگوڵەی دەف و ڕیق", 0.0, 1.3, 0.65, 0.05)

    st.markdown("**🎻 ئاوازی دەم لە پاشبنەما (Drone — بۆ تەقسیم و گۆرانی):**")
    d1, d2, d3 = st.columns(3)
    use_drone = d1.checkbox("چالاککردنی دەم (Drone)", value=True)
    drone_key = d2.selectbox("قەراری سازەکەت:", NOTES, index=2, format_func=lambda n: NOTE_KURDISH[n])
    drone_vol = d3.slider("بەرزی دەنگی دەم:", 0.05, 0.45, 0.20, 0.05)

    if st.button("▶️ دروستکردن و لێدانی لووپە شەرقییەکە", key="btn_loop"):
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
        st.success(f"🔥 لووپی **{selected_rhythm}** بە خێرایی **{loop_bpm} BPM** ئامادەیە (بەردەوام دووبارە دەبێتەوە).")
        st.audio(loop_wav, format="audio/wav", loop=True)
        st.download_button(
            label="⬇️ داگرتنی ئەم ڕیتمە (WAV)",
            data=loop_wav,
            file_name=f"oriental_loop_{loop_bpm}bpm_{drone_key}.wav",
            mime="audio/wav"
        )
