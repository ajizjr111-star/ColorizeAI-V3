import os
import sys
import hashlib
from io import BytesIO

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps
from huggingface_hub import hf_hub_download
from streamlit_image_comparison import image_comparison

# ============================================================
# COLORIZEAI V3 — CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ColorizeAI V3",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

V3_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

from ddcolor import DDColor
from ddcolor.pipeline import ColorizationPipeline

MODEL_REPO = "theajiz/colorizeai-v3-ddcolor-artistic"
MODEL_REVISION = "7f9132e190349865d231342fad44cdb325d65d40"
MODEL_FILENAME = "colorizeai_v3_artistic.pth"


# ============================================================
# MODEL LOADER — DDColor ARTISTIC (UNCHANGED ARCHITECTURE)
# ============================================================

@st.cache_resource(show_spinner=False)
def load_colorization_model():
    local_model_path = os.path.join(V3_DIR, "model", MODEL_FILENAME)

    if os.path.exists(local_model_path):
        model_path = local_model_path
    else:
        model_path = hf_hub_download(
            repo_id=MODEL_REPO,
            filename=MODEL_FILENAME,
            revision=MODEL_REVISION,
        )

    # Streamlit Community Cloud uses CPU. Kaggle can use CUDA.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DDColor(
        encoder_name="convnext-l",
        decoder_name="MultiScaleColorDecoder",
        input_size=[512, 512],
        num_input_channels=3,
        num_output_channels=2,
        last_norm="Spectral",
        do_normalize=False,
        num_queries=100,
        num_scales=3,
        dec_layers=9,
    )

    weights = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(weights, strict=True)
    model = model.to(device)
    model.eval()

    return ColorizationPipeline(
        model,
        input_size=512,
        device=device,
    )


# ============================================================
# SHARED UI HELPERS
# ============================================================

def inject_global_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'DM Sans', sans-serif;
        }
        .block-container {
            max-width: 1180px;
            padding-top: 1.4rem;
            padding-bottom: 4rem;
        }
        /* Remove Streamlit's dark top header/toolbar strip. */
        header[data-testid="stHeader"] {
            display: none !important;
            height: 0 !important;
            min-height: 0 !important;
        }
        div[data-testid="stToolbar"],
        div[data-testid="stDecoration"],
        #MainMenu,
        footer {
            display: none !important;
            height: 0 !important;
        }
        /* Remove the blank space normally reserved for the hidden header. */
        .stAppViewContainer > .main {
            padding-top: 0 !important;
        }
        .stAppViewContainer .main .block-container {
            padding-top: 1.4rem !important;
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 12px;
            min-height: 44px;
            font-weight: 700;
            transition: all .2s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            transform: translateY(-2px);
        }
        div[data-testid="stFileUploader"] {
            border-radius: 18px;
            padding: 14px;
        }
        div[data-testid="stImage"] img {
            border-radius: 16px;
        }
        div[data-testid="stAlert"] { border-radius: 14px; }
        .brand {
            font-family: 'Playfair Display', serif;
            font-size: 25px;
            font-weight: 700;
            letter-spacing: -.5px;
        }
        .eyebrow {
            font-size: 12px;
            font-weight: 800;
            letter-spacing: 3px;
        }
        .hero-title {
            font-family: 'Playfair Display', serif;
            font-size: clamp(42px, 7vw, 76px);
            line-height: 1.08;
            font-weight: 700;
            letter-spacing: -2px;
        }
        .hero-copy {
            font-size: 17px;
            line-height: 1.8;
            max-width: 700px;
            margin: 0 auto;
        }
        .feature-card {
            border-radius: 18px;
            padding: 23px;
            min-height: 180px;
            height: 100%;
        }
        .feature-card h3 {
            margin-top: 12px;
            font-size: 20px;
        }
        .feature-card p {
            line-height: 1.7;
            font-size: 14px;
        }
        .soft-divider {
            margin: 38px 0;
            border: 0;
            border-top: 1px solid rgba(150,130,190,.25);
        }

        /* Consistent motion and depth across Home, Studio and About. */
        .stApp .block-container {
            animation: pageReveal .7s ease both;
        }
        @keyframes pageReveal {
            from { opacity: 0; transform: translateY(12px); }
            to   { opacity: 1; transform: translateY(0); }
        }
        .brand {
            text-shadow: 0 0 22px rgba(220,225,232,.18);
            animation: brandGlow 4s ease-in-out infinite;
        }
        @keyframes brandGlow {
            0%, 100% { text-shadow: 0 0 12px rgba(220,225,232,.14); }
            50%      { text-shadow: 0 0 25px rgba(245,247,250,.32); }
        }
        .hero-title {
            animation: heroRise 1s cubic-bezier(.2,.75,.25,1) both,
                       titleShimmer 7s ease-in-out 1s infinite;
            background-size: 200% auto;
        }
        @keyframes heroRise {
            from { opacity: 0; transform: translateY(24px) scale(.985); }
            to   { opacity: 1; transform: translateY(0) scale(1); }
        }
        @keyframes titleShimmer {
            0%, 100% { background-position: 0% center; }
            50%      { background-position: 100% center; }
        }
        .feature-card {
            transform-style: preserve-3d;
            transition: transform .35s ease, box-shadow .35s ease,
                        border-color .35s ease;
            box-shadow: 0 12px 32px rgba(34,20,70,.08);
            animation: cardEnter .75s ease both;
        }
        .feature-card:hover {
            transform: perspective(900px) rotateX(3deg) rotateY(-3deg)
                       translateY(-7px);
            box-shadow: 0 22px 45px rgba(75,48,130,.18);
        }
        @keyframes cardEnter {
            from { opacity: 0; transform: translateY(16px); }
            to   { opacity: 1; transform: translateY(0); }
        }
        .stButton > button, .stDownloadButton > button {
            transition: transform .25s ease, box-shadow .25s ease,
                        filter .25s ease !important;
            box-shadow: 0 7px 20px rgba(91,61,160,.16);
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            transform: translateY(-3px) scale(1.01) !important;
            box-shadow: 0 12px 26px rgba(91,61,160,.28);
            filter: brightness(1.06);
        }
        div[data-testid="stImage"] img {
            transition: transform .35s ease, box-shadow .35s ease;
        }
        div[data-testid="stImage"] img:hover {
            transform: translateY(-2px);
            box-shadow: 0 15px 34px rgba(49,31,91,.14);
        }

        /* CSS-only 3D prism: no new package, model, or external service. */
        .prism-stage {
            height: 180px;
            width: 100%;
            display: flex;
            align-items: center;
            justify-content: center;
            perspective: 850px;
            margin: -2px auto 8px;
            overflow: visible;
        }
        .prism {
            position: relative;
            width: 82px;
            height: 82px;
            transform-style: preserve-3d;
            animation: prismRotate 13s linear infinite;
        }
        .prism-face {
            position: absolute;
            inset: 0;
            border: 1px solid rgba(255,255,255,.72);
            background: linear-gradient(135deg,
                rgba(220,224,230,.72), rgba(95,101,110,.45));
            box-shadow: inset 0 0 24px rgba(255,255,255,.22),
                        0 0 24px rgba(225,230,238,.12);
            backdrop-filter: blur(5px);
        }
        .prism-face.front  { transform: translateZ(41px); }
        .prism-face.back   { transform: rotateY(180deg) translateZ(41px); }
        .prism-face.right  { transform: rotateY(90deg) translateZ(41px); }
        .prism-face.left   { transform: rotateY(-90deg) translateZ(41px); }
        .prism-face.top    { transform: rotateX(90deg) translateZ(41px); }
        .prism-face.bottom { transform: rotateX(-90deg) translateZ(41px); }
        @keyframes prismRotate {
            0%   { transform: rotateX(-22deg) rotateY(0deg) rotateZ(0deg); }
            50%  { transform: rotateX(22deg) rotateY(180deg) rotateZ(12deg); }
            100% { transform: rotateX(-22deg) rotateY(360deg) rotateZ(0deg); }
        }
        .prism-caption {
            color: #C8CBD1;
            font-size: 10px;
            font-weight: 800;
            letter-spacing: 3px;
            text-align: center;
            margin-top: -2px;
        }

        /* CINEMATIC MONOCHROME 3D PARTICLE UNIVERSE — all pages */
        .particle-universe {
            position: fixed;
            inset: 0;
            z-index: 0;
            overflow: hidden;
            pointer-events: none;
            perspective: 1000px;
            background:
                radial-gradient(ellipse at 50% 46%, rgba(205,210,218,.075), transparent 48%),
                radial-gradient(ellipse at 8% 80%, rgba(220,222,226,.065), transparent 32%),
                radial-gradient(ellipse at 92% 20%, rgba(220,222,226,.05), transparent 28%);
        }
        .particle-layer {
            position: absolute;
            inset: -18%;
            transform-style: preserve-3d;
            will-change: transform;
        }
        .particle-layer::before,
        .particle-layer::after {
            content: "";
            position: absolute;
            top: 50%;
            left: 50%;
            width: 3px;
            height: 3px;
            border-radius: 50%;
            background: rgba(245,245,248,.8);
            box-shadow:
                -44vw -22vh 0 0 rgba(255,255,255,.42),
                -38vw 12vh 1px 0 rgba(230,230,235,.32),
                -32vw -39vh 0 0 rgba(255,255,255,.55),
                -27vw 28vh 1px 0 rgba(220,220,225,.34),
                -22vw -8vh 0 0 rgba(255,255,255,.42),
                -18vw 42vh 1px 0 rgba(230,230,235,.30),
                -13vw -31vh 0 0 rgba(255,255,255,.55),
                -8vw 18vh 1px 0 rgba(220,220,225,.34),
                -3vw -44vh 0 0 rgba(255,255,255,.40),
                4vw 35vh 1px 0 rgba(235,235,240,.34),
                9vw -18vh 0 0 rgba(255,255,255,.52),
                14vw 7vh 1px 0 rgba(220,220,225,.30),
                20vw -35vh 0 0 rgba(255,255,255,.46),
                25vw 26vh 1px 0 rgba(230,230,235,.38),
                31vw -4vh 0 0 rgba(255,255,255,.52),
                37vw 39vh 1px 0 rgba(220,220,225,.32),
                43vw -27vh 0 0 rgba(255,255,255,.48),
                47vw 10vh 1px 0 rgba(230,230,235,.34),
                -47vw 43vh 0 0 rgba(255,255,255,.34),
                -40vw -45vh 1px 0 rgba(220,220,225,.38),
                -34vw 2vh 0 0 rgba(255,255,255,.46),
                -29vw -18vh 1px 0 rgba(230,230,235,.30),
                -24vw 45vh 0 0 rgba(255,255,255,.45),
                -19vw -48vh 1px 0 rgba(220,220,225,.32),
                -14vw 9vh 0 0 rgba(255,255,255,.48),
                -9vw -27vh 1px 0 rgba(230,230,235,.34),
                -4vw 47vh 0 0 rgba(255,255,255,.38),
                2vw -7vh 1px 0 rgba(220,220,225,.36),
                7vw 45vh 0 0 rgba(255,255,255,.48),
                12vw -43vh 1px 0 rgba(230,230,235,.32),
                17vw 18vh 0 0 rgba(255,255,255,.42),
                22vw -13vh 1px 0 rgba(220,220,225,.34),
                28vw 47vh 0 0 rgba(255,255,255,.44),
                33vw -42vh 1px 0 rgba(230,230,235,.32),
                39vw 18vh 0 0 rgba(255,255,255,.48),
                45vw -46vh 1px 0 rgba(220,220,225,.32);
            animation: particleTravel 34s linear infinite;
        }
        .particle-layer::after {
            width: 2px;
            height: 2px;
            opacity: .55;
            filter: blur(.35px);
            transform: translate3d(18px, 12px, -130px) scale(1.45);
            animation: particleTravelReverse 48s linear infinite;
        }
        .particle-layer.layer-near {
            transform: translateZ(120px) scale(1.12);
            opacity: .45;
        }
        .particle-layer.layer-mid {
            transform: translateZ(-80px) scale(.92);
            opacity: .35;
            filter: blur(.35px);
        }
        .particle-layer.layer-far {
            transform: translateZ(-240px) scale(.78);
            opacity: .25;
            filter: blur(1px);
        }
        .particle-haze {
            position: absolute;
            left: -15%;
            right: -15%;
            bottom: -25%;
            height: 58%;
            opacity: .34;
            filter: blur(1.5px);
            background:
                radial-gradient(ellipse at 50% 0%, rgba(235,235,240,.58), transparent 5%),
                repeating-linear-gradient(166deg,
                    transparent 0 7px,
                    rgba(255,255,255,.075) 8px,
                    transparent 10px 16px);
            transform: perspective(650px) rotateX(62deg);
            animation: particleHazeFlow 22s ease-in-out infinite alternate;
        }
        /* Visible silver particle dunes: a real wave field, not just star dots. */
        .particle-cloud {
            position: absolute;
            left: -12%;
            width: 124%;
            height: 48%;
            pointer-events: none;
            transform-style: preserve-3d;
            background-image:
                radial-gradient(circle, rgba(250,250,252,.88) 0 1px, transparent 1.8px),
                radial-gradient(circle, rgba(220,220,228,.64) 0 .8px, transparent 1.6px),
                radial-gradient(circle, rgba(255,255,255,.42) 0 .65px, transparent 1.5px);
            background-size: 17px 17px, 27px 27px, 39px 39px;
            background-position: 0 0, 9px 11px, 17px 5px;
            mask-image: radial-gradient(ellipse 68% 43% at 50% 50%,
                #000 0%, rgba(0,0,0,.92) 38%, transparent 78%);
            -webkit-mask-image: radial-gradient(ellipse 68% 43% at 50% 50%,
                #000 0%, rgba(0,0,0,.92) 38%, transparent 78%);
            filter: drop-shadow(0 0 5px rgba(235,235,245,.18));
            will-change: transform, background-position;
        }
        .particle-cloud.cloud-one {
            bottom: 5%;
            opacity: .38;
            transform: perspective(850px) rotateX(61deg) rotateZ(-12deg) translateZ(65px);
            animation: cloudFlowOne 23s ease-in-out infinite alternate;
        }
        .particle-cloud.cloud-two {
            bottom: -3%;
            height: 42%;
            opacity: .23;
            background-size: 12px 12px, 22px 22px, 34px 34px;
            transform: perspective(750px) rotateX(64deg) rotateZ(-8deg) translateZ(-55px);
            animation: cloudFlowTwo 29s ease-in-out infinite alternate;
        }
        .particle-cloud.cloud-three {
            top: 10%;
            height: 35%;
            opacity: .12;
            background-size: 21px 21px, 33px 33px, 47px 47px;
            transform: perspective(900px) rotateX(58deg) rotateZ(9deg) translateZ(-180px);
            animation: cloudFlowThree 35s ease-in-out infinite alternate;
        }
        .particle-cloud::after {
            content: "";
            position: absolute;
            inset: 0;
            background:
                radial-gradient(ellipse at 20% 65%, rgba(255,255,255,.55), transparent 22%),
                radial-gradient(ellipse at 52% 42%, rgba(255,255,255,.38), transparent 25%),
                radial-gradient(ellipse at 82% 58%, rgba(255,255,255,.42), transparent 20%);
            mix-blend-mode: screen;
            filter: blur(13px);
            opacity: .45;
        }
        @keyframes cloudFlowOne {
            0% { translate: -2% 2%; rotate: -1deg; }
            50% { translate: 1% -3%; rotate: 1deg; }
            100% { translate: 3% 1%; rotate: -1deg; }
        }
        @keyframes cloudFlowTwo {
            from { translate: 2% 0; }
            to { translate: -3% -4%; }
        }
        @keyframes cloudFlowThree {
            from { translate: -1% 1%; }
            to { translate: 2% -3%; }
        }

        /* New signature 3D animation: slowly rotating chrome orbital sculpture. */
        .chrome-sculpture {
            position: absolute;
            width: min(52vw, 620px);
            height: min(52vw, 620px);
            min-width: 300px;
            min-height: 300px;
            left: 50%;
            top: 48%;
            transform: translate(-50%,-50%);
            transform-style: preserve-3d;
            perspective: 1000px;
            opacity: .24;
            filter: drop-shadow(0 0 34px rgba(220,225,235,.11));
        }
        .chrome-core {
            position: absolute;
            width: 28%;
            height: 28%;
            left: 36%;
            top: 36%;
            border-radius: 50%;
            background:
                radial-gradient(circle at 32% 27%, #FFFFFF 0%, #C9CDD3 8%, #555B64 24%, #171A20 47%, #B8BEC7 62%, #30343B 77%, #08090C 100%);
            box-shadow:
                inset -13px -17px 28px rgba(0,0,0,.78),
                inset 8px 7px 16px rgba(255,255,255,.55),
                0 0 48px rgba(225,230,238,.16);
            animation: chromePulse 9s ease-in-out infinite alternate;
        }
        .chrome-ring {
            position: absolute;
            left: 9%;
            top: 34%;
            width: 82%;
            height: 32%;
            border: 2px solid rgba(232,236,242,.68);
            border-radius: 50%;
            box-shadow:
                0 0 8px rgba(255,255,255,.25),
                inset 0 0 10px rgba(255,255,255,.12);
            transform-style: preserve-3d;
        }
        .chrome-ring.ring-a {
            transform: rotateX(68deg) rotateZ(-24deg);
            animation: chromeRingA 28s linear infinite;
        }
        .chrome-ring.ring-b {
            border-color: rgba(170,178,190,.58);
            transform: rotateX(68deg) rotateZ(56deg) rotateY(28deg);
            animation: chromeRingB 34s linear infinite reverse;
        }
        .chrome-ring.ring-c {
            left: 20%;
            top: 20%;
            width: 60%;
            height: 60%;
            border-color: rgba(245,247,250,.32);
            transform: rotateY(72deg) rotateX(18deg);
            animation: chromeRingC 40s linear infinite;
        }
        .chrome-glint {
            position: absolute;
            width: 9px;
            height: 9px;
            left: 50%;
            top: 18%;
            border-radius: 50%;
            background: #FFFFFF;
            box-shadow: 0 0 14px 5px rgba(255,255,255,.32);
            animation: glintOrbit 12s ease-in-out infinite alternate;
        }
        @keyframes chromeRingA {
            from { rotate: 0deg; }
            to { rotate: 360deg; }
        }
        @keyframes chromeRingB {
            from { rotate: 0deg; }
            to { rotate: -360deg; }
        }
        @keyframes chromeRingC {
            from { transform: rotateY(72deg) rotateX(18deg) rotateZ(0deg); }
            to { transform: rotateY(72deg) rotateX(18deg) rotateZ(360deg); }
        }
        @keyframes chromePulse {
            from { scale: .92; filter: brightness(.85); }
            to { scale: 1.08; filter: brightness(1.15); }
        }
        @keyframes glintOrbit {
            from { translate: -95px 25px; opacity: .35; }
            to { translate: 105px -18px; opacity: .9; }
        }

        @keyframes particleTravel {
            0% { transform: translate3d(0,0,0) rotateX(0deg); }
            50% { transform: translate3d(-2.5vw,-3vh,35px) rotateX(3deg); }
            100% { transform: translate3d(0,0,0) rotateX(0deg); }
        }
        @keyframes particleTravelReverse {
            0% { translate: 0 0; }
            50% { translate: 1.8vw 2vh; }
            100% { translate: 0 0; }
        }
        @keyframes particleHazeFlow {
            from { transform: perspective(650px) rotateX(62deg) translateX(-2%); }
            to { transform: perspective(650px) rotateX(62deg) translateX(3%); }
        }
        @keyframes orbitFloat {
            from { rotate: -5deg; scale: .96; }
            to { rotate: 5deg; scale: 1.04; }
        }
        .stApp .block-container {
            position: relative;
            z-index: 1;
        }

        /* Faded monochrome memory-gallery drifting behind every page. */
        .memory-gallery {
            position: fixed;
            inset: 0;
            z-index: 0;
            pointer-events: none;
            overflow: hidden;
            perspective: 1100px;
            opacity: .58;
        }
        .memory-frame {
            position: absolute;
            width: clamp(118px, 14vw, 205px);
            aspect-ratio: 3 / 4;
            border: 1px solid rgba(255,255,255,.25);
            border-radius: 13px;
            background: linear-gradient(145deg,
                rgba(255,255,255,.18), rgba(155,155,155,.035));
            box-shadow: 0 24px 70px rgba(0,0,0,.22),
                        inset 0 0 28px rgba(255,255,255,.08);
            backdrop-filter: blur(2px);
            transform-style: preserve-3d;
            filter: grayscale(1);
            opacity: .13;
            overflow: hidden;
        }
        .memory-frame::before {
            content: "";
            position: absolute;
            inset: 8% 8% 19%;
            border-radius: 8px;
            background:
                radial-gradient(ellipse at 50% 30%, rgba(255,255,255,.92) 0 13%, transparent 14%),
                radial-gradient(ellipse at 50% 76%, rgba(220,220,220,.9) 0 29%, transparent 30%),
                radial-gradient(ellipse at 50% 48%, rgba(160,160,160,.72) 0 22%, transparent 23%),
                linear-gradient(150deg, #777 0%, #282828 46%, #b8b8b8 100%);
            filter: grayscale(1) contrast(.82);
            opacity: .78;
        }
        .memory-frame::after {
            content: "A MEMORY IN TIME";
            position: absolute;
            left: 10%;
            right: 10%;
            bottom: 7%;
            color: rgba(255,255,255,.7);
            font: 700 7px/1.2 'DM Sans', sans-serif;
            letter-spacing: 2px;
            text-align: center;
        }
        .memory-frame.frame-one {
            left: -2.5%;
            top: 20%;
            transform: rotateY(22deg) rotateZ(-10deg);
            animation: memoryDriftOne 24s ease-in-out infinite;
        }
        .memory-frame.frame-two {
            right: -2%;
            top: 42%;
            width: clamp(130px, 16vw, 225px);
            transform: rotateY(-24deg) rotateZ(9deg);
            animation: memoryDriftTwo 28s ease-in-out infinite;
        }
        .memory-frame.frame-three {
            left: 18%;
            bottom: -24%;
            width: clamp(105px, 12vw, 165px);
            transform: rotateX(12deg) rotateZ(7deg);
            opacity: .075;
            animation: memoryDriftThree 32s ease-in-out infinite;
        }
        @keyframes memoryDriftOne {
            0%, 100% { translate: 0 0; rotate: 0deg; }
            50% { translate: 22px -28px; rotate: 4deg; }
        }
        @keyframes memoryDriftTwo {
            0%, 100% { translate: 0 0; rotate: 0deg; }
            50% { translate: -26px 24px; rotate: -5deg; }
        }
        @keyframes memoryDriftThree {
            0%, 100% { translate: 0 0; }
            50% { translate: 18px -32px; }
        }

        /* The upload/camera panels lift gently in 3D when hovered. */
        div[data-testid="stFileUploader"],
        div[data-testid="stCameraInput"] {
            transform: perspective(1000px) rotateX(0deg);
            transform-origin: center;
            transition: transform .35s ease, box-shadow .35s ease,
                        border-color .35s ease;
            box-shadow: 0 15px 38px rgba(0,0,0,.16);
        }
        div[data-testid="stFileUploader"]:hover,
        div[data-testid="stCameraInput"]:hover {
            transform: perspective(1000px) rotateX(2deg) translateY(-4px);
            box-shadow: 0 22px 48px rgba(0,0,0,.25);
            border-color: rgba(204,184,255,.75) !important;
        }
        .stApp .block-container {
            position: relative;
            z-index: 1;
        }

        /* Premium monochrome upload studio inspired by the supplied reference. */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border: 1px solid rgba(230,225,245,.25) !important;
            border-radius: 26px !important;
            background:
                radial-gradient(ellipse at 18% 78%, rgba(210,210,210,.12), transparent 38%),
                radial-gradient(ellipse at 82% 35%, rgba(155,155,155,.10), transparent 34%),
                linear-gradient(145deg, rgba(35,34,42,.96), rgba(8,8,12,.98) 68%) !important;
            box-shadow: 0 26px 70px rgba(0,0,0,.34),
                        inset 0 1px 0 rgba(255,255,255,.09) !important;
            padding: clamp(18px, 3vw, 30px) !important;
            overflow: hidden;
        }
        .upload-studio-shell::before {
            content: "";
            position: absolute;
            z-index: -1;
            left: -12%;
            right: -12%;
            bottom: -22%;
            height: 58%;
            opacity: .34;
            filter: blur(1px);
            background:
                radial-gradient(ellipse at 50% 0%, rgba(245,245,245,.58), transparent 4%),
                repeating-linear-gradient(168deg,
                    transparent 0 8px,
                    rgba(255,255,255,.055) 9px,
                    transparent 11px 17px);
            transform: perspective(500px) rotateX(58deg);
            animation: uploadWave 13s ease-in-out infinite alternate;
        }
        .upload-studio-shell::after {
            content: "";
            position: absolute;
            z-index: -1;
            width: 270px;
            height: 270px;
            top: -155px;
            right: -90px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(255,255,255,.13), transparent 68%);
            filter: blur(8px);
            animation: uploadGlow 8s ease-in-out infinite alternate;
        }
        @keyframes uploadWave {
            from { transform: perspective(500px) rotateX(58deg) translateX(-2%); }
            to   { transform: perspective(500px) rotateX(58deg) translateX(3%); }
        }
        @keyframes uploadGlow {
            from { transform: translate3d(-18px,10px,0); opacity:.45; }
            to   { transform: translate3d(12px,28px,0); opacity:.9; }
        }
        .upload-studio-heading {
            display:flex;
            align-items:center;
            justify-content:space-between;
            gap:16px;
            margin-bottom:20px;
        }
        .upload-studio-heading h2 {
            margin:0;
            color:#FFFFFF !important;
            font-family:'DM Sans',sans-serif;
            font-size:clamp(20px,3vw,27px);
            font-weight:700;
            letter-spacing:-.6px;
        }
        .upload-studio-heading p {
            margin:6px 0 0;
            color:#C8C4D0 !important;
            font-size:13px;
        }
        .upload-studio-mark {
            width:42px;
            height:42px;
            flex:0 0 42px;
            display:grid;
            place-items:center;
            border-radius:50%;
            color:#FFFFFF;
            font-size:20px;
            border:1px solid rgba(255,255,255,.35);
            background:linear-gradient(145deg,rgba(255,255,255,.20),rgba(255,255,255,.04));
            box-shadow:inset 0 1px 8px rgba(255,255,255,.12);
        }
        .upload-feature-row {
            display:flex;
            flex-wrap:wrap;
            gap:9px;
            margin-top:18px;
        }
        .upload-feature-pill {
            display:inline-flex;
            align-items:center;
            gap:7px;
            padding:8px 12px;
            border-radius:999px;
            color:#E7E2F0 !important;
            background:rgba(255,255,255,.075);
            border:1px solid rgba(255,255,255,.13);
            font-size:11px;
            font-weight:600;
            letter-spacing:.2px;
        }
        .upload-feature-pill span { color:#D4D7DC; }
        div[data-testid="stFileUploader"] {
            padding:0 !important;
            margin-top:8px;
            background:transparent !important;
            border:0 !important;
            box-shadow:none !important;
        }
        div[data-testid="stFileUploader"] section {
            min-height:220px;
            display:flex;
            justify-content:center;
            align-items:center;
            border:1.5px dashed rgba(235,232,242,.48) !important;
            border-radius:20px !important;
            background:
                radial-gradient(ellipse at 50% 110%, rgba(225,225,225,.15), transparent 56%),
                linear-gradient(145deg,rgba(255,255,255,.105),rgba(255,255,255,.035)) !important;
            backdrop-filter:blur(12px);
            transition:all .3s ease;
        }
        div[data-testid="stFileUploader"] section:hover {
            border-color:rgba(213,190,255,.95) !important;
            background:
                radial-gradient(ellipse at 50% 110%, rgba(205,185,255,.20), transparent 56%),
                linear-gradient(145deg,rgba(255,255,255,.14),rgba(255,255,255,.05)) !important;
            transform:translateY(-3px);
            box-shadow:0 18px 38px rgba(0,0,0,.22);
        }
        div[data-testid="stFileUploader"] section,
        div[data-testid="stFileUploader"] section *,
        div[data-testid="stFileUploader"] label,
        div[data-testid="stFileUploader"] small {
            color:#F4F1FA !important;
        }
        div[data-testid="stFileUploader"] button {
            color:#FFFFFF !important;
            background:linear-gradient(110deg,#7655D0,#A078E9) !important;
            border:0 !important;
            border-radius:10px !important;
        }
        div[data-testid="stCameraInput"] {
            border:1.5px dashed rgba(235,232,242,.40) !important;
            border-radius:20px !important;
            padding:16px !important;
            background:rgba(255,255,255,.055) !important;
        }
        div[data-testid="stCameraInput"] label,
        div[data-testid="stCameraInput"] p {
            color:#F4F1FA !important;
        }
        .upload-tip {
            margin:10px 0 0;
            color:#BEB8CC !important;
            font-size:12px;
            text-align:center;
        }

        /* Keep all labels and helper text readable on both page themes. */
        .stApp [data-testid="stWidgetLabel"] p,
        .stApp [data-testid="stMarkdownContainer"] p,
        .stApp [data-testid="stCaptionContainer"] {
            opacity: 1 !important;
        }
        .stApp input, .stApp textarea,
        .stApp [data-baseweb="select"] * {
            color: #30264A !important;
        }
        .stApp div[data-testid="stFileUploader"] section,
        .stApp div[data-testid="stFileUploader"] small {
            color: #30264A !important;
        }
        @media (max-width: 640px) {
            .particle-cloud.cloud-one { opacity: .25; }
            .particle-cloud.cloud-two { opacity: .16; }
            .particle-cloud.cloud-three { opacity: .08; }
            .particle-layer.layer-near { opacity: .28; }
            .particle-layer.layer-mid { opacity: .22; }
            .particle-layer.layer-far { opacity: .16; }
            .chrome-sculpture { opacity: .16; transform: translate(-50%,-50%) scale(.78); }
        }
        @media (prefers-reduced-motion: reduce) {
            .particle-layer, .particle-cloud, .particle-haze, .chrome-ring, .chrome-core, .chrome-glint {
                animation: none !important;
            }
        }
        @media (max-width: 640px) {
            .block-container { padding-left: 1rem; padding-right: 1rem; }
            .hero-title { letter-spacing: -1px; }
            .prism-stage { height: 145px; }
            .feature-card { min-height: 150px; }
        }
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: .01ms !important;
                animation-iteration-count: 1 !important;
                scroll-behavior: auto !important;
                transition-duration: .01ms !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_page_theme(page):
    """
    Apply one consistent monochrome graphite-and-silver theme on every page.
    The page argument is retained for compatibility with existing navigation.
    """
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(ellipse at 50% 0%, rgba(185,190,198,.075) 0%, transparent 46%),
                linear-gradient(145deg, #090A0D 0%, #111318 52%, #08090C 100%) !important;
            color: #F4F4F5 !important;
        }
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
        .stApp [data-testid="stMarkdownContainer"] strong {
            color: #F4F4F5 !important;
            opacity: 1 !important;
        }
        .stApp p, .stApp li, .stApp label,
        .stApp [data-testid="stCaptionContainer"],
        .stApp [data-testid="stWidgetLabel"],
        .stApp [data-testid="stWidgetLabel"] p,
        .stApp .stMarkdown {
            color: #D0D2D6 !important;
            opacity: 1 !important;
        }
        .stApp [data-testid="stCaptionContainer"] p {
            color: #B9BDC4 !important;
        }
        .eyebrow {
            color: #C5C9D0 !important;
            -webkit-text-fill-color: #C5C9D0 !important;
        }
        .hero-title {
            background: linear-gradient(90deg,#FFFFFF,#D5D8DE,#AEB4BD);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .hero-copy { color: #D0D2D6 !important; }

        .feature-card,
        .about-page .feature-card {
            background: linear-gradient(145deg, rgba(255,255,255,.075), rgba(255,255,255,.018)) !important;
            color: #E5E7EB !important;
            border: 1px solid rgba(220,224,230,.18) !important;
            box-shadow: 0 14px 34px rgba(0,0,0,.28);
        }
        .feature-card h3, .about-page .feature-card h3 {
            color: #F4F4F5 !important;
            -webkit-text-fill-color: #F4F4F5 !important;
            opacity: 1 !important;
        }
        .feature-card p, .feature-card li,
        .about-page .feature-card p, .about-page .feature-card li,
        .about-page .feature-card strong,
        .about-page p, .about-page li, .about-page strong {
            color: #D0D2D6 !important;
            -webkit-text-fill-color: #D0D2D6 !important;
            opacity: 1 !important;
        }
        .about-page h1, .about-page h2, .about-page h3, .about-page h4 {
            color: #F4F4F5 !important;
            -webkit-text-fill-color: #F4F4F5 !important;
            opacity: 1 !important;
        }

        div[data-testid="stFileUploader"] {
            background: rgba(255,255,255,.035) !important;
            border: 1.5px dashed #858B95 !important;
            border-radius: 18px !important;
            padding: 14px !important;
        }
        div[data-testid="stFileUploader"] label,
        div[data-testid="stFileUploader"] span,
        div[data-testid="stFileUploader"] small,
        div[data-testid="stFileUploader"] section {
            color: #F0F1F3 !important;
        }
        div[data-testid="stFileUploader"] button {
            background: linear-gradient(120deg,#555B65,#858C97) !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(255,255,255,.2) !important;
            border-radius: 10px !important;
        }
        .stApp input, .stApp textarea,
        .stApp [data-baseweb="select"] input,
        .stApp [data-baseweb="select"] div,
        .stApp [data-baseweb="select"] span {
            color: #F2F3F5 !important;
        }
        .stApp [data-baseweb="select"] > div {
            background: #202329 !important;
            border-color: #646B75 !important;
        }
        .stApp [data-testid="stRadio"] label,
        .stApp [data-testid="stCheckbox"] label,
        .stApp [data-testid="stSlider"] label {
            color: #E3E5E8 !important;
        }
        .stApp [data-testid="stAlert"] {
            background: rgba(255,255,255,.055) !important;
            border: 1px solid rgba(220,224,230,.2) !important;
            border-radius: 14px !important;
        }
        .stApp [data-testid="stAlert"] p { color: #F0F1F3 !important; }
        .stButton > button, .stDownloadButton > button {
            background: linear-gradient(115deg,#555B65,#858C97) !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(255,255,255,.22) !important;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            background: linear-gradient(115deg,#707782,#A0A6AF) !important;
            color: #FFFFFF !important;
        }
        .stApp hr { border-color: rgba(220,224,230,.18) !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def estimate_region_color(image_rgb, x, y, width, height):
    """Estimate the current DDColor prediction inside a selected rectangle."""
    h, w = image_rgb.shape[:2]
    x1 = max(0, min(int(x), w - 1))
    y1 = max(0, min(int(y), h - 1))
    x2 = max(x1 + 1, min(x1 + int(width), w))
    y2 = max(y1 + 1, min(y1 + int(height), h))
    crop = image_rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return "#8A6BC1"
    # Median is less affected by highlights and small background patches.
    median_rgb = np.median(crop.reshape(-1, 3), axis=0).astype(int)
    return "#{:02X}{:02X}{:02X}".format(*median_rgb.tolist())


def recolor_selected_region(image_rgb, rect, target_hex, iterations=5):
    """
    Isolate a user-selected object using OpenCV GrabCut and recolor it.
    The lightness channel is retained to preserve fabric/jewellery shading.
    """
    image_height, image_width = image_rgb.shape[:2]
    x, y, box_width, box_height = [int(value) for value in rect]

    x = max(0, min(x, image_width - 1))
    y = max(0, min(y, image_height - 1))
    box_width = max(2, min(box_width, image_width - x))
    box_height = max(2, min(box_height, image_height - y))

    if box_width < 3 or box_height < 3:
        raise ValueError("Please select a larger area around the object.")

    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    grabcut_mask = np.zeros((image_height, image_width), np.uint8)
    background_model = np.zeros((1, 65), np.float64)
    foreground_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(
        image_bgr,
        grabcut_mask,
        (x, y, box_width, box_height),
        background_model,
        foreground_model,
        iterations,
        cv2.GC_INIT_WITH_RECT,
    )

    foreground_mask = np.where(
        (grabcut_mask == cv2.GC_FGD) | (grabcut_mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)

    # Restrict the mask to the selected rectangle, then soften its edges.
    rectangle_mask = np.zeros_like(foreground_mask)
    rectangle_mask[y:y + box_height, x:x + box_width] = 255
    foreground_mask = cv2.bitwise_and(foreground_mask, rectangle_mask)

    if cv2.countNonZero(foreground_mask) < 20:
        raise ValueError(
            "The object could not be isolated. Try a tighter rectangle "
            "around the dress or accessory."
        )

    # Keep original lightness/texture, and shift only the chroma toward
    # the requested colour. This is more natural than painting a flat block.
    image_lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    target_rgb = np.uint8([[[
        int(target_hex[1:3], 16),
        int(target_hex[3:5], 16),
        int(target_hex[5:7], 16),
    ]]])
    target_lab = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2LAB)[0, 0]

    recolored_lab = image_lab.copy()
    # Blend the target a/b channels with the existing AI-predicted chroma.
    # Keeping L preserves folds, shadows, highlights and surface texture.
    strength = 0.72
    recolored_lab[:, :, 1] = np.clip(
        image_lab[:, :, 1].astype(np.float32) * (1 - strength)
        + float(target_lab[1]) * strength,
        0, 255,
    ).astype(np.uint8)
    recolored_lab[:, :, 2] = np.clip(
        image_lab[:, :, 2].astype(np.float32) * (1 - strength)
        + float(target_lab[2]) * strength,
        0, 255,
    ).astype(np.uint8)

    recolored_rgb = cv2.cvtColor(recolored_lab, cv2.COLOR_LAB2RGB)
    soft_mask = cv2.GaussianBlur(foreground_mask, (0, 0), sigmaX=2.0)
    alpha = (soft_mask.astype(np.float32) / 255.0)[:, :, None]

    result = (
        image_rgb.astype(np.float32) * (1.0 - alpha)
        + recolored_rgb.astype(np.float32) * alpha
    )
    return np.clip(result, 0, 255).astype(np.uint8), foreground_mask


# ============================================================
# NAVIGATION
# ============================================================

inject_global_css()

# Cinematic 3D monochrome particle universe behind every page.
st.markdown(
    """
    <div class="particle-universe" aria-hidden="true">
        <div class="particle-layer layer-far"></div>
        <div class="particle-layer layer-mid"></div>
        <div class="particle-layer layer-near"></div>
        <div class="particle-cloud cloud-one"></div>
        <div class="particle-cloud cloud-two"></div>
        <div class="particle-cloud cloud-three"></div>
        <div class="particle-haze"></div>
        <div class="chrome-sculpture">
            <div class="chrome-ring ring-a"></div>
            <div class="chrome-ring ring-b"></div>
            <div class="chrome-ring ring-c"></div>
            <div class="chrome-core"></div>
            <div class="chrome-glint"></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "colorizeai_page" not in st.session_state:
    st.session_state.colorizeai_page = "Home"

nav_left, nav_right = st.columns([1.15, 2.85])
with nav_left:
    st.markdown(
        '<div class="brand">✦ ColorizeAI <span style="color:#9B7BEA">V3</span></div>',
        unsafe_allow_html=True,
    )
with nav_right:
    st.radio(
        "Navigation",
        ["Home", "Studio", "About"],
        horizontal=True,
        label_visibility="collapsed",
        key="colorizeai_page",
    )

page = st.session_state.colorizeai_page
apply_page_theme(page)


# ============================================================
# HOME PAGE
# ============================================================

if page == "Home":
    st.markdown(
        """
        <div style="text-align:center;padding:72px 12px 45px;">
            <div class="eyebrow">✦ THE AI PHOTOGRAPHY STUDIO ✦</div>
            <div class="prism-stage" aria-hidden="true">
                <div class="prism">
                    <div class="prism-face front"></div>
                    <div class="prism-face back"></div>
                    <div class="prism-face right"></div>
                    <div class="prism-face left"></div>
                    <div class="prism-face top"></div>
                    <div class="prism-face bottom"></div>
                </div>
            </div>
            <div class="prism-caption">MEMORIES · REIMAGINED · IN COLOUR</div>
            <div class="hero-title" style="margin:18px 0 20px;">
                Bring Memories<br>Back to Life.
            </div>
            <p class="hero-copy">
                Every photograph holds a story. Rediscover its beauty
                with AI-powered colorization, transforming timeless
                black-and-white moments into vibrant memories.
            </p>
            <div class="eyebrow" style="margin-top:24px;">
                POWERED BY DDColor ARTISTIC
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    def open_studio():
        # Streamlit runs this callback before rerunning the script,
        # so it is safe to update the navigation radio's session-state key.
        st.session_state.colorizeai_page = "Studio"

    _, center, _ = st.columns([1, 1.5, 1])
    with center:
        st.button(
            "✦ Open Colorization Studio",
            use_container_width=True,
            on_click=open_studio,
            key="open_colorization_studio",
        )

    st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)
    st.markdown(
        '<div class="eyebrow">THE EXPERIENCE</div>'
        '<h2 style="font-family:Playfair Display,serif;font-size:36px;">'
        'A new life for every photograph.</h2>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    cards = [
        ("✦", "AI Colorization", "Transform grayscale photographs using the DDColor Artistic deep learning model."),
        ("◉", "Compare Results", "Explore the original and colorized photograph with an interactive comparison slider."),
        ("↓", "Download & Keep", "Save your colorized result and preserve your newly transformed memory."),
    ]
    for col, (symbol, title, description) in zip((c1, c2, c3), cards):
        with col:
            st.markdown(
                f"""
                <div class="feature-card">
                    <div style="font-size:30px;color:#D1D4DA;">{symbol}</div>
                    <h3>{title}</h3>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)
    st.markdown(
        '<div class="eyebrow">HOW IT WORKS</div>'
        '<h2 style="font-family:Playfair Display,serif;">Three simple steps.</h2>',
        unsafe_allow_html=True,
    )
    s1, s2, s3 = st.columns(3)
    steps = [
        ("01", "Add a photo", "Upload a photograph or capture one with your device camera."),
        ("02", "Colorize", "Let AI generate a color interpretation."),
        ("03", "Rediscover", "Compare and download your result."),
    ]
    for col, (num, title, desc) in zip((s1, s2, s3), steps):
        with col:
            st.markdown(
                f"""
                <div class="feature-card">
                    <div style="font-size:30px;color:#D1D4DA;font-weight:800;">{num}</div>
                    <h3>{title}</h3><p>{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        "<p style='text-align:center;margin-top:45px;'>"
        "ColorizeAI V3 · An AI-powered image colorization project</p>",
        unsafe_allow_html=True,
    )


# ============================================================
# STUDIO PAGE
# ============================================================

elif page == "Studio":
    st.markdown(
        """
        <div style="padding:22px 0 8px;">
            <div class="eyebrow">YOUR CREATIVE WORKSPACE</div>
            <h1 style="font-family:Playfair Display,serif;font-size:clamp(34px,5vw,48px);margin:8px 0;">
                Bring Your Memories Back.
            </h1>
            <p style="font-size:15px;color:#D8D0EA !important;">
                Add a photograph and let ColorizeAI transform it with AI-powered colour.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(
            """
            <div class="upload-studio-heading">
                <div>
                    <h2>Upload your image</h2>
                    <p>Choose a black-and-white photograph to begin your colour journey.</p>
                </div>
                <div class="upload-studio-mark">✦</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        input_method = st.radio(
            "Choose your image source",
            ["Upload image", "Take a photo"],
            horizontal=True,
            key="v3_input_method",
        )

        image_file = None
        if input_method == "Upload image":
            image_file = st.file_uploader(
                "Drag your image here or browse to upload",
                type=["jpg", "jpeg", "png", "webp"],
                key="v3_image_upload",
                help="Supported formats: JPG, JPEG, PNG and WEBP.",
                label_visibility="visible",
            )
            st.markdown(
                '<p class="upload-tip">Drag and drop your image here, or choose Browse files. '
                'Supported formats: JPG, PNG and WEBP.</p>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<p class="upload-tip" style="text-align:left;">Allow camera permission in your browser, '
                'then capture the photograph you want to colourize.</p>',
                unsafe_allow_html=True,
            )
            image_file = st.camera_input(
                "Capture a photograph",
                key="v3_camera_capture",
            )

        st.markdown(
            """
            <div class="upload-feature-row">
                <div class="upload-feature-pill"><span>✦</span> AI colourization</div>
                <div class="upload-feature-pill"><span>◉</span> Camera capture</div>
                <div class="upload-feature-pill"><span>◇</span> Dress & accessory refinement</div>
                <div class="upload-feature-pill"><span>↗</span> Before / after comparison</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if image_file is None:
        empty_message = (
            "Upload a JPG, PNG or WEBP photograph to begin."
            if input_method == "Upload image"
            else "Your captured photograph will appear here."
        )
        st.markdown(
            f"""
            <div style="
                background:#FFFFFF;
                border:1px solid #E3DAF7;
                border-radius:20px;
                padding:34px 22px;
                text-align:center;
                margin-top:18px;
                box-shadow:0 8px 28px rgba(64,42,110,.05);">
                <div style="font-size:42px;color:#7651C9;">✧</div>
                <h3 style="color:#F2EDFF !important;margin:10px 0;">
                    Ready to bring your memories to life?
                </h3>
                <p style="color:#D8D0EA !important;">{empty_message}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        try:
            image_bytes = image_file.getvalue()
            with Image.open(BytesIO(image_bytes)) as opened_image:
                image = ImageOps.exif_transpose(opened_image).convert("RGB")
                original_rgb = np.array(image)
            if original_rgb.size == 0:
                raise ValueError("The selected image is empty.")
        except Exception as exc:
            st.error(f"Unable to read this image: {exc}")
            st.stop()

        image_signature = hashlib.sha256(image_bytes).hexdigest()
        if st.session_state.get("upload_signature") != image_signature:
            st.session_state.upload_signature = image_signature
            st.session_state.pop("colorized_output", None)
            st.session_state.pop("refined_output", None)
            st.session_state.pop("refinement_mask", None)

        st.markdown("#### Original photograph")
        st.image(original_rgb, width="stretch")
        st.caption(
            f"Image size: {image.width:,} × {image.height:,} pixels · "
            "Original aspect ratio preserved."
        )

        if st.button(
            "✦ Colorize My Photograph",
            type="primary",
            use_container_width=True,
            key="v3_colorize_button",
        ):
            try:
                with st.spinner(
                    "Loading DDColor Artistic and colorizing your photograph..."
                ):
                    pipeline = load_colorization_model()
                    image_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)
                    output_bgr = pipeline.process(image_bgr)

                    if output_bgr is None or output_bgr.size == 0:
                        raise RuntimeError(
                            "The colorization model returned an empty image."
                        )

                    output_rgb = cv2.cvtColor(
                        output_bgr, cv2.COLOR_BGR2RGB
                    )

                    # Keep the result at the original dimensions if the
                    # pipeline returns a resized image.
                    if output_rgb.shape[:2] != original_rgb.shape[:2]:
                        output_rgb = cv2.resize(
                            output_rgb,
                            (original_rgb.shape[1], original_rgb.shape[0]),
                            interpolation=cv2.INTER_CUBIC,
                        )

                    st.session_state.colorized_output = output_rgb
                    st.session_state.pop("refined_output", None)
                    st.session_state.pop("refinement_mask", None)

                st.success("Your photograph has been colorized!")
            except Exception as error:
                st.error(f"Colorization failed: {error}")
                st.exception(error)

        if "colorized_output" in st.session_state:
            ai_output = st.session_state.colorized_output
            final_output = st.session_state.get("refined_output", ai_output)

            st.markdown("---")
            st.markdown("#### Before & after comparison")
            image_comparison(
                img1=Image.fromarray(original_rgb),
                img2=Image.fromarray(final_output),
                label1="Original",
                label2="ColorizeAI V3",
                width=1000,
                starting_position=50,
                show_labels=True,
                make_responsive=True,
            )

            st.markdown("---")
            st.markdown("#### Dress & accessory colour refinement")
            st.write(
                "DDColor first predicts colours for the whole photograph. "
                "To refine one item, draw a rectangle around that item using "
                "the controls below. OpenCV will try to separate the object "
                "from its surroundings, then you can adjust its colour."
            )
            st.info(
                "Tip: select one item at a time. For example, select the dress "
                "without including the face, background or jewellery. Small "
                "earrings and thin chains may be difficult to isolate precisely."
            )

            h, w = ai_output.shape[:2]
            # Coordinate sliders use the original image's pixel dimensions.
            # Image dimensions are included in keys to avoid stale widget state.
            key_suffix = f"{image_signature[:8]}_{w}x{h}"

            item_name = st.selectbox(
                "Which item are you refining?",
                [
                    "Dress / top",
                    "Saree",
                    "Shirt / jacket",
                    "Necklace",
                    "Earrings",
                    "Glasses",
                    "Hair accessory",
                    "Handbag",
                    "Other accessory",
                ],
                key=f"v3_item_name_{key_suffix}",
            )

            st.caption(
                "Set a rectangle that contains the item. Keep the rectangle "
                "as close to the item as possible."
            )

            default_box_w = max(2, min(w, int(w * 0.45)))
            default_box_h = max(2, min(h, int(h * 0.45)))
            c1, c2 = st.columns(2)
            with c1:
                roi_x = st.slider(
                    "Rectangle left (X)",
                    min_value=0,
                    max_value=max(0, w - 2),
                    value=0,
                    key=f"v3_roi_x_{key_suffix}",
                )
                roi_y = st.slider(
                    "Rectangle top (Y)",
                    min_value=0,
                    max_value=max(0, h - 2),
                    value=0,
                    key=f"v3_roi_y_{key_suffix}",
                )
            with c2:
                roi_w = st.slider(
                    "Rectangle width",
                    min_value=2,
                    max_value=max(2, w - roi_x),
                    value=min(default_box_w, max(2, w - roi_x)),
                    key=f"v3_roi_w_{key_suffix}_{roi_x}",
                )
                roi_h = st.slider(
                    "Rectangle height",
                    min_value=2,
                    max_value=max(2, h - roi_y),
                    value=min(default_box_h, max(2, h - roi_y)),
                    key=f"v3_roi_h_{key_suffix}_{roi_y}",
                )

            # Preview the exact rectangle that GrabCut will use.
            selection_preview = ai_output.copy()
            cv2.rectangle(
                selection_preview,
                (roi_x, roi_y),
                (min(w - 1, roi_x + roi_w - 1),
                 min(h - 1, roi_y + roi_h - 1)),
                (255, 55, 135),
                thickness=max(2, min(w, h) // 250),
            )
            st.image(
                selection_preview,
                caption="Selection preview — pink rectangle marks the item area",
                width="stretch",
            )

            # Show the AI's current predicted colour inside the selected ROI.
            predicted_hex = estimate_region_color(
                ai_output, roi_x, roi_y, roi_w, roi_h
            )
            st.markdown("**AI's current colour prediction in this area**")
            st.markdown(
                f"""
                <div style="display:flex;align-items:center;gap:12px;
                            background:rgba(126,99,193,.16);border:1px solid rgba(191,168,255,.24);
                            border-radius:12px;padding:10px 14px;">
                    <div style="width:34px;height:34px;border-radius:8px;
                                background:{predicted_hex};
                                border:1px solid #D5CBEA;"></div>
                    <div style="color:#F2EDFF;font-weight:700;">
                        {predicted_hex}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            chosen_color = st.color_picker(
                f"Choose the colour for {item_name.lower()}",
                value=predicted_hex,
                key=f"v3_color_picker_{key_suffix}",
            )

            if st.button(
                f"Apply colour to {item_name}",
                type="primary",
                use_container_width=True,
                key=f"v3_apply_refinement_{key_suffix}",
            ):
                try:
                    with st.spinner(
                        f"Isolating and refining the {item_name.lower()}..."
                    ):
                        refined, selected_mask = recolor_selected_region(
                            ai_output,
                            (roi_x, roi_y, roi_w, roi_h),
                            chosen_color,
                        )
                        st.session_state.refined_output = refined
                        st.session_state.refinement_mask = selected_mask
                        st.session_state.refinement_description = (
                            f"{item_name}: {chosen_color}"
                        )
                    st.success(
                        f"Applied the selected colour to the detected "
                        f"{item_name.lower()} region."
                    )
                except Exception as error:
                    st.error(
                        "The selected object could not be isolated cleanly. "
                        "Try adjusting the rectangle so it surrounds only "
                        "the item, then apply the colour again."
                    )
                    st.caption(str(error))

            if "refined_output" in st.session_state:
                st.markdown("#### Refined result")
                st.image(
                    st.session_state.refined_output,
                    caption=st.session_state.get(
                        "refinement_description", "Refined colour result"
                    ),
                    width="stretch",
                )
                reset_col, _ = st.columns([1, 2])
                with reset_col:
                    if st.button(
                        "Reset to AI result",
                        key=f"v3_reset_refinement_{key_suffix}",
                        use_container_width=True,
                    ):
                        st.session_state.pop("refined_output", None)
                        st.session_state.pop("refinement_mask", None)
                        st.session_state.pop("refinement_description", None)
                        st.rerun()

            # Always download the latest version (refined if available).
            final_output = st.session_state.get("refined_output", ai_output)
            result_buffer = BytesIO()
            Image.fromarray(final_output).save(
                result_buffer, format="PNG", optimize=True
            )
            st.download_button(
                "↓ Download Colorized Photograph",
                data=result_buffer.getvalue(),
                file_name="colorizeai_v3_result.png",
                mime="image/png",
                use_container_width=True,
                key=f"v3_download_result_{key_suffix}",
            )

    st.markdown(
        "<p style='text-align:center;color:#716781 !important;margin-top:40px;'>"
        "AI-generated colours are interpretations and may not exactly match "
        "the original photograph. Region refinement uses automatic foreground "
        "selection and may need a tighter selection for small accessories.</p>",
        unsafe_allow_html=True,
    )


# ============================================================
# ABOUT PAGE
# ============================================================

elif page == "About":
    # Keep About cards consistent with the site's dark-purple theme.
    st.markdown(
        """
        <style>
        .stApp .about-page .feature-card {
            background: linear-gradient(145deg,rgba(126,99,193,.20),rgba(255,255,255,.045)) !important;
            border: 1px solid rgba(191,168,255,.24) !important;
        }
        .stApp .about-page .feature-card h3,
        .stApp .about-page h1,
        .stApp .about-page h2,
        .stApp .about-page h4 {
            color: #F2EDFF !important;
            -webkit-text-fill-color: #F2EDFF !important;
            opacity: 1 !important;
        }
        .stApp .about-page p,
        .stApp .about-page li,
        .stApp .about-page strong {
            color: #D8D0EA !important;
            -webkit-text-fill-color: #D8D0EA !important;
            opacity: 1 !important;
        }
        .stApp .about-page .eyebrow {
            color: #D1D4DA !important;
            -webkit-text-fill-color: #D1D4DA !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="about-page">

        <div style="text-align:center;padding:48px 10px 30px;">
            <div class="eyebrow">THE STORY BEHIND THE PROJECT</div>
            <h1 style="font-family:Playfair Display,serif;font-size:clamp(38px,6vw,56px);margin:14px 0;color:#30204F;">
                About ColorizeAI V3
            </h1>
            <p class="hero-copy" style="color:#D8D0EA !important;">
                Bringing a fresh perspective to treasured black-and-white photographs
                through the creative possibilities of artificial intelligence.
            </p>
        </div>

        <div class="feature-card" style="background:linear-gradient(145deg,rgba(126,99,193,.20),rgba(255,255,255,.045));border:1px solid rgba(191,168,255,.24);margin-bottom:18px;">
            <div class="eyebrow">01 · PROJECT OVERVIEW</div>
            <h3 style="color:#F2EDFF !important;">Every photograph deserves to be remembered.</h3>
            <p style="color:#D8D0EA !important;">
                ColorizeAI V3 is an AI-powered image colorization web application
                designed to transform black-and-white photographs into color images.
                It uses the DDColor Artistic deep learning model to estimate plausible
                colors for objects, textures and regions in an input photograph while
                retaining the image's important visual details.
            </p>
            <p style="color:#D8D0EA !important;">
                The application provides a simple workflow: upload a photograph,
                generate a colorized result, compare the original and processed images,
                and download the result for personal use.
            </p>
        </div>

        <div class="feature-card" style="background:linear-gradient(145deg,rgba(126,99,193,.20),rgba(255,255,255,.045));border:1px solid rgba(191,168,255,.24);margin-bottom:18px;">
            <div class="eyebrow">02 · HOW IT WORKS</div>
            <h3 style="color:#F2EDFF !important;">From grayscale to color in a few steps</h3>
            <p style="color:#D8D0EA !important;"><strong>1. Add a photo:</strong> Upload a JPG, JPEG, PNG or WEBP image, or capture a still photograph using your device camera.</p>
            <p style="color:#D8D0EA !important;"><strong>2. Prepare:</strong> The application reads the uploaded image and prepares it for the colorization pipeline.</p>
            <p style="color:#D8D0EA !important;"><strong>3. AI colorization:</strong> The DDColor Artistic model analyses the image and predicts color information.</p>
            <p style="color:#D8D0EA !important;"><strong>4. Compare:</strong> Use the interactive before-and-after slider to inspect the original and colorized versions.</p>
            <p style="color:#D8D0EA !important;"><strong>5. Download:</strong> Save the generated result as a PNG image.</p>
        </div>

        <div class="feature-card" style="background:linear-gradient(145deg,rgba(126,99,193,.20),rgba(255,255,255,.045));border:1px solid rgba(191,168,255,.24);margin-bottom:18px;">
            <div class="eyebrow">03 · THE AI MODEL</div>
            <h3 style="color:#F2EDFF !important;">Powered by DDColor Artistic</h3>
            <p style="color:#D8D0EA !important;">
                ColorizeAI V3 uses the DDColor architecture with an artistic model
                configuration. The application loads the trained checkpoint and runs
                inference through the DDColor colorization pipeline. The model is
                configured with a ConvNeXt-L encoder and a MultiScaleColorDecoder.
            </p>
            <p style="color:#D8D0EA !important;">
                The model receives a photograph and predicts two color channels,
                which are used by the colorization pipeline to produce the final
                color image. The deployed application runs on CPU when a CUDA-enabled
                device is not available.
            </p>
        </div>

        <div class="feature-card" style="background:linear-gradient(145deg,rgba(126,99,193,.20),rgba(255,255,255,.045));border:1px solid rgba(191,168,255,.24);margin-bottom:18px;">
            <div class="eyebrow">04 · FEATURES</div>
            <h3 style="color:#F2EDFF !important;">A focused, easy-to-use creative workspace</h3>
            <p style="color:#D8D0EA !important;">✦ Multiple image formats: JPG, JPEG, PNG and WEBP.</p>
            <p style="color:#D8D0EA !important;">✦ Image upload and browser-based camera capture.</p>
            <p style="color:#D8D0EA !important;">✦ AI-powered colorization using DDColor Artistic.</p>
            <p style="color:#D8D0EA !important;">✦ Interactive before-and-after image comparison.</p>
            <p style="color:#D8D0EA !important;">✦ PNG download of the generated colorized image.</p>
            <p style="color:#D8D0EA !important;">✦ A browser-based interface that does not require installing a desktop application.</p>
        </div>

        <div class="feature-card" style="background:linear-gradient(145deg,rgba(126,99,193,.20),rgba(255,255,255,.045));border:1px solid rgba(191,168,255,.24);margin-bottom:18px;">
            <div class="eyebrow">05 · TECHNOLOGY STACK</div>
            <h3 style="color:#F2EDFF !important;">Tools and technologies</h3>
            <p style="color:#D8D0EA !important;"><strong>Programming language:</strong> Python</p>
            <p style="color:#D8D0EA !important;"><strong>Deep learning:</strong> PyTorch and DDColor Artistic</p>
            <p style="color:#D8D0EA !important;"><strong>Web application:</strong> Streamlit</p>
            <p style="color:#D8D0EA !important;"><strong>Image processing:</strong> OpenCV, NumPy and Pillow</p>
            <p style="color:#D8D0EA !important;"><strong>Model hosting:</strong> Hugging Face</p>
            <p style="color:#D8D0EA !important;"><strong>Deployment and source control:</strong> Streamlit Community Cloud and GitHub</p>
        </div>

        <div class="feature-card" style="background:linear-gradient(145deg,rgba(126,99,193,.20),rgba(255,255,255,.045));border:1px solid rgba(191,168,255,.24);margin-bottom:18px;">
            <div class="eyebrow">06 · PURPOSE AND LIMITATIONS</div>
            <h3 style="color:#F2EDFF !important;">Technology as a creative aid</h3>
            <p style="color:#D8D0EA !important;">
                The objective of ColorizeAI V3 is to make AI-assisted photograph
                colorization accessible through a straightforward and interactive
                web experience. It can help users explore how an old photograph
                might look in color and create a new visual interpretation of it.
            </p>
            <p style="color:#D8D0EA !important;">
                Colorization is an AI prediction, not a recovery of the photograph's
                original colors. The generated colors may differ from historical
                reality, and results can vary depending on image quality, lighting,
                contrast and subject matter. Please review the result before treating
                any color as historically accurate.
            </p>
        </div>

        <div style="text-align:center;padding:24px 10px 12px;">
            <div class="eyebrow">COLORIZEAI V3</div>
            <h3 style="font-family:Playfair Display,serif;color:#F2EDFF !important;">A new way to rediscover old memories.</h3>
            <p style="color:#D8D0EA !important;">Powered by DDColor Artistic · Built with Python and Streamlit</p>
        </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
