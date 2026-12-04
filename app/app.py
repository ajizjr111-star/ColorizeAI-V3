import textwrap

import os
import sys
import streamlit as st
from streamlit_image_comparison import image_comparison
import torch
import cv2
import numpy as np
from PIL import Image
from huggingface_hub import hf_hub_download

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ColorizeAI V3",
    page_icon="🎨",
    layout="wide"
)

st.markdown(
    textwrap.dedent("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');

    .stApp {
        background: radial-gradient(ellipse at top, #242044 0%, #11111F 45%, #0B0B14 100%);
        color: #F4F1FF;
        font-family: 'DM Sans', sans-serif;
    }

    .block-container {
        max-width: 1150px;
        padding-top: 2.5rem;
        padding-bottom: 4rem;
    }

    h1 {
        font-family: 'Playfair Display', serif !important;
        font-size: 3.2rem !important;
        color: #FFFFFF !important;
        letter-spacing: -1px;
    }

    h2, h3 {
        color: #E8E1FF !important;
    }

    p, label, .stMarkdown {
        color: #D0CBE0;
    }

    div[data-testid="stFileUploader"] {
        background: rgba(135, 110, 210, 0.09);
        border: 1px dashed #9A83D8;
        border-radius: 18px;
        padding: 18px;
    }

    .stButton > button, .stDownloadButton > button {
        background: linear-gradient(110deg, #7757D9, #A276ED);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.7rem 1.5rem;
        font-weight: 700;
        transition: 0.2s ease;
    }

    .stButton > button:hover, .stDownloadButton > button:hover {
        background: linear-gradient(110deg, #9274EC, #B58BFF);
        color: white;
        border: none;
        transform: translateY(-2px);
    }

    div[data-testid="stImage"] img {
        border-radius: 14px;
    }

    div[data-testid="stAlert"] {
        border-radius: 12px;
    }

    hr {
        border-color: rgba(180, 160, 230, 0.2);
    }
    </style>
    """),
    unsafe_allow_html=True
)

V3_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

from ddcolor import DDColor
from ddcolor.pipeline import ColorizationPipeline

MODEL_FILENAME = "colorizeai_v3_artistic.pth"

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------


MODEL_REPO = "theajiz/colorizeai-v3-ddcolor-artistic"
MODEL_REVISION = "7f9132e190349865d231342fad44cdb325d65d40"
MODEL_FILENAME = "colorizeai_v3_artistic.pth"


@st.cache_resource
def load_colorization_model():

    local_model_path = os.path.join(
        V3_DIR,
        "model",
        MODEL_FILENAME
    )

    if os.path.exists(local_model_path):
        model_path = local_model_path
    else:
        model_path = hf_hub_download(
            repo_id=MODEL_REPO,
            filename=MODEL_FILENAME,
            revision=MODEL_REVISION
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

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
        dec_layers=9
    )

    weights = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(weights, strict=True)
    model = model.to(device)
    model.eval()

    pipeline = ColorizationPipeline(
        model,
        input_size=512,
        device=device
    )

    return pipeline



# --------------------------------------------------
# COLORIZEAI V3 - PREMIUM WEBSITE INTERFACE
# --------------------------------------------------

# Navigation
if "colorizeai_page" not in st.session_state:
    st.session_state.colorizeai_page = "Home"

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');

.stApp {
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.5rem;
    padding-bottom: 4rem;
}

#MainMenu, footer {
    visibility: hidden;
}

div[data-testid="stRadio"] > div {
    gap: 12px;
}

div[data-testid="stRadio"] label {
    font-weight: 700;
}

.stButton > button, .stDownloadButton > button {
    border-radius: 12px;
    padding: 0.7rem 1.3rem;
    font-weight: 700;
    transition: all .2s ease;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-2px);
}

div[data-testid="stFileUploader"] {
    border-radius: 18px;
}

div[data-testid="stImage"] img {
    border-radius: 16px;
}

.feature-card {
    border-radius: 18px;
    padding: 24px;
    height: 100%;
    margin-bottom: 12px;
}

.section-label {
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: clamp(42px, 7vw, 76px);
    font-weight: 700;
    line-height: 1.08;
    letter-spacing: -2px;
}

.hero-subtitle {
    font-size: 18px;
    line-height: 1.8;
    max-width: 680px;
    margin: 0 auto;
}

</style>
""", unsafe_allow_html=True)

# Navigation bar
nav_col1, nav_col2 = st.columns([1.1, 3])

with nav_col1:
    st.markdown(
        "<h3 style='margin:5px 0;font-family:Playfair Display,serif;'>"
        "✦ ColorizeAI <span style='color:#9B7BEA;'>V3</span></h3>",
        unsafe_allow_html=True
    )

with nav_col2:
    selected_page = st.radio(
        "Navigation",
        ["Home", "Studio", "About"],
        horizontal=True,
        label_visibility="collapsed",
        key="colorizeai_page"
    )

# --------------------------------------------------
# HOME PAGE - DARK LANDING EXPERIENCE
# --------------------------------------------------

if selected_page == "Home":

    st.markdown("""
    <style>
    .stApp {
        background:
            radial-gradient(ellipse at 50% 0%, #30265C 0%, transparent 48%),
            linear-gradient(145deg, #101020, #0B0B14 75%);
        color: #F7F4FF;
    }

    h1, h2, h3, p, label {
        color: #F2EDFF;
    }

    .hero {
        text-align: center;
        padding: 95px 12px 75px;
    }

    .hero-title {
        background: linear-gradient(90deg, #FFFFFF, #C8B5FF, #A68AFF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-subtitle {
        color: #C5BEDB;
    }

    .section-label {
        color: #B39AFF;
    }

    .feature-card {
        background: linear-gradient(145deg, rgba(126,99,193,.18), rgba(255,255,255,.035));
        border: 1px solid rgba(191,168,255,.20);
        color: #EAE4FF;
    }

    .feature-card p {
        color: #C7C0D9;
        line-height: 1.7;
    }

    .home-divider {
        border-color: rgba(190,170,255,.18);
        margin: 45px 0;
    }

    div[data-testid="stRadio"] label {
        color: #EDE7FF;
    }

    .stRadio [data-testid="stMarkdownContainer"] p {
        color: #EDE7FF;
    }
    </style>

    <div class="hero">
        <div class="section-label">✦ THE AI PHOTOGRAPHY STUDIO ✦</div>
        <div class="hero-title">Bring Memories<br>Back to Life.</div>
        <p class="hero-subtitle">
            Every photograph holds a story. Rediscover its beauty
            with AI-powered colorization, transforming timeless
            black-and-white moments into vibrant memories.
        </p>
        <br>
        <div class="section-label">POWERED BY DDColor ARTISTIC</div>
    </div>
    """, unsafe_allow_html=True)

    _, center_col, _ = st.columns([1, 1.5, 1])
    with center_col:
        if st.button("✦ Open Colorization Studio", use_container_width=True):
            st.session_state.colorizeai_page = "Studio"
            st.rerun()

    st.markdown("<hr class='home-divider'>", unsafe_allow_html=True)

    st.markdown(
        "<div class='section-label'>THE EXPERIENCE</div>"
        "<h2 style='font-family:Playfair Display,serif;font-size:36px;'>"
        "A new life for every photograph.</h2>",
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size:30px;">✦</div>
            <h3>AI Colorization</h3>
            <p>Transform grayscale photographs using the DDColor Artistic deep learning model.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size:30px;">◉</div>
            <h3>Compare Results</h3>
            <p>Explore the original and colorized photograph through an interactive comparison slider.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size:30px;">↓</div>
            <h3>Download & Keep</h3>
            <p>Save your colorized result as an image and keep your newly transformed memory.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr class='home-divider'>", unsafe_allow_html=True)

    st.markdown(
        "<div class='section-label'>HOW IT WORKS</div>"
        "<h2 style='font-family:Playfair Display,serif;'>"
        "Three simple steps.</h2>",
        unsafe_allow_html=True
    )

    steps = st.columns(3)
    step_data = [
        ("01", "Upload", "Choose a black-and-white photograph."),
        ("02", "Colorize", "Let the AI model generate its color interpretation."),
        ("03", "Rediscover", "Compare and download your result.")
    ]

    for column, (number, title, description) in zip(steps, step_data):
        with column:
            st.markdown(
                f"""
                <div class="feature-card">
                    <div style="font-size:30px;color:#B39AFF;font-weight:800;">{number}</div>
                    <h3>{title}</h3>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown(
        "<p style='text-align:center;color:#9C94B3;margin-top:55px;'>"
        "ColorizeAI V3 · An AI-powered image colorization project"
        "</p>",
        unsafe_allow_html=True
    )

# --------------------------------------------------
# STUDIO PAGE - LIGHT WORKSPACE
# --------------------------------------------------

elif selected_page == "Studio":

    st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(145deg, #F8F7FC, #EFECF8);
        color: #25213A;
    }

    h1, h2, h3, p, label {
        color: #29243D;
    }

    .stMarkdown p, .stCaption {
        color: #69647A;
    }

    div[data-testid="stRadio"] label {
        color: #332B4A;
    }

    .stButton > button, .stDownloadButton > button {
        background: linear-gradient(110deg, #7655CF, #9C78E9);
        color: white;
        border: 0;
    }

    .stButton > button:hover, .stDownloadButton > button:hover {
        background: linear-gradient(110deg, #6240BC, #8963DA);
        color: white;
        border: 0;
    }

    div[data-testid="stFileUploader"] {
        background: white;
        border: 1px dashed #A895D6;
        padding: 18px;
    }

    div[data-testid="stAlert"] {
        border-radius: 14px;
    }
    </style>

    <div style="padding:30px 0 15px;">
        <div class="section-label" style="color:#8767CC;">
            YOUR CREATIVE WORKSPACE
        </div>
        <h1 style="font-family:Playfair Display,serif;font-size:43px;">
            AI Colorization Studio
        </h1>
        <p style="color:#69647A;">
            Upload a photograph, bring it to life and preserve the result.
        </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose your black-and-white photograph",
        type=["jpg", "jpeg", "png", "webp"],
        key="v3_image_upload"
    )

    if uploaded_file is not None:

        upload_signature = (
            uploaded_file.name,
            uploaded_file.getvalue()[:128]
        )

        if st.session_state.get("upload_signature") != upload_signature:
            st.session_state.upload_signature = upload_signature
            st.session_state.pop("colorized_output", None)

        image = Image.open(uploaded_file).convert("RGB")
        original_rgb = np.array(image)

        st.markdown("#### Your original photograph")
        st.image(original_rgb, use_container_width=True)

        if st.button("✦ Colorize My Photograph", type="primary",
                     use_container_width=True):

            try:
                with st.spinner(
                    "Preparing your photograph and generating colours..."
                ):
                    pipeline = load_colorization_model()

                    image_bgr = cv2.cvtColor(
                        original_rgb,
                        cv2.COLOR_RGB2BGR
                    )

                    output_bgr = pipeline.process(image_bgr)

                    output_rgb = cv2.cvtColor(
                        output_bgr,
                        cv2.COLOR_BGR2RGB
                    )

                    st.session_state.colorized_output = output_rgb

                st.success("Your photograph has been colorized!")

            except Exception as error:
                st.error(f"Colorization failed: {error}")

        if "colorized_output" in st.session_state:

            output_rgb = st.session_state.colorized_output

            st.markdown("---")
            st.markdown("#### Your transformed photograph")

            image_comparison(
                img1=Image.fromarray(original_rgb),
                img2=Image.fromarray(output_rgb),
                label1="Original",
                label2="ColorizeAI V3",
                width=1000,
                starting_position=50,
                show_labels=True,
                make_responsive=True
            )

            from io import BytesIO

            result_image = Image.fromarray(output_rgb)
            buffer = BytesIO()
            result_image.save(buffer, format="PNG")

            st.download_button(
                label="↓ Download Colorized Photograph",
                data=buffer.getvalue(),
                file_name="colorizeai_v3_result.png",
                mime="image/png",
                use_container_width=True
            )

    else:
        st.markdown("""
        <div style="
            background:white;
            border:1px solid #E4DDF1;
            border-radius:18px;
            padding:35px;
            text-align:center;
            margin-top:20px;">
            <div style="font-size:44px;">✧</div>
            <h3>Ready to bring your memories to life?</h3>
            <p style="color:#77718A;">
                Upload a JPG, PNG or WEBP photograph to begin.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        "<p style='text-align:center;color:#918AA1;margin-top:45px;'>"
        "AI-generated colours are interpretations and may not match "
        "the original photograph exactly.</p>",
        unsafe_allow_html=True
    )

# --------------------------------------------------
# ABOUT PAGE
# --------------------------------------------------

elif selected_page == "About":

    st.markdown("""
    <style>
    .stApp {
        background:
            radial-gradient(ellipse at top, #30265C 0%, transparent 48%),
            linear-gradient(145deg, #101020, #0B0B14 75%);
        color: #F7F4FF;
    }

    h1, h2, h3, p {
        color: #F2EDFF;
    }

    .about-card {
        background: rgba(126,99,193,.13);
        border: 1px solid rgba(191,168,255,.20);
        border-radius: 18px;
        padding: 25px;
        margin: 15px 0;
    }
    </style>

    <div style="padding:55px 0 25px;text-align:center;">
        <div class="section-label" style="color:#B39AFF;">
            THE STORY BEHIND THE PROJECT
        </div>
        <h1 style="font-family:Playfair Display,serif;font-size:52px;">
            About ColorizeAI V3
        </h1>
        <p style="color:#C5BEDB;font-size:17px;">
            Where artificial intelligence meets the art of remembering.
        </p>
    </div>

    <div class="about-card">
        <h2>Our Project</h2>
        <p style="color:#C7C0D9;line-height:1.9;">
            ColorizeAI V3 is an AI-powered image colorization application
            that transforms grayscale photographs into visually appealing
            color images. It uses the DDColor Artistic deep learning model
            to predict suitable colours while preserving important
            photographic details.
        </p>
    </div>

    <div class="about-card">
        <h2>Technology Behind the Experience</h2>
        <p style="color:#C7C0D9;line-height:1.9;">
            Python · PyTorch · DDColor Artistic · Streamlit · OpenCV ·
            NumPy · Hugging Face
        </p>
    </div>

    <div class="about-card">
        <h2>Our Objective</h2>
        <p style="color:#C7C0D9;line-height:1.9;">
            To make AI-powered image colorization accessible through
            a simple, interactive and user-friendly web application.
        </p>
    </div>

    <p style="text-align:center;color:#9C94B3;margin-top:40px;">
        ColorizeAI V3 · Powered by DDColor Artistic
    </p>
    """, unsafe_allow_html=True)
