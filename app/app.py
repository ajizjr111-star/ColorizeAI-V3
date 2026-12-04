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
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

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
# USER INTERFACE
# --------------------------------------------------

st.markdown(
    textwrap.dedent("""
    <div style="text-align:center; padding:35px 0 25px;">
        <div style="color:#B9A5FF; font-size:14px; letter-spacing:4px; font-weight:700;">
            ✦ THE AI PHOTOGRAPHY STUDIO ✦
        </div>
        <h1 style="font-size:58px !important; margin:12px 0;
                   background:linear-gradient(90deg,#FFFFFF,#BDA6FF);
                   -webkit-background-clip:text;
                   -webkit-text-fill-color:transparent;">
            ColorizeAI V3
        </h1>
        <p style="font-size:18px; color:#C7BEDF;">
            Bring timeless memories back to life.
        </p>
        <p style="font-size:12px; letter-spacing:2px; color:#A995DB;">
            POWERED BY DDColor ARTISTIC
        </p>
    </div>
    """),
    unsafe_allow_html=True
)

st.markdown("### ✦ Restore your photograph")
st.caption("Upload a black-and-white image and let AI bring colour back to your memories.")

uploaded_file = st.file_uploader(
    "Upload your black-and-white photograph",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    original_rgb = np.array(image)

    st.markdown("### Original Photograph")

    st.image(
        original_rgb,
        use_container_width=True
    )

    if st.button("✨ Colorize Image", type="primary"):

        try:
            with st.spinner("Loading AI model and colorizing..."):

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

            st.success("Colorization completed!")

            st.markdown("### Before & After Comparison")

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

            result_image = Image.fromarray(output_rgb)

            from io import BytesIO

            buffer = BytesIO()
            result_image.save(buffer, format="PNG")

            st.download_button(
                label="⬇️ Download Colorized Image",
                data=buffer.getvalue(),
                file_name="colorizeai_v3_result.png",
                mime="image/png"
            )

        except Exception as error:
            st.error(f"Colorization failed: {error}")

st.markdown("---")
st.caption("ColorizeAI V3 | Powered by DDColor Artistic")
