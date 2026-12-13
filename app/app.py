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
        #MainMenu, footer { visibility: hidden; }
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
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_page_theme(page):
    if page in ("Home", "About"):
        st.markdown(
            """
            <style>
            .stApp {
                background:
                    radial-gradient(ellipse at 50% 0%, #30265C 0%, transparent 48%),
                    linear-gradient(145deg, #101020, #0B0B14 78%) !important;
                color: #F7F4FF !important;
            }
            .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
                color: #F2EDFF !important;
            }
            .stApp p, .stApp label, .stApp [data-testid="stCaptionContainer"] {
                color: #C8C0DC !important;
            }
            .eyebrow { color: #B9A1FF !important; }
            .hero-title {
                background: linear-gradient(90deg,#FFFFFF,#C8B5FF,#A68AFF);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }
            .hero-copy { color: #C9C1DC !important; }
            .feature-card {
                background: linear-gradient(145deg,rgba(126,99,193,.19),rgba(255,255,255,.035));
                border: 1px solid rgba(191,168,255,.22);
            }
            .feature-card h3 { color: #F0E9FF !important; }
            .feature-card p { color: #C8C0DC !important; }
            div[data-testid="stRadio"] label { color: #F0E9FF !important; }
            .stButton > button, .stDownloadButton > button {
                background: linear-gradient(110deg,#7655D0,#A078E9) !important;
                color: white !important;
                border: 0 !important;
            }
            .stButton > button:hover, .stDownloadButton > button:hover {
                background: #6243B5 !important;
                color: white !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <style>
            .stApp {
                background: linear-gradient(135deg,#F8F6FF 0%,#F0EBFF 55%,#FAF9FF 100%) !important;
                color: #30264A !important;
            }
            .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
                color: #30204F !important;
                opacity: 1 !important;
            }
            .stApp p, .stApp label, .stApp [data-testid="stCaptionContainer"] {
                color: #403957 !important;
            }
            .eyebrow { color: #7651C9 !important; }
            div[data-testid="stRadio"] label {
                color: #30264A !important;
                font-weight: 700 !important;
            }
            div[data-testid="stFileUploader"] {
                background: #FFFFFF !important;
                border: 1.5px dashed #A58AE8 !important;
                border-radius: 20px !important;
                padding: 18px !important;
            }
            div[data-testid="stFileUploader"] label,
            div[data-testid="stFileUploader"] span,
            div[data-testid="stFileUploader"] small {
                color: #30264A !important;
            }
            div[data-testid="stFileUploader"] button {
                background: #6541B8 !important;
                color: #FFFFFF !important;
                border: none !important;
                border-radius: 10px !important;
            }
            .stButton > button, .stDownloadButton > button {
                background: linear-gradient(110deg,#6944BD,#9268DF) !important;
                color: #FFFFFF !important;
                border: none !important;
            }
            .stButton > button:hover, .stDownloadButton > button:hover {
                background: #54349E !important;
                color: #FFFFFF !important;
            }
            div[data-testid="stAlert"] { border-radius: 14px !important; }
            </style>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# NAVIGATION
# ============================================================

inject_global_css()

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
                    <div style="font-size:30px;color:#B9A1FF;">{symbol}</div>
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
                    <div style="font-size:30px;color:#B9A1FF;font-weight:800;">{num}</div>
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
        <div style="padding:30px 0 18px;">
            <div class="eyebrow">YOUR CREATIVE WORKSPACE</div>
            <h1 style="font-family:Playfair Display,serif;font-size:44px;margin:8px 0;">
                AI Colorization Studio
            </h1>
            <p style="font-size:16px;">
                Upload a photograph or take a picture with your device camera.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Choose the input method. st.camera_input captures a still photograph
    # through the browser; the browser will ask for camera permission.
    input_method = st.radio(
        "Choose how to add your photograph",
        ["Upload image", "Take a photo"],
        horizontal=True,
        key="v3_input_method",
    )

    image_file = None
    if input_method == "Upload image":
        image_file = st.file_uploader(
            "Choose your black-and-white photograph",
            type=["jpg", "jpeg", "png", "webp"],
            key="v3_image_upload",
            help="Supported formats: JPG, JPEG, PNG and WEBP.",
        )
    else:
        st.info(
            "Allow camera access when your browser asks. Position the photograph "
            "inside the camera frame and capture it."
        )
        image_file = st.camera_input(
            "Capture a photograph",
            key="v3_camera_capture",
        )

    if image_file is None:
        if input_method == "Upload image":
            empty_message = "Upload a JPG, PNG or WEBP photograph to begin."
        else:
            empty_message = "Your captured photograph will appear here."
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
                <h3 style="color:#30204F !important;margin:10px 0;">
                    Ready to bring your memories to life?
                </h3>
                <p style="color:#625873 !important;">{empty_message}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        try:
            # Read the same bytes for uploads and camera captures.
            image_bytes = image_file.getvalue()

            # Apply EXIF orientation so phone/camera photos are not rotated.
            with Image.open(BytesIO(image_bytes)) as opened_image:
                image = ImageOps.exif_transpose(opened_image).convert("RGB")
                original_rgb = np.array(image)

            if original_rgb.size == 0:
                raise ValueError("The selected image is empty.")

        except Exception as exc:
            st.error(f"Unable to read this image: {exc}")
            st.stop()

        # A content hash avoids stale results when a different photo is
        # selected, even if two photos have the same filename.
        image_signature = hashlib.sha256(image_bytes).hexdigest()
        if st.session_state.get("upload_signature") != image_signature:
            st.session_state.upload_signature = image_signature
            st.session_state.pop("colorized_output", None)

        st.markdown("#### Original photograph")
        st.image(original_rgb, width="stretch")

        st.caption(
            f"Image size: {image.width:,} × {image.height:,} pixels · "
            "The original aspect ratio is preserved."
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

                    # The existing DDColor pipeline expects an OpenCV-style
                    # BGR image. Keep this conversion to preserve its contract.
                    image_bgr = cv2.cvtColor(
                        original_rgb, cv2.COLOR_RGB2BGR
                    )
                    output_bgr = pipeline.process(image_bgr)

                    if output_bgr is None or output_bgr.size == 0:
                        raise RuntimeError(
                            "The colorization model returned an empty image."
                        )

                    output_rgb = cv2.cvtColor(
                        output_bgr, cv2.COLOR_BGR2RGB
                    )
                    st.session_state.colorized_output = output_rgb

                st.success("Your photograph has been colorized!")

            except Exception as error:
                st.error(f"Colorization failed: {error}")
                st.exception(error)

        if "colorized_output" in st.session_state:
            output_rgb = st.session_state.colorized_output

            # Guard against showing an old result if the current input changes.
            if output_rgb.shape[:2] == original_rgb.shape[:2]:
                st.markdown("---")
                st.markdown("#### Before & after comparison")
                image_comparison(
                    img1=Image.fromarray(original_rgb),
                    img2=Image.fromarray(output_rgb),
                    label1="Original",
                    label2="ColorizeAI V3",
                    width=1000,
                    starting_position=50,
                    show_labels=True,
                    make_responsive=True,
                )

                result_buffer = BytesIO()
                Image.fromarray(output_rgb).save(
                    result_buffer, format="PNG", optimize=True
                )

                st.download_button(
                    "↓ Download Colorized Photograph",
                    data=result_buffer.getvalue(),
                    file_name="colorizeai_v3_result.png",
                    mime="image/png",
                    use_container_width=True,
                    key="v3_download_result",
                )
            else:
                st.info("Please colorize the currently selected photograph again.")

    st.markdown(
        "<p style='text-align:center;color:#716781 !important;margin-top:40px;'>"
        "AI-generated colours are interpretations and may not exactly match "
        "the original photograph. Small accessories and fine details can be "
        "ambiguous to an AI model.</p>",
        unsafe_allow_html=True,
    )


# ============================================================
# ABOUT PAGE
# ============================================================

elif page == "About":
    # Force readable dark typography on the light About-page cards.
    # This scoped CSS overrides any dark-theme styles retained by Streamlit.
    st.markdown(
        """
        <style>
        .stApp .about-page .feature-card {
            background: #FFFFFF !important;
            color: #30264A !important;
            border: 1px solid #E3DAF7 !important;
        }
        .stApp .about-page .feature-card h3,
        .stApp .about-page h1,
        .stApp .about-page h2,
        .stApp .about-page h4 {
            color: #30204F !important;
            -webkit-text-fill-color: #30204F !important;
            opacity: 1 !important;
        }
        .stApp .about-page .feature-card p,
        .stApp .about-page .feature-card li,
        .stApp .about-page .feature-card strong,
        .stApp .about-page > p,
        .stApp .about-page > div p {
            color: #403957 !important;
            -webkit-text-fill-color: #403957 !important;
            opacity: 1 !important;
        }
        .stApp .about-page .eyebrow {
            color: #7651C9 !important;
            -webkit-text-fill-color: #7651C9 !important;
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
            <p class="hero-copy" style="color:#625873 !important;">
                Bringing a fresh perspective to treasured black-and-white photographs
                through the creative possibilities of artificial intelligence.
            </p>
        </div>

        <div class="feature-card" style="background:#FFFFFF;border:1px solid #E3DAF7;margin-bottom:18px;">
            <div class="eyebrow">01 · PROJECT OVERVIEW</div>
            <h3 style="color:#30204F !important;">Every photograph deserves to be remembered.</h3>
            <p style="color:#625873 !important;">
                ColorizeAI V3 is an AI-powered image colorization web application
                designed to transform black-and-white photographs into color images.
                It uses the DDColor Artistic deep learning model to estimate plausible
                colors for objects, textures and regions in an input photograph while
                retaining the image's important visual details.
            </p>
            <p style="color:#625873 !important;">
                The application provides a simple workflow: upload a photograph,
                generate a colorized result, compare the original and processed images,
                and download the result for personal use.
            </p>
        </div>

        <div class="feature-card" style="background:#FFFFFF;border:1px solid #E3DAF7;margin-bottom:18px;">
            <div class="eyebrow">02 · HOW IT WORKS</div>
            <h3 style="color:#30204F !important;">From grayscale to color in a few steps</h3>
            <p style="color:#625873 !important;"><strong>1. Add a photo:</strong> Upload a JPG, JPEG, PNG or WEBP image, or capture a still photograph using your device camera.</p>
            <p style="color:#625873 !important;"><strong>2. Prepare:</strong> The application reads the uploaded image and prepares it for the colorization pipeline.</p>
            <p style="color:#625873 !important;"><strong>3. AI colorization:</strong> The DDColor Artistic model analyses the image and predicts color information.</p>
            <p style="color:#625873 !important;"><strong>4. Compare:</strong> Use the interactive before-and-after slider to inspect the original and colorized versions.</p>
            <p style="color:#625873 !important;"><strong>5. Download:</strong> Save the generated result as a PNG image.</p>
        </div>

        <div class="feature-card" style="background:#FFFFFF;border:1px solid #E3DAF7;margin-bottom:18px;">
            <div class="eyebrow">03 · THE AI MODEL</div>
            <h3 style="color:#30204F !important;">Powered by DDColor Artistic</h3>
            <p style="color:#625873 !important;">
                ColorizeAI V3 uses the DDColor architecture with an artistic model
                configuration. The application loads the trained checkpoint and runs
                inference through the DDColor colorization pipeline. The model is
                configured with a ConvNeXt-L encoder and a MultiScaleColorDecoder.
            </p>
            <p style="color:#625873 !important;">
                The model receives a photograph and predicts two color channels,
                which are used by the colorization pipeline to produce the final
                color image. The deployed application runs on CPU when a CUDA-enabled
                device is not available.
            </p>
        </div>

        <div class="feature-card" style="background:#FFFFFF;border:1px solid #E3DAF7;margin-bottom:18px;">
            <div class="eyebrow">04 · FEATURES</div>
            <h3 style="color:#30204F !important;">A focused, easy-to-use creative workspace</h3>
            <p style="color:#625873 !important;">✦ Multiple image formats: JPG, JPEG, PNG and WEBP.</p>
            <p style="color:#625873 !important;">✦ Image upload and browser-based camera capture.</p>
            <p style="color:#625873 !important;">✦ AI-powered colorization using DDColor Artistic.</p>
            <p style="color:#625873 !important;">✦ Interactive before-and-after image comparison.</p>
            <p style="color:#625873 !important;">✦ PNG download of the generated colorized image.</p>
            <p style="color:#625873 !important;">✦ A browser-based interface that does not require installing a desktop application.</p>
        </div>

        <div class="feature-card" style="background:#FFFFFF;border:1px solid #E3DAF7;margin-bottom:18px;">
            <div class="eyebrow">05 · TECHNOLOGY STACK</div>
            <h3 style="color:#30204F !important;">Tools and technologies</h3>
            <p style="color:#625873 !important;"><strong>Programming language:</strong> Python</p>
            <p style="color:#625873 !important;"><strong>Deep learning:</strong> PyTorch and DDColor Artistic</p>
            <p style="color:#625873 !important;"><strong>Web application:</strong> Streamlit</p>
            <p style="color:#625873 !important;"><strong>Image processing:</strong> OpenCV, NumPy and Pillow</p>
            <p style="color:#625873 !important;"><strong>Model hosting:</strong> Hugging Face</p>
            <p style="color:#625873 !important;"><strong>Deployment and source control:</strong> Streamlit Community Cloud and GitHub</p>
        </div>

        <div class="feature-card" style="background:#FFFFFF;border:1px solid #E3DAF7;margin-bottom:18px;">
            <div class="eyebrow">06 · PURPOSE AND LIMITATIONS</div>
            <h3 style="color:#30204F !important;">Technology as a creative aid</h3>
            <p style="color:#625873 !important;">
                The objective of ColorizeAI V3 is to make AI-assisted photograph
                colorization accessible through a straightforward and interactive
                web experience. It can help users explore how an old photograph
                might look in color and create a new visual interpretation of it.
            </p>
            <p style="color:#625873 !important;">
                Colorization is an AI prediction, not a recovery of the photograph's
                original colors. The generated colors may differ from historical
                reality, and results can vary depending on image quality, lighting,
                contrast and subject matter. Please review the result before treating
                any color as historically accurate.
            </p>
        </div>

        <div style="text-align:center;padding:24px 10px 12px;">
            <div class="eyebrow">COLORIZEAI V3</div>
            <h3 style="font-family:Playfair Display,serif;color:#30204F !important;">A new way to rediscover old memories.</h3>
            <p style="color:#403957 !important;">Powered by DDColor Artistic · Built with Python and Streamlit</p>
        </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
