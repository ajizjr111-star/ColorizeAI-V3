
# ==============================================
# COLORIZEAI V3 — GLOBAL VISUAL CONTRAST FIX
# ==============================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background: linear-gradient(
        135deg,
        #F8F6FF 0%,
        #F0EBFF 55%,
        #FAF9FF 100%
    ) !important;
    color: #30264A !important;
}

/* Main content width */
.block-container {
    max-width: 1180px;
    padding-top: 1.5rem;
    padding-bottom: 4rem;
}

/* Headings */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #30204F !important;
    opacity: 1 !important;
}

/* General text */
.stApp p,
.stApp label,
.stApp span,
.stApp .stMarkdown,
.stApp .stCaption,
.stApp [data-testid="stCaptionContainer"] {
    color: #403957;
}

/* Hero title */
.hero-title {
    color: #30204F !important;
    -webkit-text-fill-color: #30204F !important;
}

/* Section labels */
.section-label {
    color: #7651C9 !important;
    font-weight: 800;
    letter-spacing: 3px;
}

/* Navigation */
div[data-testid="stRadio"] label {
    color: #30264A !important;
    font-weight: 700 !important;
}

/* Upload area */
div[data-testid="stFileUploader"] {
    background: #FFFFFF !important;
    border: 1.5px dashed #A58AE8 !important;
    border-radius: 20px !important;
    padding: 20px !important;
}

/* Upload instructions */
div[data-testid="stFileUploader"] label,
div[data-testid="stFileUploader"] span,
div[data-testid="stFileUploader"] small,
div[data-testid="stFileUploader"] section {
    color: #30264A !important;
}

/* Upload button */
div[data-testid="stFileUploader"] button {
    background: #6541B8 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
}

/* Cards */
.feature-card,
.empty-state,
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border: 1px solid #E3DAF7 !important;
    border-radius: 20px !important;
    color: #30264A !important;
}

/* Card text */
.feature-card h3,
.feature-card p,
.empty-state h2,
.empty-state p {
    color: #30264A !important;
}

/* Main buttons */
.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(
        110deg,
        #6944BD,
        #9268DF
    ) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.7rem 1.3rem !important;
    font-weight: 700 !important;
    transition: all 0.2s ease;
}

/* Button hover */
.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #54349E !important;
    color: #FFFFFF !important;
    transform: translateY(-2px);
}

/* Input fields */
.stTextInput input,
.stTextArea textarea,
.stSelectbox div[data-baseweb="select"] {
    background: #FFFFFF !important;
    color: #30264A !important;
    border-radius: 10px !important;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 14px !important;
}

/* Images */
div[data-testid="stImage"] img {
    border-radius: 16px !important;
}

/* Comparison section */
div[data-testid="stHorizontalBlock"] {
    color: #30264A;
}

/* Dividers */
hr {
    border-color: #E3DAF7 !important;
}

/* Footer and menu */
#MainMenu,
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# END OF GLOBAL VISUAL CONTRAST FIX
