"""
Entry point: the landing page and the navigation menu shared by every page.

Run with ``streamlit run main.py``.
"""
import streamlit as st
import sys
import os
import threading
import traceback


def _serialise_mathtext() -> None:
    """Let only one figure at a time use Matplotlib's mathtext parser.

    The parser (pyparsing) is not thread-safe.  Streamlit runs every browser
    session, and a rerun started while the previous run is still drawing, in
    its own thread; two threads rendering tick labels such as 10^0 at the same
    time raised "ParseException: Expected end of text".  A process-wide lock
    around the parser removes the race; it costs nothing when only one figure
    is drawn."""
    try:
        import matplotlib.mathtext as _mt
        if getattr(_mt.MathTextParser.parse, "_locked", False):
            return
        _lock = threading.RLock()
        _orig = _mt.MathTextParser.parse

        def parse(self, *args, **kwargs):
            with _lock:
                return _orig(self, *args, **kwargs)
        parse._locked = True
        _mt.MathTextParser.parse = parse
    except Exception:                                           # noqa: BLE001
        pass


_serialise_mathtext()


# Page configuration
st.set_page_config(
    page_title="Seismological Data Analysis Application",
    page_icon=os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "app_logo.png"),
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .module-card {
        padding: 1.5rem;
        border-radius: 10px;
        border: 2px solid #e0e0e0;
        transition: all 0.3s;
        height: 100%;
    }
    .module-card:hover {
        border-color: #1f77b4;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .module-title {
        font-size: 1.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .module-description {
        color: #666;
        margin-bottom: 1rem;
    }
    .feature-list {
        list-style: none;
        padding: 0;
    }
    .feature-list li:before {
        content: "✓ ";
        color: #4CAF50;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Application logo (globe with a seismogram) and name, shown above the navigation on every page
import base64 as _b64
_LOGO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "app_logo.svg")
try:
    with open(_LOGO_PATH, "rb") as _f:
        LOGO_URI = "data:image/svg+xml;base64," + _b64.b64encode(_f.read()).decode()
except OSError:
    LOGO_URI = ""
st.markdown(f"""
    <style>
    [data-testid="stSidebarNav"]::before {{
        content: "Seismological Data Analysis Application";
        display: block;
        min-height: 2.9rem;
        padding: 0.35rem 0.4rem 0.6rem 3.4rem;
        margin: 0 0 0.6rem 0;
        background: url("{LOGO_URI}") no-repeat 0.3rem 0.2rem / 2.7rem 2.7rem;
        font-size: 1.05rem;
        font-weight: 700;
        line-height: 1.3;
        border-bottom: 1px solid rgba(128, 128, 128, 0.3);
    }}
    /* every page in the menu: bold, on a shaded rounded box like the open page */
    [data-testid="stSidebarNavLink"] {{
        background-color: color-mix(in srgb, currentColor 8%, transparent);
        border-radius: 0.5rem;
        margin-bottom: 0.25rem;
    }}
    [data-testid="stSidebarNavLink"] span {{
        font-weight: 700 !important;
    }}
    [data-testid="stSidebarNavLink"][aria-current="page"] {{
        background-color: color-mix(in srgb, currentColor 16%, transparent);
    }}
    /* tabs on every page: bold labels on shaded rounded boxes, like the menu;
       the row wraps instead of scrolling when the labels are long.
       Streamlit 1.65 draws tabs with react-aria: tab = [data-testid="stTab"],
       row = [role="tablist"], selected tab = [aria-selected="true"]. */
    [data-testid="stTabs"] [role="tablist"] {{
        gap: 0.4rem !important;
        flex-wrap: wrap !important;
        overflow: visible !important;
        padding-bottom: 0.35rem !important;
    }}
    [data-testid="stTabs"] [role="tablist"]::after {{
        display: none !important;
    }}
    [data-testid="stTab"] {{
        background-color: color-mix(in srgb, currentColor 8%, transparent) !important;
        border: 1px solid transparent !important;
        border-radius: 0.5rem !important;
        padding: 0.15rem 0.85rem !important;
    }}
    [data-testid="stTab"] p, [data-testid="stTab"] span {{
        font-weight: 700 !important;
    }}
    [data-testid="stTab"]:hover {{
        background-color: color-mix(in srgb, currentColor 13%, transparent) !important;
    }}
    [data-testid="stTab"][aria-selected="true"],
    [data-testid="stTab"][data-selected="true"] {{
        background-color: color-mix(in srgb, currentColor 18%, transparent) !important;
        border-color: color-mix(in srgb, currentColor 35%, transparent) !important;
    }}
    [data-testid="stTab"] .react-aria-SelectionIndicator {{
        display: none !important;
    }}
    </style>
""", unsafe_allow_html=True)


def home():
    """Landing page."""
    
    # Header
    st.markdown(f'<div class="main-header"><img src="{LOGO_URI}" alt="" style="height:3.4rem;vertical-align:middle;margin-right:0.6rem">Seismological Data Analysis Application</div>', unsafe_allow_html=True)
    st.markdown("### An open-source Python framework for the analysis of local earthquakes")
    st.markdown("---")
    
    # Introduction
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.markdown("""
        **Welcome to the Seismological Data Analysis Application**
        
        Each analysis is a tested Python library. Each page gathers the settings, calls its
        library and displays the result; the same functions can be called from scripts.
        """)
    
    with col2:
        st.metric("Modules", "6")
    with col3:
        st.metric("ML Models", "5", help="PhaseNet, EQTransformer, source-parameter CNN, "
                  "ML starting location, trace-QC anomaly model")
    
    st.markdown("---")
    
    # Module Cards
    st.markdown("## 📚 Available Modules")
    
    # Define modules
    modules = [
        {
            "title": "📍 Earthquake Location",
            "icon": "📍",
            "description": "Locate seismic events using classical and ML-enhanced methods",
            "features": [
                "Automatic phase picking (PhaseNet, EQTransformer, GPD, EQTP via SeisBench; STA/LTA)",
                "Probabilistic oct-tree search (NonLinLoc-style) + Levenberg-Marquardt",
                "ML starting location trained on this network's synthetic travel times",
                "Bayesian MCMC over hypocentre, velocity and error scale",
                "Uncertainty ellipsoids and engine comparison"
            ],
            "page": "pages/1_📍_Earthquake_Location.py",
            "status": "✅ Available"
        },
        {
            "title": "📊 Source Parameters",
            "icon": "📊",
            "description": "Estimate source parameters using Brune model and ML methods",
            "features": [
                "Brune spectral fitting with t* and site terms",
                "Iterative Bayesian MCMC (IB-SPE)",
                "1-D CNN ensemble for Omega0, fc, t* (simulation-trained)",
                "CNN vs MCMC comparison on the same spectra",
                "Uncertainty propagated to Mw and stress drop"
            ],
            "page": "pages/2_📊_Source_Parameters.py",
            "status": "✅ Available"
        },
        {
            "title": "🌊 Moment Tensor Inversion",
            "icon": "🌊",
            "description": "Full-waveform moment tensors from discrete-wavenumber Green's functions",
            "features": [
                "Green's functions by discrete wavenumber integration",
                "Validated against the exact whole-space solution",
                "Full, deviatoric or double-couple inversion",
                "Depth resolved from the waveforms, with the whole curve",
                "Jackknife and bootstrap: is the CLVD real?",
                "Source type on the Tape & Tape lune; QuakeML export"
            ],
            "page": "pages/3_🌊_Moment_Tensor.py",
            "status": "✅ Available"
        },
        {
            "title": "📡 Receiver Function",
            "icon": "📡",
            "description": "Analyze crustal structure using receiver functions",
            "features": [
                "Three deconvolution methods (water-level, iterative, multitaper)",
                "H-κ stacking with bootstrap confidence intervals",
                "Interactive trace review with a decision log",
                "CCP depth migration and stacking",
                "Joint inversion with surface-wave dispersion",
                "Full provenance and one-click reproduction"
            ],
            "page": "pages/4_📡_Receiver_Function.py",
            "status": "✅ Available"
        },
        {
            "title": "📐 Focal Mechanism",
            "icon": "📐",
            "description": "First-motion and amplitude-ratio mechanisms with an ensemble uncertainty",
            "features": [
                "Polarities and S/P amplitude ratios",
                "Probabilistic polarity likelihood (near-nodal aware)",
                "Velocity and hypocentre ensembles (HASH-style)",
                "Honest uncertainty: the acceptable solutions are drawn",
                "Michael stress inversion with a bootstrap",
                "QuakeML, FOCMEC and HASH export"
            ],
            "page": "pages/5_📐_Focal_Mechanism.py",
            "status": "✅ Available"
        },
        {
            "title": "🔍 Data Processing",
            "icon": "🔍",
            "description": "Load, process, and analyze seismic waveforms",
            "features": [
                "Waveform loading and format conversion",
                "Response removal, filtering, resampling",
                "Automatic phase picking (SeisBench and STA/LTA)",
                "Trace QC: physical checks + Isolation Forest"
            ],
            "page": "pages/6_🔍_Data_Processing.py",
            "status": "✅ Available"
        }
    ]
    
    # Display modules in grid
    cols = st.columns(3)
    for idx, module in enumerate(modules):
        col = cols[idx % 3]
        with col:
            st.markdown(f"""
            <div class="module-card">
                <div class="module-title">{module['title']}</div>
                <div class="module-description">{module['description']}</div>
                <div><strong>Status:</strong> {module['status']}</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Features
            with st.expander("Features"):
                for feature in module['features']:
                    st.write(f"• {feature}")
            
            # Navigation button
            if module['status'] == "✅ Available":
                if st.button(f"Open {module['title']}", key=f"btn_{idx}"):
                    st.switch_page(module['page'])
    
    st.markdown("---")
    
    # Quick Start Guide
    col_guide, col_button = st.columns([3, 1])
    with col_guide:
        st.markdown("### 📖 New here?")
        st.markdown(
            "The **User Guide** walks through the whole platform step by step, including "
            "a five-minute tour that runs the receiver-function workflow on synthetic "
            "data with a known answer — so you learn the interface and check your "
            "installation at the same time."
        )
        st.markdown(
            "**No data of your own yet?** Real, open recordings with catalogue values "
            "for comparison are built in: a Mw 4.5 Ridgecrest aftershock recorded by "
            "32 stations, loaded in **Data Processing → 📂 Load Waveforms & "
            "StationXML** and passed from there to Location, Source Parameters, "
            "Moment Tensor and Focal Mechanism; and 275 teleseismic events at station "
            "RAYN in Saudi Arabia, opened in Receiver Function."
        )
    with col_button:
        if st.button("Open 📖 User Guide", key="btn_user_guide", type="primary"):
            st.switch_page("pages/0_📖_User_Guide.py")

    with st.expander("🚀 Quick Start"):
        st.markdown("""
        ### Typical routes through the platform

        **Crustal structure**
        1. **Prepare data**: Data Processing — extract, convert, condition your waveforms
        2. **Open a project**: Receiver Function — create a project folder that holds everything
        3. **Bring records in** (tab 1): download from an FDSN data centre, upload miniSEED
           with StationXML, or load the synthetic demo or the example station
        4. **Pre-process** (tab 2): filter, rotate and screen the records by signal-to-noise
        5. **Deconvolve and review** (tab 3): run the deconvolution, then accept and reject
           with reasons, all logged
        6. **Measure** (tabs 4–5): H-κ stacking with bootstrap uncertainty, and
           common-conversion-point cross-sections

        **Source parameters**
        1. **Prepare data**: Data Processing — response removal and QC culling
        2. **Locate**: Earthquake Location — automatic or manual picking, classical or probabilistic
        3. **Estimate**: Source Parameters — Brune model, MCMC, or the iterative Bayesian scheme
        4. **Check**: the AI Dashboard flags anomalies; the About & Help tab documents the assumptions

        ### ML/AI features

        - **Automatic phase picking** — PhaseNet, EQTransformer, GPD and EQTP through SeisBench, and STA/LTA
        - **ML source parameters** — a CNN ensemble reads each station spectrum and returns
          Omega0, fc and t* with uncertainties; Mw and stress drop follow from the same physics as MCMC
        - **ML starting location** — a model trained on synthetic travel times for your own network
        - **Trace QC** — physical checks (SNR, clipping, spikes, hum, drift) plus an anomaly score

        ### Tips

        - Receiver-function projects are stored on disk, so no work is lost when the browser is closed
        - Other modules keep their results in memory, so results should be exported before the session ends
        - All plots are interactive (zoom, pan, hover)
        - Hover the ⓘ beside any parameter to see what it does and when to change it
        - Load the 🧪 example data in Data Processing (Receiver Function: its own example project) to practise before loading your own data
        """)
    
    # Sidebar
    with st.sidebar:
        st.subheader("About")
        st.info("""
        **Developers:** Musa A. Tijani and Ali K. Abdelfattah

        **Version:** 1.0.0
        
        **Framework:** Streamlit
        
        **ML/AI:** PyTorch, SeisBench, scikit-learn
        """)
        
        st.markdown("---")
        
        st.subheader("Settings")
        from utils.app_theme import theme_selector

        theme_selector()

PAGES = {
    "": [
        st.Page(home, title="Home", icon="🏠", default=True),
        st.Page("pages/0_📖_User_Guide.py", title="User Guide", icon="📖"),
    ],
    "Analysis modules": [
        st.Page("pages/6_🔍_Data_Processing.py", title="Data Processing", icon="🔍"),
        st.Page("pages/1_📍_Earthquake_Location.py", title="Earthquake Location", icon="📍"),
        st.Page("pages/2_📊_Source_Parameters.py", title="Source Parameters", icon="📊"),
        st.Page("pages/3_🌊_Moment_Tensor.py", title="Moment Tensor", icon="🌊"),
        st.Page("pages/5_📐_Focal_Mechanism.py", title="Focal Mechanism", icon="📐"),
        st.Page("pages/4_📡_Receiver_Function.py", title="Receiver Function", icon="📡"),
    ],
}

try:
    st.navigation(PAGES).run()
except Exception as _exc:                                       # noqa: BLE001
    # Streamlit's own stop and rerun signals derive from BaseException and pass
    # through.  Anything else is shown as a short message, with the details
    # available on request, instead of a full traceback across the page.
    st.error("This step could not be completed. If a button was pressed or a selection "
             "changed while the page was still working (running indicator at the top "
             "right), wait until it stops and repeat the last action. If the message "
             "returns, the details below identify the cause.")
    with st.expander("Technical details"):
        st.code("".join(traceback.format_exception(type(_exc), _exc, _exc.__traceback__)))

