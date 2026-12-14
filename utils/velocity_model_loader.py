"""
velocity_model_loader.py

Implements:
1) VelocityModelManager with:
   - 4 preset models (Saudi Arabia, Global, Oceanic, Continental)
   - load from .txt/.dat/.csv files
   - parse pasted text
2) render_velocity_model_ui(proj):
   - preset selector (dropdown)
   - file uploader
   - paste text area
   - show current model table
   - updates proj.velocity_model immediately on load
"""

from __future__ import annotations

import io
import csv
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import streamlit as st

try:
    import pandas as pd  # optional (tabular display of the model)
except Exception:
    pd = None


Layer = Dict[str, float]
VelocityModel = Dict[str, Any]  # expects at least {'layers': List[Layer]}


def _is_comment_or_empty(line: str) -> bool:
    s = line.strip()
    return (not s) or s.startswith("#") or s.startswith("//") or s.startswith(";") or s.startswith("%")


def _as_float(x: str) -> float:
    # Allow commas in numbers like "1,000" (rare), remove them
    return float(x.replace(",", ""))


@dataclass
class VelocityModelManager:
    """
    Manage velocity model loading, validation, and storage.

    Model format:
        {
          'name': 'Some Name',
          'layers': [
              {'depth_km': 0.0, 'vp_kms': 5.8, 'vs_kms': 3.36},
              ...
          ]
        }
    """

    # Required: 4 presets
    PRESET_MODELS: Dict[str, List[Layer]] = None

    current_model: Optional[VelocityModel] = None
    current_name: str = "None"

    def __post_init__(self) -> None:
        if self.PRESET_MODELS is None:
            # Preset models:
            # - "Saudi Arabia": layered crustal model, consistent with the ProjectState default.
            # - "Global" is a generic global-average style.
            # - "Oceanic" is a thin crust / fast mantle-top style.
            # - "Continental" is a thicker crust style.
            self.PRESET_MODELS = {
                "Saudi Arabia": [
                    {"depth_km": 0.0, "vp_kms": 5.80, "vs_kms": 3.36},
                    {"depth_km": 5.6, "vp_kms": 6.50, "vs_kms": 3.75},
                    {"depth_km": 16.0, "vp_kms": 6.70, "vs_kms": 3.85},
                    {"depth_km": 20.0, "vp_kms": 7.19, "vs_kms": 4.15},
                    {"depth_km": 35.0, "vp_kms": 8.05, "vs_kms": 4.48},
                ],
                "Global": [
                    {"depth_km": 0.0, "vp_kms": 5.60, "vs_kms": 3.20},
                    {"depth_km": 10.0, "vp_kms": 6.20, "vs_kms": 3.55},
                    {"depth_km": 20.0, "vp_kms": 6.70, "vs_kms": 3.85},
                    {"depth_km": 35.0, "vp_kms": 8.00, "vs_kms": 4.45},
                ],
                "Oceanic": [
                    {"depth_km": 0.0, "vp_kms": 5.00, "vs_kms": 2.90},
                    {"depth_km": 2.0, "vp_kms": 6.50, "vs_kms": 3.70},
                    {"depth_km": 7.0, "vp_kms": 7.90, "vs_kms": 4.40},
                    {"depth_km": 20.0, "vp_kms": 8.10, "vs_kms": 4.50},
                ],
                "Continental": [
                    {"depth_km": 0.0, "vp_kms": 5.90, "vs_kms": 3.40},
                    {"depth_km": 10.0, "vp_kms": 6.30, "vs_kms": 3.60},
                    {"depth_km": 20.0, "vp_kms": 6.70, "vs_kms": 3.85},
                    {"depth_km": 35.0, "vp_kms": 8.00, "vs_kms": 4.45},
                    {"depth_km": 45.0, "vp_kms": 8.10, "vs_kms": 4.50},
                ],
            }

    def list_presets(self) -> List[str]:
        return list(self.PRESET_MODELS.keys())

    # -----------------------------
    # Validation / normalization
    # -----------------------------
    def _normalize_layers(self, layers: List[Layer]) -> List[Layer]:
        cleaned: List[Layer] = []
        for lyr in layers:
            try:
                d = float(lyr["depth_km"])
                vp = float(lyr["vp_kms"])
                vs = float(lyr["vs_kms"])
            except Exception:
                continue

            if d < 0:
                continue
            if vp <= 0 or vs <= 0:
                continue

            cleaned.append({"depth_km": d, "vp_kms": vp, "vs_kms": vs})

        cleaned.sort(key=lambda x: x["depth_km"])

        # Remove duplicate depths (keep last occurrence)
        dedup: Dict[float, Layer] = {}
        for lyr in cleaned:
            dedup[lyr["depth_km"]] = lyr
        cleaned = [dedup[k] for k in sorted(dedup.keys())]

        if len(cleaned) < 2:
            raise ValueError(f"Need at least 2 layers; got {len(cleaned)}.")

        return cleaned

    def _build_model(self, name: str, layers: List[Layer]) -> VelocityModel:
        norm = self._normalize_layers(layers)
        return {"name": name, "layers": norm}

    # -----------------------------
    # Preset loading
    # -----------------------------
    def load_preset(self, name: str) -> VelocityModel:
        if name not in self.PRESET_MODELS:
            raise ValueError(f"Unknown preset model: {name}")
        model = self._build_model(name, self.PRESET_MODELS[name])
        self.current_model = model
        self.current_name = name
        return model

    # -----------------------------
    # Text parsing
    # -----------------------------
    def parse_pasted_text(self, text: str, name: str = "Pasted Model") -> VelocityModel:
        """
        Accepts either whitespace-delimited or comma-delimited lines.

        Expected per-line format (minimum 3 columns):
            depth_km vp_kms vs_kms

        Examples:
            0.0  5.8  3.36
            10.0 6.4  3.7

        Comments/blank lines ignored: #, //, ;, %
        """
        layers: List[Layer] = []

        for raw in text.splitlines():
            if _is_comment_or_empty(raw):
                continue

            line = raw.strip()

            # Decide delimiter: if it contains commas, treat as CSV-like
            if "," in line:
                parts = [p.strip() for p in line.split(",") if p.strip()]
            else:
                parts = [p for p in line.split() if p]

            if len(parts) < 3:
                continue

            try:
                depth = _as_float(parts[0])
                vp = _as_float(parts[1])
                vs = _as_float(parts[2])
                layers.append({"depth_km": depth, "vp_kms": vp, "vs_kms": vs})
            except Exception:
                # ignore malformed row
                continue

        model = self._build_model(name, layers)
        self.current_model = model
        self.current_name = name
        return model

    # -----------------------------
    # File loading
    # -----------------------------
    def _parse_csv_text(self, text: str) -> List[Layer]:
        """
        CSV supports:
        - With headers: depth_km,vp_kms,vs_kms
        - Without headers: depth_km,vp_kms,vs_kms as first 3 columns
        """
        layers: List[Layer] = []

        f = io.StringIO(text)
        reader = csv.reader(f)

        rows = []
        for row in reader:
            if not row:
                continue
            # handle comment lines in CSV
            if row and row[0].strip().startswith("#"):
                continue
            rows.append([c.strip() for c in row if c is not None])

        if not rows:
            return layers

        # Detect header
        header = [c.lower() for c in rows[0]]
        has_header = ("depth_km" in header) and ("vp_kms" in header) and ("vs_kms" in header)

        if has_header:
            idx_depth = header.index("depth_km")
            idx_vp = header.index("vp_kms")
            idx_vs = header.index("vs_kms")
            data_rows = rows[1:]
            for r in data_rows:
                if len(r) <= max(idx_depth, idx_vp, idx_vs):
                    continue
                try:
                    layers.append(
                        {
                            "depth_km": _as_float(r[idx_depth]),
                            "vp_kms": _as_float(r[idx_vp]),
                            "vs_kms": _as_float(r[idx_vs]),
                        }
                    )
                except Exception:
                    continue
        else:
            # assume first three columns are depth, vp, vs
            for r in rows:
                if len(r) < 3:
                    continue
                try:
                    layers.append(
                        {
                            "depth_km": _as_float(r[0]),
                            "vp_kms": _as_float(r[1]),
                            "vs_kms": _as_float(r[2]),
                        }
                    )
                except Exception:
                    continue

        return layers

    def load_from_bytes(self, data: bytes, filename: str = "uploaded_model.txt") -> VelocityModel:
        """
        Load model from uploaded file bytes.
        Supports: .txt, .dat, .vel (text with columns) and .csv.
        """
        try:
            text = data.decode("utf-8")
        except Exception:
            # fallback: latin-1
            text = data.decode("latin-1", errors="ignore")

        lname = filename.lower()
        if lname.endswith(".csv"):
            layers = self._parse_csv_text(text)
            model = self._build_model(filename, layers)
        else:
            model = self.parse_pasted_text(text, name=filename)

        self.current_model = model
        self.current_name = filename
        return model


def _model_to_dataframe(model: Optional[VelocityModel]):
    if not model or "layers" not in model:
        return None

    layers = model.get("layers", [])
    if pd is None:
        # Streamlit can accept dict-of-lists as well
        return {
            "depth_km": [l.get("depth_km") for l in layers],
            "vp_kms": [l.get("vp_kms") for l in layers],
            "vs_kms": [l.get("vs_kms") for l in layers],
            "vp_vs": [
                (l.get("vp_kms") / l.get("vs_kms")) if (l.get("vs_kms") not in (None, 0)) else None
                for l in layers
            ],
        }

    df = pd.DataFrame(layers)
    if not df.empty and ("vp_kms" in df.columns) and ("vs_kms" in df.columns):
        df["vp_vs"] = df["vp_kms"] / df["vs_kms"]
    return df


def render_velocity_model_ui(proj) -> None:
    """
    Streamlit UI used by the Earthquake Location page modal.

    Requirements implemented:
    - Preset selector (dropdown with 4 models)
    - File uploader (.txt/.dat/.csv)
    - Paste text area
    - Current model table
    - Updates proj.velocity_model immediately when loaded
    """
    st.subheader("Velocity Model Loader")

    # Persistent manager
    if "vm_manager" not in st.session_state:
        st.session_state.vm_manager = VelocityModelManager()

    manager: VelocityModelManager = st.session_state.vm_manager

    # Sync manager with current project model (if any)
    if getattr(proj, "velocity_model", None) and isinstance(proj.velocity_model, dict) and "layers" in proj.velocity_model:
        manager.current_model = proj.velocity_model
        manager.current_name = proj.velocity_model.get("name", manager.current_name)

    # Input options (preset, file, pasted table) and the current model
    tab1, tab2, tab3, tab4 = st.tabs(
        ["🎯 Preset Models", "📂 Upload File", "📝 Paste Data", "📊 Current Model"]
    )

    with tab1:
        st.caption("Select one of the 4 preset velocity models.")
        preset_name = st.selectbox("Preset model", manager.list_presets(), key="vm_preset_select")
        c1, c2 = st.columns([1, 2])

        if c1.button("Load preset", key="vm_load_preset", use_container_width=True):
            try:
                model = manager.load_preset(preset_name)
                proj.velocity_model = model
                st.success(f"Loaded preset: {preset_name}")
            except Exception as e:
                st.error(str(e))

        # Preview selected preset
        try:
            preview = {"name": preset_name, "layers": manager.PRESET_MODELS[preset_name]}
            st.write("Preview:")
            st.dataframe(_model_to_dataframe(preview), use_container_width=True)
        except Exception:
            pass

    with tab2:
        st.caption("Upload a velocity model file (.txt, .dat, .csv).")
        st.markdown("Expected columns per line/row: `depth_km vp_kms vs_kms` (whitespace or CSV).")

        up = st.file_uploader(
            "Upload file",
            type=["txt", "dat", "csv", "vel"],
            key="vm_file_uploader",
            accept_multiple_files=False,
        )

        if up is not None:
            if st.button("Load file", key="vm_load_file", use_container_width=True):
                try:
                    model = manager.load_from_bytes(up.getvalue(), filename=up.name)
                    proj.velocity_model = model
                    st.success(f"Loaded model from file: {up.name}")
                except Exception as e:
                    st.error(str(e))

    with tab3:
        st.caption("Paste your velocity model as text (one layer per line).")
        st.markdown("Example:\n\n``````")

        pasted = st.text_area(
            "Paste velocity model",
            height=220,
            key="vm_paste_text",
            placeholder="depth_km vp_kms vs_kms\n0.0 5.80 3.36\n5.6 6.50 3.75\n...",
        )

        if st.button("Load pasted text", key="vm_load_paste", use_container_width=True):
            try:
                model = manager.parse_pasted_text(pasted, name="Pasted Model")
                proj.velocity_model = model
                st.success("Loaded model from pasted text.")
            except Exception as e:
                st.error(str(e))

    with tab4:
        current = getattr(proj, "velocity_model", None)
        if not current or "layers" not in current:
            st.info("No velocity model loaded yet. Load a preset, file, or pasted text.")
        else:
            model_name = current.get("name", "Unnamed Model")
            st.write(f"Current model: **{model_name}**")
            st.dataframe(_model_to_dataframe(current), use_container_width=True)
            st.caption(f"Layers: {len(current.get('layers', []))}")
