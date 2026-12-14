"""
Waveform and Inventory Data Loader Module
Supports MSEED, SAC, Full SEED, StationXML, RESP, ZIP archives, and multi-file directories.
"""
import os
import io
import glob
import zipfile
import tempfile
from typing import Union, Optional, List, Dict, Any, Tuple
import obspy
from obspy import Stream, Trace, Inventory, read, read_inventory

def load_waveform(
    file_source: Union[str, os.PathLike, io.BytesIO, bytes],
    format: Optional[str] = None,
    **kwargs
) -> Stream:
    """
    Load seismic waveform data (MiniSEED, SAC, SEED, etc.) into an ObsPy Stream.
    Handles file paths, bytes, file buffers, and ZIP containers.
    
    Args:
        file_source: File path, bytes buffer, or UploadedFile.
        format: Optional format specification ('MSEED', 'SAC', 'GSE2', etc.).
        **kwargs: Additional parameters passed to obspy.read.
        
    Returns:
        obspy.Stream: Stream containing loaded traces.
    """
    # 1. Handle bytes / UploadedFile
    if hasattr(file_source, 'read'):
        # Check if it's a zip archive
        try:
            content = file_source.read()
            if hasattr(file_source, 'seek'):
                file_source.seek(0)
            return load_waveform_from_bytes(content, filename=getattr(file_source, 'name', 'data'), format=format, **kwargs)
        except Exception:
            if hasattr(file_source, 'seek'):
                file_source.seek(0)
            return read(file_source, format=format, **kwargs)

    if isinstance(file_source, bytes):
        return load_waveform_from_bytes(file_source, format=format, **kwargs)

    path_str = str(file_source)

    # 2. If path is a ZIP archive
    if path_str.lower().endswith('.zip') and os.path.isfile(path_str):
        return load_waveforms_from_zip(path_str, format=format, **kwargs)

    # 3. If path is a directory
    if os.path.isdir(path_str):
        return load_waveforms_from_directory(path_str, format=format, **kwargs)

    # 4. Standard file read
    try:
        if format:
            stream = read(path_str, format=format, **kwargs)
        else:
            stream = read(path_str, **kwargs)
        return stream
    except Exception as e:
        raise ValueError(f"Failed to load waveform from '{path_str}': {e}") from e

def load_waveform_from_bytes(
    data_bytes: bytes,
    filename: str = "data",
    format: Optional[str] = None,
    **kwargs
) -> Stream:
    """
    Load waveform from raw bytes. If ZIP, unpacks and reads all seismic traces.
    """
    # Check if ZIP signature (PK\x03\x04)
    if data_bytes.startswith(b'PK\x03\x04'):
        zip_buf = io.BytesIO(data_bytes)
        with zipfile.ZipFile(zip_buf, 'r') as zf:
            st = Stream()
            for name in zf.namelist():
                if name.endswith('/') or name.startswith('__MACOSX'):
                    continue
                try:
                    file_content = zf.read(name)
                    sub_st = read(io.BytesIO(file_content), **kwargs)
                    for tr in sub_st:
                        st.append(tr)
                except Exception:
                    pass
            if len(st) > 0:
                return st

    # Standard stream read from bytes buffer
    buf = io.BytesIO(data_bytes)
    try:
        if format:
            return read(buf, format=format, **kwargs)
        return read(buf, **kwargs)
    except Exception:
        # Try writing to temp file as fallback for formats requiring seekable file descriptors
        suffix = os.path.splitext(filename)[1] if filename else ".mseed"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data_bytes)
            tmp_path = tmp.name
        try:
            st = read(tmp_path, format=format, **kwargs)
            return st
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

def load_waveforms_from_zip(
    zip_path: str,
    format: Optional[str] = None,
    **kwargs
) -> Stream:
    """Load all readable seismic waveform files from inside a ZIP archive."""
    st = Stream()
    with zipfile.ZipFile(zip_path, 'r') as zf:
        for name in zf.namelist():
            if name.endswith('/') or name.startswith('__MACOSX'):
                continue
            try:
                content = zf.read(name)
                sub_st = read(io.BytesIO(content), format=format, **kwargs)
                for tr in sub_st:
                    st.append(tr)
            except Exception:
                continue
    return st

def load_waveforms_from_directory(
    directory_path: str,
    patterns: Optional[List[str]] = None,
    recursive: bool = True,
    format: Optional[str] = None,
    **kwargs
) -> Stream:
    """
    Recursively scan a directory and load all waveform files into a single Stream.
    """
    if patterns is None:
        patterns = ["*.mseed", "*.miniseed", "*.sac", "*.SAC", "*.seed", "*.MSEED", "*.ms"]

    st = Stream()
    found_files = []

    for pat in patterns:
        if recursive:
            found_files.extend(glob.glob(os.path.join(directory_path, "**", pat), recursive=True))
        else:
            found_files.extend(glob.glob(os.path.join(directory_path, pat)))

    for fp in set(found_files):
        try:
            sub = read(fp, format=format, **kwargs)
            for tr in sub:
                st.append(tr)
        except Exception:
            pass

    return st

def load_inventory(
    file_source: Union[str, os.PathLike, io.BytesIO, bytes],
    format: Optional[str] = None,
    **kwargs
) -> Inventory:
    """
    Load station inventory metadata (StationXML, RESP, SC3ML, etc.) into an ObsPy Inventory.
    Automatically harmonizes missing station coordinates from channel coordinates.
    """
    if hasattr(file_source, 'read'):
        content = file_source.read()
        if hasattr(file_source, 'seek'):
            file_source.seek(0)
        return load_inventory_from_bytes(content, format=format, **kwargs)

    if isinstance(file_source, bytes):
        return load_inventory_from_bytes(file_source, format=format, **kwargs)

    path_str = str(file_source)
    try:
        if format:
            inv = read_inventory(path_str, format=format, **kwargs)
        else:
            inv = read_inventory(path_str, **kwargs)
        from .metadata import harmonize_inventory_coordinates
        return harmonize_inventory_coordinates(inv)
    except Exception as e:
        raise ValueError(f"Failed to load station inventory from '{path_str}': {e}") from e

def extract_inventory_from_seed(
    file_source: Union[str, os.PathLike, io.BytesIO, bytes],
    **kwargs
) -> Optional[Inventory]:
    """
    Extract embedded station inventory (networks, stations, channels, responses, PAZ)
    directly from a Full SEED or Dataless SEED container or ZIP archive.
    Automatically backfills station coordinates from channels if station coordinates are 0.0/missing.

    Returns:
        obspy.Inventory if station control headers exist, or None if pure waveform data.
    """
    from .metadata import harmonize_inventory_coordinates

    def _extract_raw() -> Optional[Inventory]:
        # 1. Handle file buffers / bytes
        data_bytes = None
        if hasattr(file_source, 'read'):
            try:
                data_bytes = file_source.read()
            finally:
                if hasattr(file_source, 'seek'):
                    file_source.seek(0)
        elif isinstance(file_source, bytes):
            data_bytes = file_source

        if data_bytes is not None:
            # Check if ZIP container
            if data_bytes.startswith(b'PK\x03\x04'):
                try:
                    zip_buf = io.BytesIO(data_bytes)
                    with zipfile.ZipFile(zip_buf, 'r') as zf:
                        for name in zf.namelist():
                            if name.endswith('/') or name.startswith('__MACOSX'):
                                continue
                            lower = name.lower()
                            if lower.endswith(('.seed', '.dataless', '.xml', '.stationxml')) or 'resp' in lower:
                                try:
                                    sub_content = zf.read(name)
                                    inv = extract_inventory_from_seed(sub_content, **kwargs)
                                    if inv and len(inv) > 0:
                                        return inv
                                except Exception:
                                    continue
                except Exception:
                    pass

            # Direct in-memory parse
            try:
                inv = read_inventory(io.BytesIO(data_bytes), format="SEED", **kwargs)
                if inv and len(inv) > 0:
                    return inv
            except Exception:
                pass

            try:
                inv = read_inventory(io.BytesIO(data_bytes), **kwargs)
                if inv and len(inv) > 0:
                    return inv
            except Exception:
                pass

            # Tempfile parse with .seed extension
            with tempfile.NamedTemporaryFile(suffix=".seed", delete=False) as tmp:
                tmp.write(data_bytes)
                tmp_path = tmp.name
            try:
                try:
                    inv = read_inventory(tmp_path, format="SEED", **kwargs)
                    if inv and len(inv) > 0:
                        return inv
                except Exception:
                    inv = read_inventory(tmp_path, **kwargs)
                    if inv and len(inv) > 0:
                        return inv
            except Exception:
                pass
            finally:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass

            return None

        # 2. Handle file path
        path_str = str(file_source)
        if not os.path.exists(path_str):
            return None

        # If ZIP file
        if path_str.lower().endswith('.zip') and os.path.isfile(path_str):
            try:
                with zipfile.ZipFile(path_str, 'r') as zf:
                    for name in zf.namelist():
                        if name.endswith('/') or name.startswith('__MACOSX'):
                            continue
                        lower = name.lower()
                        if lower.endswith(('.seed', '.dataless', '.xml', '.stationxml')) or 'resp' in lower:
                            try:
                                content = zf.read(name)
                                inv = extract_inventory_from_seed(content, **kwargs)
                                if inv and len(inv) > 0:
                                    return inv
                            except Exception:
                                continue
            except Exception:
                pass
            return None

        # If directory
        if os.path.isdir(path_str):
            for root, _, files in os.walk(path_str):
                for f in files:
                    lower = f.lower()
                    if lower.endswith(('.seed', '.dataless', '.xml', '.stationxml')) or 'resp' in lower:
                        fp = os.path.join(root, f)
                        try:
                            inv = extract_inventory_from_seed(fp, **kwargs)
                            if inv and len(inv) > 0:
                                return inv
                        except Exception:
                            continue
            return None

        # Single file path
        try:
            inv = read_inventory(path_str, format="SEED", **kwargs)
            if inv and len(inv) > 0:
                return inv
        except Exception:
            pass

        try:
            inv = read_inventory(path_str, **kwargs)
            if inv and len(inv) > 0:
                return inv
        except Exception:
            pass

        return None

    raw_inv = _extract_raw()
    return harmonize_inventory_coordinates(raw_inv)


def load_inventory_from_bytes(
    data_bytes: bytes,
    format: Optional[str] = None,
    **kwargs
) -> Inventory:
    """Load inventory from bytes buffer and harmonize coordinates."""
    from .metadata import harmonize_inventory_coordinates

    def _load() -> Inventory:
        buf = io.BytesIO(data_bytes)
        try:
            if format:
                return read_inventory(buf, format=format, **kwargs)
            return read_inventory(buf, **kwargs)
        except Exception:
            pass

        # Try SEED format directly if not specified
        if not format:
            try:
                return read_inventory(io.BytesIO(data_bytes), format="SEED", **kwargs)
            except Exception:
                pass

        # Fallback to temp file
        suffix = ".xml" if data_bytes.strip().startswith(b"<?xml") or data_bytes.strip().startswith(b"<FDSNStationXML") else ".seed"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data_bytes)
            tmp_path = tmp.name
        try:
            if format:
                return read_inventory(tmp_path, format=format, **kwargs)
            try:
                return read_inventory(tmp_path, **kwargs)
            except Exception:
                return read_inventory(tmp_path, format="SEED" if suffix == ".seed" else "STATIONXML", **kwargs)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    loaded = _load()
    return harmonize_inventory_coordinates(loaded)


def save_waveform(
    stream: Stream,
    output_path: Union[str, os.PathLike],
    format: str = "MSEED",
    **kwargs
) -> None:
    """Save an ObsPy Stream to file."""
    os.makedirs(os.path.dirname(os.path.abspath(str(output_path))), exist_ok=True)
    stream.write(str(output_path), format=format, **kwargs)

