"""Streamlit view of the event-level combination (modules/source_params/event_combination.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from .event_combination import METHOD_NOTE, combine_events


def _fmt_range(v, lo, hi, nd=2, sci=False):
    if not np.isfinite(v):
        return "—"
    if sci:
        return f"{v:.2e} ({lo:.2e}–{hi:.2e})"
    return f"{v:.{nd}f} ({lo:.{nd}f}–{hi:.{nd}f})"


def render_event_table(records: pd.DataFrame, key: str, source_label: str) -> None:
    """Event values with their uncertainties, the pooled scatter and downloads."""
    st.markdown("#### Event source parameters (all stations combined)")
    if records is None or records.empty:
        st.info("No station estimates to combine yet.")
        return
    excl = st.checkbox("Leave out station estimates flagged as implausible or outside the band",
                       value=False, key=f"{key}_excl",
                       help="Flagged estimates are kept by default, so the uncertainty is not "
                            "reduced by excluding stations selectively. Excluding them is a "
                            "choice that should be reported with the results.")
    res = combine_events(records, exclude_flagged=excl)
    ev = res.events
    if ev.empty:
        st.info("No event could be combined.")
        return
    st.caption(METHOD_NOTE)

    show = pd.DataFrame({
        "event": ev["event"], "phase": ev["phase"], "stations": ev["n_stations"],
        "Mw (16–84 %)": [_fmt_range(*x) for x in zip(ev.get("Mw", np.nan), ev.get("Mw_16%", np.nan),
                                                        ev.get("Mw_84%", np.nan))],
        "fc Hz (16–84 %)": [_fmt_range(*x) for x in zip(ev.get("fc_Hz", np.nan), ev.get("fc_Hz_16%", np.nan),
                                                           ev.get("fc_Hz_84%", np.nan))],
        "Δσ MPa (16–84 %)": [_fmt_range(*x) for x in zip(ev.get("stress_drop_MPa", np.nan),
                                                            ev.get("stress_drop_MPa_16%", np.nan),
                                                            ev.get("stress_drop_MPa_84%", np.nan))],
        "radius m (16–84 %)": [_fmt_range(*x, nd=0) for x in zip(ev.get("radius_m", np.nan),
                                                                    ev.get("radius_m_16%", np.nan),
                                                                    ev.get("radius_m_84%", np.nan))],
        "M0 N m (16–84 %)": [_fmt_range(*x, sci=True) for x in zip(ev.get("M0_Nm", np.nan),
                                                                     ev.get("M0_Nm_16%", np.nan),
                                                                     ev.get("M0_Nm_84%", np.nan))],
        "notes": ev["notes"],
    })
    st.dataframe(show, use_container_width=True, hide_index=True)

    pt = res.pooled_table()
    with st.expander("Between-station scatter τ (estimated from the whole data set)"):
        st.dataframe(pt, use_container_width=True, hide_index=True)
        st.caption("τ is the station-to-station scatter in log10 units (τ factor = 10^τ; for example, 1.4 "
                   "means stations typically differ by a factor of 1.4). It is estimated once per "
                   "parameter and phase from every event seen by two or more stations, and is "
                   "added to every station's own uncertainty before averaging.")
    for n in res.notes:
        st.caption("ℹ️ " + n)
    st.caption("Not included in these intervals: systematic choices shared by every station "
               "(source model constant k, β and ρ at the source, the spreading model). They move "
               "all events together and should be stated separately when the results are reported.")

    c1, c2, c3 = st.columns(3)
    c1.download_button("Event table (CSV)", ev.to_csv(index=False),
                       file_name=f"event_source_parameters_{source_label}.csv", mime="text/csv",
                       key=f"{key}_dl_ev")
    c2.download_button("Between-station τ (CSV)", pt.to_csv(index=False),
                       file_name=f"between_station_tau_{source_label}.csv", mime="text/csv",
                       key=f"{key}_dl_tau")
    c3.download_button("Station estimates used (CSV)", res.records.to_csv(index=False),
                       file_name=f"station_estimates_used_{source_label}.csv", mime="text/csv",
                       key=f"{key}_dl_rec")
