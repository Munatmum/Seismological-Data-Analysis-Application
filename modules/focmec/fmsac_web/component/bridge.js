/*
 * bridge.js -- connects Prof. Ali Kamel Attia's FMSAC Web focal-mechanism
 * application (index.html, unchanged) to the Streamlit application.
 *
 *  Streamlit -> FMSAC  : the current Earthquake Location event (SAC traces with
 *                        the hypocentre and P picks in their headers, the
 *                        analyst's P polarities, the velocity model) is loaded
 *                        through FMSAC's own file handlers, exactly as if the
 *                        user had chosen the files, so nothing is uploaded.
 *  FMSAC -> Streamlit  : the solution (both nodal planes, fit, P/T axes), the
 *                        station table (azimuth, take-off angle, polarity) and
 *                        the stereonet image are sent back whenever they change.
 *
 * The FMSAC code itself is not modified: this script only uses its globals
 * (rows, EV, FM_SOLUTION, parseVModel, renderTable) and its DOM elements.
 * Streamlit's component protocol is implemented directly (no npm build).
 */
(function () {
  "use strict";

  // ------------------------------------------------------------ protocol
  function send(type, extra) {
    window.parent.postMessage(Object.assign({ isStreamlitMessage: true, apiVersion: 1, type: type }, extra || {}), "*");
  }
  // Height of the content itself.  documentElement.scrollHeight can never be
  // smaller than the frame, so reporting it (plus a margin) made the frame grow
  // a little on every report, without end.  The bottom of the last element of
  // the page does not depend on the frame size.
  function contentHeight() {
    var wrap = document.querySelector(".wrap") || document.body;
    var r = wrap.getBoundingClientRect();
    return Math.ceil(r.bottom + window.scrollY);
  }
  function setHeight() {
    var h = contentHeight() + 2;
    if (setHeight.last && Math.abs(h - setHeight.last) < 2) return;
    setHeight.last = h;
    send("streamlit:setFrameHeight", { height: h });
  }
  function setValue(v) { send("streamlit:setComponentValue", { value: v, dataType: "json" }); }

  var lastSignature = null;
  var loading = false;
  var lastSent = "";

  // ------------------------------------------------------------ helpers
  function b64ToBytes(b64) {
    var bin = atob(b64), n = bin.length, out = new Uint8Array(n);
    for (var i = 0; i < n; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }
  function el(id) { return document.getElementById(id); }

  function banner(html) {
    var b = el("st-bridge-banner");
    if (!b) {
      b = document.createElement("div");
      b.id = "st-bridge-banner";
      b.style.cssText = "padding:8px 14px;font-size:13.5px;line-height:1.45";
      var w = document.querySelector(".wrap") || document.body;
      w.insertBefore(b, w.firstChild);
    }
    b.innerHTML = html;
  }

  // ------------------------------------------------------------ load event
  async function loadEvent(p) {
    loading = true;
    try {
      // 1. velocity model, through FMSAC's own parser
      if (p.vmodel_text && typeof parseVModel === "function") parseVModel(p.vmodel_text);

      // 2. SAC files, through FMSAC's own <input type=file> change handler
      var dt = new DataTransfer();
      (p.sac_files || []).forEach(function (f) {
        dt.items.add(new File([b64ToBytes(f.b64)], f.name, { type: "application/octet-stream" }));
      });
      var inp = el("sacFiles");
      inp.files = dt.files;
      inp.dispatchEvent(new Event("change", { bubbles: true }));
      // the handler is async: wait until every file has been parsed
      var want = (p.sac_files || []).length;
      for (var k = 0; k < 200; k++) {
        await sleep(50);
        if (rows.length >= Math.min(want, 1) && /Loaded/.test(el("diag").textContent)) break;
      }

      // 3. the hypocentre from the Location solution
      if (p.event) {
        el("evla").value = Number(p.event.lat).toFixed(4);
        el("evlo").value = Number(p.event.lon).toFixed(4);
        el("evdp").value = Number(p.event.depth_km).toFixed(1);
      }
      // 4. take-off angles (FMSAC's Compute button)
      el("btnCompute").click();

      // 5. the analyst's P polarities from the Location picks
      var pol = p.polarities || {};
      var nSet = 0;
      rows.forEach(function (r) {
        var key = (r.net || "") + "." + (r.sta || "");
        var v = pol[key] || pol["." + (r.sta || "")] || pol[r.sta || ""];
        if (v === "+" || v === "-") { r.pol = (v === "+") ? "+" : "−"; nSet++; }
      });
      renderTable();
      banner("Loaded from <b>Earthquake Location</b>: event <b>" + (p.event_id || "current") + "</b>, " +
             rows.length + " vertical trace(s), " + nSet + " P polarit" + (nSet === 1 ? "y" : "ies") +
             " from the picks" + (p.vmodel_name ? ", velocity model <b>" + p.vmodel_name + "</b>" : "") +
             ". Take-off angles are already computed through this model. Press <b>Compute &amp; Solve</b> to solve " +
             "the mechanism from these polarities, or open <b>Pick Polarities</b> first to check or change them.");
    } catch (e) {
      banner("Could not load the event: " + e);
      console.error(e);
    } finally {
      loading = false;
      setHeight();
    }
  }

  // ------------------------------------------------------------ report back
  function snapshot() {
    if (loading) return null;
    var s = (typeof FM_SOLUTION !== "undefined") ? FM_SOLUTION : null;
    var sol = null;
    if (s && isFinite(s.strike)) {
      sol = {
        strike: s.strike, dip: s.dip, rake: s.rake,
        aux: s.aux ? { strike: s.aux.strike, dip: s.aux.dip, rake: s.aux.rake } : null,
        correct: s.correct, wrong: s.wrong, nodal: s.nodal, used: s.used, fitPct: s.fitPct,
        manual: (typeof MANUAL_MODE !== "undefined") ? !!MANUAL_MODE : false,
        p_axis: (el("p-axis") || {}).textContent || "",
        t_axis: (el("t-axis") || {}).textContent || ""
      };
    }
    var table = rows.map(function (r) {
      return { id: r.id, net: r.net, sta: r.sta, stla: r.stla, stlo: r.stlo, az: r.az, baz: r.baz,
               dist_km: r.dist_km, tk: r.tk, tk_plot: r.tk_plot, az_used: r.az_used,
               pol: r.pol === "−" ? "-" : r.pol, method: r.method, pmark: r.pmark };
    });
    return { solution: sol, stations: table,
             event: (typeof EV !== "undefined") ? EV : null, signature: lastSignature };
  }
  function poll() {
    var snap = snapshot();
    if (!snap) return;
    var key = JSON.stringify(snap);
    if (key === lastSent) return;
    lastSent = key;
    if (snap.solution) {
      try { snap.stereonet_png = el("stereo").toDataURL("image/png"); } catch (e) { /* ignore */ }
    }
    setValue(snap);
  }

  // ------------------------------------------------------------ picker panel
  // FMSAC's picker is a full-window fixed overlay.  Inside the application the
  // "window" is the whole (page-long) frame, and the picker sized its canvas
  // to it, which made the frame -- and the picker -- grow without end.  Here
  // the picker opens in place, directly under the buttons, at a fixed height.
  var PICKER_H = 600;                       // px, toolbar + waveform + list
  (function () {
    var st = document.createElement("style");
    st.textContent =
      "#modal.modal{position:static!important;inset:auto!important;width:100%!important;" +
      "height:auto!important;background:transparent!important;z-index:auto!important;" +
      "margin:0 0 16px!important;padding:0!important}" +
      "#modal.modal.show{display:block!important}" +
      "#modal .picker{width:100%!important;height:" + PICKER_H + "px!important;max-height:" +
      PICKER_H + "px!important}" +
      "#modal .picker .list{max-height:" + PICKER_H + "px}" +
      "#modal .pickwrap{min-height:0!important}";
    document.head.appendChild(st);
  })();
  function embedPicker() {
    var m = el("modal"), b = el("btnPick");
    var card = b && b.closest(".card");
    if (m && card && card.nextElementSibling !== m) card.parentNode.insertBefore(m, card.nextElementSibling);
  }
  function scrollParentTo(node) {
    // bring the opened picker into view in the application page
    try {
      var fr = window.frameElement;
      if (!fr) return;
      var top = fr.getBoundingClientRect().top + node.getBoundingClientRect().top;
      var host = fr.ownerDocument.defaultView;
      var sc = fr.closest("[data-testid='stMain'], section.main, .main") || null;
      if (sc && sc.scrollHeight > sc.clientHeight) sc.scrollBy({ top: top - 80, behavior: "smooth" });
      else host.scrollBy({ top: top - 80, behavior: "smooth" });
    } catch (e) { /* cross-origin: leave the page where it is */ }
  }
  function watchModal() {
    var m = el("modal");
    if (!m) return;
    new MutationObserver(function () {
      if (m.classList.contains("show")) {
        setHeight();
        setTimeout(function () { scrollParentTo(m); }, 120);
      } else setHeight();
    }).observe(m, { attributes: true, attributeFilter: ["class"] });
  }

  // ------------------------------------------------------------ compute & solve
  // In the application the take-off angles are computed as soon as the event
  // arrives, so "Compute Angles" alone appeared to do nothing.  Here it
  // recomputes the angles (FMSAC's own handler runs first) and then solves
  // the mechanism with FMSAC's own Solve, when there are enough polarities.
  function nPolarities() {
    return rows.filter(function (r) {
      return (r.pol === "+" || r.pol === "−") && isFinite(r.tk);
    }).length;
  }
  function wireCompute() {
    var b = el("btnCompute");
    if (!b || b.dataset.stWired) return;
    b.dataset.stWired = "1";
    b.textContent = "Compute & Solve";
    b.title = "Recompute take-off angles through the velocity model, then solve the " +
              "focal mechanism from the + / − polarities (FMSAC grid search)";
    b.addEventListener("click", function () {
      if (loading) return;                  // the loader calls Compute itself
      var n = nPolarities();
      if (n >= 8) {
        el("btnSolveFM").click();
        var res = el("np1");
        if (res) setTimeout(function () { scrollParentTo(res.closest(".card") || res); }, 150);
      } else {
        el("diag").textContent = "Take-off angles computed. Only " + n +
          " usable + / − polarities; FMSAC needs at least 8 to solve. Use Pick Polarities to add more.";
      }
    });
  }

  // ------------------------------------------------------------ theme
  // The page around the plots follows the application's theme (the one chosen
  // in the sidebar), which Streamlit sends with every render.  Only colours,
  // font and spacing change; FMSAC's code and its plots are untouched -- the
  // stereonet, waveform and uncertainty canvases keep their own dark drawing
  // surface, because their lines and labels are drawn for it.
  function hexRgb(h) {
    h = String(h || "").replace("#", "");
    if (h.length === 3) h = h.split("").map(function (c) { return c + c; }).join("");
    var n = parseInt(h, 16);
    return isNaN(n) ? [128, 128, 128] : [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  function onColour(h) {             // readable text on a filled button
    var c = hexRgb(h).map(function (v) { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); });
    var L = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    return L > 0.4 ? "#111111" : "#ffffff";
  }
  function mix(a, b, w) {            // w of a, 1-w of b
    var x = hexRgb(a), y = hexRgb(b);
    return "rgb(" + [0, 1, 2].map(function (i) { return Math.round(w * x[i] + (1 - w) * y[i]); }).join(",") + ")";
  }
  var lastTheme = "";
  function applyTheme(t) {
    if (!t || !t.backgroundColor) return;
    var key = JSON.stringify(t);
    if (key === lastTheme) return;
    lastTheme = key;
    var bg = t.backgroundColor, sec = t.secondaryBackgroundColor || bg, tx = t.textColor || "#222",
        pr = t.primaryColor || "#C2571A", light = (t.base || "light") !== "dark";
    var muted = mix(tx, bg, 0.62), border = mix(tx, bg, 0.18), hover = mix(pr, bg, 0.08),
        sel = mix(pr, bg, 0.16), onPr = onColour(pr);
    var font = t.font === "serif" ? '"Source Serif Pro","Source Serif 4",Georgia,serif'
             : t.font === "monospace" ? '"Source Code Pro",monospace'
             : '"Source Sans Pro","Source Sans 3",system-ui,sans-serif';
    var ok = light ? "#15803d" : "#86efac", warn = light ? "#b45309" : "#fcd34d",
        err = light ? "#b91c1c" : "#fca5a5", info = light ? "#1d4ed8" : "#93c5fd";
    var css = [
      ":root{--bg:" + bg + ";--panel:" + sec + ";--card:" + bg + ";--text:" + tx + ";--muted:" + muted +
        ";--border:" + border + ";--accent:" + pr + ";--accent2:" + pr + ";--ok:" + ok + ";--warn:" + warn + ";--err:" + err + "}",
      "html,body{height:auto!important;background:" + bg + "!important;color:" + tx + ";font-family:" + font + ";font-size:14px}",
      ".wrap{max-width:none!important;margin:0!important;padding:2px 1px 0!important}",
      ".wrap>h1,.wrap>.subtitle{display:none}",
      ".card{background:" + bg + "!important;border:1px solid " + border + "!important;border-radius:8px!important}",
      "h2,h3,h4,b,strong{color:" + tx + "}",
      "label,.small{color:" + muted + "!important}",
      "input[type=text],input[type=number],textarea,select{background:" + bg + "!important;color:" + tx + "!important;border:1px solid " + border + "!important;border-radius:6px!important;font-family:inherit}",
      "input[type=file]{color:" + muted + "!important;font-family:inherit!important;font-size:13px}",
      // file pickers drawn like the application's upload buttons
      "input[type=file]::file-selector-button{background:" + bg + ";color:" + tx + ";border:1px solid " + border +
        ";border-radius:8px;padding:6px 14px;margin-right:10px;font-family:inherit;font-size:13px;cursor:pointer}",
      "input[type=file]::file-selector-button:hover{border-color:" + pr + ";color:" + pr + "}",
      // one typeface for the whole panel, as in the rest of the application
      "body *:not(code):not(pre):not(.mono){font-family:" + font + "!important}",
      "button{background:" + pr + "!important;color:" + onPr + "!important;border:1px solid " + pr + "!important;border-radius:8px!important;font-family:inherit;font-weight:600}",
      "button.secondary{background:" + bg + "!important;color:" + tx + "!important;border:1px solid " + border + "!important}",
      "button.ghost{background:transparent!important;color:" + muted + "!important;border:1px dashed " + border + "!important}",
      "button:hover{filter:brightness(0.95)}",
      "thead th{background:" + sec + "!important;color:" + tx + "!important;border-bottom:1px solid " + border + "!important}",
      "tbody td{color:" + tx + "!important;border-bottom:1px solid " + border + "!important}",
      "tbody tr:hover{background:" + hover + "!important}",
      ".badge,.pill{background:" + sec + "!important;color:" + tx + "!important;border-color:" + border + "!important}",
      ".ok{color:" + ok + "!important}.warn{color:" + warn + "!important}.err{color:" + err + "!important}",
      ".stereo-wrap{background:" + sec + "!important;border-color:" + border + "!important;border-radius:8px!important}",
      // the stereonet is drawn on white: give the canvas the same white and centre it
      "#stereo{background:#ffffff!important;margin:0 auto!important;border-radius:6px!important}",
      "#rake-results th,#rake-results td{border-bottom:1px solid " + border + "!important}",
      ".modal{background:" + mix(bg, "#000000", 0.94) + "!important}",
      ".picker{background:" + bg + "!important;border-color:" + border + "!important;border-radius:8px!important}",
      ".picker .list{background:" + sec + "!important;border-color:" + border + "!important}",
      ".picker .list .item{border-color:" + border + "!important;color:" + tx + "}",
      ".picker .list .item:hover{background:" + hover + "!important}",
      ".picker .list .item.active,.picker .list .item.active .meta{background:" + pr + "!important;color:" + onPr + "!important}",
      ".picker .plot .toolbar{background:" + sec + "!important;border-color:" + border + "!important}",
      ".picker .plot .toolbar.tb2{background:" + bg + "!important}",
      ".picker .plot .toolbar .btn{background:" + bg + "!important;color:" + tx + "!important;border:1px solid " + border + "!important;border-radius:6px!important}",
      ".picker .plot .toolbar .btn.primary{background:" + pr + "!important;color:" + onPr + "!important;border-color:" + pr + "!important}",
      "#uqTabs{border-color:" + border + "!important}",
      "#uqTabs button{background:transparent!important;color:" + muted + "!important;border:1px solid " + border + "!important}",
      "#uqTabs button.on{background:" + pr + "!important;color:" + onPr + "!important;border-color:" + pr + "!important}",
      "#uqCard .uq-prog{background:" + sec + "!important;border-color:" + border + "!important}",
      "#uqCard .uq-prog>div{background:" + pr + "!important}",
      "#uqCard .uq-t th{background:" + sec + "!important}",
      "#uqCard .uq-t tr.sel td{background:" + sel + "!important}",
      "#uqCard .bar{background:" + sec + "!important;border-color:" + border + "!important}",
      "#uqCard .uq-grade{background:" + bg + "!important}",
      "#uqCard .uq-kv span{color:" + muted + "!important}",
      "#uqCard .uq-notes li.ok{color:" + ok + "!important}#uqCard .uq-notes li.warn{color:" + warn + "!important}#uqCard .uq-notes li.info{color:" + info + "!important}",
      "#uqCard .uq-opts label{color:" + tx + "!important}",
      "#uqCard .uq-stale{background:" + mix("#f59e0b", bg, 0.15) + "!important;border-color:#d97706!important;color:" + warn + "!important}",
      "#st-bridge-banner{background:" + sec + "!important;color:" + tx + "!important;border:1px solid " + border + "!important;border-left:4px solid " + pr + "!important;border-radius:8px!important;max-width:none!important;margin:0 0 12px!important;font-family:" + font + "!important}"
    ].join("\n");
    var st = document.getElementById("st-bridge-theme");
    if (!st) { st = document.createElement("style"); st.id = "st-bridge-theme"; document.head.appendChild(st); }
    st.textContent = css;
    setHeight();
  }

  // ------------------------------------------------------------ layout
  // FMSAC draws its stereonet at a fixed 800 CSS pixels (its click-to-pick
  // geometry depends on that), so inside the narrower Streamlit page the two
  // columns are stacked rather than squeezed.  Layout only; no code changes.
  (function () {
    var st = document.createElement("style");
    st.textContent = "@media (max-width: 1700px){ .grid{grid-template-columns:minmax(0,1fr) !important;} }" +
      " .stereo-wrap{overflow-x:auto}";
    document.head.appendChild(st);
  })();

  // ------------------------------------------------------------ wiring
  window.addEventListener("message", function (ev) {
    var d = ev.data || {};
    if (d.type !== "streamlit:render") return;
    applyTheme(d.theme);
    var p = (d.args || {}).payload || null;
    var sig = (d.args || {}).signature || null;
    if (p && sig && sig !== lastSignature) {
      lastSignature = sig;
      lastSent = "";
      loadEvent(p);
    }
    setHeight();
  });

  // ------------------------------------------------------------ stereonet
  // FMSAC scales the canvas for high-resolution screens (backing store x the
  // device pixel ratio, drawing transform x the same ratio) but then takes the
  // centre and radius from the enlarged backing size.  The circle is therefore
  // centred only when the ratio is exactly 1; at other ratios (browser zoom,
  // display scaling) it is shifted and part of the canvas stays unpainted.
  // Setting the view in CSS pixels, the units the drawing transform uses,
  // centres it at any ratio.  FMSAC's code is not changed.
  function fixStereoGeometry() {
    try {
      if (typeof stereo === "undefined" || typeof view === "undefined") return;
      var w = parseFloat(stereo.style.width) || 800, h = parseFloat(stereo.style.height) || 800;
      if (Math.abs(view.cx - w / 2) < 0.5 && Math.abs(view.cy - h / 2) < 0.5) return;
      view.cx = w / 2; view.cy = h / 2; view.R = Math.min(w, h) * 0.42;
      if (typeof drawStereo === "function") drawStereo();
    } catch (e) { /* leave FMSAC's own geometry */ }
  }
  fixStereoGeometry();

  embedPicker();
  wireCompute();
  watchModal();
  try { new ResizeObserver(setHeight).observe(document.querySelector(".wrap") || document.body); } catch (e) { setInterval(setHeight, 1000); }
  setInterval(poll, 800);
  send("streamlit:componentReady");
  setHeight();
})();
