/* ============================================================================
 takeoff_fix.js -- corrected take-off angles for FMSAC Web

 Replaces FMSAC's takeoffAngle(distanceKm, depthKm).  The original routine
 integrates only up-going rays but returns the angle on the down-going side
 (alpha < 90 deg measured from the downward vertical), so every near station
 was placed on the wrong part of the focal sphere; beyond ~25 km it fell back
 to a straight up-going ray, so refracted (head-wave) first arrivals, which
 leave the source downward, were never modelled.

 This version works in a flat-layered Earth built from FMSAC's own VMODEL
 (sampled through vpAtDepth in thin layers, so gradient models are handled
 too) and returns the take-off angle of the FIRST ARRIVAL:
   * the direct up-going ray (ray parameter found by bisection on distance),
     angle = 180 - asin(p * v_source)   (from the downward vertical);
   * every head wave along the top of a layer faster than everything above
     it, angle = asin(v_source / v_refractor);
 whichever has the smallest travel time.  Convention unchanged: degrees from
 the downward vertical, > 90 = up-going, as rayVecNED and the fallback use.
============================================================================ */
(function(){
  const DZ = 0.05;                       // km, layer thickness of the sampled model
  function layers(zmax){
    const out = [];                      // {top, h, v}
    for(let z = 0; z < zmax - 1e-9; z += DZ){
      const h = Math.min(DZ, zmax - z);
      out.push({top: z, h, v: vpAtDepth(z + 0.5*h)});
    }
    return out;
  }
  function fixedTakeoff(distanceKm, depthKm){
    const zs = Math.max(0.0, depthKm);
    const zBottom = Math.max(zs + 1, (VMODEL.length ? VMODEL[VMODEL.length-1].depth : 40) + 60);
    const L = layers(zBottom);
    const vsrc = vpAtDepth(zs);
    // layers above the source (surface -> source)
    const up = []; for(const l of L){ if(l.top >= zs - 1e-9) break; up.push({h: Math.min(l.h, zs - l.top), v: l.v}); }
    const below = L.filter(l => l.top >= zs - 1e-9);
    let best = null;
    // ---- direct up-going ray
    if(up.length === 0){
      best = {t: distanceKm / vsrc, angle: 90.0, method: 'direct'};
    }else{
      let vmaxUp = vsrc; for(const l of up) vmaxUp = Math.max(vmaxUp, l.v);
      const X = p => { let x = 0; for(const l of up){ const q = p*l.v; x += l.h*q/Math.sqrt(1 - q*q); } return x; };
      let lo = 0, hi = (1/vmaxUp)*(1 - 1e-12);
      if(X(hi) >= distanceKm){
        for(let it = 0; it < 200; it++){ const m = 0.5*(lo+hi); if(X(m) < distanceKm) lo = m; else hi = m; }
        const p = 0.5*(lo+hi);
        let t = 0; for(const l of up){ const q = p*l.v; t += l.h/(l.v*Math.sqrt(1 - q*q)); }
        best = {t, angle: 180 - toDeg(Math.asin(Math.min(1, p*vsrc))), method: 'direct'};
      }
    }
    // ---- head waves along the top of each faster layer below the source
    let vmax = vsrc; for(const l of up) vmax = Math.max(vmax, l.v);
    let xDown = 0, tDownTerm = [];      // accumulate layers between source and refractor
    for(let k = 0; k < below.length; k++){
      const vr = below[k].v;
      if(k > 0 && vr > vmax + 1e-9){
        const p = 1/vr;
        let xmin = 0, tau = 0;
        for(const l of up){ const q = p*l.v; xmin += l.h*q/Math.sqrt(1-q*q); tau += l.h*Math.sqrt(1/(l.v*l.v) - p*p); }
        // source -> refractor (down leg) and refractor -> surface (up leg): the layers
        // between the source and the refractor are crossed twice, those above the source once
        for(let j = 0; j < k; j++){ const l = below[j]; const q = p*l.v; xmin += 2*l.h*q/Math.sqrt(1-q*q); tau += 2*l.h*Math.sqrt(1/(l.v*l.v) - p*p); }
        if(distanceKm >= xmin){
          const t = distanceKm*p + tau;
          if(!best || t < best.t) best = {t, angle: toDeg(Math.asin(Math.min(1, vsrc/vr))), method: 'head'};
        }
      }
      vmax = Math.max(vmax, vr);
    }
    if(!best){
      const inc = Math.atan2(distanceKm, Math.max(zs, 1e-3));
      return {angle: 180 - toDeg(inc), method: 'fallback'};
    }
    return {angle: best.angle, method: best.method, time: best.t};
  }
  // FMSAC calls takeoffAngle by its global name, so redefining it here is enough.
  if(typeof window !== 'undefined') window.takeoffAngle = fixedTakeoff;
  if(typeof globalThis !== 'undefined') globalThis.__fixedTakeoff = fixedTakeoff;
  try{ takeoffAngle = fixedTakeoff; }catch(e){}
})();
