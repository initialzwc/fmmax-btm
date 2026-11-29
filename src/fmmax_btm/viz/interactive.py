"""Export any YAML/Layout into a self-contained interactive 3D/2D RGB ray-tracing HTML view.

Physical workflow:
1. Fix Eyebox position/size and sample human eye pupil locations inside the Eyebox.
2. From every pupil location, project the FULL FOV cone down to the glass substrate -> OC shape.
3. Compute EPE from the RGB-union per-(lambda, FOV) IC-fanout ∩ OC-back-fanout overlap.
4. Adjust k-space directions (phi1: IC->EPE, phi2: EPE->OC) live — with a full RGB mini k-space
   diagram inside the n_amb / n_sub TIR annulus and one-click k-space optimizer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Union

from fmmax_btm.config.loader import Layout, load_layout


def _layout_to_js_config(layout: Layout) -> Dict[str, Any]:
    """Serialize a resolved ``Layout`` into the JSON payload consumed by the interactive HTML."""
    ics = layout.couplers_by_role("IC")
    epes = layout.couplers_by_role("EPE")
    ocs = layout.couplers_by_role("OC")

    ic = ics[0] if ics else None
    epe = epes[0] if epes else None
    oc = ocs[0] if ocs else None

    def _poly_info(c):
        if c is None:
            return None
        minx, miny, maxx, maxy = c.polygon.bounds
        cent = c.polygon.centroid
        n_ridge = c.spec.profile.ridge.n if c.spec.profile.ridge.n is not None else 1.9
        return {
            "name": c.name,
            "face": c.face,
            "cx": float(cent.x),
            "cy": float(cent.y),
            "w": float(maxx - minx),
            "h": float(maxy - miny),
            "r": float(0.5 * min(maxx - minx, maxy - miny)),
            "period": float(c.period_um),
            "angleDeg": float(c.orientation_deg),
            "nRidge": float(n_ridge),
        }

    eb = layout.spec.eyebox
    fov = layout.spec.source.fov_deg
    wls = [float(w) for w in layout.spec.source.wavelengths_um]

    ic_info = _poly_info(ic) or {
        "name": "IC", "face": "top", "cx": 0.0, "cy": 0.0, "w": 4.0, "h": 4.0, "r": 2.0,
        "period": 0.365, "angleDeg": -45.0, "nRidge": 1.9,
    }
    oc_info = _poly_info(oc) or {
        "name": "OC", "face": "top", "cx": 22.0, "cy": 0.0, "w": 18.35, "h": 12.74, "r": 6.0,
        "period": 0.365, "angleDeg": -135.0, "nRidge": 1.9,
    }
    phi1 = float(ic_info["angleDeg"])
    phi2 = float(((oc_info["angleDeg"] + 180.0 + 180.0) % 360.0) - 180.0)
    wl_label = "/".join(f"{w*1000:.0f}" for w in wls)

    return {
        "title": f"AR 全彩 RGB 波导交互式 Ray Tracing ({wl_label} nm · n_sub={layout.n_substrate}, n_g={ic_info['nRidge']})",
        "wg": {
            "thickness": float(layout.spec.waveguide.thickness),
            "nSub": float(layout.n_substrate),
            "nAmb": float(layout.n_ambient),
            "nGrating": float(ic_info["nRidge"]),
            "wavelengths": wls,
        },
        "fov": {
            "maxX": float(max(abs(fov.x[0]), abs(fov.x[1]))),
            "maxY": float(max(abs(fov.y[0]), abs(fov.y[1]))),
        },
        "eyebox": {
            "cx": float(eb.center[0]),
            "cy": float(eb.center[1]),
            "w": float(eb.size[0]),
            "h": float(eb.size[1]),
            "eyeRelief": float(eb.eye_relief),
            "pupilDiameter": float(eb.pupil_diameter),
        },
        "kspace": {
            "periodIC": float(ic_info["period"]),
            "periodOC": float(oc_info["period"]),
            "phi1": phi1,
            "phi2": phi2,
        },
        "ic": ic_info,
        "epe": _poly_info(epe) or {
            "name": "EPE", "face": "top", "cx": 11.0, "cy": -12.0, "w": 20.0, "h": 22.0, "r": 8.0,
            "period": 0.2581, "angleDeg": 90.0, "nRidge": 1.9,
        },
        "oc": oc_info,
    }


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>__PAGE_TITLE__</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-3 sm:p-4">
  <div class="max-w-6xl mx-auto space-y-3">
    <!-- Header & Toolbar -->
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 flex flex-wrap items-center justify-between gap-2.5">
      <div class="min-w-0">
        <h1 class="text-base font-semibold leading-tight" id="pageTitle">__PAGE_TITLE__</h1>
        <p class="text-xs text-[var(--muted-foreground)] mt-0.5">
          固定 Eyebox → 全瞳孔位置全视场 FOV 锥投影定出 OC → RGB 全波段统一 k 空间闭合 + EPE 并集 · 同侧入射/出射（全 top 面）
        </p>
      </div>
      <div class="flex flex-wrap items-center gap-1.5 text-xs">
        <button id="modeOrbit" class="px-2.5 py-1.5 rounded-lg font-medium border border-[var(--border)] cursor-pointer">3D 旋转</button>
        <button id="modeDrag" class="px-2.5 py-1.5 rounded-lg font-medium border border-[var(--border)] cursor-pointer">拖动区域</button>
        <button id="btnOptK" class="px-2.5 py-1.5 rounded-lg font-medium bg-[var(--primary)] text-[var(--primary-foreground)] hover:opacity-90 cursor-pointer">
          自动优化 k 方向去重叠
        </button>
        <select id="wlFilter" class="px-2 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--background)] text-[var(--foreground)] cursor-pointer">
          <option value="all" selected>显示: RGB 全彩光线</option>
        </select>
        <label class="flex items-center gap-1 px-2 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--background)] cursor-pointer select-none">
          <input id="showCones" type="checkbox" checked class="accent-[var(--primary)]" />
          <span>瞳孔锥</span>
        </label>
        <label class="flex items-center gap-1 px-2 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--background)] cursor-pointer select-none">
          <input id="showFanout" type="checkbox" checked class="accent-[var(--primary)]" />
          <span>Fanout</span>
        </label>
        <button id="viewIso" class="px-2 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--background)] hover:opacity-80 cursor-pointer">3D</button>
        <button id="viewTop" class="px-2 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--background)] hover:opacity-80 cursor-pointer">俯视</button>
        <button id="viewSide" class="px-2 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--background)] hover:opacity-80 cursor-pointer">侧视</button>
        <button id="btnReset" class="px-2 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--background)] hover:opacity-80 cursor-pointer">重置</button>
      </div>
    </div>

    <!-- Canvas Card -->
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl overflow-hidden">
      <div class="relative w-full" style="height: 480px;">
        <canvas id="scene" class="w-full h-full block touch-none"></canvas>
        <div id="hintBadge" class="pointer-events-none absolute top-3 left-3 px-2.5 py-1 rounded-md text-xs bg-[var(--background)]/85 border border-[var(--border)] text-[var(--muted-foreground)]"></div>
        <div id="statusBadge" class="pointer-events-none absolute top-3 right-3 px-2.5 py-1.5 rounded-md text-xs font-mono tabular-nums bg-[var(--background)]/85 border border-[var(--border)]"></div>
        <div class="pointer-events-none absolute bottom-3 left-3 flex flex-wrap gap-x-3 gap-y-1 px-2.5 py-1.5 rounded-md text-xs bg-[var(--background)]/85 border border-[var(--border)]">
          <span class="flex items-center gap-1.5"><i class="inline-block w-3 h-0.5 bg-[#3b82f6]"></i>Blue (460nm)</span>
          <span class="flex items-center gap-1.5"><i class="inline-block w-3 h-0.5 bg-[#22c55e]"></i>Green (532nm)</span>
          <span class="flex items-center gap-1.5"><i class="inline-block w-3 h-0.5 bg-[#ef4444]"></i>Red (630nm)</span>
          <span class="flex items-center gap-1.5"><i class="inline-block w-3 h-0.5 bg-[#ec4899]"></i>瞳孔全视场锥</span>
        </div>
      </div>

      <!-- Controls Row 1: k-space & Period + Eyebox + FOV -->
      <div class="border-t border-[var(--border)] p-3 grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3 text-xs">
        <label class="flex flex-col gap-1">
          <span class="flex justify-between text-[#3b82f6] font-medium">
            <span>k 方向 φ₁</span><span id="valPhi1" class="font-mono tabular-nums"></span>
          </span>
          <input id="phi1" type="range" min="-175" max="175" step="0.5" class="accent-[#3b82f6] w-full" />
        </label>
        <label class="flex flex-col gap-1">
          <span class="flex justify-between text-[#22c55e] font-medium">
            <span>k 方向 φ₂</span><span id="valPhi2" class="font-mono tabular-nums"></span>
          </span>
          <input id="phi2" type="range" min="-175" max="175" step="0.5" class="accent-[#22c55e] w-full" />
        </label>
        <label class="flex flex-col gap-1">
          <span class="flex justify-between text-[var(--muted-foreground)]">
            <span>周期 Λ_IC</span><span id="valPeriod" class="font-mono tabular-nums text-[var(--foreground)]"></span>
          </span>
          <input id="periodIC" type="range" min="0.300" max="0.460" step="0.001" class="accent-[var(--primary)] w-full" />
        </label>
        <label class="flex flex-col gap-1">
          <span class="flex justify-between text-[var(--muted-foreground)]">
            <span>Eyebox 宽</span><span id="valEbW" class="font-mono tabular-nums text-[var(--foreground)]"></span>
          </span>
          <input id="ebW" type="range" min="6" max="20" step="0.5" class="accent-[var(--primary)] w-full" />
        </label>
        <label class="flex flex-col gap-1">
          <span class="flex justify-between text-[var(--muted-foreground)]">
            <span>Eyebox 高</span><span id="valEbH" class="font-mono tabular-nums text-[var(--foreground)]"></span>
          </span>
          <input id="ebH" type="range" min="4" max="16" step="0.5" class="accent-[var(--primary)] w-full" />
        </label>
        <label class="flex flex-col gap-1">
          <span class="flex justify-between text-[var(--muted-foreground)]">
            <span>Eye Relief</span><span id="valER" class="font-mono tabular-nums text-[var(--foreground)]"></span>
          </span>
          <input id="eyeRelief" type="range" min="10" max="26" step="1" class="accent-[var(--primary)] w-full" />
        </label>
        <label class="flex flex-col gap-1">
          <span class="flex justify-between text-[var(--muted-foreground)]">
            <span>追迹 θx/θy</span><span id="valFovXY" class="font-mono tabular-nums text-[var(--foreground)]"></span>
          </span>
          <div class="flex gap-1">
            <input id="fovX" type="range" min="-10" max="10" step="0.5" value="0" class="accent-[var(--primary)] w-1/2" />
            <input id="fovY" type="range" min="-7.5" max="7.5" step="0.5" value="0" class="accent-[var(--primary)] w-1/2" />
          </div>
        </label>
        <label class="flex flex-col gap-1">
          <span class="flex justify-between text-[var(--muted-foreground)]">
            <span>z 放大</span><span id="valZScale" class="font-mono tabular-nums text-[var(--foreground)]"></span>
          </span>
          <input id="zScale" type="range" min="1" max="14" step="1" value="6" class="accent-[var(--primary)] w-full" />
        </label>
      </div>

      <!-- Controls Row 2: Region positions & FOV -->
      <div class="border-t border-[var(--border)] px-3 py-2 flex flex-wrap items-center justify-between gap-3 text-xs bg-[var(--background)]/40">
        <div class="flex items-center gap-2">
          <span class="font-semibold text-[#3b82f6]">IC</span>
          <label class="flex items-center gap-1"><span class="text-[var(--muted-foreground)]">x</span><input id="icX" type="number" step="0.5" class="w-14 px-1.5 py-0.5 rounded border border-[var(--border)] bg-[var(--background)] font-mono text-xs" /></label>
          <label class="flex items-center gap-1"><span class="text-[var(--muted-foreground)]">y</span><input id="icY" type="number" step="0.5" class="w-14 px-1.5 py-0.5 rounded border border-[var(--border)] bg-[var(--background)] font-mono text-xs" /></label>
        </div>
        <div class="flex items-center gap-2">
          <span class="font-semibold text-[#f97316]">EPE 偏移</span>
          <label class="flex items-center gap-1"><span class="text-[var(--muted-foreground)]">Δx</span><input id="epeDx" type="number" step="0.5" class="w-14 px-1.5 py-0.5 rounded border border-[var(--border)] bg-[var(--background)] font-mono text-xs" /></label>
          <label class="flex items-center gap-1"><span class="text-[var(--muted-foreground)]">Δy</span><input id="epeDy" type="number" step="0.5" class="w-14 px-1.5 py-0.5 rounded border border-[var(--border)] bg-[var(--background)] font-mono text-xs" /></label>
        </div>
        <div class="flex items-center gap-2">
          <span class="font-semibold text-[#ef4444]">Fixed Eyebox</span>
          <label class="flex items-center gap-1"><span class="text-[var(--muted-foreground)]">x</span><input id="ebX" type="number" step="0.5" class="w-14 px-1.5 py-0.5 rounded border border-[var(--border)] bg-[var(--background)] font-mono text-xs" /></label>
          <label class="flex items-center gap-1"><span class="text-[var(--muted-foreground)]">y</span><input id="ebY" type="number" step="0.5" class="w-14 px-1.5 py-0.5 rounded border border-[var(--border)] bg-[var(--background)] font-mono text-xs" /></label>
        </div>
        <div class="flex items-center gap-2">
          <span class="text-[var(--muted-foreground)]">设计半视场</span>
          <input id="fovMax" type="range" min="4" max="15" step="1" class="accent-[var(--primary)] w-24" />
          <span id="valFovMax" class="font-mono tabular-nums"></span>
        </div>
      </div>

      <!-- Readout -->
      <div id="coordBar" class="border-t border-[var(--border)] px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--muted-foreground)] font-mono tabular-nums"></div>
    </div>
  </div>

  <script>
    const CONFIG = __LAYOUT_JSON__;
    const canvas = document.getElementById('scene');
    const ctx = canvas.getContext('2d');
    const WG = CONFIG.wg;
    const WLS = WG.wavelengths && WG.wavelengths.length > 0 ? WG.wavelengths : [0.460, 0.532, 0.630];

    function wlColor(wl) {
      if (wl < 0.495) return '#3b82f6'; // Blue
      if (wl < 0.580) return '#22c55e'; // Green
      return '#ef4444';                 // Red
    }
    function wlTag(wl) {
      if (wl < 0.495) return 'B';
      if (wl < 0.580) return 'G';
      return 'R';
    }

    // Populate wavelength filter dropdown
    const wlSel = document.getElementById('wlFilter');
    WLS.forEach((w, i) => {
      const opt = document.createElement('option');
      opt.value = String(i);
      opt.textContent = `单色: ${wlTag(w)} (${(w * 1000).toFixed(0)}nm)`;
      wlSel.appendChild(opt);
    });

    function makeInitialState() {
      return {
        ic: { ...CONFIG.ic, face: 'top' },
        epe: { ...CONFIG.epe, face: 'top', dx: 0, dy: 0 },
        oc: { ...CONFIG.oc, face: 'top', dx: 0, dy: 0 },
        eyebox: { ...CONFIG.eyebox },
        phi1: CONFIG.kspace.phi1,
        phi2: CONFIG.kspace.phi2,
        periodIC: CONFIG.kspace.periodIC,
        fovMaxX: CONFIG.fov.maxX,
        fovMaxY: CONFIG.fov.maxY,
        fovX: 0,
        fovY: 0,
        zScale: 6,
        wlFilter: 'all',
        showCones: true,
        showFanout: true,
        mode: 'orbit',
        cam: { yaw: -0.48, pitch: 0.68, zoom: 9.6, panX: -35, panY: 18 },
        dragging: null,
        hoverTarget: null,
      };
    }

    let state = makeInitialState();

    // ---------- 2D Convex Geometry ----------
    function cross2(o, a, b) { return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]); }

    function convexHull(points) {
      if (points.length <= 2) return points.slice();
      const pts = points.slice().sort((a, b) => a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]);
      const lower = [];
      for (const p of pts) {
        while (lower.length >= 2 && cross2(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
        lower.push(p);
      }
      const upper = [];
      for (let i = pts.length - 1; i >= 0; i--) {
        const p = pts[i];
        while (upper.length >= 2 && cross2(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
        upper.push(p);
      }
      upper.pop(); lower.pop();
      return lower.concat(upper);
    }

    function clipHalfPlane(poly, a, b) {
      const out = [];
      if (!poly || poly.length === 0) return out;
      const inside = (p) => cross2(a, b, p) >= -1e-9;
      const intersect = (p1, p2) => {
        const dx1 = p2[0] - p1[0], dy1 = p2[1] - p1[1];
        const dx2 = b[0] - a[0], dy2 = b[1] - a[1];
        const denom = dx1 * dy2 - dy1 * dx2;
        if (Math.abs(denom) < 1e-12) return p1;
        const t = ((a[0] - p1[0]) * dy2 - (a[1] - p1[1]) * dx2) / denom;
        return [p1[0] + t * dx1, p1[1] + t * dy1];
      };
      let s = poly[poly.length - 1];
      for (const e of poly) {
        if (inside(e)) { if (!inside(s)) out.push(intersect(s, e)); out.push(e); }
        else if (inside(s)) { out.push(intersect(s, e)); }
        s = e;
      }
      return out;
    }

    function clipConvexPoly(subject, clip) {
      let out = subject.slice();
      for (let i = 0; i < clip.length; i++) {
        out = clipHalfPlane(out, clip[i], clip[(i + 1) % clip.length]);
        if (out.length === 0) break;
      }
      return out;
    }

    function polyArea(poly) {
      if (!poly || poly.length < 3) return 0;
      let a = 0;
      for (let i = 0; i < poly.length; i++) {
        const [x0, y0] = poly[i], [x1, y1] = poly[(i + 1) % poly.length];
        a += x0 * y1 - x1 * y0;
      }
      return Math.abs(a) * 0.5;
    }

    function pointInConvex(x, y, poly) {
      if (!poly || poly.length < 3) return false;
      for (let i = 0; i < poly.length; i++) {
        if (cross2(poly[i], poly[(i + 1) % poly.length], [x, y]) < -1e-7) return false;
      }
      return true;
    }

    function polyCentroid(poly) {
      if (!poly || poly.length === 0) return [0, 0];
      let cx = 0, cy = 0;
      for (const p of poly) { cx += p[0]; cy += p[1]; }
      return [cx / poly.length, cy / poly.length];
    }

    function polyBounds(polys) {
      let minx = Infinity, miny = Infinity, maxx = -Infinity, maxy = -Infinity;
      for (const poly of polys) {
        for (const [x, y] of poly) {
          if (x < minx) minx = x; if (x > maxx) maxx = x;
          if (y < miny) miny = y; if (y > maxy) maxy = y;
        }
      }
      return { minx, miny, maxx, maxy };
    }

    function shiftPoly(poly, dx, dy) { return poly.map(([x, y]) => [x + dx, y + dy]); }

    function circlePoly(cx, cy, r, n = 20) {
      const pts = [];
      for (let i = 0; i < n; i++) {
        const a = (i / n) * Math.PI * 2;
        pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]);
      }
      return pts;
    }

    function rectPoly(cx, cy, w, h) {
      return [[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2], [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]];
    }

    function sweepPoly(poly, dir, len = 95) {
      const nrm = Math.hypot(dir[0], dir[1]);
      if (nrm < 1e-9) return poly;
      const ux = (dir[0] / nrm) * len, uy = (dir[1] / nrm) * len;
      return convexHull(poly.concat(poly.map(([x, y]) => [x + ux, y + uy])));
    }

    function fovToK(fxDeg, fyDeg) {
      const tx = Math.tan(fxDeg * Math.PI / 180);
      const ty = Math.tan(fyDeg * Math.PI / 180);
      const nrm = Math.sqrt(1 + tx * tx + ty * ty);
      return [WG.nAmb * tx / nrm, WG.nAmb * ty / nrm, WG.nAmb / nrm];
    }

    // Closed RGB 3-grating k-space at a specific wavelength (supports asymmetric periodOC != periodIC)
    function kSpaceAtWl(wl, phi1Deg, phi2Deg, periodIC, periodOC = null) {
      const pOC = periodOC || (periodIC * (CONFIG.kspace.periodOC / CONFIG.kspace.periodIC));
      const k1Mag = wl / periodIC;
      const k2Mag = wl / pOC;
      const kIC = [k1Mag * Math.cos(phi1Deg * Math.PI / 180), k1Mag * Math.sin(phi1Deg * Math.PI / 180)];
      const k2 = [k2Mag * Math.cos(phi2Deg * Math.PI / 180), k2Mag * Math.sin(phi2Deg * Math.PI / 180)];
      const kEPE = [k2[0] - kIC[0], k2[1] - kIC[1]];
      const kOC = [-k2[0], -k2[1]];
      const epeMag = Math.hypot(kEPE[0], kEPE[1]);
      const periodEPE = epeMag > 1e-6 ? wl / epeMag : 0;
      const angleEPE = Math.atan2(kEPE[1], kEPE[0]) * 180 / Math.PI;
      const angleOC = Math.atan2(kOC[1], kOC[0]) * 180 / Math.PI;
      return { wl, kIC, kEPE, kOC, periodIC, periodEPE, periodOC: pOC, angleIC: phi1Deg, angleEPE, angleOC };
    }

    // ---------- Full-FOV Pupil-Cone OC + RGB-Union EPE Synthesis ----------
    function computeGeometry(overridePhi1 = null, overridePhi2 = null) {
      const p1 = overridePhi1 !== null ? overridePhi1 : state.phi1;
      const p2 = overridePhi2 !== null ? overridePhi2 : state.phi2;
      const ksList = WLS.map((wl) => kSpaceAtWl(wl, p1, p2, state.periodIC));
      const ksRef = ksList[Math.floor(ksList.length / 2)];

      const icPoly = circlePoly(state.ic.cx, state.ic.cy, state.ic.r, 24);
      const eb = state.eyebox;
      const ebPoly = rectPoly(eb.cx, eb.cy, eb.w, eb.h);
      const rp = 0.5 * (eb.pupilDiameter || 4.0);

      // 1. Sample human eye pupils across FIXED Eyebox and cast FULL FOV cones onto substrate -> OC
      const hxC = Math.max(0, eb.w / 2 - rp);
      const hyC = Math.max(0, eb.h / 2 - rp);
      const uList = hxC > 1e-6 ? [-1, 0, 1] : [0];
      const vList = hyC > 1e-6 ? [-1, 0, 1] : [0];

      const pupils = [];
      const ocAllPts = [];
      const fx = state.fovMaxX, fy = state.fovMaxY;

      for (const v of vList) {
        const py = eb.cy + v * hyC;
        for (const u of uList) {
          const px = eb.cx + u * hxC;
          const disk = circlePoly(px, py, rp, 16);
          const conePts = [], coneCorners = [];
          for (const ax of [-fx, fx]) {
            for (const ay of [-fy, fy]) {
              const dx = -eb.eyeRelief * Math.tan(ax * Math.PI / 180);
              const dy = -eb.eyeRelief * Math.tan(ay * Math.PI / 180);
              coneCorners.push([px + dx, py + dy]);
              for (const pt of shiftPoly(disk, dx, dy)) conePts.push(pt);
            }
          }
          const coneFootprint = convexHull(conePts);
          for (const pt of coneFootprint) ocAllPts.push(pt);
          pupils.push({ cx: px, cy: py, u, v, disk, coneFootprint, coneCorners });
        }
      }

      const ocPoly = shiftPoly(convexHull(ocAllPts), state.oc.dx, state.oc.dy);

      // 2. Per-(RGB wavelength, FOV) TIR check + IC-fanout ∩ OC-back-fanout -> RGB-union EPE
      const fovPts = [
        [-fx, -fy], [0, -fy], [fx, -fy],
        [-fx, 0],   [0, 0],   [fx, 0],
        [-fx, fy],  [0, fy],  [fx, fy],
      ];
      const icFanAllPts = [], ocBackAllPts = [], epePts = [];
      const tirByWl = {};

      for (const ks of ksList) {
        let wlTirOk = true;
        for (const [ax, ay] of fovPts) {
          const [kx, ky, kz] = fovToK(ax, ay);
          const k1 = [kx + ks.kIC[0], ky + ks.kIC[1]];
          const k2 = [k1[0] + ks.kEPE[0], k1[1] + ks.kEPE[1]];
          const m1 = Math.hypot(k1[0], k1[1]), m2 = Math.hypot(k2[0], k2[1]);
          if (m1 <= WG.nAmb || m1 >= WG.nSub || m2 <= WG.nAmb || m2 >= WG.nSub) wlTirOk = false;

          const dx = -eb.eyeRelief * (kx / kz);
          const dy = -eb.eyeRelief * (ky / kz);
          const ocF = clipConvexPoly(shiftPoly(ebPoly, dx + state.oc.dx, dy + state.oc.dy), ocPoly);
          if (ocF.length < 3) continue;
          const icFanF = sweepPoly(icPoly, k1, 75);
          const ocBackF = sweepPoly(ocF, [-k2[0], -k2[1]], 75);
          for (const p of icFanF) icFanAllPts.push(p);
          for (const p of ocBackF) ocBackAllPts.push(p);
          for (const p of clipConvexPoly(icFanF, ocBackF)) epePts.push(p);
        }
        tirByWl[wlTag(ks.wl)] = wlTirOk;
      }

      const icFanoutPoly = convexHull(icFanAllPts);
      const ocBackPoly = convexHull(ocBackAllPts);
      const epeRawPoly = epePts.length >= 3 ? convexHull(epePts) : [];
      const epePoly = epeRawPoly.length >= 3 ? shiftPoly(epeRawPoly, state.epe.dx, state.epe.dy) : [];

      const overlaps = [];
      const ovIC_EPE = epePoly.length >= 3 ? polyArea(clipConvexPoly(icPoly, epePoly)) : 0;
      const ovEPE_OC = epePoly.length >= 3 ? polyArea(clipConvexPoly(epePoly, ocPoly)) : 0;
      const ovIC_OC = polyArea(clipConvexPoly(icPoly, ocPoly));
      if (ovIC_EPE > 0.05) overlaps.push(`IC∩EPE(${ovIC_EPE.toFixed(1)}mm²)`);
      if (ovEPE_OC > 0.05) overlaps.push(`EPE∩OC(${ovEPE_OC.toFixed(1)}mm²)`);
      if (ovIC_OC > 0.05) overlaps.push(`IC∩OC(${ovIC_OC.toFixed(1)}mm²)`);

      const allShapes = [icPoly, ocPoly];
      if (epePoly.length >= 3) allShapes.push(epePoly);
      const b = polyBounds(allShapes);
      const pad = 4.0;
      const wgBox = { xmin: b.minx - pad, xmax: b.maxx + pad, ymin: b.miny - pad, ymax: b.ymax + pad };

      return { ksList, ksRef, icPoly, ebPoly, ocPoly, epePoly, icFanoutPoly, ocBackPoly, pupils, wgBox, overlaps, ovTotal: ovIC_EPE + ovEPE_OC + ovIC_OC, tirByWl };
    }

    function optimizeKDirections() {
      let best = null;
      for (let p1 = -35; p1 >= -65; p1 -= 2.5) {
        for (let p2 = 35; p2 <= 65; p2 += 2.5) {
          const g = computeGeometry(p1, p2);
          const allTir = Object.values(g.tirByWl).every(Boolean);
          if (allTir && g.ovTotal < 0.01 && g.epePoly.length >= 3) {
            const area = polyArea(g.epePoly);
            if (!best || area < best.area) best = { p1, p2, area };
          }
        }
      }
      if (best) {
        state.phi1 = best.p1;
        state.phi2 = best.p2;
        state.epe.dx = 0; state.epe.dy = 0; state.oc.dx = 0; state.oc.dy = 0;
        syncInputs();
        draw();
      }
    }

    // ---------- Multi-Wavelength RGB Physical 3D Ray Tracer (same-side +z, all couplers on top face) ----------
    function traceRays(geom) {
      const { ksList, ocPoly, epePoly, wgBox } = geom;
      const [kxIn, kyIn, kzIn] = fovToK(state.fovX, state.fovY);
      const t = WG.thickness;
      const zEyeVis = t + (state.eyebox.eyeRelief * 0.36) / state.zScale;

      const activeKs = state.wlFilter === 'all' ? ksList : [ksList[parseInt(state.wlFilter, 10)] || ksList[0]];
      const seeds = state.wlFilter === 'all'
        ? [[state.ic.cx, state.ic.cy]]
        : [
            [state.ic.cx, state.ic.cy],
            [state.ic.cx - state.ic.r * 0.45, state.ic.cy + state.ic.r * 0.45],
            [state.ic.cx + state.ic.r * 0.45, state.ic.cy - state.ic.r * 0.45],
          ];

      const segments = [];
      let eyeboxHits = 0;
      let quads = { TL: 0, TR: 0, BL: 0, BR: 0 };
      const zProj = zEyeVis * 0.92;

      for (const ks of activeKs) {
        const col = wlColor(ks.wl);
        const queue = [];

        for (const [sx, sy] of seeds) {
          const sx0 = sx - (zProj - t) * (kxIn / kzIn);
          const sy0 = sy - (zProj - t) * (kyIn / kzIn);
          segments.push({ x0: sx0, y0: sy0, z0: zProj, x1: sx, y1: sy, z1: t, color: col, alpha: 0.9, width: 1.8 });

          const kx1 = kxIn + ks.kIC[0], ky1 = kyIn + ks.kIC[1];
          const k1sq = kx1 * kx1 + ky1 * ky1;
          if (k1sq <= WG.nAmb * WG.nAmb || k1sq >= WG.nSub * WG.nSub) continue;
          const kz1 = -Math.sqrt(WG.nSub * WG.nSub - k1sq);
          queue.push({ x: sx, y: sy, z: t, kx: kx1, ky: ky1, kz: kz1, stage: 'ic_epe', bounces: 0, energy: 1.0, epeSplits: 0, ocSplits: 0 });
        }

        let wlSegs = 0;
        while (queue.length > 0 && wlSegs < 950) {
          const ray = queue.shift();
          if (ray.bounces >= 120 || ray.energy < 0.04) continue;
          const nextZ = ray.z === 0 ? t : 0;
          const dz = nextZ - ray.z;
          if (dz * ray.kz <= 1e-9) continue;

          const nx = ray.x + dz * (ray.kx / ray.kz);
          const ny = ray.y + dz * (ray.ky / ray.kz);
          const inWg = nx >= wgBox.xmin && nx <= wgBox.xmax && ny >= wgBox.ymin && ny <= wgBox.ymax;

          segments.push({ x0: ray.x, y0: ray.y, z0: ray.z, x1: nx, y1: ny, z1: nextZ, color: col, alpha: Math.max(0.18, ray.energy * 0.78), width: 1.2 });
          wlSegs++;
          if (!inWg) continue;

          const face = nextZ === t ? 'top' : 'bottom';
          let interacted = false;

          if (face === 'top' && ray.stage === 'ic_epe' && pointInConvex(nx, ny, epePoly)) {
            interacted = true;
            queue.push({ ...ray, x: nx, y: ny, z: nextZ, kz: -ray.kz, bounces: ray.bounces + 1, energy: ray.energy * 0.87, epeSplits: ray.epeSplits + 1 });
            if (ray.epeSplits < 14) {
              const kx2 = ray.kx + ks.kEPE[0], ky2 = ray.ky + ks.kEPE[1];
              const k2sq = kx2 * kx2 + ky2 * ky2;
              if (k2sq > WG.nAmb * WG.nAmb && k2sq < WG.nSub * WG.nSub) {
                const kz2 = -Math.sign(ray.kz) * Math.sqrt(WG.nSub * WG.nSub - k2sq);
                queue.push({ x: nx, y: ny, z: nextZ, kx: kx2, ky: ky2, kz: kz2, stage: 'epe_oc', bounces: ray.bounces + 1, energy: ray.energy * 0.65, epeSplits: ray.epeSplits + 1, ocSplits: 0 });
              }
            }
          }

          if (face === 'top' && ray.stage === 'epe_oc' && pointInConvex(nx, ny, ocPoly)) {
            interacted = true;
            queue.push({ ...ray, x: nx, y: ny, z: nextZ, kz: -ray.kz, bounces: ray.bounces + 1, energy: ray.energy * 0.85, ocSplits: ray.ocSplits + 1 });
            const kxOut = ray.kx + ks.kOC[0], kyOut = ray.ky + ks.kOC[1];
            const kOutSq = kxOut * kxOut + kyOut * kyOut;
            if (kOutSq < WG.nAmb * WG.nAmb && ray.ocSplits % 2 === 0) {
              const kzOut = Math.sqrt(WG.nAmb * WG.nAmb - kOutSq);
              const exPhys = nx + state.eyebox.eyeRelief * (kxOut / kzOut);
              const eyPhys = ny + state.eyebox.eyeRelief * (kyOut / kzOut);
              const dxEb = exPhys - state.eyebox.cx, dyEb = eyPhys - state.eyebox.cy;
              const inEb = Math.abs(dxEb) <= state.eyebox.w / 2 && Math.abs(dyEb) <= state.eyebox.h / 2;
              if (inEb) {
                eyeboxHits++;
                if (dxEb <= 0 && dyEb >= 0) quads.TL++;
                if (dxEb >= 0 && dyEb >= 0) quads.TR++;
                if (dxEb <= 0 && dyEb <= 0) quads.BL++;
                if (dxEb >= 0 && dyEb <= 0) quads.BR++;
              }
              segments.push({ x0: nx, y0: ny, z0: nextZ, x1: exPhys, y1: eyPhys, z1: zEyeVis, color: inEb ? col : '#94a3b8', alpha: inEb ? Math.max(0.45, ray.energy * 0.92) : 0.14, width: inEb ? 1.75 : 1.0 });
            }
          }

          if (!interacted) {
            queue.push({ ...ray, x: nx, y: ny, z: nextZ, kz: -ray.kz, bounces: ray.bounces + 1 });
          }
        }
      }
      return { segments, eyeboxHits, quads, zEyeVis };
    }

    // ---------- 3D Projection & Drawing ----------
    const WORLD_CENTER = [13, -7];

    function project(x, y, z) {
      const wx = x - WORLD_CENTER[0], wy = y - WORLD_CENTER[1], wz = z * state.zScale;
      const cy = Math.cos(state.cam.yaw), sy = Math.sin(state.cam.yaw);
      const cp = Math.cos(state.cam.pitch), sp = Math.sin(state.cam.pitch);
      const x1 = wx * cy - wy * sy;
      const y1 = wx * sy + wy * cy;
      const z2 = y1 * sp + wz * cp;
      return {
        x: canvas.clientWidth / 2 + state.cam.panX + x1 * state.cam.zoom,
        y: canvas.clientHeight / 2 + state.cam.panY - z2 * state.cam.zoom,
      };
    }

    function screenToWorldXY(sx, sy) {
      const t = WG.thickness;
      const p0 = project(0, 0, t), px = project(1, 0, t), py = project(0, 1, t);
      const a = px.x - p0.x, b = py.x - p0.x, c = px.y - p0.y, d = py.y - p0.y;
      const det = a * d - b * c;
      if (Math.abs(det) < 1e-6) return null;
      const rx = sx - p0.x, ry = sy - p0.y;
      return { x: (d * rx - b * ry) / det, y: (-c * rx + a * ry) / det };
    }

    function drawPoly3D(pts2D, z, fill, stroke, lineWidth = 1.4, dashed = false) {
      if (!pts2D || pts2D.length < 3) return;
      const pts = pts2D.map(([x, y]) => project(x, y, z));
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(pts[0].x, pts[0].y);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
      ctx.closePath();
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lineWidth; if (dashed) ctx.setLineDash([5, 3]); ctx.stroke(); }
      ctx.restore();
    }

    function drawQuad3D(pts3D, fill, stroke, lineWidth = 1.0) {
      const pts = pts3D.map(([x, y, z]) => project(x, y, z));
      ctx.save();
      ctx.beginPath(); ctx.moveTo(pts[0].x, pts[0].y);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
      ctx.closePath();
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lineWidth; ctx.stroke(); }
      ctx.restore();
    }

    function drawKArrow(cx, cy, z, angleDeg, color, len = 3.0) {
      const phi = angleDeg * Math.PI / 180;
      const p0 = project(cx, cy, z);
      const p1 = project(cx + len * Math.cos(phi), cy + len * Math.sin(phi), z);
      ctx.save();
      ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 2.0;
      ctx.beginPath(); ctx.moveTo(p0.x, p0.y); ctx.lineTo(p1.x, p1.y); ctx.stroke();
      const ang = Math.atan2(p1.y - p0.y, p1.x - p0.x), hs = 6.5;
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p1.x - hs * Math.cos(ang - 0.45), p1.y - hs * Math.sin(ang - 0.45));
      ctx.lineTo(p1.x - hs * Math.cos(ang + 0.45), p1.y - hs * Math.sin(ang + 0.45));
      ctx.closePath(); ctx.fill();
      ctx.restore();
    }

    // Full RGB k-space diagram inset inside n_amb / n_sub TIR annulus
    function drawKSpaceInset(ksList, theme) {
      const w = canvas.clientWidth, h = canvas.clientHeight;
      const size = 158, pad = 12;
      const x0 = w - size - pad, y0 = h - size - pad;
      const cx = x0 + size / 2, cy = y0 + size / 2;
      const scale = (size * 0.42) / WG.nSub;

      ctx.save();
      ctx.fillStyle = theme.insetBg;
      ctx.strokeStyle = theme.glassEdge;
      ctx.lineWidth = 1.0;
      ctx.beginPath(); ctx.roundRect(x0, y0, size, size, 8); ctx.fill(); ctx.stroke();

      // n_sub=2.0 and n_amb=1.0 TIR circles
      ctx.beginPath(); ctx.arc(cx, cy, WG.nSub * scale, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(59,130,246,0.08)'; ctx.fill();
      ctx.strokeStyle = 'rgba(59,130,246,0.55)'; ctx.stroke();

      ctx.beginPath(); ctx.arc(cx, cy, WG.nAmb * scale, 0, Math.PI * 2);
      ctx.setLineDash([3, 2]); ctx.strokeStyle = theme.muted; ctx.stroke(); ctx.setLineDash([]);

      // Input FOV square
      const fx = state.fovMaxX, fy = state.fovMaxY;
      const fovCorners = [[-fx, -fy], [fx, -fy], [fx, fy], [-fx, fy]].map(([ax, ay]) => fovToK(ax, ay));

      function drawFovBox(ox, oy, col, lw = 1.1) {
        ctx.beginPath();
        fovCorners.forEach(([kx, ky], i) => {
          const px = cx + (ox + kx) * scale;
          const py = cy - (oy + ky) * scale;
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        });
        ctx.closePath();
        ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.stroke();
      }
      drawFovBox(0, 0, theme.fg, 1.0);

      // Draw ALL THREE RGB FOV shifts & triangles!
      for (const ks of ksList) {
        const col = wlColor(ks.wl);
        const k1x = ks.kIC[0], k1y = ks.kIC[1];
        const k2x = k1x + ks.kEPE[0], k2y = k1y + ks.kEPE[1];
        drawFovBox(k1x, k1y, col, 1.3);
        drawFovBox(k2x, k2y, col, 1.3);

        ctx.strokeStyle = col; ctx.lineWidth = 1.1; ctx.globalAlpha = 0.7;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + k1x * scale, cy - k1y * scale);
        ctx.lineTo(cx + k2x * scale, cy - k2y * scale);
        ctx.lineTo(cx, cy);
        ctx.stroke();
        ctx.globalAlpha = 1.0;
      }

      ctx.font = '600 12px ui-monospace, monospace';
      ctx.fillStyle = theme.fg;
      ctx.textAlign = 'left';
      ctx.fillText(`RGB k-space (n=${WG.nSub})`, x0 + 7, y0 + 15);
      ctx.restore();
    }

    function getThemeColors() {
      const style = getComputedStyle(document.documentElement);
      const isLight = document.documentElement.classList.contains('light');
      return {
        fg: style.getPropertyValue('--foreground').trim() || (isLight ? '#111827' : '#f3f4f6'),
        muted: style.getPropertyValue('--muted-foreground').trim() || (isLight ? '#6b7280' : '#9ca3af'),
        glassFill: isLight ? 'rgba(148, 163, 184, 0.14)' : 'rgba(148, 163, 184, 0.10)',
        glassEdge: isLight ? 'rgba(71, 85, 105, 0.55)' : 'rgba(148, 163, 184, 0.45)',
        eyeboxStroke: isLight ? '#dc2626' : '#f87171',
        eyeboxFill: isLight ? 'rgba(220, 38, 38, 0.08)' : 'rgba(248, 113, 113, 0.10)',
        insetBg: isLight ? 'rgba(255, 255, 255, 0.92)' : 'rgba(17, 24, 39, 0.90)',
      };
    }

    let lastGeom = null;

    function draw() {
      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth, h = canvas.clientHeight;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const geom = computeGeometry();
      lastGeom = geom;
      const { ksList, ksRef, icPoly, ebPoly, ocPoly, epePoly, icFanoutPoly, ocBackPoly, pupils, wgBox, overlaps, tirByWl } = geom;
      const theme = getThemeColors();
      const t = WG.thickness;

      // 1. Glass substrate (n=2.0)
      const b0 = [wgBox.xmin, wgBox.ymin, 0], b1 = [wgBox.xmax, wgBox.ymin, 0], b2 = [wgBox.xmax, wgBox.ymax, 0], b3 = [wgBox.xmin, wgBox.ymax, 0];
      const t0 = [wgBox.xmin, wgBox.ymin, t], t1 = [wgBox.xmax, wgBox.ymin, t], t2 = [wgBox.xmax, wgBox.ymax, t], t3 = [wgBox.xmin, wgBox.ymax, t];
      drawPoly3D([[wgBox.xmin, wgBox.ymin], [wgBox.xmax, wgBox.ymin], [wgBox.xmax, wgBox.ymax], [wgBox.xmin, wgBox.ymax]], 0, theme.glassFill, theme.glassEdge, 1.0, true);
      drawQuad3D([b0, b1, t1, t0], theme.glassFill, theme.glassEdge, 0.9);
      drawQuad3D([b1, b2, t2, t1], theme.glassFill, theme.glassEdge, 0.9);
      drawQuad3D([b2, b3, t3, t2], theme.glassFill, theme.glassEdge, 0.9);
      drawQuad3D([b3, b0, t0, t3], theme.glassFill, theme.glassEdge, 0.9);
      drawPoly3D([[wgBox.xmin, wgBox.ymin], [wgBox.xmax, wgBox.ymin], [wgBox.xmax, wgBox.ymax], [wgBox.xmin, wgBox.ymax]], t, theme.glassFill, theme.glassEdge, 1.2, false);

      // 2. Fanout construction wedges
      if (state.showFanout) {
        drawPoly3D(icFanoutPoly, t, 'rgba(59,130,246,0.06)', 'rgba(59,130,246,0.32)', 1.0, true);
        drawPoly3D(ocBackPoly, t, 'rgba(34,197,94,0.06)', 'rgba(34,197,94,0.32)', 1.0, true);
      }

      // 3. All 3 regions on top face (z = t, n_grating = 1.9)
      const hasOv = overlaps.length > 0;
      const icH = state.mode === 'drag' && state.hoverTarget === 'IC';
      drawPoly3D(icPoly, t, icH ? 'rgba(59,130,246,0.42)' : 'rgba(59,130,246,0.22)', '#3b82f6', icH ? 2.6 : 1.8, false);
      drawKArrow(state.ic.cx, state.ic.cy, t, ksRef.angleIC, '#3b82f6', 2.6);

      if (epePoly.length >= 3) {
        const epeH = state.mode === 'drag' && state.hoverTarget === 'EPE';
        drawPoly3D(epePoly, t, epeH ? 'rgba(249,115,22,0.42)' : 'rgba(249,115,22,0.24)', hasOv ? '#ef4444' : '#f97316', epeH ? 2.6 : 2.0, false);
        const [ex, ey] = polyCentroid(epePoly);
        drawKArrow(ex, ey, t, ksRef.angleEPE, '#f97316', 3.0);
      }

      const ocH = state.mode === 'drag' && state.hoverTarget === 'OC';
      drawPoly3D(ocPoly, t, ocH ? 'rgba(34,197,94,0.38)' : 'rgba(34,197,94,0.20)', hasOv ? '#ef4444' : '#22c55e', ocH ? 2.6 : 2.0, false);
      const [ocx, ocy] = polyCentroid(ocPoly);
      drawKArrow(ocx, ocy, t, ksRef.angleOC, '#22c55e', 3.2);

      // 4. Traced RGB 3D Rays
      const { segments, eyeboxHits, quads, zEyeVis } = traceRays(geom);
      ctx.save(); ctx.lineCap = 'round';
      for (const s of segments) {
        const p0 = project(s.x0, s.y0, s.z0), p1 = project(s.x1, s.y1, s.z1);
        ctx.strokeStyle = s.color; ctx.globalAlpha = s.alpha; ctx.lineWidth = s.width;
        ctx.beginPath(); ctx.moveTo(p0.x, p0.y); ctx.lineTo(p1.x, p1.y); ctx.stroke();
      }
      ctx.restore();

      // 5. Fixed Eyebox + sampled human eye pupils + full-FOV projection cones
      const ebH = state.mode === 'drag' && state.hoverTarget === 'Eyebox';
      drawPoly3D(ebPoly, zEyeVis, ebH ? 'rgba(239,68,68,0.22)' : theme.eyeboxFill, theme.eyeboxStroke, ebH ? 2.8 : 1.9, true);

      if (state.showCones) {
        for (const p of pupils) {
          const isKey = (p.u === 0 && p.v === 0) || (Math.abs(p.u) === 1 && Math.abs(p.v) === 1);
          drawPoly3D(p.disk, zEyeVis, 'rgba(236,72,153,0.18)', '#ec4899', isKey ? 1.4 : 0.9, false);
          if (isKey) {
            const pTop = project(p.cx, p.cy, zEyeVis);
            ctx.save();
            ctx.strokeStyle = 'rgba(236,72,153,0.36)';
            ctx.lineWidth = 1.0;
            ctx.setLineDash([3, 3]);
            for (const [cx2, cy2] of p.coneCorners) {
              const pBot = project(cx2 + state.oc.dx, cy2 + state.oc.dy, t);
              ctx.beginPath(); ctx.moveTo(pTop.x, pTop.y); ctx.lineTo(pBot.x, pBot.y); ctx.stroke();
            }
            ctx.restore();
          }
        }
      }

      // 6. Labels + RGB k-space inset
      ctx.save();
      ctx.font = '600 12px ui-sans-serif, system-ui, sans-serif';
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillStyle = theme.fg;
      const pProj = project(state.ic.cx, state.ic.cy, zEyeVis * 0.96);
      ctx.fillText('RGB Projector (+z)', pProj.x, pProj.y - 10);
      const pIC = project(state.ic.cx, state.ic.cy, t);
      ctx.fillText('IC', pIC.x, pIC.y - 14);
      if (epePoly.length >= 3) {
        const [ex, ey] = polyCentroid(epePoly);
        const pEPE = project(ex, ey, t);
        ctx.fillText('EPE (RGB并集)', pEPE.x, pEPE.y - 12);
      }
      const pOC = project(ocx, ocy, t);
      ctx.fillText('OC (全视场瞳孔锥)', pOC.x, pOC.y - 12);
      const pEb = project(state.eyebox.cx, state.eyebox.cy + state.eyebox.h / 2 + 1.5, zEyeVis);
      ctx.fillStyle = theme.eyeboxStroke;
      ctx.fillText(`Fixed Eyebox (${state.eyebox.w.toFixed(1)}×${state.eyebox.h.toFixed(1)} mm)`, pEb.x, pEb.y);
      ctx.restore();

      drawKSpaceInset(ksList, theme);

      // Diagnostics
      const ocB = polyBounds([ocPoly]);
      const tirAllOk = Object.values(tirByWl).every(Boolean);
      const tirStr = Object.entries(tirByWl).map(([k, ok]) => `${k}:${ok ? '✓' : '✗'}`).join(' ');
      const ovText = hasOv ? `⚠️ 重叠: ${overlaps.join(', ')}` : '✓ 0 重叠';
      const stEl = document.getElementById('statusBadge');
      stEl.textContent = `${ovText} | TIR[${tirStr}] | 象限 TL:${quads.TL} TR:${quads.TR} BL:${quads.BL} BR:${quads.BR}`;
      stEl.style.color = hasOv || !tirAllOk || quads.BR === 0 ? '#ef4444' : '';

      document.getElementById('coordBar').innerHTML =
        `<span>n_sub=${WG.nSub} · n_g=${WG.nGrating || 1.9}</span>` +
        `<span>IC: Λ=${state.periodIC.toFixed(3)}μm @ ${ksRef.angleIC.toFixed(0)}°</span>` +
        `<span>EPE: Λ=${ksRef.periodEPE.toFixed(3)}μm @ ${ksRef.angleEPE.toFixed(1)}°</span>` +
        `<span>OC: Λ=${state.periodIC.toFixed(3)}μm @ ${ksRef.angleOC.toFixed(0)}° · ${(ocB.maxx-ocB.minx).toFixed(1)}×${(ocB.maxy-ocB.miny).toFixed(1)}mm</span>` +
        `<span>Eyebox命中: ${eyeboxHits}</span>`;
    }

    function syncInputs() {
      document.getElementById('phi1').value = state.phi1;
      document.getElementById('valPhi1').textContent = `${state.phi1 >= 0 ? '+' : ''}${state.phi1.toFixed(1)}°`;
      document.getElementById('phi2').value = state.phi2;
      document.getElementById('valPhi2').textContent = `${state.phi2 >= 0 ? '+' : ''}${state.phi2.toFixed(1)}°`;
      document.getElementById('periodIC').value = state.periodIC;
      document.getElementById('valPeriod').textContent = `${state.periodIC.toFixed(3)}μm`;
      document.getElementById('ebW').value = state.eyebox.w;
      document.getElementById('valEbW').textContent = `${state.eyebox.w.toFixed(1)}mm`;
      document.getElementById('ebH').value = state.eyebox.h;
      document.getElementById('valEbH').textContent = `${state.eyebox.h.toFixed(1)}mm`;
      document.getElementById('eyeRelief').value = state.eyebox.eyeRelief;
      document.getElementById('valER').textContent = `${state.eyebox.eyeRelief}mm`;
      document.getElementById('fovMax').value = state.fovMaxX;
      document.getElementById('valFovMax').textContent = `±${state.fovMaxX}°`;
      document.getElementById('valFovXY').textContent = `${state.fovX.toFixed(0)}°,${state.fovY.toFixed(0)}°`;
      document.getElementById('zScale').value = state.zScale;
      document.getElementById('valZScale').textContent = `${state.zScale}×`;
      document.getElementById('icX').value = state.ic.cx.toFixed(1);
      document.getElementById('icY').value = state.ic.cy.toFixed(1);
      document.getElementById('epeDx').value = state.epe.dx.toFixed(1);
      document.getElementById('epeDy').value = state.epe.dy.toFixed(1);
      document.getElementById('ebX').value = state.eyebox.cx.toFixed(1);
      document.getElementById('ebY').value = state.eyebox.cy.toFixed(1);
    }

    function syncModeUI() {
      const bO = document.getElementById('modeOrbit'), bD = document.getElementById('modeDrag');
      const hint = document.getElementById('hintBadge');
      const act = ['bg-[var(--primary)]', 'text-[var(--primary-foreground)]'];
      const idl = ['bg-[var(--background)]', 'text-[var(--foreground)]'];
      if (state.mode === 'orbit') {
        bO.classList.add(...act); bO.classList.remove(...idl);
        bD.classList.add(...idl); bD.classList.remove(...act);
        canvas.style.cursor = 'grab';
        hint.textContent = '3D 旋转模式：拖动旋转 · 滚轮缩放 · 右下角实时显示 RGB k-space (n=2.0)';
      } else {
        bD.classList.add(...act); bD.classList.remove(...idl);
        bO.classList.add(...idl); bO.classList.remove(...act);
        canvas.style.cursor = 'move';
        hint.textContent = '拖动区域模式：直接拖 IC / EPE / OC / Eyebox（空白处可旋转 3D）';
      }
    }

    function hitTest(sx, sy) {
      if (!lastGeom) return null;
      const wpt = screenToWorldXY(sx, sy);
      if (!wpt) return null;
      if (Math.hypot(wpt.x - state.ic.cx, wpt.y - state.ic.cy) <= state.ic.r + 1.2) return 'IC';
      if (Math.abs(wpt.x - state.eyebox.cx) <= state.eyebox.w / 2 && Math.abs(wpt.y - state.eyebox.cy) <= state.eyebox.h / 2) return 'Eyebox';
      if (pointInConvex(wpt.x, wpt.y, lastGeom.epePoly)) return 'EPE';
      if (pointInConvex(wpt.x, wpt.y, lastGeom.ocPoly)) return 'OC';
      return null;
    }

    canvas.addEventListener('pointerdown', (e) => {
      const rect = canvas.getBoundingClientRect();
      const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
      canvas.setPointerCapture(e.pointerId);
      if (state.mode === 'drag') {
        const hit = hitTest(sx, sy);
        if (hit) {
          const wpt = screenToWorldXY(sx, sy);
          const orig = hit === 'IC' ? [state.ic.cx, state.ic.cy]
                     : hit === 'Eyebox' ? [state.eyebox.cx, state.eyebox.cy]
                     : hit === 'EPE' ? [state.epe.dx, state.epe.dy]
                     : [state.oc.dx, state.oc.dy];
          state.dragging = { type: 'region', key: hit, startWx: wpt.x, startWy: wpt.y, ox: orig[0], oy: orig[1] };
          return;
        }
      }
      if (e.shiftKey || e.button === 2) {
        state.dragging = { type: 'pan', startX: sx, startY: sy, origPanX: state.cam.panX, origPanY: state.cam.panY };
      } else {
        state.dragging = { type: 'orbit', startX: sx, startY: sy, origYaw: state.cam.yaw, origPitch: state.cam.pitch };
        canvas.style.cursor = 'grabbing';
      }
    });

    canvas.addEventListener('pointermove', (e) => {
      const rect = canvas.getBoundingClientRect();
      const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
      if (!state.dragging) {
        if (state.mode === 'drag') {
          const hit = hitTest(sx, sy);
          if (hit !== state.hoverTarget) { state.hoverTarget = hit; canvas.style.cursor = hit ? 'grab' : 'default'; draw(); }
        }
        return;
      }
      if (state.dragging.type === 'region') {
        const wpt = screenToWorldXY(sx, sy);
        if (wpt) {
          const dx = wpt.x - state.dragging.startWx, dy = wpt.y - state.dragging.startWy;
          const k = state.dragging.key;
          if (k === 'IC') { state.ic.cx = state.dragging.ox + dx; state.ic.cy = state.dragging.oy + dy; }
          else if (k === 'Eyebox') { state.eyebox.cx = state.dragging.ox + dx; state.eyebox.cy = state.dragging.oy + dy; }
          else if (k === 'EPE') { state.epe.dx = state.dragging.ox + dx; state.epe.dy = state.dragging.oy + dy; }
          else if (k === 'OC') { state.oc.dx = state.dragging.ox + dx; state.oc.dy = state.dragging.oy + dy; }
          syncInputs(); draw();
        }
      } else if (state.dragging.type === 'pan') {
        state.cam.panX = state.dragging.origPanX + (sx - state.dragging.startX);
        state.cam.panY = state.dragging.origPanY + (sy - state.dragging.startY);
        draw();
      } else if (state.dragging.type === 'orbit') {
        state.cam.yaw = state.dragging.origYaw + (sx - state.dragging.startX) * 0.008;
        state.cam.pitch = Math.max(-0.05, Math.min(Math.PI / 2, state.dragging.origPitch + (sy - state.dragging.startY) * 0.008));
        draw();
      }
    });

    canvas.addEventListener('pointerup', () => { state.dragging = null; syncModeUI(); });
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      state.cam.zoom = Math.max(4, Math.min(32, state.cam.zoom * (e.deltaY < 0 ? 1.1 : 0.91)));
      draw();
    }, { passive: false });
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());

    document.getElementById('modeOrbit').onclick = () => { state.mode = 'orbit'; syncModeUI(); draw(); };
    document.getElementById('modeDrag').onclick = () => { state.mode = 'drag'; syncModeUI(); draw(); };
    document.getElementById('btnOptK').onclick = optimizeKDirections;
    document.getElementById('wlFilter').onchange = (e) => { state.wlFilter = e.target.value; draw(); };
    document.getElementById('showCones').onchange = (e) => { state.showCones = e.target.checked; draw(); };
    document.getElementById('showFanout').onchange = (e) => { state.showFanout = e.target.checked; draw(); };
    document.getElementById('viewIso').onclick = () => { state.cam = { yaw: -0.48, pitch: 0.68, zoom: 9.6, panX: -35, panY: 18 }; draw(); };
    document.getElementById('viewTop').onclick = () => { state.cam = { yaw: 0, pitch: Math.PI / 2, zoom: 9.6, panX: -35, panY: 18 }; draw(); };
    document.getElementById('viewSide').onclick = () => { state.cam = { yaw: 0, pitch: 0.04, zoom: 9.6, panX: -35, panY: 18 }; draw(); };
    document.getElementById('btnReset').onclick = () => {
      state = makeInitialState();
      document.getElementById('wlFilter').value = 'all';
      document.getElementById('showCones').checked = true;
      document.getElementById('showFanout').checked = true;
      syncInputs(); syncModeUI(); draw();
    };

    document.getElementById('phi1').oninput = (e) => { state.phi1 = parseFloat(e.target.value); syncInputs(); draw(); };
    document.getElementById('phi2').oninput = (e) => { state.phi2 = parseFloat(e.target.value); syncInputs(); draw(); };
    document.getElementById('periodIC').oninput = (e) => { state.periodIC = parseFloat(e.target.value); syncInputs(); draw(); };
    document.getElementById('ebW').oninput = (e) => { state.eyebox.w = parseFloat(e.target.value); syncInputs(); draw(); };
    document.getElementById('ebH').oninput = (e) => { state.eyebox.h = parseFloat(e.target.value); syncInputs(); draw(); };
    document.getElementById('eyeRelief').oninput = (e) => { state.eyebox.eyeRelief = parseFloat(e.target.value); syncInputs(); draw(); };
    document.getElementById('fovMax').oninput = (e) => {
      state.fovMaxX = parseFloat(e.target.value);
      state.fovMaxY = +(state.fovMaxX * 0.75).toFixed(1);
      const fxEl = document.getElementById('fovX'), fyEl = document.getElementById('fovY');
      fxEl.min = -state.fovMaxX; fxEl.max = state.fovMaxX;
      fyEl.min = -state.fovMaxY; fyEl.max = state.fovMaxY;
      state.fovX = Math.max(-state.fovMaxX, Math.min(state.fovMaxX, state.fovX));
      state.fovY = Math.max(-state.fovMaxY, Math.min(state.fovMaxY, state.fovY));
      fxEl.value = state.fovX; fyEl.value = state.fovY;
      syncInputs(); draw();
    };
    document.getElementById('fovX').oninput = (e) => { state.fovX = parseFloat(e.target.value); syncInputs(); draw(); };
    document.getElementById('fovY').oninput = (e) => { state.fovY = parseFloat(e.target.value); syncInputs(); draw(); };
    document.getElementById('zScale').oninput = (e) => { state.zScale = parseInt(e.target.value, 10); syncInputs(); draw(); };
    document.getElementById('icX').oninput = (e) => { state.ic.cx = parseFloat(e.target.value) || 0; draw(); };
    document.getElementById('icY').oninput = (e) => { state.ic.cy = parseFloat(e.target.value) || 0; draw(); };
    document.getElementById('epeDx').oninput = (e) => { state.epe.dx = parseFloat(e.target.value) || 0; draw(); };
    document.getElementById('epeDy').oninput = (e) => { state.epe.dy = parseFloat(e.target.value) || 0; draw(); };
    document.getElementById('ebX').oninput = (e) => { state.eyebox.cx = parseFloat(e.target.value) || 0; draw(); };
    document.getElementById('ebY').oninput = (e) => { state.eyebox.cy = parseFloat(e.target.value) || 0; draw(); };

    window.addEventListener('resize', draw);
    window.addEventListener('themechange', draw);
    syncInputs();
    syncModeUI();
    draw();
  </script>
</body>
</html>
"""


def export_interactive_html(
    layout: Layout,
    output_path: Union[str, Path],
) -> Path:
    """Export any ``Layout`` (loaded from YAML/JSON) to a self-contained interactive 3D HTML file."""
    cfg = _layout_to_js_config(layout)
    html = _HTML_TEMPLATE.replace("__PAGE_TITLE__", cfg["title"]).replace(
        "__LAYOUT_JSON__", json.dumps(cfg, ensure_ascii=False)
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export an AR waveguide YAML layout to an interactive 3D RGB ray-tracing HTML."
    )
    parser.add_argument("yaml_path", help="Path to waveguide YAML/JSON layout file")
    parser.add_argument("-o", "--output", default="waveguide_interactive.html", help="Output HTML path")
    args = parser.parse_args()
    layout = load_layout(args.yaml_path)
    out = export_interactive_html(layout, args.output)
    print(f"Exported interactive ray-tracing HTML -> {out}")


if __name__ == "__main__":
    main()
