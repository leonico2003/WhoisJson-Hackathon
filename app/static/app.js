const state = {
  profile: "municipal",
  varName: "T",
  hourIdx: 0,
  forecast: null,
  gridCache: {},
  currentGrid: null,
  selectedPoint: { row: 28, col: 16, label: "Huaraz" },
  playTimer: null,
};

const ROWS = 70, COLS = 35;
const mapCanvas = document.getElementById("mapCanvas");
const mapCtx = mapCanvas.getContext("2d");
const legendCanvas = document.getElementById("legendCanvas");
const legendCtx = legendCanvas.getContext("2d");

function lerpColor(stops, t) {
  const x = Math.max(0, Math.min(1, t));
  const scaled = x * (stops.length - 1);
  const idx = Math.min(Math.floor(scaled), stops.length - 2);
  const f = scaled - idx;
  const a = stops[idx], b = stops[idx + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}

const PALETTES = {
  T: [[30, 58, 138], [56, 189, 248], [16, 185, 129], [250, 204, 21], [239, 68, 68]],
  GFS_T: [[30, 58, 138], [56, 189, 248], [16, 185, 129], [250, 204, 21], [239, 68, 68]],
  DIFF_T: [[37, 99, 235], [147, 197, 253], [241, 245, 249], [252, 165, 165], [220, 38, 38]],
  RH: [[146, 64, 14], [245, 158, 11], [52, 211, 153], [14, 165, 233], [30, 64, 175]],
  WSPD: [[15, 23, 42], [14, 165, 233], [168, 85, 247], [244, 63, 94]],
  RISK: [[16, 185, 129], [56, 189, 248], [245, 158, 11], [239, 68, 68]],
  UNCERT: [[15, 23, 42], [56, 189, 248], [250, 204, 21], [239, 68, 68]],
};

function drawLegend(varName, vmin, vmax, unit) {
  const pal = PALETTES[varName] || PALETTES.T;
  const w = legendCanvas.width, h = legendCanvas.height;
  const img = legendCtx.createImageData(w, h);
  for (let y = 0; y < h; y++) {
    const t = 1 - y / (h - 1);
    const [r, g, b] = lerpColor(pal, t);
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      img.data[i] = r; img.data[i + 1] = g; img.data[i + 2] = b; img.data[i + 3] = 255;
    }
  }
  legendCtx.putImageData(img, 0, 0);
  document.getElementById("legendMax").textContent = vmax.toFixed(0);
  document.getElementById("legendMin").textContent = vmin.toFixed(0);
  document.getElementById("legendUnit").textContent = unit;
}

function drawMap() {
  if (!state.currentGrid || !state.forecast) return;
  const { values, u_ms, v_ms, vmin, vmax, var: varName, unit } = state.currentGrid;
  const hillshade = state.forecast.meta.hillshade;
  const useHill = document.getElementById("chkHillshade").checked;
  const useWind = document.getElementById("chkWind").checked;
  const usePins = document.getElementById("chkPins").checked;
  const pal = PALETTES[varName] || PALETTES.T;

  const cw = mapCanvas.width / COLS;
  const ch = mapCanvas.height / ROWS;
  mapCtx.clearRect(0, 0, mapCanvas.width, mapCanvas.height);

  for (let r = 0; r < ROWS; r++) {
    const y = (ROWS - 1 - r) * ch; // fila 0 = Sur -> abajo; fila 69 = Norte -> arriba
    for (let c = 0; c < COLS; c++) {
      const val = values[r][c];
      const t = (val - vmin) / Math.max(vmax - vmin, 1e-6);
      let [R, G, B] = lerpColor(pal, t);
      if (useHill) {
        const hs = 0.62 + 0.55 * hillshade[r][c];
        R = Math.min(255, Math.round(R * hs));
        G = Math.min(255, Math.round(G * hs));
        B = Math.min(255, Math.round(B * hs));
      }
      mapCtx.fillStyle = `rgb(${R},${G},${B})`;
      mapCtx.fillRect(c * cw, y, Math.ceil(cw), Math.ceil(ch));
    }
  }

  // Flechas de viento (U: oeste->este, V: sur->norte)
  if (useWind) {
    mapCtx.strokeStyle = "rgba(255,255,255,0.72)";
    mapCtx.lineWidth = 1.25;
    for (let r = 2; r < ROWS; r += 4) {
      const cy = (ROWS - 1 - r + 0.5) * ch;
      for (let c = 2; c < COLS; c += 3) {
        const cx = (c + 0.5) * cw;
        const u = u_ms[r][c], v = v_ms[r][c];
        const mag = Math.hypot(u, v);
        if (mag < 0.4) continue;
        const scale = Math.min(18, 4 + mag * 1.45);
        const dx = (u / mag) * scale;
        const dy = -(v / mag) * scale; // norte es -y en canvas
        const ex = cx + dx, ey = cy + dy;
        mapCtx.beginPath();
        mapCtx.moveTo(cx, cy);
        mapCtx.lineTo(ex, ey);
        const ang = Math.atan2(dy, dx);
        mapCtx.lineTo(ex - 4 * Math.cos(ang - 0.5), ey - 4 * Math.sin(ang - 0.5));
        mapCtx.moveTo(ex, ey);
        mapCtx.lineTo(ex - 4 * Math.cos(ang + 0.5), ey - 4 * Math.sin(ang + 0.5));
        mapCtx.stroke();
      }
    }
  }

  // Pines de localidades reales
  if (usePins) {
    mapCtx.font = "600 10px Inter, system-ui, sans-serif";
    for (const loc of state.forecast.localities) {
      const px = (loc.col + 0.5) * cw;
      const py = (ROWS - 1 - loc.row + 0.5) * ch;
      const isSel = state.selectedPoint && loc.row === state.selectedPoint.row && loc.col === state.selectedPoint.col;
      mapCtx.beginPath();
      mapCtx.arc(px, py, isSel ? 5.5 : 3.5, 0, Math.PI * 2);
      mapCtx.fillStyle = loc.risk_level === "ALTO" ? "#ef4444" : (loc.risk_level === "MODERADO" ? "#f59e0b" : "#38bdf8");
      mapCtx.fill();
      mapCtx.lineWidth = isSel ? 2.2 : 1.1;
      mapCtx.strokeStyle = "#ffffff";
      mapCtx.stroke();

      if (loc.kind === "capital" || loc.kind === "paso" || isSel) {
        mapCtx.fillStyle = "rgba(8,14,26,0.78)";
        const tw = mapCtx.measureText(loc.name).width;
        mapCtx.fillRect(px + 6, py - 8, tw + 6, 13);
        mapCtx.fillStyle = "#f8fafc";
        mapCtx.fillText(loc.name, px + 9, py + 2);
      }
    }
  }

  // Cruz en el punto seleccionado
  if (state.selectedPoint) {
    const sx = (state.selectedPoint.col + 0.5) * cw;
    const sy = (ROWS - 1 - state.selectedPoint.row + 0.5) * ch;
    mapCtx.beginPath();
    mapCtx.arc(sx, sy, 8.5, 0, Math.PI * 2);
    mapCtx.strokeStyle = "#facc15";
    mapCtx.lineWidth = 2;
    mapCtx.stroke();
  }

  drawLegend(varName, vmin, vmax, unit);
}

function renderPointChart(pt) {
  const svg = document.getElementById("pointChart");
  const ser = pt.series;
  const W = 460, H = 155, padL = 34, padR = 12, padT = 12, padB = 24;
  const vals = ser.flatMap(d => [d.t_c - d.t_std, d.t_c + d.t_std, d.gfs_t_c]);
  const ymin = Math.floor(Math.min(...vals, 0) - 1);
  const ymax = Math.ceil(Math.max(...vals, 5) + 1);
  const xPos = i => padL + (i / Math.max(ser.length - 1, 1)) * (W - padL - padR);
  const yPos = v => padT + (1 - (v - ymin) / Math.max(ymax - ymin, 1)) * (H - padT - padB);

  const line3km = ser.map((d, i) => `${i === 0 ? "M" : "L"}${xPos(i).toFixed(1)},${yPos(d.t_c).toFixed(1)}`).join(" ");
  const lineGfs = ser.map((d, i) => `${i === 0 ? "M" : "L"}${xPos(i).toFixed(1)},${yPos(d.gfs_t_c).toFixed(1)}`).join(" ");
  const bandTop = ser.map((d, i) => `${xPos(i).toFixed(1)},${yPos(d.t_c + d.t_std).toFixed(1)}`).join(" ");
  const bandBot = [...ser].reverse().map((d, i) => `${xPos(ser.length - 1 - i).toFixed(1)},${yPos(d.t_c - d.t_std).toFixed(1)}`).join(" ");
  const yZero = yPos(0);
  const xCur = xPos(state.hourIdx);

  let ticks = "";
  for (let i = 0; i < ser.length; i += 8) {
    ticks += `<text x="${xPos(i).toFixed(1)}" y="${H - 6}" fill="#8fa4c8" font-size="9" text-anchor="middle">${ser[i].lima_hour}h</text>`;
  }

  svg.innerHTML = `
    <line x1="${padL}" y1="${yZero.toFixed(1)}" x2="${W - padR}" y2="${yZero.toFixed(1)}" stroke="rgba(96,165,250,0.45)" stroke-dasharray="3,3"/>
    <text x="4" y="${(yZero + 3).toFixed(1)}" fill="#60a5fa" font-size="9">0°C</text>
    <text x="4" y="${padT + 6}" fill="#8fa4c8" font-size="9">${ymax}°</text>
    <text x="4" y="${H - padB}" fill="#8fa4c8" font-size="9">${ymin}°</text>
    <polygon points="${bandTop} ${bandBot}" fill="rgba(56,189,248,0.16)"/>
    <path d="${lineGfs}" fill="none" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4,3"/>
    <path d="${line3km}" fill="none" stroke="#38bdf8" stroke-width="2.2"/>
    <line x1="${xCur.toFixed(1)}" y1="${padT}" x2="${xCur.toFixed(1)}" y2="${H - padB}" stroke="#facc15" stroke-width="1.5"/>
    ${ticks}
  `;
}

async function loadPoint(row, col, label) {
  state.selectedPoint = { row, col, label };
  const qs = new URLSearchParams({ row, col, profile: state.profile });
  if (label) qs.set("label", label);
  const pt = await fetch(`/api/point?${qs}`).then(r => r.json());
  document.getElementById("ptTitle").textContent = pt.label;
  document.getElementById("ptCoords").textContent = `${pt.lat}°, ${pt.lon}° · Elevación DEM: ${pt.elev_m} m`;
  const badge = document.getElementById("ptBadge");
  badge.textContent = `${pt.risk_level} (${pt.risk_max})`;
  badge.className = `badge badge-${pt.risk_level}`;
  document.getElementById("ptRec").textContent = pt.recommendation;
  document.getElementById("ptMetrics").textContent = `Tmín ${pt.tmin_c}°C · Vmáx ${pt.wmax_kmh} km/h · RHmín ${pt.rh_min}%`;
  state.lastPointData = pt;
  renderPointChart(pt);
  drawMap();
}

async function loadGrid() {
  const key = `${state.profile}|${state.varName}|${state.hourIdx}`;
  if (!state.gridCache[key]) {
    const qs = new URLSearchParams({ hour_idx: state.hourIdx, var: state.varName, profile: state.profile });
    state.gridCache[key] = await fetch(`/api/grid?${qs}`).then(r => r.json());
  }
  state.currentGrid = state.gridCache[key];
  const tMeta = state.forecast.times[state.hourIdx];
  document.getElementById("timeLabel").textContent = `${tMeta.lima_label} (Lima)`;
  drawMap();
  if (state.lastPointData) renderPointChart(state.lastPointData);
}

async function loadForecast() {
  const fc = await fetch(`/api/forecast?profile=${state.profile}`).then(r => r.json());
  state.forecast = fc;
  state.gridCache = {};

  const slider = document.getElementById("timeSlider");
  slider.max = fc.times.length - 1;
  if (state.hourIdx > fc.times.length - 1) state.hourIdx = 0;
  slider.value = state.hourIdx;

  document.getElementById("statusBadge").textContent =
    `Mezcla 50/50 · ${fc.meta.device.toUpperCase()} · ${fc.meta.latency_s}s · caché ${fc.meta.gfs_cache_age_h}h`;

  document.getElementById("kpiTmin").textContent = `${fc.kpis.tmin_domain_c} °C`;
  document.getElementById("kpiTminSub").textContent = `Pico helada: ${fc.critical_hours.coldest_lima}`;
  document.getElementById("kpiFrost").textContent = `${fc.kpis.frost_area_pct}%`;
  document.getElementById("kpiFrostSub").textContent = `GFS 27 km detecta: ${fc.kpis.gfs_frost_area_pct}%`;
  document.getElementById("kpiWind").textContent = `${fc.kpis.wmax_domain_kmh} km/h`;
  document.getElementById("kpiWindSub").textContent = `Pico viento: ${fc.critical_hours.windiest_lima}`;
  document.getElementById("kpiRisk").textContent = fc.kpis.global_risk_level;
  document.getElementById("kpiRiskSub").textContent = `Aire seco crítico: ${fc.kpis.dry_area_pct}%`;

  const tbody = document.getElementById("locTableBody");
  tbody.innerHTML = "";
  for (const loc of fc.localities) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${loc.name}</strong><div class="muted">${loc.zone}</div></td>
      <td>${loc.elev_m} m</td>
      <td>${loc.tmin_c}°C</td>
      <td>${loc.wspd_max_kmh} km/h</td>
      <td><span class="badge badge-${loc.risk_level}">${loc.risk_level}</span></td>
    `;
    tr.addEventListener("click", () => {
      document.querySelectorAll("#locTableBody tr").forEach(el => el.classList.remove("selected"));
      tr.classList.add("selected");
      loadPoint(loc.row, loc.col, loc.name);
    });
    tbody.appendChild(tr);
  }

  const bandsEl = document.getElementById("bandsGrid");
  bandsEl.innerHTML = fc.elevation_bands.map(b => `
    <div class="band-item">
      <strong>${b.band}</strong>
      <span>Tmín: ${b.tmin_c}°C · Tmáx: ${b.tmax_c}°C</span>
      <span>Helada: ${b.frost_area_pct}% · Vmáx: ${b.wspd_max_kmh} km/h</span>
    </div>
  `).join("");

  await loadGrid();
  const topLoc = fc.localities[0];
  if (topLoc) await loadPoint(topLoc.row, topLoc.col, topLoc.name);
}

// Eventos UI
document.getElementById("profileSelect").addEventListener("change", e => {
  state.profile = e.target.value;
  loadForecast();
});

document.getElementById("layerTabs").addEventListener("click", e => {
  const btn = e.target.closest(".tab");
  if (!btn) return;
  document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
  btn.classList.add("active");
  state.varName = btn.dataset.var;
  loadGrid();
});

["chkHillshade", "chkWind", "chkPins"].forEach(id =>
  document.getElementById(id).addEventListener("change", drawMap)
);

document.getElementById("timeSlider").addEventListener("input", e => {
  state.hourIdx = parseInt(e.target.value, 10);
  loadGrid();
});

document.getElementById("btnPlay").addEventListener("click", e => {
  if (state.playTimer) {
    clearInterval(state.playTimer);
    state.playTimer = null;
    e.target.textContent = "▶ Play";
  } else {
    e.target.textContent = "⏸ Pausa";
    state.playTimer = setInterval(() => {
      state.hourIdx = (state.hourIdx + 1) % state.forecast.times.length;
      document.getElementById("timeSlider").value = state.hourIdx;
      loadGrid();
    }, 650);
  }
});

document.getElementById("btnColdest").addEventListener("click", () => {
  state.hourIdx = state.forecast.critical_hours.coldest_idx;
  document.getElementById("timeSlider").value = state.hourIdx;
  loadGrid();
});

document.getElementById("btnWindiest").addEventListener("click", () => {
  state.hourIdx = state.forecast.critical_hours.windiest_idx;
  document.getElementById("timeSlider").value = state.hourIdx;
  loadGrid();
});

mapCanvas.addEventListener("mousemove", e => {
  if (!state.currentGrid || !state.forecast) return;
  const rect = mapCanvas.getBoundingClientRect();
  const c = Math.min(COLS - 1, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * COLS)));
  const r = Math.min(ROWS - 1, Math.max(0, ROWS - 1 - Math.floor(((e.clientY - rect.top) / rect.height) * ROWS)));
  const val = state.currentGrid.values[r][c];
  const elev = state.forecast.meta.dem[r][c];
  const lat = state.forecast.meta.wrf_lats[r];
  const lon = state.forecast.meta.wrf_lons[c];
  const tip = document.getElementById("mapTooltip");
  tip.innerHTML = `<strong>${val} ${state.currentGrid.unit}</strong><br/>Alt: ${elev} m · (${lat}°, ${lon}°)`;
  tip.style.left = `${Math.min(e.clientX - rect.left + 12, rect.width - 150)}px`;
  tip.style.top = `${Math.max(e.clientY - rect.top - 42, 8)}px`;
  tip.classList.remove("hidden");
});

mapCanvas.addEventListener("mouseleave", () => {
  document.getElementById("mapTooltip").classList.add("hidden");
});

mapCanvas.addEventListener("click", e => {
  if (!state.forecast) return;
  const rect = mapCanvas.getBoundingClientRect();
  const c = Math.min(COLS - 1, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * COLS)));
  const r = Math.min(ROWS - 1, Math.max(0, ROWS - 1 - Math.floor(((e.clientY - rect.top) / rect.height) * ROWS)));
  const near = state.forecast.localities.find(l => Math.hypot(l.row - r, l.col - c) <= 1.5);
  loadPoint(r, c, near ? near.name : `Punto Cordillera (${r}, ${c})`);
});

// Boletín COEL
document.getElementById("btnBulletin").addEventListener("click", async () => {
  const b = await fetch(`/api/bulletin?profile=${state.profile}`).then(r => r.json());
  document.getElementById("bulletinText").textContent = b.whatsapp_text;
  document.getElementById("bulletinModal").classList.remove("hidden");
});
document.getElementById("btnCloseModal").addEventListener("click", () => {
  document.getElementById("bulletinModal").classList.add("hidden");
});
document.getElementById("btnCopyBulletin").addEventListener("click", async () => {
  await navigator.clipboard.writeText(document.getElementById("bulletinText").textContent);
  document.getElementById("btnCopyBulletin").textContent = "✓ Copiado";
  setTimeout(() => (document.getElementById("btnCopyBulletin").textContent = "Copiar texto WhatsApp"), 1800);
});
document.getElementById("btnPrintBulletin").addEventListener("click", () => window.print());

loadForecast();
