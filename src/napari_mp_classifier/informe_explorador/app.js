"use strict";
const NC = D.nc, P = D.particulas, N = P.length;
const ORDEN = ["PET", "HDPE", "PVC", "LDPE", "PP", "PS"];
const NOMBRES = {PET: "Tereftalato de polietileno", HDPE: "Polietileno de alta densidad", PVC: "Policloruro de vinilo",
  LDPE: "Polietileno de baja densidad", PP: "Polipropileno", PS: "Poliestireno", [NC]: "No clasificable"};
const POLIMEROS = [...new Set([...ORDEN.filter(c => D.calibracion.some(k => k.p === c)), ...D.calibracion.map(k => k.p)])];
const CLASES = [...POLIMEROS, NC];
const UL = D.escala ? "µm" : "px", UA = D.escala ? "µm²" : "px²";
const $ = s => document.querySelector(s);
const esc = t => String(t).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const f = (v, d = 1) => v == null ? "—" : v.toLocaleString("es-AR", {minimumFractionDigits: d, maximumFractionDigits: d});
const pct = (v, d = 1) => v == null ? "—" : f(100 * v, d) + " %";
const color = c => `var(--${c === NC ? "NC" : ORDEN.includes(c) ? c : "OTRO"})`;
const corto = c => c === NC ? "No clasif." : esc(c);
const nombre = c => NOMBRES[c] || esc(c);
const vals = (a, k) => a.map(p => p[k]).filter(v => v != null);
const suma = a => a.reduce((s, v) => s + v, 0);
function cuantil(a, q) { if (!a.length) return null; const v = [...a].sort((x, y) => x - y), i = (v.length - 1) * q, lo = Math.floor(i); return v[lo] + (v[Math.ceil(i)] - v[lo]) * (i - lo); }
const mediana = a => cuantil(a, .5);
function wilson(k, n) { if (!n) return [null, null]; const z = 1.96, h = k / n, d = 1 + z * z / n, c = (h + z * z / (2 * n)) / d, w = z * Math.sqrt(h * (1 - h) / n + z * z / (4 * n * n)) / d; return [Math.max(0, c - w), Math.min(1, c + w)]; }
const grupo = c => P.filter(p => p.p === c);
const ASIG = P.filter(p => p.p !== NC), REV = P.filter(p => p.revisar);
const AREA_TOTAL = suma(vals(P, "area"));

/* ---------- símbolos: cada polímero tiene color y forma ---------- */
const PUNTOS = {HDPE: [[-1,-1],[1,-1],[1,1],[-1,1]], PVC: [[0,-1.3],[1.15,.8],[-1.15,.8]], LDPE: [[0,-1.35],[1.35,0],[0,1.35],[-1.35,0]], PP: [[0,1.3],[1.15,-.8],[-1.15,-.8]],
  PS: [[-.4,-1.2],[.4,-1.2],[.4,-.4],[1.2,-.4],[1.2,.4],[.4,.4],[.4,1.2],[-.4,1.2],[-.4,.4],[-1.2,.4],[-1.2,-.4],[-.4,-.4]]};
function trazo(c, x, y, r) {
  if (c === NC) return `<path d="M${x-r} ${y-r}L${x+r} ${y+r}M${x+r} ${y-r}L${x-r} ${y+r}" style="fill:none;stroke:${color(c)};stroke-width:2"/>`;
  const pts = PUNTOS[c];
  const d = pts ? "M" + pts.map(([a, b]) => `${x+a*r} ${y+b*r}`).join("L") + "Z" : `M${x-r} ${y}a${r} ${r} 0 1 0 ${2*r} 0a${r} ${r} 0 1 0 ${-2*r} 0Z`;
  return `<path d="${d}" style="fill:${color(c)};stroke:var(--panel);stroke-width:1"/>`;
}
const etiqueta = c => `<span class="pol"><svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">${trazo(c, 6, 6, 4)}</svg>${corto(c)}</span>`;
const leyenda = () => `<div class="ley">${CLASES.filter(c => grupo(c).length || c !== NC).map(etiqueta).join("")}</div>`;
const describe = p => `Partícula ${p.id}: ${p.p === NC ? "no clasificable" : p.p}, ${f(p.diam)} ${UL}${p.revisar ? ", para revisar" : ""}`;

/* ---------- estado ---------- */
const est = {vista: "resumen", sel: (REV[0] || P[0] || {}).id, filtro: "todas", buscar: "", orden: ["id", 1],
  plano: D.columnas[0] === "g_flim" ? "flim" : "esp", ids: true, contornos: true, medida: "diam"};
const visible = p => (est.filtro === "todas" || (est.filtro === "revisar" ? p.revisar : p.p === est.filtro)) &&
  (!est.buscar || `${p.id} ${p.p === NC ? "no clasificable" : p.p} ${p.obs.join(" ")}`.toLowerCase().includes(est.buscar.toLowerCase()));

/* ---------- imagen ---------- */
function barraEscala() {
  if (!D.escala) return "";
  const objetivo = D.ancho * D.escala / 6, base = 10 ** Math.floor(Math.log10(objetivo));
  const um = [5, 2, 1].map(m => m * base).find(v => v <= objetivo) || base, px = um / D.escala, y = D.alto * .96, x = D.ancho * .03, t = D.ancho / 34;
  return `<path d="M${x} ${y}h${px}" stroke="#fff" stroke-width="${D.ancho/110}"/><text x="${x}" y="${y - t*.6}" fill="#fff" font-size="${t}">${um.toLocaleString("es-AR")} µm</text>`;
}
function campo(filtro = () => true) {
  const u = D.ancho / 320;
  return `<svg class="campo" viewBox="0 0 ${D.ancho} ${D.alto}" role="group" aria-label="Imagen con las partículas detectadas"><image href="${D.imagen}" width="${D.ancho}" height="${D.alto}" preserveAspectRatio="none"/>` +
    P.map(p => { const sel = p.id === est.sel; return `<g class="hit" data-id="${p.id}" tabindex="0" role="button" aria-label="${describe(p)}" opacity="${filtro(p) ? 1 : .15}">
      <polygon points="${p.poligono}" style="fill:transparent;stroke:${sel ? "#fff" : est.contornos ? color(p.p) : "transparent"};stroke-width:${(sel ? 2.8 : 1.4) * u};${p.p === NC && !sel ? `stroke-dasharray:${3*u} ${2*u}` : ""}"/>
      ${est.ids ? `<text x="${p.cx + 6*u}" y="${p.cy - 6*u}" style="fill:#fff;font-size:${8.5*u}px;paint-order:stroke;stroke:#000;stroke-width:${2.5*u}px">${p.id}${p.revisar ? "!" : ""}</text>` : ""}</g>`; }).join("") + barraEscala() + "</svg>";
}
function recorte(p) {
  const xs = p.poligono.split(" ").map(s => s.split(",").map(Number));
  const lado = 2.1 * Math.max(...xs.map(([x, y]) => Math.max(Math.abs(x - p.cx), Math.abs(y - p.cy))), 6);
  return `<svg class="campo" viewBox="${p.cx - lado/2} ${p.cy - lado/2} ${lado} ${lado}" role="img" aria-label="Ampliación de la partícula ${p.id}"><image href="${D.imagen}" width="${D.ancho}" height="${D.alto}" preserveAspectRatio="none"/><polygon points="${p.poligono}" fill="none" style="stroke:${color(p.p)};stroke-width:${lado/120}"/></svg>`;
}

/* ---------- phasores ---------- */
function elipse(k, i) {
  const a = k.cov[i][i], b = k.cov[i][i+1], d = k.cov[i+1][i+1], t = (a + d) / 2, q = Math.hypot((a - d) / 2, b);
  const aceptacion = D.parametros.estrategia === "centroide" && k.umbral != null, r = aceptacion ? Math.sqrt(k.umbral) : 2;
  return {p: k.p, x: k.centro[i], y: k.centro[i+1], rx: r * Math.sqrt(t + q), ry: r * Math.sqrt(Math.max(t - q, 0)), ang: .5 * Math.atan2(2 * b, a - d)};
}
function fasor(plano, filtro = () => true, marcar = true) {
  const flim = plano === "flim", cg = flim ? "g_flim" : "g_esp", cs = flim ? "s_flim" : "s_esp", i = D.columnas.indexOf(cg);
  const el = D.calibracion.map(k => elipse(k, i)), puntos = P.filter(p => p.phasor[cg] != null && p.phasor[cs] != null);
  const xs = [...puntos.map(p => p.phasor[cg]), ...el.flatMap(e => [e.x - e.rx, e.x + e.rx])];
  const ys = [...puntos.map(p => p.phasor[cs]), ...el.flatMap(e => [e.y - e.ry, e.y + e.ry])];
  let x0 = Math.min(...xs) - .03, x1 = Math.max(...xs) + .03, y0 = Math.min(...ys) - .03, y1 = Math.max(...ys) + .03;
  const W = 460, H = 390, m = {l: 44, r: 10, t: 12, b: 36}, k = Math.min((W - m.l - m.r) / (x1 - x0), (H - m.t - m.b) / (y1 - y0));
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, hw = (W - m.l - m.r) / 2 / k, hh = (H - m.t - m.b) / 2 / k;
  x0 = cx - hw; x1 = cx + hw; y0 = cy - hh; y1 = cy + hh;
  const X = v => m.l + (v - x0) * k, Y = v => H - m.b - (v - y0) * k;
  const marcas = (a, b) => { const bruto = (b - a) / 6, base = 10 ** Math.floor(Math.log10(bruto)), paso = [1, 2, 2.5, 5, 10].map(n => n * base).find(v => v >= bruto), r = []; for (let v = Math.ceil(a / paso) * paso; v <= b; v += paso) r.push(+v.toFixed(4)); return r; };
  let s = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto" role="group" aria-label="Diagrama de phasores ${flim ? "FLIM" : "espectral"}"><clipPath id="rec-${plano}"><rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}"/></clipPath>`;
  marcas(x0, x1).forEach(v => s += `<path d="M${X(v)} ${m.t}V${H - m.b}" stroke="var(--line)"/><text x="${X(v)}" y="${H - m.b + 15}" text-anchor="middle" font-size="11" fill="var(--mut)">${f(v, 2)}</text>`);
  marcas(y0, y1).forEach(v => s += `<path d="M${m.l} ${Y(v)}H${W - m.r}" stroke="var(--line)"/><text x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end" font-size="11" fill="var(--mut)">${f(v, 2)}</text>`);
  s += `<g clip-path="url(#rec-${plano})"><circle cx="${X(flim ? .5 : 0)}" cy="${Y(0)}" r="${(flim ? .5 : 1) * k}" fill="none" stroke="var(--mut)" stroke-dasharray="4 4"/>`;
  el.forEach(e => s += `<ellipse cx="${X(e.x)}" cy="${Y(e.y)}" rx="${e.rx * k}" ry="${e.ry * k}" transform="rotate(${-e.ang * 180 / Math.PI} ${X(e.x)} ${Y(e.y)})" style="fill:${color(e.p)};fill-opacity:.09;stroke:${color(e.p)}"/>`);
  puntos.forEach(p => { const x = X(p.phasor[cg]), y = Y(p.phasor[cs]); s += `<g class="hit" data-id="${p.id}" tabindex="0" role="button" aria-label="${describe(p)}" opacity="${filtro(p) ? 1 : .12}"><circle cx="${x}" cy="${y}" r="9" fill="transparent"/>${trazo(p.p, x, y, 4.2)}</g>`; });
  const s0 = marcar && puntos.find(p => p.id === est.sel);
  if (s0) s += `<circle cx="${X(s0.phasor[cg])}" cy="${Y(s0.phasor[cs])}" r="11" fill="none" stroke="var(--fg)" stroke-width="2" pointer-events="none"/>`;
  el.forEach(e => s += `<text x="${X(e.x)}" y="${Y(e.y + e.ry) - 3}" text-anchor="middle" font-size="11" font-weight="700" fill="var(--fg)" style="paint-order:stroke;stroke:var(--panel);stroke-width:3px" pointer-events="none">${esc(e.p)}</text>`);
  return s + `</g><text x="${(W + m.l) / 2}" y="${H - 4}" text-anchor="middle" font-size="12" fill="var(--mut)">g</text><text x="10" y="${H / 2}" font-size="12" fill="var(--mut)">s</text></svg>`;
}
const notaElipses = () => D.parametros.estrategia !== "centroide" ? "Las elipses muestran 2 desvíos de la calibración; este clasificador no las usa como región de aceptación." :
  D.parametros.confianza == null ? "El rechazo está desactivado. Las elipses muestran 2 desvíos de la calibración." :
  `Las elipses son la proyección en este plano de la región de aceptación, que tiene ${D.columnas.length} dimensiones.${D.columnas.length > 2 ? " Un punto dentro de una elipse puede quedar rechazado." : ""}`;

/* ---------- histogramas ---------- */
function histograma(valores, {titulo, unidad = "", limite = null, tope = null}) {
  if (!valores.length) return `<p class="mut">Sin datos.</p>`;
  const v = tope == null ? valores : valores.map(x => Math.min(x, tope));
  const a = limite != null ? 0 : Math.min(...v), b = tope != null ? tope : Math.max(...v, a + 1e-9);
  const n = Math.min(16, Math.max(6, Math.ceil(Math.sqrt(v.length)) + 2)), paso = (b - a) / n || 1, h = Array(n).fill(0);
  v.forEach(x => h[Math.min(n - 1, Math.floor((x - a) / paso))]++);
  const W = 460, H = 230, m = {l: 34, r: 10, t: 12, b: 38}, mx = Math.max(...h), ancho = (W - m.l - m.r) / n, Y = c => H - m.b - c / mx * (H - m.t - m.b);
  let s = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto" role="img" aria-label="${esc(titulo)}">`;
  [...new Set([0, Math.round(mx / 2), mx])].forEach(c => s += `<path d="M${m.l} ${Y(c)}H${W - m.r}" stroke="var(--line)"/><text x="${m.l - 6}" y="${Y(c) + 4}" text-anchor="end" font-size="11" fill="var(--mut)">${c}</text>`);
  h.forEach((c, i) => s += `<rect x="${m.l + i * ancho + 1}" y="${Y(c)}" width="${ancho - 2}" height="${H - m.b - Y(c)}" rx="3" style="fill:var(--accent)"><title>${f(a + i * paso, 2)} a ${f(a + (i + 1) * paso, 2)} ${unidad}: ${c}</title></rect>`);
  [0, .25, .5, .75, 1].forEach(q => s += `<text x="${m.l + q * (W - m.l - m.r)}" y="${H - m.b + 15}" text-anchor="${q === 0 ? "start" : q === 1 ? "end" : "middle"}" font-size="11" fill="var(--mut)">${f(a + q * (b - a), 1)}${q === 1 && tope != null ? "+" : ""}</text>`);
  if (limite != null && limite <= b) { const x = m.l + (limite - a) / (b - a) * (W - m.l - m.r); s += `<path d="M${x} ${m.t}V${H - m.b}" stroke="var(--fg)" stroke-width="2" stroke-dasharray="5 3"/><text x="${x + 5}" y="${m.t + 10}" font-size="11" fill="var(--fg)">umbral</text>`; }
  return s + `<text x="${(W + m.l) / 2}" y="${H - 4}" text-anchor="middle" font-size="12" fill="var(--mut)">${esc(titulo)}${unidad ? ` (${unidad})` : ""}</text></svg>`;
}

/* ---------- tablas ---------- */
const th = (t, txt) => `<th${txt ? ' class="txt"' : ""}>${t}</th>`;
const panel = (titulo, cuerpo, extra = "") => `<section class="panel"><header><h2>${titulo}</h2>${extra}</header>${cuerpo}</section>`;
function composicion() {
  const filas = CLASES.map(c => { const g = grupo(c), [lo, hi] = wilson(g.length, N), d = vals(g, "diam"); return {c, k: g.length, fr: N ? g.length / N : null, lo, hi, area: suma(vals(g, "area")), med: mediana(d), min: d.length ? Math.min(...d) : null, max: d.length ? Math.max(...d) : null, score: mediana(vals(g, "score"))}; });
  return `<div class="scroll"><table><thead><tr>${th("Polímero")}${th("Nombre", 1)}${th("n")}${th("Fracción")}${th("Fracción e IC 95 %", 1)}${th(`Área (${UA})`)}${th("Del área")}${th(`Ø mediano (${UL})`)}${th(`Ø mín.–máx. (${UL})`)}${th("Puntaje mediano")}</tr></thead><tbody>` +
    filas.map(r => `<tr><td>${etiqueta(r.c)}</td><td class="txt">${nombre(r.c)}</td><td>${r.k}</td><td>${pct(r.fr)}</td><td class="txt">${N ? `<div class="rango" title="IC ${pct(r.lo, 0)} a ${pct(r.hi, 0)}"><i style="left:${100*r.lo}%;width:${100*(r.hi-r.lo)}%"></i><b style="left:${100*r.fr}%;background:${color(r.c)}"></b></div><span class="chico mut">${pct(r.lo, 0)} a ${pct(r.hi, 0)}</span>` : "—"}</td><td>${f(r.area)}</td><td>${pct(AREA_TOTAL ? r.area / AREA_TOTAL : null)}</td><td>${f(r.med)}</td><td>${r.k ? `${f(r.min)}–${f(r.max)}` : "—"}</td><td>${f(r.score, 2)}</td></tr>`).join("") +
    `<tr class="total"><td>Total</td><td></td><td>${N}</td><td>${N ? "100,0 %" : "—"}</td><td></td><td>${f(AREA_TOTAL)}</td><td>${AREA_TOTAL ? "100,0 %" : "—"}</td><td>${f(mediana(vals(P, "diam")))}</td><td></td><td></td></tr></tbody></table></div>`;
}

/* ---------- vistas ---------- */
const kpi = (v, t, d = "") => `<div class="kpi"><b>${v}</b><span>${t}</span><small>${d}</small></div>`;
function hallazgos() {
  if (!N) return "<p>No se detectaron partículas. El análisis no es concluyente. Revisá el enfoque, la señal y la segmentación.</p>";
  const cuentas = POLIMEROS.map(c => [c, grupo(c).length]).filter(x => x[1]), mx = Math.max(0, ...cuentas.map(x => x[1])), lid = cuentas.filter(x => x[1] === mx).map(x => esc(x[0]));
  const d = vals(P, "diam");
  return `<div class="prosa"><p>Se detectaron <b>${N}</b> partículas. <b>${ASIG.length}</b> recibieron un polímero y <b>${N - ASIG.length}</b> quedaron como no clasificables.</p>
  <p>${!lid.length ? "Ninguna partícula recibió un polímero." : lid.length > 1 ? `Los más frecuentes empatan con ${mx} cada uno: ${lid.join(", ")}.` : `El más frecuente es <b>${lid[0]}</b>, con ${mx}.`}</p>
  <p>La mitad central de los diámetros va de <b>${f(cuantil(d, .25))}</b> a <b>${f(cuantil(d, .75))} ${UL}</b>.</p>
  <p>${REV.length ? `<b>${REV.length}</b> partículas necesitan revisión visual. <button data-accion="revisar">Revisarlas</button>` : "Ninguna partícula quedó marcada para revisión."}</p></div>`;
}
function listaControles() { return `<ul class="controles">${D.controles.map(c => `<li><span class="marca${c.ok ? " ok" : ""}" aria-label="${c.ok ? "Cumple" : "Pendiente"}">${c.ok ? "✓" : "!"}</span><div><b>${esc(c.texto)}</b><div class="mut chico">${esc(c.detalle)}</div></div></li>`).join("")}</ul>`; }
function vResumen() {
  const d = vals(P, "diam"), pend = D.controles.filter(c => !c.ok).length;
  return `<div class="kpis">${kpi(N, "Partículas", "detectadas")}${kpi(ASIG.length, "Con polímero", N ? pct(ASIG.length / N, 0) + " del total" : "")}${kpi(N - ASIG.length, "No clasificables", N ? pct((N - ASIG.length) / N, 0) + " del total" : "")}${kpi(REV.length, "Para revisar", "inspección visual")}${kpi(`${f(mediana(d))} <small>${UL}</small>`, "Diámetro mediano", d.length ? `de ${f(Math.min(...d))} a ${f(Math.max(...d))}` : "")}${kpi(`${f(AREA_TOTAL, 0)} <small>${UA}</small>`, "Área total", "suma de partículas")}${kpi("—", "Concentración", "no calculada: faltan datos de filtrado y blancos")}</div>
  <div class="dos">${panel("Qué muestra este análisis", hallazgos())}${panel("Estado de los controles", listaControles(), `<span class="mut chico">${pend ? pend + (pend === 1 ? " pendiente" : " pendientes") : "sin pendientes"}</span>`)}</div>
  ${panel("Composición", composicion(), '<span class="mut chico">El intervalo refleja solo la cantidad contada, no los errores de clasificación.</span>')}
  <div class="dos">${panel("Distribución en la imagen", campo() + leyenda(), '<span class="mut chico">Elegí una partícula para explorarla.</span>')}<div style="display:grid;gap:14px">${panel("Tamaños", histograma(d, {titulo: "Diámetro equivalente", unidad: UL}), '<span class="mut chico">Todas las partículas</span>')}${panel("Puntaje de rechazo", histograma(vals(P, "score"), {titulo: "Puntaje", limite: D.parametros.confianza == null ? null : 1, tope: 3}), '<span class="mut chico">Hasta 1 se acepta. La última barra agrupa lo que pasa de 3.</span>')}</div></div>`;
}
function explicacion(p) {
  if (p.score == null) return "No tiene un phasor válido, por eso no se clasificó. Suele deberse a falta de señal.";
  if (D.parametros.confianza == null) return "El rechazo está desactivado: se asignó el polímero más compatible aunque pueda estar lejos de todos.";
  let t = p.p === NC ? "Quedó fuera de la región de aceptación del polímero más compatible." : `Quedó dentro de la región de aceptación de ${esc(p.p)}.`;
  const otros = (p.candidatos || []).slice(1).filter(c => c.cociente != null && c.cociente <= 1).map(c => esc(c.p));
  if (p.p !== NC && otros.length) t += ` También cae dentro de la de ${otros.join(", ")}: la señal no distingue con claridad entre ellos.`;
  const motivos = {"cerca del umbral": "Está cerca del límite de aceptación.", "phasor heterogéneo": "La señal no es pareja: puede ser una mezcla o dos partículas juntas."};
  return t + p.obs.map(o => " " + (motivos[o] || `Observación: ${esc(o)}.`)).join("");
}
function candidatos(p) {
  if (!p.candidatos) return `<p class="mut chico">La comparación con cada polímero solo está disponible con el clasificador por centroide y un phasor válido.</p>`;
  if (D.parametros.confianza == null) return `<p class="mut chico">Orden de compatibilidad: ${p.candidatos.map(c => esc(c.p)).join(", ")}.</p>`;
  return p.candidatos.map(c => `<div class="cand">${etiqueta(c.p)}<span class="pista"><i style="width:${Math.max(0, Math.min((Math.log10(Math.max(c.cociente, .1)) + 1) / 3, 1)) * 100}%;background:${color(c.p)}"></i><b style="left:33.33%"></b></span><span class="v">${c.cociente > 99 ? "> 99" : f(c.cociente, 2)}</span></div>`).join("") +
    `<p class="mut chico">Distancia relativa al umbral de cada polímero: menor es más cerca y la línea marca 1. Las barras usan escala logarítmica, de 0,1 a 100. El orden sigue la regla del clasificador, que también considera la dispersión de cada grupo. No son probabilidades.</p>`;
}
function inspector(p, lista) {
  if (!p) return `<h2>Detalle</h2><p class="mut">Ninguna partícula coincide con el filtro.</p>`;
  const i = lista.findIndex(x => x.id === p.id), fila = (a, b) => `<dt>${a}</dt><dd>${b}</dd>`;
  const ph = D.columnas.map(c => fila(c.replace("_flim", " FLIM").replace("_esp", " espectral"), f(p.phasor[c], 3))).join("");
  const disp = Object.entries(p.dispersion).map(([m, v]) => fila(`Dispersión ${m === "flim" ? "FLIM" : "espectral"}`, f(v, 3))).join("");
  return `<header><h2>Partícula ${p.id}</h2><span class="mut chico">${i + 1} de ${lista.length}</span></header>${recorte(p)}
  <p style="font-size:21px;font-weight:700;margin-top:10px">${etiqueta(p.p)}</p><p class="mut">${nombre(p.p)}${D.validada || p.p === NC ? "" : " · asignación exploratoria"}</p>
  <p class="explica${p.revisar ? " rev" : ""}" style="margin-top:10px">${explicacion(p)}</p>
  <div class="seg" style="margin-top:10px"><button data-mover="-1" id="ant">← Anterior</button><button data-mover="1" id="sig">Siguiente →</button></div>
  <div class="bloque"><h3>Comparación con cada polímero</h3>${candidatos(p)}</div>
  <div class="bloque"><h3>Tamaño y forma</h3><dl>${fila("Diámetro equivalente", `${f(p.diam, 2)} ${UL}`)}${fila("Área", `${f(p.area)} ${UA}`)}${fila("Perímetro", `${f(p.perimetro)} ${UL}`)}${fila("Relación de aspecto", f(p.aspecto, 2))}${fila("Excentricidad", f(p.excentricidad, 2))}${fila("Solidez", f(p.solidez, 2))}${fila("Posición x, y", `${f(p.cx * (D.escala || 1))}; ${f(p.cy * (D.escala || 1))} ${UL}`)}</dl></div>
  <div class="bloque"><h3>Señal de fluorescencia</h3><dl>${fila("Intensidad media", f(p.intensidad, 3))}${fila("Intensidad total", f(p.intensidad_total))}${ph}${disp}${p.tau ? fila("τ de fase aparente", p.tau[0] == null ? "—" : f(p.tau[0], 2) + " ns") + fila("τ de modulación aparente", p.tau[1] == null ? "—" : f(p.tau[1], 2) + " ns") : ""}</dl></div>`;
}
const COLS = [["id", "ID", p => p.id], ["p", "Asignación", p => etiqueta(p.p)], ["score", "Puntaje", p => f(p.score, 2)], ["diam", `Ø (${UL})`, p => f(p.diam)], ["area", `Área (${UA})`, p => f(p.area)], ["aspecto", "Aspecto", p => f(p.aspecto, 2)], ["solidez", "Solidez", p => f(p.solidez, 2)], ["intensidad", "Int. media", p => f(p.intensidad, 3)]];
function ordenadas() { const [k, d] = est.orden; return P.filter(visible).sort((a, b) => { const x = a[k], y = b[k]; if (x == null) return 1; if (y == null) return -1; return (x > y ? 1 : x < y ? -1 : a.id - b.id) * d; }); }
function vExplorar() {
  return `<div class="barra-filtros" id="filtros"></div><div class="explorar">
  <section class="panel"><header><h2>Imagen</h2><span class="seg"><button data-capa="contornos" aria-pressed="${est.contornos}">Contornos</button><button data-capa="ids" aria-pressed="${est.ids}">Números</button></span></header><div id="img"></div>${leyenda()}</section>
  <section class="panel"><header><h2>Phasores</h2><span class="seg">${[["flim", "FLIM", "g_flim"], ["esp", "Espectral", "g_esp"]].filter(x => D.columnas.includes(x[2])).map(([k, t]) => `<button data-plano="${k}" aria-pressed="${est.plano === k}">${t}</button>`).join("")}</span></header><div id="fas"></div><p class="mut chico" style="margin-top:8px">${notaElipses()}</p></section>
  <aside class="panel" id="insp" aria-live="polite"></aside></div>
  <section class="panel"><header><h2 id="cuenta"></h2><span class="seg"><input type="search" id="buscar" placeholder="Buscar ID, polímero u observación" aria-label="Buscar partículas" size="30" value="${esc(est.buscar)}"><button data-accion="csv">Descargar CSV</button><button data-accion="copiar">Copiar CSV</button></span></header><p class="mut chico" id="msg" role="status"></p><div class="scroll alta" id="tabla"></div></section>`;
}
function pintarExplorar() {
  const L = ordenadas(); if (L.length && !L.some(p => p.id === est.sel)) est.sel = L[0].id;
  $("#filtros").innerHTML = [["todas", "Todas", N], ["revisar", "Para revisar", REV.length], ...CLASES.filter(c => grupo(c).length).map(c => [c, etiqueta(c), grupo(c).length])].map(([k, t, n]) => `<button data-filtro="${esc(k)}" aria-pressed="${est.filtro === k}">${t} <b class="num">${n}</b></button>`).join("");
  $("#img").innerHTML = campo(visible); $("#fas").innerHTML = fasor(est.plano, visible);
  $("#insp").innerHTML = inspector(L.find(p => p.id === est.sel), L);
  $("#cuenta").textContent = `Partículas (${L.length} de ${N})`;
  $("#tabla").innerHTML = `<table><thead><tr>${COLS.map(([k, t]) => `<th><button data-orden="${k}">${t}${est.orden[0] === k ? (est.orden[1] > 0 ? " ↑" : " ↓") : ""}</button></th>`).join("")}${th("Observaciones", 1)}</tr></thead><tbody>${L.map(p => `<tr class="fila${p.id === est.sel ? " sel" : ""}" data-id="${p.id}" tabindex="0">${COLS.map(c => `<td>${c[2](p)}</td>`).join("")}<td class="txt libre">${esc(p.obs.join("; "))}</td></tr>`).join("")}</tbody></table>`;
}
function resumenMedida(k) {
  return `<div class="scroll"><table><thead><tr>${th("Polímero")}${th("n")}${th("Mínimo")}${th("Cuartil 1")}${th("Mediana")}${th("Cuartil 3")}${th("Máximo")}</tr></thead><tbody>${CLASES.filter(c => grupo(c).length).map(c => { const v = vals(grupo(c), k); return `<tr><td>${etiqueta(c)}</td><td>${v.length}</td>${[0, .25, .5, .75, 1].map(q => `<td>${f(cuantil(v, q), 2)}</td>`).join("")}</tr>`; }).join("")}</tbody></table></div>`;
}
function puntosPorClase(k, titulo) {
  const todos = vals(P, k); if (!todos.length) return `<p class="mut">Sin datos.</p>`;
  const cls = CLASES.filter(c => grupo(c).length), a = Math.min(...todos), b = Math.max(...todos, a + 1e-9), W = 460, fh = 28, H = cls.length * fh + 40, X = v => 80 + (v - a) / (b - a) * (W - 96);
  return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto" role="group" aria-label="${titulo} por polímero">` + [0, .5, 1].map(q => `<path d="M${X(a + q*(b-a))} 4V${H - 36}" stroke="var(--line)"/><text x="${X(a + q*(b-a))}" y="${H - 22}" text-anchor="middle" font-size="11" fill="var(--mut)">${f(a + q*(b-a), 1)}</text>`).join("") +
    cls.map((c, i) => { const y = 18 + i * fh, med = mediana(vals(grupo(c), k)); return `<text x="4" y="${y + 4}" font-size="12" fill="var(--fg)">${corto(c)}</text>` + grupo(c).filter(p => p[k] != null).map(p => `<g class="hit" data-id="${p.id}" tabindex="0" role="button" aria-label="${describe(p)}"><circle cx="${X(p[k])}" cy="${y}" r="7" fill="transparent"/>${trazo(c, X(p[k]), y, 3.8)}</g>`).join("") + (med == null ? "" : `<path d="M${X(med)} ${y - 9}v18" stroke="var(--fg)" stroke-width="2"/>`); }).join("") +
    `<text x="${W / 2}" y="${H - 5}" text-anchor="middle" font-size="12" fill="var(--mut)">${titulo}; la línea marca la mediana</text></svg>`;
}
function vDistribuciones() {
  const medidas = [["diam", "Diámetro", UL], ["area", "Área", UA], ["aspecto", "Relación de aspecto", ""], ["intensidad", "Intensidad media", ""]];
  const [k, t, u] = medidas.find(m => m[0] === est.medida);
  return `<div class="barra-filtros">${medidas.map(m => `<button data-medida="${m[0]}" aria-pressed="${est.medida === m[0]}">${m[1]}</button>`).join("")}</div>
  <div class="dos">${panel(`Distribución de ${t.toLowerCase()}`, histograma(vals(P, k), {titulo: t, unidad: u}))}${panel(`${t} por asignación`, puntosPorClase(k, u ? `${t} (${u})` : t))}</div>
  ${panel(`Resumen de ${t.toLowerCase()}${u ? ` (${u})` : ""}`, resumenMedida(k))}
  <div class="dos">${panel("Puntaje de rechazo", histograma(vals(P, "score"), {titulo: "Puntaje", limite: D.parametros.confianza == null ? null : 1, tope: 3}), '<span class="mut chico">Los valores mayores a 3 se agrupan en la última barra.</span>')}${panel("Cómo leerlo", '<div class="prosa"><p>El puntaje compara la distancia de cada partícula con el umbral de aceptación. Hasta 1 se acepta.</p><p>Muchos valores cerca de 1 indican asignaciones sensibles al umbral elegido. Muchos valores altos pueden deberse a materiales que no están en la calibración, o a una muestra medida en otras condiciones.</p><p><b>No es una probabilidad de acierto.</b></p></div>')}</div>`;
}
function verificacion() {
  const v = D.verificacion; if (!v) return "";
  return panel("Verificación con composición conocida", `<p style="margin-bottom:10px">Exactitud <b>${pct(v.exactitud)}</b> y exactitud balanceada <b>${pct(v.balanceada)}</b> sobre ${v.n} regiones detectadas.${v.no_detectadas == null ? "" : ` <b>${v.no_detectadas}</b> partículas de referencia no tuvieron una detección con superposición suficiente y no entran en esas cifras.`}</p><div class="scroll"><table class="matriz"><thead><tr><th>Real / asignado</th>${v.etiquetas.map(e => th(corto(e))).join("")}</tr></thead><tbody>${v.matriz.map((r, i) => `<tr><td>${etiqueta(v.etiquetas[i])}</td>${r.map((n, j) => `<td style="${n ? `background:color-mix(in srgb,var(--accent) ${12 + 30 * n / Math.max(...r)}%,transparent)` : ""}${i === j ? ";font-weight:700" : ""}">${n}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`);
}
function vCalidad() {
  const nombres = D.columnas.map(c => c.replace("_flim", " FLIM").replace("_esp", " esp."));
  const tabla = `<div class="scroll"><table><thead><tr>${th("Polímero")}${th("Mediciones")}${nombres.map(n => th(`${n} (media ± desvío)`)).join("")}${th("Umbral d²")}</tr></thead><tbody>${POLIMEROS.map(c => D.calibracion.find(k => k.p === c)).map(k => `<tr><td>${etiqueta(k.p)}</td><td>${k.n || "—"}</td>${k.centro.map((c, i) => `<td>${f(c, 3)} ± ${f(k.desvio[i], 3)}</td>`).join("")}<td>${f(k.umbral, 2)}</td></tr>`).join("")}</tbody></table></div>`;
  const meta = Object.entries(D.calibracion_metadatos);
  const planos = [["flim", "Phasor FLIM", "g_flim"], ["esp", "Phasor espectral", "g_esp"]].filter(x => D.columnas.includes(x[2]));
  return `<div class="dos">${panel("Controles del análisis", listaControles())}${panel("Datos de la calibración", meta.length ? `<dl>${meta.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>` : '<p class="mut">No registra datos de adquisición.</p>')}</div>
  ${verificacion()}${panel("Calibración de referencia", tabla)}<div class="dos">${planos.map(([k, t]) => panel(t, fasor(k, undefined, false) + leyenda())).join("")}</div><p class="mut chico">${notaElipses()}</p>`;
}
const MODAL = {fusion: "FLIM y espectral combinados", flim: "FLIM", espectral: "Espectral"};
const ESTRATEGIA = {centroide: "análisis discriminante cuadrático (centroide)", knn: "vecinos más cercanos (KNN)", gmm: "gaussianas por polímero (GMM)"};
function vMetodo() {
  const q = D.parametros, t = D.trazabilidad, fila = (a, b) => `<dt>${a}</dt><dd>${b}</dd>`;
  return `<div class="dos">${panel("Cómo se analizó", `<div class="prosa"><ul><li>Segmentación por ${q.segmentacion === "kmeans" ? "K-means" : "umbral"}.</li><li>Phasor por partícula: ${q.metodo_centro === "mediana" ? "mediana de sus píxeles" : "promedio de sus píxeles ponderado por intensidad"}${q.erosion_borde_px ? `, excluyendo hasta ${q.erosion_borde_px} px de borde (menos en partículas chicas)` : ""}.</li><li>Clasificador: ${ESTRATEGIA[q.estrategia] || esc(q.estrategia)}.</li><li>${q.confianza == null ? "Rechazo desactivado." : `Rechazo «no clasificable» con confianza ${f(q.confianza, 3)}.`}</li><li>Modalidad: ${MODAL[q.modalidad]}.</li>${q.frecuencia_mhz ? `<li>Los tiempos de vida son aparentes, calculados a ${f(q.frecuencia_mhz, 2)} MHz a partir del phasor de cada partícula, y suponen un FLIM calibrado.</li>` : ""}</ul></div>`)}
  ${panel("Alcance y limitaciones", '<div class="prosa"><ul><li>Solo se puede asignar un polímero incluido en la calibración.</li><li>«No clasificable» no significa que no sea plástico. Incluye otros materiales, mezclas y señales sin phasor válido.</li><li>Lo que la segmentación no detecta no entra en ningún conteo. Compará la imagen con los contornos.</li><li>Los tamaños salen de la proyección en dos dimensiones.</li><li>El programa no comprueba que equipo, excitación, detectores y tinción coincidan con los de la calibración.</li><li>No se calcula concentración: faltan volumen o área filtrada, fracción analizada y blancos.</li></ul></div>')}</div>
  <div class="dos">${panel("Trazabilidad", `<dl>${fila("Fecha del informe", esc(D.fecha))}${fila("Archivo", t.archivo ? esc(t.archivo) : "no registrado")}${fila("SHA-256", t.sha256 ? `<code>${t.sha256}</code>` : "no registrada")}${fila("Imagen", `${D.ancho} × ${D.alto} px`)}${fila("Escala", D.escala ? `${f(D.escala, 4)} µm por píxel` : "no informada")}${Object.entries(t.versiones).map(([k, v]) => fila(esc(k), esc(v))).join("")}</dl>`)}${panel("Glosario", D.glosario.map(([a, b]) => `<details><summary><b>${esc(a)}</b></summary><p class="mut" style="margin:4px 0 10px">${esc(b)}</p></details>`).join(""))}</div>`;
}
const VISTAS = [["resumen", "Resumen", vResumen], ["explorar", "Explorar partículas", vExplorar], ["distribuciones", "Distribuciones", vDistribuciones], ["calidad", "Calidad y calibración", vCalidad], ["metodo", "Método y trazabilidad", vMetodo]];
function pintar() {
  $("#nav").innerHTML = VISTAS.map(([k, t]) => `<button role="tab" data-vista="${k}" aria-selected="${est.vista === k}">${t}</button>`).join("");
  $("#vista").innerHTML = VISTAS.find(v => v[0] === est.vista)[2]();
  if (est.vista === "explorar") pintarExplorar();
}

/* ---------- exportar ---------- */
function csv() {
  const celda = v => { if (v == null) return ""; let s = String(v); if (typeof v === "string" && /^[=+\-@\t\r]/.test(s)) s = "'" + s; return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  const claves = ["id", "p", "score", "diam", "area", "perimetro", "aspecto", "excentricidad", "solidez", "intensidad", "intensidad_total", "cx", "cy"];
  const cab = ["id", "asignacion", "puntaje", `diametro_${D.escala ? "um" : "px"}`, `area_${D.escala ? "um2" : "px2"}`, `perimetro_${D.escala ? "um" : "px"}`, "relacion_aspecto", "excentricidad", "solidez", "intensidad_media", "intensidad_total", "centro_col_px", "centro_fila_px", ...D.columnas, "observaciones", "muestra", "estado"];
  return [cab, ...ordenadas().map(p => [...claves.map(k => p[k]), ...D.columnas.map(c => p.phasor[c]), p.obs.join("; "), D.muestra, D.validada ? "calibracion declarada validada" : "exploratorio"])].map(r => r.map(celda).join(",")).join("\n");
}
function descargar() { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob(["﻿" + csv()], {type: "text/csv"})); a.download = "particulas.csv"; a.click(); URL.revokeObjectURL(a.href); $("#msg").textContent = "Se exportan las filas visibles. Si no se descarga, usá «Copiar CSV»."; }
function copiar() { navigator.clipboard.writeText(csv()).then(() => $("#msg").textContent = "Copiadas las filas visibles.", () => $("#msg").textContent = "El navegador no permitió copiar. Usá «Descargar CSV»."); }

/* ---------- eventos ---------- */
function elegir(id, origen) {
  est.sel = id;
  if (est.vista !== "explorar") { est.vista = "explorar"; est.filtro = "todas"; est.buscar = ""; pintar(); $("#nav").scrollIntoView(); }
  else pintarExplorar();
  if (origen) document.querySelector(`#${origen} [data-id="${id}"]`)?.focus({preventScroll: true});
}
function mover(d) { const L = ordenadas(); if (!L.length) return; const i = L.findIndex(p => p.id === est.sel); est.sel = L[(i + d + L.length) % L.length].id; pintarExplorar(); $(d < 0 ? "#ant" : "#sig").focus({preventScroll: true}); }
document.addEventListener("click", e => {
  const b = e.target.closest("button"), q = b ? b.dataset : {};
  if (q.vista) { est.vista = q.vista; pintar(); $(`[data-vista="${q.vista}"]`).focus({preventScroll: true}); return; }
  if (q.mover) return mover(+q.mover);
  if (q.accion === "revisar") { est.vista = "explorar"; est.filtro = "revisar"; est.buscar = ""; return pintar(); }
  if (q.accion === "csv") return descargar();
  if (q.accion === "copiar") return copiar();
  let foco = null;
  if (q.filtro) { est.filtro = q.filtro; foco = `[data-filtro="${CSS.escape(q.filtro)}"]`; }
  else if (q.plano) { est.plano = q.plano; foco = `[data-plano="${q.plano}"]`; }
  else if (q.capa) { est[q.capa] = !est[q.capa]; foco = `[data-capa="${q.capa}"]`; }
  else if (q.orden) { est.orden = [q.orden, est.orden[0] === q.orden ? -est.orden[1] : 1]; foco = `[data-orden="${q.orden}"]`; }
  else if (q.medida) { est.medida = q.medida; foco = `[data-medida="${q.medida}"]`; }
  if (foco) { if (q.plano || q.capa || q.medida) pintar(); else pintarExplorar(); $(foco)?.focus({preventScroll: true}); return; }
  const el = e.target.closest("[data-id]"); if (el) elegir(+el.dataset.id, el.closest("#img,#fas,#tabla")?.id);
});
document.addEventListener("keydown", e => {
  const el = e.target.closest?.("[data-id]");
  if (el && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); elegir(+el.dataset.id, el.closest("#img,#fas,#tabla")?.id); }
});
document.addEventListener("input", e => { if (e.target.id === "buscar") { est.buscar = e.target.value; pintarExplorar(); } });
const tip = document.createElement("div"); tip.id = "tip"; tip.hidden = true; document.body.appendChild(tip);
document.addEventListener("pointermove", e => { const el = e.target.closest?.("svg [data-id]"); if (!el) { tip.hidden = true; return; } tip.textContent = describe(P.find(p => p.id === +el.dataset.id)); tip.hidden = false; tip.style.left = Math.min(e.clientX + 12, innerWidth - 250) + "px"; tip.style.top = e.clientY + 14 + "px"; });

$("#aviso").innerHTML = D.aviso ? `<div class="aviso">${esc(D.aviso)}</div>` : "";
$("#cab").innerHTML = `<div><h1>${esc(D.muestra)}</h1><p class="mut">Análisis de microplásticos · ${MODAL[D.parametros.modalidad]} · ${esc(D.fecha)}${D.descripcion ? `<br>${esc(D.descripcion)}` : ""}</p></div><span class="estado${D.validada ? " ok" : ""}">${D.validada ? "Calibración declarada validada" : "Exploratorio · calibración no validada"}</span>`;
$("#pie").textContent = "Napari-MP · Los nombres de polímero dependen de la calibración usada.";
pintar();
