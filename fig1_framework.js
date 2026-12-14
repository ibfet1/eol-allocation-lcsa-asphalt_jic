// Fig. 1 (a)-(c) as native, fully editable PowerPoint shapes.
// Writes Fig1_editable.pptx (whole figure on one slide) and Fig1_panels_editable.pptx (one panel per slide).
const pptxgen = require("pptxgenjs");
const S = new pptxgen().shapes;
const F = "Arial";
const K = "000000", BL = "0000FF", GR = "008A3E", PU = "7030A0", RD = "E00000", GY = "000000";   // all text in true black (formerly grey 595959)

// ---------------------------------------------------------------- helpers
const t = (text, o = {}) => ({ text, options: { fontFace: F, ...o } });
const sub = (text, o = {}) => t(text, { subscript: true, ...o });
function textbox(slide, runs, o) {
  slide.addText(runs, { isTextBox: true, fontFace: F, margin: 0, valign: "middle", ...o });
}
function card(slide, runs, o) {
  slide.addText(runs, {
    shape: S.ROUNDED_RECTANGLE, rectRadius: 0.06, fontFace: F, align: "center", valign: "middle", margin: 0.05,
    ...o,
  });
}
function seg(slide, x1, y1, x2, y2, o = {}) {
  const line = { color: o.color || K, width: o.width || 1.25, dashType: o.dash || "solid" };
  if (o.arrow) line.endArrowType = "triangle";
  slide.addShape(S.LINE, {
    x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    flipH: x2 < x1, flipV: y2 < y1, line, objectName: o.name,
  });
}
function path(slide, pts, o = {}) {        // polyline; arrowhead on the last segment only
  for (let i = 0; i < pts.length - 1; i++) {
    seg(slide, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], { ...o, arrow: o.arrow && i === pts.length - 2 });
  }
}
function label(slide, text, x, y, o = {}) {
  textbox(slide, [t(text, { fontSize: o.size || 9, bold: o.bold, italic: o.italic, color: o.color || K })],
    { x, y, w: o.w || 1.5, h: o.h || 0.25, align: o.align || "left", ...o.extra });
}

// ================================================================ Fig. 1a
function drawA(sl) {
  label(sl, "(a)", 0.12, 0.05, { size: 12, w: 0.4 });

  // ---- inputs
  label(sl, "Inputs", 0.2, 0.55, { size: 10.5, bold: true, w: 1.55, align: "center" });
  const inW = 1.55, inX = 0.2;
  card(sl, [t("Market RAP", { bold: true, fontSize: 10, color: K, breakLine: true }),
    t("binder ", { fontSize: 8.5, color: GY }), t("b", { fontSize: 8.5, italic: true, color: GY }),
    sub("c", { fontSize: 8.5, color: GY }), t(", activity DoA", { fontSize: 8.5, color: GY })],
    { x: inX, y: 0.95, w: inW, h: 0.66, fill: { color: "FFFFFF" }, line: { color: K, width: 1.25 } });
  card(sl, [t("End-of-life tyres", { bold: true, fontSize: 10, color: K, breakLine: true }),
    t("→ crumb rubber", { bold: true, fontSize: 10, color: K, breakLine: true }),
    t("cut-off: grinding only", { fontSize: 8.5, color: GY })],
    { x: inX, y: 1.81, w: inW, h: 0.72, fill: { color: "FFFFFF" }, line: { color: K, width: 1.25 } });
  card(sl, [t("Counterfactual fate", { bold: true, fontSize: 9.5, color: K, breakLine: true }),
    t("cement-kiln fuel", { fontSize: 8.5, color: GY, breakLine: true }),
    t("(replaces pet-coke)", { fontSize: 8.5, color: GY })],
    { x: inX, y: 2.95, w: inW, h: 0.72, fill: { color: "FFFFFF" }, line: { color: K, width: 1.0, dashType: "dash" } });
  seg(sl, inX + inW / 2, 2.53, inX + inW / 2, 2.95, { dash: "dash", width: 1.0 });
  textbox(sl, [t("s", { italic: true, fontSize: 8.5 }), sub("ELT", { fontSize: 8.5 }), t(" Δ", { fontSize: 8.5 }),
    sub("ELT", { fontSize: 8.5 }), t(": consequential", { fontSize: 8.5, breakLine: true }),
    t("benchmark only", { fontSize: 8.5 })], { x: inX, y: 3.72, w: inW, h: 0.4, align: "center", color: K });

  // ---- generations
  const gens = [["Generation 1", 1.95], ["Generation 2", 4.35], ["Generation g (steady state)", 7.0]];
  const gw = 2.05, bx = 0.1, bw = gw - 2 * bx, bh = 0.66, rows = [0.95, 1.81, 2.67, 3.53];
  const mods = [
    [BL, "A1–A3  Product stage", "binder, rubber, SBS, RAP, plant heat"],
    [GR, "A4–A5  Construction", "haul to site, paving, tack coat"],
    [PU, "Use stage", null],
    [RD, "C1–C4  End of life", "milling, haul, processing, disposal"],
  ];
  for (const [name, gx] of gens) {
    sl.addShape(S.ROUNDED_RECTANGLE, { x: gx, y: 0.45, w: gw, h: 3.92, rectRadius: 0.08,
      fill: { color: "FFFFFF" }, line: { color: "7F7F7F", width: 1.0 }, objectName: name,
      shadow: { type: "outer", blur: 4, offset: 2, angle: 45, color: "000000", opacity: 0.18 } });
    label(sl, name, gx, 0.55, { size: 10.5, bold: true, w: gw, align: "center" });
    mods.forEach(([col, ttl, det], i) => {
      const runs = [t(ttl, { bold: true, fontSize: 9.5, color: "FFFFFF", breakLine: true })];
      if (det) runs.push(t(det, { fontSize: 8, color: "FFFFFF" }));
      else runs.push(t("service life ", { fontSize: 8, color: "FFFFFF" }), t("L", { fontSize: 8, italic: true, color: "FFFFFF" }),
        sub("j", { fontSize: 8, color: "FFFFFF" }), t(" (friction criterion)", { fontSize: 8, color: "FFFFFF" }));
      card(sl, runs, { x: gx + bx, y: rows[i], w: bw, h: bh, fill: { color: col }, line: { color: col, width: 0.75 },
        shadow: { type: "outer", blur: 3, offset: 1.5, angle: 45, color: "000000", opacity: 0.30 } });
      if (i < 3) seg(sl, gx + gw / 2, rows[i] + bh, gx + gw / 2, rows[i + 1], { arrow: true, width: 1.25 });
    });
  }
  const midA = rows[0] + bh / 2, midC = rows[3] + bh / 2;
  // inputs -> generation 1
  seg(sl, inX + inW, midA, gens[0][1] + bx, midA, { arrow: true, width: 1.5 });
  path(sl, [[inX + inW, 2.17], [1.88, 2.17], [1.88, midA + 0.18], [gens[0][1] + bx, midA + 0.18]], { arrow: true, width: 1.5 });
  // own millings loops
  const loop = (fromX, toX, jx) => path(sl, [[fromX, midC], [jx, midC], [jx, midA], [toX, midA]], { arrow: true, width: 1.5 });
  loop(gens[0][1] + gw - bx, gens[1][1] + bx, 4.175);
  loop(gens[1][1] + gw - bx, gens[2][1] + bx, 6.7);
  textbox(sl, [t("own millings (", { fontSize: 8.5, italic: true }), t("ω", { fontSize: 8.5, italic: true }),
    t(")", { fontSize: 8.5, italic: true })],
    { x: 4.175 - 0.75, y: 2.6 - 0.11, w: 1.5, h: 0.22, rotate: 270, align: "center", fill: { color: "FFFFFF" } });
  textbox(sl, [t("• • •", { fontSize: 11, bold: true })],
    { x: 6.7 - 0.3, y: 2.6 - 0.14, w: 0.6, h: 0.28, rotate: 270, align: "center", fill: { color: "FFFFFF" } });

  // ---- end-of-life routes (feed module D)
  const fx = 9.35, fw = 1.45;
  label(sl, "End-of-life routes", fx - 0.05, 0.55, { size: 10.5, bold: true, w: fw + 0.1, align: "center" });
  const fates = [
    [BL, "Asphalt recycling (", "a", ")", "credit: active binder", "+ aggregate"],
    [GR, "Unbound layers (", "u", ")", "credit: aggregate", null],
    [K, "Landfill, other (", "l", ")", "no credit", null],
  ];
  const jx = 9.15;
  fates.forEach(([col, a, s_, b, l1, l2], i) => {
    const runs = [t(a, { bold: true, fontSize: 9, color: col }), t("ψ", { bold: true, italic: true, fontSize: 9, color: col }),
      sub(s_, { bold: true, fontSize: 9, color: col }), t(b, { bold: true, fontSize: 9, color: col, breakLine: true }),
      t(l1, { fontSize: 8, color: K, breakLine: !!l2 })];
    if (l2) runs.push(t(l2, { fontSize: 8, color: K }));
    card(sl, runs, { x: fx, y: rows[i], w: fw, h: bh, fill: { color: "FFFFFF" }, line: { color: col, width: 1.75 } });
    seg(sl, jx, rows[i] + bh / 2, fx, rows[i] + bh / 2, { arrow: true, width: 1.5 });
  });
  path(sl, [[gens[2][1] + gw - bx, midC], [jx, midC], [jx, rows[0] + bh / 2]], { width: 1.5 });
  textbox(sl, [t("Module D (EN 15804+A2):", { bold: true, fontSize: 8.5, breakLine: true }),
    t("net flow (MFR − SM)", { fontSize: 8.5, breakLine: true }), t("× quality of the output", { fontSize: 8.5 })],
    { x: fx - 0.05, y: 3.6, w: fw + 0.1, h: 0.55, align: "center" });
}

// ================================================================ Fig. 1b
function drawB(sl) {
  label(sl, "(b)", 0.12, 0.05, { size: 12, w: 0.4 });
  const x0 = 1.0, x1 = 10.0, ay = 1.78;
  const X = (s) => x0 + (x1 - x0) * s;
  // axis
  seg(sl, x0 - 0.25, ay, x1 + 0.3, ay, { width: 2.0, arrow: true });
  for (const s of [0, 0.25, 0.5, 0.75, 1]) {
    seg(sl, X(s), ay, X(s), ay + 0.09, { width: 1.25 });
    label(sl, String(s), X(s) - 0.3, ay + 0.11, { size: 9.5, w: 0.6, align: "center" });
  }
  textbox(sl, [t("Substitution rate ", { fontSize: 10.5 }), t("s", { fontSize: 10.5, italic: true }),
    t(" of RAP in the regional market", { fontSize: 10.5 })], { x: 3.2, y: 2.18, w: 4.6, h: 0.28, align: "center" });
  label(sl, "◄  RAP surplus", 0.25, 2.18, { size: 9, italic: true, color: GY, w: 1.6 });
  label(sl, "RAP scarcity  ►", 9.15, 2.18, { size: 9, italic: true, color: GY, w: 1.6, align: "right" });

  // rules: label card, pin, marker
  const rules = [
    [0.0, K, "Cut-off", "EN 15804 A–C"],
    [0.2, PU, "CFF, A = 0.8", null],
    [0.5, PU, "CFF, A = 0.5", "≡ 50:50"],
    [0.8, PU, "CFF, A = 0.2", null],
    [1.0, RD, "0:100", "≈ EN 15804 A–C + D"],
  ];
  for (const [s, col, a, b] of rules) {
    const runs = [t(a, { bold: true, fontSize: 10, color: col, breakLine: !!b })];
    if (b) runs.push(t(b, { fontSize: 8.5, color: K }));
    card(sl, runs, { x: X(s) - 0.8, y: 0.45, w: 1.6, h: 0.62, fill: { color: "FFFFFF" }, line: { color: col, width: 1.75 } });
    seg(sl, X(s), 1.07, X(s), ay - 0.08, { color: col, width: 1.5 });
    sl.addShape(S.OVAL, { x: X(s) - 0.085, y: ay - 0.085, w: 0.17, h: 0.17, fill: { color: col }, line: { color: "FFFFFF", width: 0.75 } });
  }
  label(sl, "Implied substitution rate of each attributional rule", 3.0, 0.12, { size: 9, italic: true, color: GY, w: 5.0, align: "center" });

  // markets
  label(sl, "Observed re-use share (EAPA):", 0.25, 2.69, { size: 9, color: K, w: 2.4 });
  const mk = [[0.25, "Saturated (IT)"], [0.73, "Intermediate (ES)"], [0.87, "Constrained (DE)"]];
  for (const [s, name] of mk) {
    sl.addShape(S.ISOSCELES_TRIANGLE, { x: X(s) - 0.1, y: 2.62, w: 0.2, h: 0.18, fill: { color: BL }, line: { color: BL, width: 0.5 } });
  }
  textbox(sl, [t("Saturated (IT)", { fontSize: 8.5, bold: true, color: BL, breakLine: true }), t("0.25", { fontSize: 8.5, color: BL })],
    { x: X(0.25) - 0.7, y: 2.83, w: 1.4, h: 0.36, align: "center" });
  textbox(sl, [t("Intermediate (ES)", { fontSize: 8.5, bold: true, color: BL, breakLine: true }), t("0.73", { fontSize: 8.5, color: BL })],
    { x: X(0.73) - 1.25, y: 2.83, w: 1.4, h: 0.36, align: "right" });
  textbox(sl, [t("Constrained (DE)", { fontSize: 8.5, bold: true, color: BL, breakLine: true }), t("0.87", { fontSize: 8.5, color: BL })],
    { x: X(0.87) - 0.15, y: 2.83, w: 1.4, h: 0.36, align: "left" });

  // consequential benchmark
  const e = { fontSize: 10.5 }, ei = { fontSize: 10.5, italic: true }, es = { fontSize: 10.5 };
  const eq = [t("Consequential benchmark:   ", { fontSize: 10.5, bold: true }),
    t("Y", ei), t(" = ", e), t("Y", ei), sub("A–C", es), t(" + ", e), t("r", ei), t(" [", e), t("s U", ei), sub("in", es),
    t(" + (1 − ", e), t("s", ei), t(") ", e), t("U", ei), sub("u", es), t("] − ", e), t("E", ei), sub("out", es),
    t(" [", e), t("s U", ei), sub("out", es), t(" + (1 − ", e), t("s", ei), t(") ", e), t("U", ei), sub("u", es),
    t("] + ", e), t("s", ei), sub("ELT", es), t(" Δ", e), sub("ELT", es), t(" ", e), t("m", ei), sub("CR", es, ), t("", { breakLine: true }),
    t("Attributional rules sit at a fixed ", { fontSize: 9, italic: true, color: GY }),
    t("s", { fontSize: 9, italic: true, color: GY }), t("; the regional market sets the true ", { fontSize: 9, italic: true, color: GY }),
    t("s", { fontSize: 9, italic: true, color: GY }), t(".", { fontSize: 9, italic: true, color: GY })];
  card(sl, eq, { x: 0.5, y: 3.32, w: 10.0, h: 0.72, fill: { color: "FFFFFF" }, line: { color: K, width: 1.0 } });
}

// ================================================================ Fig. 1c
function drawC(sl) {
  label(sl, "(c)", 0.12, 0.05, { size: 12, w: 0.4 });
  const cw = 2.25, xs = [0.9, 3.45, 6.0, 8.55], r1 = 0.55, r2 = 1.95, r3 = 3.35, h = 0.9;
  const sh = () => ({ type: "outer", blur: 3, offset: 1.5, angle: 45, color: "000000", opacity: 0.25 });
  // phase labels
  [["INPUTS", r1], ["SURROGATE", r2], ["OUTPUTS", r3]].forEach(([txt, y]) =>
    textbox(sl, [t(txt, { fontSize: 9, bold: true, color: GY, charSpacing: 1 })],
      { x: 0.42 - 0.45, y: y + h / 2 - 0.12, w: 0.9, h: 0.24, rotate: 270, align: "center" }));
  // row 1: numbered steps
  const steps = [
    [BL, "Published inventory data", [t("39 values for 9 inputs:", { breakLine: true }), t("LCIs, EPDs, agency data")]],
    [BL, "Conjugate Bayesian update", [t("normal–inverse-gamma posteriors", { breakLine: true }), t("+ 13 elicited priors")]],
    [PU, "Isoprobabilistic transform", [t("22 inputs mapped to a standard", { breakLine: true }), t("normal germ "),
      t("ξ", { italic: true }), t(" ~ "), t("N", { italic: true }), t("(0, "), t("I", { italic: true }), t(")")]],
    [PU, "Smolyak sparse grid", [t("Genz–Keister rule,", { breakLine: true }), t("19,185 nodes")]],
  ];
  steps.forEach(([col, ttl, det], i) => {
    const runs = [t(ttl, { bold: true, fontSize: 10, color: col, breakLine: true }),
      ...det.map((r) => ({ text: r.text, options: { ...r.options, fontSize: 8.5, color: K } }))];
    card(sl, runs, { x: xs[i], y: r1, w: cw, h, fill: { color: "FFFFFF" }, line: { color: col, width: 1.75 }, shadow: sh(),
      margin: [0.05, 0.05, 0.05, 0.25] });
    sl.addText([t(String(i + 1), { bold: true, fontSize: 10, color: "FFFFFF" })],
      { shape: S.OVAL, x: xs[i] - 0.14, y: r1 - 0.14, w: 0.34, h: 0.34, fill: { color: col }, line: { color: "FFFFFF", width: 1 },
        align: "center", valign: "middle", margin: 0, fontFace: F });
    if (i < 3) seg(sl, xs[i] + cw, r1 + h / 2, xs[i + 1], r1 + h / 2, { arrow: true, width: 1.5 });
  });
  // row 2: model runs and PCE surrogate
  card(sl, [t("EN 15804+A2 LCA model", { bold: true, fontSize: 10, color: K, breakLine: true }),
    t("multi-generation binder balance;", { fontSize: 8.5, color: K, breakLine: true }),
    t("one run per grid node (19,185 runs)", { fontSize: 8.5, color: K })],
    { x: xs[3], y: r2, w: cw, h, fill: { color: "FFFFFF" }, line: { color: K, width: 1.75 }, shadow: sh() });
  seg(sl, xs[3] + cw / 2, r1 + h, xs[3] + cw / 2, r2, { arrow: true, width: 1.5 });
  const px = xs[0], pw = xs[3] - 0.3 - xs[0];
  card(sl, [t("Polynomial chaos expansion", { bold: true, fontSize: 11.5, color: "FFFFFF" }),
    t("   (Hermite, total degree 4)", { fontSize: 9.5, color: "FFFFFF", breakLine: true }),
    t("1,475 terms  ·  624 outputs for GWP-total and ADP-fossil  ·  validation ", { fontSize: 9, color: "FFFFFF" }),
    t("Q", { fontSize: 9, italic: true, color: "FFFFFF" }), t("2", { fontSize: 9, superscript: true, color: "FFFFFF" }),
    t(" ≥ 0.995", { fontSize: 9, color: "FFFFFF", breakLine: true }),
    t("deterministic: no random sampling", { fontSize: 8.5, italic: true, color: "FFFFFF" })],
    { x: px, y: r2, w: pw, h, fill: { color: "1A1A1A" }, line: { color: "1A1A1A", width: 1 }, shadow: sh() });
  seg(sl, xs[3], r2 + h / 2, px + pw, r2 + h / 2, { arrow: true, width: 1.5 });
  // row 3: analyses on the surrogate
  const outs = [
    [GR, "Sobol indices", "analytical, for pairwise", "differences"],
    [RD, "FORM / SORM", "rank-reversal and joint", "GWP–ADP-fossil probabilities"],
    [BL, "Inverse FORM", "90 % credible intervals", null],
    [PU, "EVPPI", "value of further research", null],
  ];
  const by = r2 + h + 0.22, cx = px + pw / 2;
  seg(sl, cx, r2 + h, cx, by, { width: 1.5 });
  seg(sl, xs[0] + cw / 2, by, xs[3] + cw / 2, by, { width: 1.5 });
  outs.forEach(([col, ttl, l1, l2], i) => {
    const runs = [t(ttl, { bold: true, fontSize: 10.5, color: "FFFFFF", breakLine: true }),
      t(l1, { fontSize: 8.5, color: "FFFFFF", breakLine: !!l2 })];
    if (l2) runs.push(t(l2, { fontSize: 8.5, color: "FFFFFF" }));
    card(sl, runs, { x: xs[i], y: r3, w: cw, h, fill: { color: col }, line: { color: col, width: 0.75 }, shadow: sh() });
    seg(sl, xs[i] + cw / 2, by, xs[i] + cw / 2, r3, { arrow: true, width: 1.5 });
  });
}

// ---------------------------------------------------------------- output
const W = 11.0, PH = 4.8;
const OFF = JSON.parse(process.env.FIG1_OFF || "[0, 4.5, 8.62]");   // top of each panel on the combined slide
const HT = parseFloat(process.env.FIG1_H || "13.0");
function shifted(sl, dy) {             // same slide, every object moved down by dy inches
  return {
    set background(v) {},
    addText: (r, o) => sl.addText(r, { ...o, y: o.y + dy }),
    addShape: (tp, o) => sl.addShape(tp, { ...o, y: o.y + dy }),
    addImage: (o) => sl.addImage({ ...o, y: o.y + dy }),
  };
}
const draws = [drawA, drawB, drawC];
{
  const p = new pptxgen();
  p.defineLayout({ name: "FIG1", width: W, height: HT }); p.layout = "FIG1";
  p.title = "Figure 1. Modelling framework (editable)";
  const sl = p.addSlide(); sl.background = { color: "FFFFFF" };
  draws.forEach((fn, i) => fn(shifted(sl, OFF[i])));
  p.writeFile({ fileName: (process.env.OUTDIR || __dirname) + "/Fig1_editable.pptx" }).then((f) => console.log("wrote", f));
}
{
  const p = new pptxgen();
  p.defineLayout({ name: "PANEL", width: W, height: PH }); p.layout = "PANEL";
  p.title = "Figure 1 panels (a), (b), (c) (editable)";
  draws.forEach((fn) => { const sl = p.addSlide(); sl.background = { color: "FFFFFF" }; fn(sl); });
  p.writeFile({ fileName: (process.env.OUTDIR || __dirname) + "/Fig1_panels_editable.pptx" }).then((f) => console.log("wrote", f));
}
