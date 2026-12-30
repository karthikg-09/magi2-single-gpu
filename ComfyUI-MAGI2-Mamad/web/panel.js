// What the time estimate looks like. It knows nothing about ComfyUI: draw(answer, state) shows, on.* tells what the user did.

const STYLE = `
.m2e { --ink: var(--input-text, #ddd); --soft: color-mix(in srgb, var(--ink) 72%, transparent); --line: color-mix(in srgb, var(--ink) 18%, transparent);
  --rest: color-mix(in srgb, var(--ink) 50%, transparent); --main: color-mix(in srgb, var(--primary-background, #0b8ce9) 80%, var(--ink)); --field: var(--comfy-input-bg, #222);
  box-sizing: border-box; padding: 4px 6px 6px; color: var(--ink); font: 12px/1.45 Inter, Arial, sans-serif; font-variant-numeric: tabular-nums; cursor: default; user-select: text; }
.lg-node .m2e { --field: var(--component-node-widget-background, #313235); }
.m2e * { box-sizing: border-box; }
.m2e [hidden] { display: none !important; }
.m2e p { margin: 0; }
.m2e .top { display: flex; align-items: baseline; flex-wrap: wrap; column-gap: 8px; }
.m2e .time { font-size: 28px; line-height: 1.2; font-weight: 600; letter-spacing: -.01em; }
.m2e .unit { font-size: 14px; }
.m2e .soft { color: var(--soft); }
.m2e .bar { display: flex; gap: 2px; height: 10px; margin: 8px 0 6px; }
.m2e .bar i { display: block; min-width: 3px; background: var(--rest); }
.m2e .bar i:first-child { border-radius: 3px 0 0 3px; }
.m2e .bar i:last-child { border-radius: 0 3px 3px 0; }
.m2e .bar i.steps, .m2e .parts i.steps { background: var(--main); }
.m2e.new > * { display: none; } .m2e.new::before { content: "Estimating the time..."; opacity: .7; }
.m2e .parts { display: flex; flex-wrap: wrap; gap: 2px 14px; margin: 0; padding: 0; list-style: none; }
.m2e .parts i { display: inline-block; width: 8px; height: 8px; margin-right: 5px; border-radius: 2px; background: var(--rest); }
.m2e .why { margin-top: 8px; }
.m2e .fit { margin-top: 6px; }
.m2e .hint { justify-content: space-between; margin-bottom: 8px; padding: 6px 8px; border: 1px solid var(--main); border-radius: 4px; }
.m2e .hint button { flex: none; border-color: var(--main); font-weight: 600; padding: 4px 10px; }
.m2e h4 { margin: 0; font-size: 12px; font-weight: 600; }
.m2e section { margin-top: 10px; padding-top: 8px; border-top: 1px solid var(--line); }
.m2e .head { display: flex; align-items: center; gap: 8px; min-height: 24px; }
.m2e .head .soft { flex: 1; min-width: 0; }
.m2e .head .right { text-align: right; padding-right: 9px; }
.m2e button { font: inherit; color: var(--ink); background: var(--field); border: 1px solid var(--line); border-radius: 4px; padding: 2px 8px; cursor: pointer; }
.m2e button:hover:not(:disabled) { border-color: var(--ink); }
.m2e button:disabled { cursor: default; color: var(--soft); }
.m2e button:focus-visible, .m2e input:focus-visible, .m2e select:focus-visible, .m2e summary:focus-visible { outline: 2px solid var(--main); outline-offset: 1px; }
.m2e .sweep div.all { display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; margin-top: 4px; }
.m2e .sweep button { padding: 4px 2px; text-align: center; line-height: 1.35; }
.m2e .sweep b, .m2e .sweep small { display: block; }
.m2e .sweep b { font-weight: 600; }
.m2e .sweep small { font-size: 11px; color: var(--soft); min-height: 15px; }
.m2e .sweep button[aria-pressed=true] { border-color: var(--main); box-shadow: inset 0 -3px var(--main); }
.m2e .each table { width: 100%; border-spacing: 0; margin-top: 2px; }
.m2e .each td { padding: 3px 0; vertical-align: top; }
.m2e .each td + td { padding-left: 12px; text-align: right; white-space: nowrap; }
.m2e .each .name { padding: 0; background: none; border: 0; text-align: left; }
.m2e .faster button { display: flex; width: 100%; justify-content: space-between; gap: 12px; margin-top: 4px; padding: 4px 8px; text-align: left; }
.m2e .faster button b { font-weight: 600; white-space: nowrap; }
.m2e .faster button[aria-pressed=true] { border-color: var(--main); box-shadow: inset 3px 0 var(--main); }
.m2e .row { display: grid; grid-template-columns: 1fr auto 84px; align-items: center; gap: 8px; min-height: 26px; }
.m2e .row .in { display: flex; align-items: center; justify-content: flex-end; gap: 5px; }
.m2e .row .in span { min-width: 28px; color: var(--soft); }
.m2e input, .m2e select { font: inherit; height: 22px; color: var(--ink); background: var(--field); border: 1px solid transparent; border-radius: 4px; padding: 0 6px; }
.m2e input { width: 58px; text-align: right; }
.m2e input:hover, .m2e select:hover { border-color: var(--line); }
.m2e select { max-width: 170px; }
.m2e .typed input, .m2e .typed select { border-color: var(--main); }
.m2e .whatif { display: flex; align-items: center; gap: 6px; margin-bottom: 8px; padding: 6px 8px; border: 1px solid var(--main); border-radius: 4px; }
.m2e .whatif p { flex: 1; min-width: 0; }
.m2e .whatif button { flex: none; }
.m2e .which { display: flex; align-items: center; gap: 6px; margin-bottom: 4px; }
.m2e .which .name { padding: 0 2px; background: none; border: 0; text-decoration: underline; text-decoration-color: var(--rest); text-underline-offset: 3px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.m2e .which select { flex: 1; max-width: none; min-width: 0; }
.m2e summary { cursor: pointer; min-height: 24px; display: flex; align-items: center; gap: 6px; }
.m2e summary::before { content: ""; border: 4px solid transparent; border-left-color: var(--soft); border-right-width: 0; flex: none; }
.m2e details[open] > summary::before { transform: rotate(90deg); }
.m2e summary h4 { flex: none; }
.m2e summary .soft { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.m2e dl { display: grid; grid-template-columns: 1fr auto; gap: 2px 12px; margin: 4px 0 0; }
.m2e dt { color: var(--soft); }
.m2e dd { margin: 0; text-align: right; }
`;

/** 402 -> "6 min 42 s". An estimate is rounded to what it can know: 6 min 40 s. */
export function time(s, estimate = false) {
  if (!Number.isFinite(s)) return "";
  if (estimate) s = s < 60 ? s : s < 180 ? 5 * Math.round(s / 5) : s < 3600 ? 10 * Math.round(s / 10) : 60 * Math.round(s / 60);
  s = s > 0 && s < 1 ? 1 : Math.round(s);
  const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), rest = s % 60;
  if (h) return `${h} h${m ? ` ${m} min` : ""}`;
  return m ? `${m} min${rest ? ` ${rest} s` : ""}` : `${rest} s`;
}

/** 380, 860 -> "6 to 15 min": for a time that is hardly known. */
function between(low, high) {
  if (high < 120) return `${Math.floor(low / 5) * 5 || 1} to ${Math.ceil(high / 5) * 5} s`;
  return low >= 60 && high < 5400 ? `${Math.floor(low / 60)} to ${Math.ceil(high / 60)} min` : `${time(low, true)} to ${time(high, true)}`;
}

/** 410 -> "7 min", 160 -> "2.5 min": beside such a time. */
const coarse = s => s < 120 ? `${Math.ceil(s / 10) * 10} s` : s < 3600 ? `${s < 300 ? Math.round(s / 30) / 2 : Math.round(s / 60)} min` : `${Math.round(s / 360) / 10} h`;

const round = (x, n = 1) => String(Number(Number(x).toFixed(n)));

/** { seconds: 12, clips: 1 } -> "12 s": what a button offers. */
const said = c => [c.width && `${c.width} × ${c.height}`, c.seconds && `${round(c.seconds)} s`, c.clips === 1 && !c.width && !c.seconds && "one clip at a time"].filter(Boolean).join(", ");

function el(tag, props = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k in e ? e[k] = v : e.setAttribute(k, v);
  e.append(...children.filter(c => c != null));
  return e;
}

// key, label, unit after the field, kind of value, tooltip
const CLIP = [
  ["size", "Size", "", null, "Width and height, in steps of 16."],
  ["seconds", "Length", "s", "number", "0.1 to 3600 seconds."],
  ["fps", "Frames per second", "", [12.5, 25], "25 doubles the frames to compute."],
  ["steps", "Steps", "", "number", "The model is made for 16."],
  ["bits", "Bits per weight", "", "text", "How precisely the experts are read. fast: 1.4, balanced: 1.58, best: 2.25."],
  ["clips", "Clips at once", "", "number", "More at once: longer until the first is done, less time per clip."],
];
const PC = [
  ["card", "Card", "", [], "Choose another card to see its time."],
  ["card_free_gb", "Free card memory", "GB", "number", "What other programs leave free."],
  ["ram_free_gb", "Free RAM", "GB", "number", "The more, the less is read again from the SSD in every step."],
  ["ssd_gb_s", "SSD", "GB/s", "number", "How fast the disk with the model reads."],
];
const FROM = { read: "read now", measured: "measured", typed: "typed", guessed: "assumed", learned: "from your clips" };
const PARTS = { load: "Loading", text: "Prompt", check: "First-time test", decode: "Decoding and saving" };

export class Panel {
  /** on: { change(part, key, value), back(), apply(), measure(), pick(id), point(id), open(part, isOpen), grown() } */
  constructor(on) {
    this.on = on;
    this.fields = {};
    const rows = (part, list) => list.map(([key, label, unit, kind, tip]) => this.#row(part, key, label, unit, kind, tip));
    const fold = (part, title, ...inside) => {
      const line = el("span", { className: "soft" }), d = el("details", {}, el("summary", {}, el("h4", { textContent: title }), line), ...inside);
      d.addEventListener("toggle", () => { on.open?.(part, d.open); this.#lines(); on.grown?.(); });
      return [d, line];
    };
    this.which = el("div", { className: "which" }, "For", this.name = el("button", { className: "name", title: "Show this node", onclick: () => on.point(this.name.value) }),
      this.picker = el("select", { "aria-label": "Sampler", onchange: () => on.pick(this.picker.value) }), this.show = el("button", { textContent: "Show", onclick: () => on.point(this.picker.value) }));
    this.none = el("p", { className: "soft", textContent: "No MAGI-2 sampler in this workflow. This is the time of the clip below." });
    this.assumed = el("p", { className: "soft" });
    this.refs = el("p", { className: "why", style: "margin-bottom: 8px" });
    this.note = el("p", { className: "why soft" });
    this.whatif = el("div", { className: "whatif" }, this.iftext = el("p"), this.use = el("button", { textContent: "Set in the workflow", onclick: () => on.apply() }), el("button", { textContent: "Undo", onclick: () => on.back() }));
    this.time = el("span", { className: "time" }); this.unit = el("span", { className: "unit" });
    this.hint = el("div", { className: "head hint" }, this.hinttext = el("span"), this.first = el("button", { textContent: "Measure this PC", onclick: () => on.measure() }));
    this.range = el("p", { className: "soft" }); this.all = el("p", { className: "why" }); this.bar = el("div", { className: "bar", "aria-hidden": "true" }); this.parts = el("ul", { className: "parts" });
    this.why = el("p", { className: "why" }); this.fit = el("button", { className: "fit" }); this.last = el("p", { className: "why soft" });
    this.sweep = el("section", { className: "sweep" }); this.each = el("section", { className: "each" });
    this.faster = el("section", { className: "faster" });
    [this.clip, this.clipline] = fold("clip", "Clip", ...rows("clip", CLIP), this.also = el("p", { className: "soft" }));
    this.button = el("button", { textContent: "Measure this PC", title: "Reads from the SSD and computes on the card, for about 10 seconds. The first time takes longer.", onclick: () => on.measure() });
    [this.pc, this.pcline] = fold("pc", "This PC", ...rows("pc", PC), el("div", { className: "head" }, this.when = el("span", { className: "soft" }), this.button));
    [this.more, this.moreline] = fold("more", "Numbers", this.numbers = el("dl"));
    this.root = el("div", { className: "m2e new" }, el("style", { textContent: STYLE }), this.which, this.none, this.assumed, this.refs, this.hint, this.whatif, el("div", { className: "top" }, this.time, this.unit), this.range, this.all, this.bar, this.parts, this.why, this.fit, this.note, this.last,
      this.each, this.sweep, this.faster, this.sectionClip = el("section", {}, this.clip), this.sectionPC = el("section", {}, this.pc), this.sectionMore = el("section", {}, this.more));
    this.which.hidden = this.whatif.hidden = this.hint.hidden = this.fit.hidden = this.faster.hidden = this.last.hidden = this.sweep.hidden = this.each.hidden = true;
  }

  #row(part, key, label, unit, kind, tip) {
    const from = el("span", { className: "soft" });
    const send = (name, e) => { const text = e.value.trim(); this.on.change(part, name, text === "" ? null : name === "bits" || name === "card" || isNaN(text.replace(",", ".")) ? text : Number(text.replace(",", "."))); };
    const field = (name, aria) => {
      const e = Array.isArray(kind) ? el("select", {}, ...kind.map(v => el("option", { value: v, textContent: v }))) : el("input", { type: "text", inputMode: name === "bits" ? "text" : "decimal", autocomplete: "off", spellcheck: false });
      e.setAttribute("aria-label", aria);
      e.title = Array.isArray(kind) ? tip : `${tip} Leave empty to go back.`;
      e.addEventListener("change", () => send(name, e));
      e.addEventListener("keydown", event => { event.stopPropagation(); if (event.key === "Enter") e.blur(); });
      this.fields[name] = { e, from };
      return e;
    };
    const inside = key === "size" ? [field("width", "Width"), "×", field("height", "Height"), el("span")] : [field(key, label), el("span", { textContent: unit })];
    const row = el("div", { className: "row" }, el("span", { textContent: label, title: tip }), el("div", { className: "in" }, ...inside), from);
    for (const name of key === "size" ? ["width", "height"] : [key]) this.fields[name].row = row;
    return row;
  }

  #set(name, value, from, typed) {
    const { e, from: note, row } = this.fields[name];
    if (document.activeElement !== e) {
      if (e.tagName === "SELECT" && value != null && ![...e.options].some(o => o.value === String(value))) e.append(el("option", { value, textContent: value }));
      e.value = value ?? "";
    }
    note.textContent = from ?? "";
    row.classList.toggle("typed", !!typed);
  }

  /** The one-line summary of a closed part. */
  #lines() {
    if (!this.a) return;
    const v = k => this.a.clip?.[k]?.value, pc = (this.a.tried ?? this.a.now).pc ?? {}, p = k => pc[k]?.value;
    this.clipline.textContent = this.clip.open ? "" : `${v("width")} × ${v("height")}, ${v("seconds")} s, ${v("steps")} steps, ${[...(this.a.also ?? []).map(x => x.split(",")[0]), ""].join(", ")}${v("bits")} bits${this.a.clip?.bits?.fixed ? " (set by the file)" : ""}, ${v("clips") > 1 ? `${v("clips")} clips at once` : "one clip"}`;
    this.pcline.textContent = this.pc.open ? "" : [p("card") ?? "no RTX card", p("ram_free_gb") != null && `${round(p("ram_free_gb"), 0)} GB of RAM free`, p("ssd_gb_s") != null && `SSD ${round(p("ssd_gb_s"))} GB/s`].filter(Boolean).join(", ");
    const s = (this.a.tried ?? this.a.now).step?.s;
    this.moreline.textContent = this.more.open || s == null ? "" : `${round(s)} s per step`;
  }

  /** a: the answer of the server. { samplers, sampler, note, clip: {key: {value, from}}, also, now: estimate, tried: estimate or null, tries: [text], cards, busy } */
  draw(a, state = {}) {
    this.a = a;
    this.root.classList.remove("new");                               // until the first answer, the node says nothing
    const r = a.tried ?? a.now, asked = { clip: state.clip ?? {}, pc: state.pc ?? {} };
    const samplers = a.samplers ?? [], choice = samplers.length > 1;
    this.which.hidden = !samplers.length;
    this.none.hidden = !!samplers.length || !!r.wrong;
    this.assumed.hidden = !a.latent || !samplers.length || !!r.wrong;
    if (!this.assumed.hidden) {
      const { width, height, seconds } = a.clip;
      this.assumed.textContent = `${a.latent === "none" ? "No latent is connected" : "The size of the latent is known only during the run"}: this is the time for ${round(seconds.value)} s at ${width.value} × ${height.value}.`;
    }
    this.refs.textContent = a.references ?? "";
    this.refs.hidden = !a.references || !!r.wrong;
    this.name.hidden = choice;
    this.picker.hidden = this.show.hidden = !choice;
    if (choice) { this.picker.replaceChildren(...samplers.map(s => el("option", { value: s.id, textContent: `${s.name} (#${s.id})` }))); this.picker.value = a.sampler; }
    else if (samplers.length) { this.name.value = samplers[0].id; this.name.textContent = samplers[0].name; }
    this.note.textContent = a.note ?? "";
    this.note.hidden = !a.note;
    this.whatif.hidden = !a.tries?.length;
    this.iftext.textContent = a.tries?.length ? `What if: ${a.tries.join(", ")}` : "";
    this.use.hidden = !a.set?.length;
    this.use.disabled = !a.sampler;

    const fits = r.fits !== false, clips = a.clip?.clips?.value ?? 1;
    const several = a.generations ?? [], n = several.length && fits ? r.total_s / r.per_clip_s : 1;       // low_s and high_s are per clip
    const rough = r.exact === false, about = s => rough ? coarse(s) : time(s, true);
    this.time.textContent = fits ? rough ? between(r.low_s * n, r.high_s * n) : time(several.length ? r.total_s : r.per_clip_s, true) : r.wrong ? "No estimate" : r.try ? "May not fit" : "Not on this PC";
    this.unit.textContent = !fits ? "" : several.length ? `for all ${several.length} generations` : rough ? "per clip" : `per clip${a.tried && a.now?.fits !== false ? `, instead of ${time(a.now.per_clip_s, true)}` : ""}`;
    this.range.textContent = fits && !rough && r.low_s != null ? `Between ${time(r.low_s, true)} and ${time(r.high_s, true)}.` : "";
    this.all.textContent = `All ${clips} clips: ${about(r.total_s)}`;
    this.all.hidden = !fits || clips < 2 || several.length > 0;
    this.range.hidden = !this.range.textContent;
    this.bar.hidden = this.parts.hidden = !fits;
    const after = fits ? r.parts.reduce((s, p) => s + (p.key === "decode" || p.key === "save" ? p.s : 0), 0) : 0;
    const parts = fits ? [...r.parts.filter(p => p.key !== "decode" && p.key !== "save"), { key: "decode", s: after }].filter(p => p.s >= .5) : [];
    this.bar.replaceChildren(...parts.map(p => { const i = el("i", { className: p.key, title: `${p.label ?? PARTS[p.key] ?? p.name}: ${time(p.s)}` }); i.style.flex = `${p.s} 1 0`; return i; }));
    this.parts.replaceChildren(...parts.map(p => el("li", {}, el("i", { className: p.key }), `${p.label ?? PARTS[p.key] ?? p.name} `, el("span", { className: "soft", textContent: rough ? coarse(p.s) : time(p.s) }))));
    this.why.textContent = fits ? r.sentence ?? "" : r.why;
    this.fit.hidden = fits || !r.largest;
    if (!this.fit.hidden) { this.fit.textContent = `Try ${said(r.largest.clip)}`; this.fit.onclick = () => this.on.change("clip", null, r.largest.clip); }
    const l = a.now?.learned;
    this.last.hidden = !l?.last_measured_s;
    this.last.textContent = this.last.hidden ? "" : `The steps of your last clip: estimated ${time(l.last_estimated_s, true)}, took ${time(l.last_measured_s)}.`;

    this.each.hidden = !several.length;
    this.each.replaceChildren(el("div", { className: "head" }, el("h4", { textContent: "Generations" }), el("span", { className: "soft right", style: "padding: 0", textContent: "steps done after" })), el("table", {}, ...several.map((g, i) => {
      const at = r.generations?.[i];
      return el("tr", {}, el("td", {}, el("button", { className: "name", title: "Show this node", textContent: `${i + 1}. ${g.name}`, onclick: () => this.on.point(g.id) }), el("div", { className: "soft", textContent: `${g.width} × ${g.height}, ${round(g.seconds)} s, ${g.steps} steps, ${g.bits} bits` })),
        el("td", { textContent: !at ? "" : at.fits === false ? "may be too large" : at.done_s == null ? "" : about(at.done_s) }));
    })));

    const sweep = several.length ? [] : r.sweep ?? [];
    this.sweep.hidden = !sweep.length;
    this.sweep.replaceChildren(el("div", { className: "head" }, el("h4", { textContent: "Clips at once" }), el("span", { className: "soft right", style: "padding: 0", textContent: "time per clip" })), el("div", { className: "all" }, ...sweep.map(x => {
      const on = x.clips === clips, tried = on && "clips" in asked.clip;
      return el("button", { "aria-pressed": on, disabled: !x.fits, title: !x.fits ? "Too much for the memory of this card." : `${x.clips === 1 ? "One clip" : `All ${x.clips} clips`}: ${about(x.total_s)}${on ? "" : ". Try it here, the workflow stays as it is."}`,
        onclick: () => tried ? this.on.change("clip", "clips", null) : on || this.on.change("clip", "clips", x.clips) },
        `${x.clips}`, el("b", { textContent: x.fits ? about(x.per_clip_s) : "–" }), el("small", { textContent: !x.fits ? "does not fit" : x.clips === r.best_clips ? "best" : "" }));
    })), ...(r.best_clips === 1 ? [el("p", { className: "soft", style: "margin-top: 4px", textContent: "On this PC, several at once save little." })] : []));

    const faster = a.now?.fits !== false ? a.now?.faster ?? [] : [];
    this.faster.hidden = !faster.length;
    this.faster.replaceChildren(el("div", { className: "head" }, el("h4", { textContent: "Faster with" }), el("span", { className: "soft right", textContent: "per clip" })), ...faster.map(f => {
      const [part, change] = Object.entries(f.change)[0], on = Object.entries(change).every(([k, v]) => asked[part][k] === v);
      return el("button", { "aria-pressed": on, title: on ? "Undo" : "Try it here. The workflow stays as it is.", onclick: () => on ? this.on.back() : this.on.change(part, null, change) }, el("span", { textContent: f.text }), el("b", { textContent: about(f.per_clip_s) }));
    }));

    const size = "width" in asked.clip || "height" in asked.clip;
    for (const [name, c] of Object.entries(a.clip ?? {})) if (this.fields[name]) {
      const typed = !c.fixed && (name === "width" || name === "height" ? size : name in asked.clip);
      this.fields[name].e.disabled = !!c.fixed;
      this.#set(name, c.value, typed ? "typed" : c.from, typed);
    }
    this.also.textContent = a.also?.length ? `Also counted: ${a.also.join(", ")}.` : "";
    this.also.hidden = !a.also?.length;

    const pc = r.pc ?? {}, cards = this.fields.card.e;
    if (a.cards && cards.options.length < a.cards.length) cards.replaceChildren(...a.cards.map(c => el("option", { value: c, textContent: c })));
    for (const [name] of PC) {
      const x = pc[name]?.value, typed = name in asked.pc;
      this.#set(name, x == null ? "" : name === "card" ? x : round(x), typed ? (name !== "card" ? "typed" : pc[name]?.calculated ? "calculated" : "chosen") : x == null ? name === "card" ? "none found" : "" : FROM[pc[name]?.from] ?? pc[name]?.from, typed);
    }
    if (r.pc && pc.card?.value == null && !r.wrong && !this.opened) this.opened = this.pc.open = true;      // the sentence asks to choose a card
    this.when.textContent = pc.measured_at ? `Measured on ${pc.measured_at}` : "Not measured yet";
    const newCard = pc.card?.calculated && !["measured", "learned"].includes(pc.card_speed?.from) && !("card" in asked.pc), newDisk = pc.ssd_gb_s?.from === "guessed";
    const wide = fits && rough && r.high_s > 2 * r.low_s;             // more than two to one: say why
    const because = pc.card?.calculated && !["measured", "learned"].includes(pc.card_speed?.from) ? "this card has not been measured yet" : several.length ? "different generations in one run have not been measured yet"
        : newDisk ? "the speed of your SSD is not known yet" : pc.card_speed?.from === "measured" ? "this PC has not made a clip yet" : "";
    this.hinttext.textContent = wide && because ? `The range is wide because ${because}.` : newCard ? "This card has not been measured yet, so this is a rough guess." : newDisk ? "How fast your SSD reads is not known yet." : (r.note ?? "").replace(/ Measure this PC.*$/, "");
    this.hint.hidden = !fits || !this.hinttext.textContent;
    this.first.hidden = !newCard && !newDisk;
    for (const button of [this.button, this.first]) { button.disabled = !!a.busy; button.textContent = a.busy === "measuring" ? "Measuring, about 10 s" : "Measure this PC"; }

    this.sectionClip.hidden = several.length > 0 || !a.clip?.width;
    this.sectionPC.hidden = !a.cards;
    const numbers = this.#numbers(r);
    this.sectionMore.hidden = !numbers.length || !fits;
    this.numbers.replaceChildren(...numbers.flatMap(([k, x]) => [el("dt", { textContent: k }), el("dd", { textContent: x })]));
    this.#lines();
    this.on.grown?.();
  }

  #numbers(r) {
    const s = r.step ?? {}, p = r.plan ?? {}, have = (x, f) => x == null ? null : f(x);
    return [["Per step", have(s.s, x => `${round(x)} s`)],
      ["Reading from the SSD, per step", have(s.read_s, x => `${round(x)} s${s.read_gb != null ? `, ${round(s.read_gb, 0)} GB` : ""}`)],
      ["Computing on the card, per step", have(s.card_s, x => `${round(x)} s`)],
      ["Tokens", have(p.tokens, x => x.toLocaleString("en"))],
      ["Bits per weight, by step", have(p.bits, b => b.length > 2 && b.slice(1).every(x => x === b[1]) ? `${round(b[0], 2)}, then ${round(b[1], 2)}` : b.map(x => round(x, 2)).join(" "))],
      ["Experts kept in RAM", have(p.kept_in_ram_gb, x => `${round(x)} GB`)],
      ["Layers that wait in RAM", have(p.layers_in_ram, x => `${x} of 40`)],
      ["Layers read from the SSD, per step", have(p.layers_from_ssd || null, x => `${x} of 40`)],
      ["Computed in pieces of", have(p.piece || null, x => `${x.toLocaleString("en")} tokens`)],
      ["Tokens that wait in RAM", have(p.waiting || null, x => x.toLocaleString("en"))],
      ["Card memory used", have(p.card_gb, x => `${round(x)} GB`)],
      ["RAM used", have(p.ram_gb, x => `${round(x)} GB`)],
      ["PCIe", have(r.pc?.pcie_gb_s?.value, x => `${round(x)} GB/s, ${FROM[r.pc.pcie_gb_s.from] ?? r.pc.pcie_gb_s.from}`)]].filter(([, x]) => x != null);
  }
}
