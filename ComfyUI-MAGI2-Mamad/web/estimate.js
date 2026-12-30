// The node 'MAGI-2 Home Time Estimate' in ComfyUI's page: reads the workflow, asks the server, and lets panel.js draw the answer.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { Panel } from "./panel.js";

const TYPE = "MAGI2HomeTimeEstimate", MUTED = 2, BYPASSED = 4, WIDTH = 400;
const UNUSED = ["seed", "noise_seed", "control_after_generate", "what_if"];         // they change often and never the time
const views = new Map();                                             // node -> its view
let encoded = null;                                                  // stands for the prompt of the last finished run, which ComfyUI doesn't encode again

// ---- the workflow as the server reads it: { id: { class_type, title, inputs } }. Nodes inside a subgraph have the id "12:5".

const inside = node => node.subgraph?.nodes ? node.subgraph : null;
const idOf = nodes => nodes.map(n => n.id).join(":");
const linkIn = (graph, id) => id == null ? null : graph?.links?.get?.(id) ?? graph?.links?.[id] ?? null;
const all = links => links?.values ? [...links.values()] : Object.values(links ?? {});
const linkOf = (node, slot) => node.getInputLink && !inside(node) ? node.getInputLink(slot) : all(node.graph?.links).find(l => String(l.target_id) === String(node.id) && l.target_slot === slot) ?? null;

/** Whether a wire fits: a type can be a list, "MAGI2_REFERENCES,MAGI2_REF_SPEC". */
const share = (a, b) => a != null && b != null && (a === "*" || b === "*" || String(a).split(",").some(t => String(b).split(",").includes(t)));

/** Where the value of an input comes from: { id, slot } of a node that runs, { widget, node } of a value written on the page, or null. up: the subgraph nodes around this one. */
function origin(node, slot, up, depth = 0) {
  const link = depth < 50 && linkOf(node, slot);
  return link ? follow(node.graph, link, up, depth + 1) : null;
}

function follow(graph, link, up, depth) {
  if (String(link.origin_id) === "-10") {                            // the input side of a subgraph: go on outside
    const host = up.at(-1), name = graph.inputs?.[link.origin_slot]?.name, slot = host?.inputs?.findIndex(i => i.name === name) ?? -1;
    if (slot < 0) return null;
    const widget = host.widgets?.find(w => w.name === (host.inputs[slot].widget?.name ?? name));
    return origin(host, slot, up.slice(0, -1), depth) ?? (widget ? { widget, node: host } : null);
  }
  const from = graph.getNodeById(link.origin_id);
  if (!from || from.mode === MUTED) return null;
  if (from.mode === BYPASSED) {                                      // the first input that takes this type passes through, as in ComfyUI: the one in the same place first
    const type = from.outputs?.[link.origin_slot]?.type, slots = [link.origin_slot, ...(from.inputs ?? []).keys()], is = i => from.inputs?.[i]?.type;
    const slot = share(is(link.origin_slot), type) ? link.origin_slot : slots.find(i => is(i) === type) ?? slots.find(i => share(is(i), type));
    return slot == null ? null : origin(from, slot, up, depth);
  }
  if (inside(from)) {
    const inner = linkIn(from.subgraph, from.subgraph.outputs?.[link.origin_slot]?.linkIds?.[0]);
    return inner ? follow(from.subgraph, inner, [...up, from], depth + 1) : null;
  }
  if (from.type === "PrimitiveNode") return from.widgets?.[0] ? { widget: from.widgets[0], node: from } : null;
  if (from.isVirtualNode) {                                          // Reroute, Get and Set
    const next = from.resolveVirtualOutput?.(link.origin_slot);
    if (next?.node) return { id: idOf([...up, next.node]), slot: next.slot };
    const other = from.getInputLink?.(link.origin_slot) ?? linkOf(from, 0);
    return other ? follow(from.graph, other, up, depth + 1) : null;
  }
  return { id: idOf([...up, from]), slot: link.origin_slot };
}

/** Of a very long text only a number goes along that changes with it. */
const mark = text => "#long:" + [...text].reduce((h, c) => (Math.imul(h, 31) + c.codePointAt(0)) | 0, 7);

/** places: "id|input" -> { widget, node }, to write a value back. */
function read(graph, up = [], out = {}, places = new Map()) {
  for (const node of graph?.nodes ?? []) {
    if (node.mode === MUTED || node.mode === BYPASSED) continue;
    if (inside(node)) { read(node.subgraph, [...up, node], out, places); continue; }
    if (node.isVirtualNode) continue;
    const id = idOf([...up, node]), inputs = {};
    const put = (name, place) => {
      const v = place.widget.value;
      if (!UNUSED.includes(name) && ["number", "boolean", "string"].includes(typeof v)) { inputs[name] = v.length > 20000 ? mark(v) : v; places.set(`${id}|${name}`, place); }
    };
    for (const widget of node.widgets ?? []) if (widget.name && widget.type !== "button") put(widget.name, { widget, node });
    (node.inputs ?? []).forEach((input, slot) => {
      if (!linkOf(node, slot)) return;
      const from = origin(node, slot, up);
      if (from?.widget) put(input.name, from);
      else if (from) inputs[input.name] = [from.id, from.slot];
    });
    out[id] = { class_type: node.comfyClass ?? node.type, title: node.title, inputs };
  }
  return { graph: out, places };
}

function write({ widget, node }, value) {
  if (widget.setValue) widget.setValue(value, { node, canvas: app.canvas });
  else { widget.value = value; widget.callback?.(value, app.canvas, node); }
}

const workflow = () => app.rootGraph ?? app.graph;

async function call(what, body, wait) {
  try {
    return await (await api.fetchApi(`/magi2_home/${what}`, { method: "POST", headers: { "Content-Type": "application/json" }, body, signal: AbortSignal.timeout(wait) })).json();
  } catch {
    return { error: "ComfyUI does not answer." };
  }
}

// ---- one node

class View {
  constructor(node) {
    this.node = node;
    this.state = {};                                                 // { sampler, clip: {typed}, pc: {typed}, open: [parts] }, saved with the workflow
    this.asked = 0;
    this.panel = new Panel({
      change: (part, key, value) => {
        const values = Object.entries({ ...this.state[part], ...(key === null ? value : { [key]: value }) });
        this.put({ [part]: Object.fromEntries(values.filter(([, v]) => v != null && v !== "")) });
      },
      back: () => this.put({ clip: {}, pc: {} }),
      pick: id => this.put({ sampler: id }),
      open: (part, open) => {
        const parts = new Set(this.state.open);
        parts[open ? "add" : "delete"](part);
        this.state = { ...this.state, open: [...parts] };
      },
      point: id => this.point(id),
      apply: () => this.apply(),
      measure: () => this.measure(),
      grown: () => this.fit(),
    });
    this.box = document.createElement("div");
    this.box.append(this.panel.root);
    for (const name of ["pointerdown", "mousedown", "dblclick"]) this.box.addEventListener(name, e => { if (e.target.closest("input, select, button, summary")) e.stopPropagation(); });
  }

  /** What is saved, without what is empty. */
  get value() {
    return Object.fromEntries(Object.entries(this.state).filter(([, v]) => v != null && (typeof v !== "object" || Object.keys(v).length)));
  }

  set value(v) {
    this.state = v && typeof v === "object" ? { ...v } : {};
    const open = [...(this.state.open ?? [])];
    for (const part of ["clip", "pc", "more"]) this.panel[part].open = open.includes(part);
    this.last = null;
  }

  put(change) {
    this.state = { ...this.state, ...change };
    workflow()?.setDirtyCanvas?.(true, true);
    this.ask();
  }

  body() {
    return { graph: read(workflow()).graph, me: this.path, sampler: this.state.sampler, what_if: { clip: this.state.clip, pc: this.state.pc }, encoded, real: this.checked?.real };
  }

  /** The id of this node as the server knows it, with the subgraphs around it. */
  get path() {
    const find = (graph, up) => {
      for (const n of graph?.nodes ?? []) {
        if (n === this.node) return idOf([...up, n]);
        const deeper = inside(n) && find(n.subgraph, [...up, n]);
        if (deeper) return deeper;
      }
    };
    return find(workflow(), []);
  }

  /** During a run the node saw the real prompt and latent. */
  ran(news) {
    this.checked = news;
    this.ask();
  }

  /** Shows which sampler is meant: selects it, and brings it into view if it isn't. */
  point(id) {
    let graph = workflow(), node = null;
    for (const part of String(id).split(":")) {
      node = graph?.getNodeById?.(part) ?? graph?.nodes?.find(n => String(n.id) === part);
      if (!node || node.graph === app.canvas.graph) break;
      graph = inside(node);
    }
    if (!node) return;
    app.canvas.deselectAll?.();
    app.canvas.selectNode?.(node, false);
    const [x, y, w, h] = app.canvas.visible_area ?? [], [cx, cy] = [node.pos[0] + node.size[0] / 2, node.pos[1] + node.size[1] / 2];
    if (!(cx > x && cx < x + w && cy > y && cy < y + h)) app.canvas.centerOnNode?.(node);
    app.canvas.setDirty(true, true);
  }

  /** Asks if something changed since the last time, and every 20 seconds because free memory changes too. */
  async ask(anyway = true) {
    if (this.measuring) return;
    let body;
    try { body = JSON.stringify(this.body()); } catch (e) { body = this.last; console.warn("MAGI-2 Home Time Estimate cannot read the workflow:", e); if (!this.last) return; }
    const now = Date.now();
    if (!anyway && body === this.last && now - this.asked < 20000) return;
    if (this.waiting) { this.next = true; return; }                  // one question at a time; the newest comes after it
    [this.last, this.asked, this.waiting] = [body, now, true];
    const a = await call("estimate", body, 30000);
    this.waiting = false;
    if (!this.measuring) this.show(a);
    if (this.next) { this.next = false; this.ask(); }
  }

  show(a) {
    this.answer = a.error ? { now: { fits: false, wrong: true, why: `The estimate failed: ${a.error}`, pc: {} }, clip: {} } : a;
    this.answer.note = this.answer.checked || !this.checked?.real ? this.checked?.note : null;                     // the server drops what a run saw when the settings change
    this.panel.draw(this.answer, this.state);
  }

  async measure() {
    this.measuring = true;
    this.panel.draw({ ...this.answer, busy: "measuring" }, this.state);
    const result = await call("measure", JSON.stringify(this.body()), 600000);
    this.measuring = false;
    if (result.error) app.extensionManager?.toast?.add?.({ severity: "warn", summary: "MAGI-2 Home Time Estimate", detail: result.error, life: 8000 });
    this.ask();
  }

  /** Writes the tried settings into the workflow, as if the user had typed them there. */
  apply() {
    const graph = workflow(), { places } = read(graph), { set = [], missing = [] } = this.answer ?? {};
    graph.beforeChange?.();
    for (const { node, input, value } of set) if (places.has(`${node}|${input}`)) write(places.get(`${node}|${input}`), value);
    graph.afterChange?.();
    this.put({ clip: Object.fromEntries(Object.entries(this.state.clip ?? {}).filter(([k]) => missing.includes(k))) });
    const tracker = app.extensionManager?.workflow?.activeWorkflow?.changeTracker;
    tracker?.captureCanvasState ? tracker.captureCanvasState() : tracker?.checkState?.();
  }

  /** The node is as high as what it shows. */
  fit() {
    cancelAnimationFrame(this.frame);
    this.frame = requestAnimationFrame(() => {
      const node = this.node, high = this.panel.root.offsetHeight;
      if (!high || high === this.high || node.flags?.collapsed) return;
      this.high = high;
      node.setSize([node.size[0], node.computeSize()[1]]);
      node.setDirtyCanvas?.(true, true);
    });
  }
}

function look(anyway) {
  if (document.hidden || app.configuringGraph) return;
  for (const view of views.values()) if (view.node.graph) view.ask(anyway);
}

app.registerExtension({
  name: "MAGI2Home.TimeEstimate",

  /** The panel is a widget that only the page knows. It is saved with the workflow but not sent with a run: a what-if must never make ComfyUI run the sampler again. */
  nodeCreated(node) {
    if (node.comfyClass !== TYPE) return;
    const view = new View(node), high = () => (view.panel.root.offsetHeight || 330) + 8;
    node.addDOMWidget("what_if", "magi2_home_estimate", view.box, {
      getValue: () => view.value, setValue: v => { view.value = v; }, getMinHeight: high, getMaxHeight: high, hideOnZoom: false, margin: 4, serialize: false,
    });
    views.set(node, view);
    if (node.size[0] < WIDTH) node.setSize([WIDTH, node.size[1]]);
    const { onAdded, onRemoved } = node;                 // a node is removed and added again when it moves into a subgraph
    node.onAdded = function () { views.set(node, view); return onAdded?.apply(this, arguments); };
    node.onRemoved = function () { views.delete(node); return onRemoved?.apply(this, arguments); };
  },

  setup() {
    setInterval(look, 400, false);
    let text = null;
    api.addEventListener("execution_start", () => { text = views.values().next().value?.answer?.text ?? null; });
    api.addEventListener("executed", ({ detail }) => {
      const news = detail?.output?.magi2_estimate?.[0];
      if (news) for (const view of views.values()) if (view.path === String(detail.node)) view.ran(news);
    });
    api.addEventListener("execution_success", () => { encoded = text; });
    for (const name of ["execution_start", "execution_success", "execution_error", "execution_interrupted"]) api.addEventListener(name, () => setTimeout(look, 800, true));
  },
});
