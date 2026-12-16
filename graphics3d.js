// graphics3d.js - simple interactive 3D animations and games in the browser, rendered with WebGPU.
//
// A WebGPU implementation of the graphics3d API designed by Andrew Merrill
// (https://inside.catlin.edu/site/compsci/resources/python/graphics/PythonGraphics3D.html).
//
//   <script type="module">
//   import "./graphics3d.js";
//   await makeGraphicsWindow(800, 600);
//   function startWorld(world) {
//     world.earth = Sphere3D(3, 36, { colors: ["red", "blue"] });
//     world.angle = 0;
//   }
//   function updateWorld(world) { world.angle += 1; }
//   function drawWorld(world) { draw3D(world.earth, 0, 0, -10, 0, world.angle, 0); }
//   runGraphics(startWorld, updateWorld, drawWorld);
//   </script>
//
// Every function is exported from this module and, unless you set
// globalThis.GRAPHICS3D_NO_GLOBALS = true before importing, is also defined as a global.

import * as api from "./graphics3d.js";

export const version = "1.2-webgpu";

const SAMPLES = 4;            // MSAA sample count
const UFLOATS = 64;           // floats of uniform data per draw call (256 bytes)
const MAX_LIGHTS = 8;
const RAD = Math.PI / 180;

const SHADER = /* wgsl */ `
struct DrawU {
  vp: mat4x4f,
  model: mat4x4f,
  eye: vec4f,      // xyz = camera position, w = 1 if fog applies
  flags: vec4f,    // x = lit, y = textured, z = is line, w = selection id
  misc: vec4f,     // xy = viewport size in pixels, z = line width in pixels, w = near clip
  uvs: vec4f,      // xy = texture coordinate scale
  pad: mat4x4f,
}
struct FrameU {
  amb: vec4f,      // x = ambient, y = number of lights, z = fog mode, w = fog density
  fogColor: vec4f,
  lights: array<vec4f, 8>,   // xyz = position, w = intensity
}
@group(0) @binding(0) var<uniform> frame: FrameU;
@group(0) @binding(1) var<storage, read> draws: array<DrawU>;
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var smp: sampler;

struct VOut {
  @builtin(position) position: vec4f,
  @location(0) wpos: vec3f,
  @location(1) nrm: vec3f,
  @location(2) uv: vec2f,
  @location(3) col: vec4f,
  @location(4) depth: f32,
  @location(5) @interpolate(flat) index: u32,
}

@vertex fn vmain(@location(0) pos: vec3f, @location(1) nrm: vec3f, @location(2) uv: vec2f,
                 @location(3) col: vec4f, @builtin(instance_index) instance: u32) -> VOut {
  let u = draws[instance];
  let mvp = u.vp * u.model;
  var o: VOut;
  var clip: vec4f;
  if (u.flags.z > 0.5) {
    // a line segment drawn as a screen-space quad: pos = this end, nrm = the other end
    var a = mvp * vec4f(pos, 1.0);
    var b = mvp * vec4f(nrm, 1.0);
    let nearW = u.misc.w;
    if (a.w < nearW && b.w < nearW) {
      clip = vec4f(2.0, 2.0, 2.0, 1.0);
    } else {
      if (a.w < nearW) { a = mix(a, b, (nearW - a.w) / (b.w - a.w)); }
      else if (b.w < nearW) { b = mix(b, a, (nearW - b.w) / (a.w - b.w)); }
      let halfVP = u.misc.xy * 0.5;
      var d = (b.xy / b.w - a.xy / a.w) * halfVP;
      let len = length(d);
      if (len > 1e-6) { d = d / len; } else { d = vec2f(1.0, 0.0); }
      let perp = vec2f(-d.y, d.x);
      let side = uv.x * (1.0 - 2.0 * uv.y);
      clip = vec4f(a.xy + perp * side * u.misc.z * 0.5 / halfVP * a.w, a.zw);
    }
    o.wpos = pos;
    o.nrm = vec3f(0.0, 1.0, 0.0);
  } else {
    clip = mvp * vec4f(pos, 1.0);
    o.wpos = (u.model * vec4f(pos, 1.0)).xyz;
    o.nrm = mat3x3f(u.model[0].xyz, u.model[1].xyz, u.model[2].xyz) * nrm;
  }
  o.position = clip;
  o.uv = uv * u.uvs.xy;
  o.col = col;
  o.depth = clip.w;
  o.index = instance;
  return o;
}

@fragment fn fmain(in: VOut) -> @location(0) vec4f {
  let u = draws[in.index];
  let t = textureSample(tex, smp, in.uv);
  var c = vec4f(in.col.rgb * in.col.a, in.col.a);     // colors are blended premultiplied
  if (u.flags.y > 0.5) { c = t; }
  if (c.a < 0.004) { discard; }
  if (u.flags.x > 0.5) {
    var N = normalize(in.nrm);
    if (dot(N, u.eye.xyz - in.wpos) < 0.0) { N = -N; }     // two-sided lighting
    var light = frame.amb.x;
    let n = i32(frame.amb.y);
    for (var i = 0; i < n; i++) {
      let L = normalize(frame.lights[i].xyz - in.wpos);
      light += frame.lights[i].w * max(dot(N, L), 0.0);
    }
    c = vec4f(saturate(c.rgb * light), c.a);
  }
  if (frame.amb.z > 0.5 && u.eye.w > 0.5) {
    let x = frame.amb.w * in.depth;
    var visible = exp(-x);
    if (frame.amb.z > 1.5) { visible = exp(-x * x); }
    c = vec4f(mix(frame.fogColor.rgb * c.a, c.rgb, saturate(visible)), c.a);
  }
  return c;
}
`;

///////////////////////////////////////////////////////////////////////////
// global state

export class World {}

class Camera {
  constructor() { this.x = this.y = this.z = 0; this.heading = this.pitch = this.roll = 0; }
}

export class Viewport {
  constructor(label, x, y, width, height) {
    this.label = label; this.x = x; this.y = y; this.width = width; this.height = height;
    this.camera = new Camera();
    this._key = ""; this._state = null;
  }
}

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

const G = {
  device: null, canvas: null, context: null, width: 0, height: 0, scale: 1, pw: 0, ph: 0,
  fullscreen: false, running: false, world: null, frameRate: 60, actualFPS: 0, fpsInterval: 0,
  startTime: performance.now(), background: [0, 0, 0], fov: 45, near: 0.1, far: 1000,
  wire: false, lighting: false, ambient: 0.3, lights: [],
  fogMode: 0, fogDensity: 0.05, fogColor: [1, 1, 1],
  mainVP: new Viewport(null, 0, 0, 0, 0), viewports: new Map(),
  stack: [IDENTITY], cmds: [], udata: new Float32Array(256 * UFLOATS), ucount: 0, labels: [],
  frame: 0, last: null, textures: new Map(), selection: false,
  keys: new Map(), buttons: { 1: false, 2: false, 3: false }, mouse: [0, 0],
  listeners: new Map(), timers: [], music: null, deadZone: 0.05, axisNames: new Map(), padState: new Map(),
  defaultFont: null, defaultFontSize: 30, title: null, drawFunction: null, finish: null,
};
G.camVP = G.mainVP;
G.drawVP = G.mainVP;

function parseArgs(args, spec) {
  // positional arguments in the order of `spec`, optionally followed by an object of named arguments
  const names = Object.keys(spec);
  const out = { ...spec };
  let n = args.length;
  if (n > 0) {
    const last = args[n - 1];
    if (last && typeof last === "object" && Object.getPrototypeOf(last) === Object.prototype) {
      const keys = Object.keys(last);
      if (keys.every((k) => k in spec)) { Object.assign(out, last); n--; }
    }
  }
  for (let i = 0; i < n && i < names.length; i++) if (args[i] !== undefined) out[names[i]] = args[i];
  return out;
}

function fail(message) { throw new Error("graphics3d: " + message); }

function needDevice() {
  if (!G.device) fail("call  await makeGraphicsWindow(width, height)  before anything else");
  return G.device;
}

///////////////////////////////////////////////////////////////////////////
// colors

const COLOR_DATA = `aliceblue f0f8ff antiquewhite faebd7 aqua 00ffff aquamarine 7fffd4 azure f0ffff beige f5f5dc
bisque ffe4c4 black 000000 blanchedalmond ffebcd blue 0000ff blueviolet 8a2be2 brown a52a2a burlywood deb887
cadetblue 5f9ea0 chartreuse 7fff00 chocolate d2691e coral ff7f50 cornflowerblue 6495ed cornsilk fff8dc
crimson dc143c cyan 00ffff darkblue 00008b darkcyan 008b8b darkgoldenrod b8860b darkgray a9a9a9
darkgreen 006400 darkgrey a9a9a9 darkkhaki bdb76b darkmagenta 8b008b darkolivegreen 556b2f darkorange ff8c00
darkorchid 9932cc darkred 8b0000 darksalmon e9967a darkseagreen 8fbc8f darkslateblue 483d8b
darkslategray 2f4f4f darkslategrey 2f4f4f darkturquoise 00ced1 darkviolet 9400d3 deeppink ff1493
deepskyblue 00bfff dimgray 696969 dimgrey 696969 dodgerblue 1e90ff firebrick b22222 floralwhite fffaf0
forestgreen 228b22 fuchsia ff00ff gainsboro dcdcdc ghostwhite f8f8ff gold ffd700 goldenrod daa520
gray 808080 green 008000 greenyellow adff2f grey 808080 honeydew f0fff0 hotpink ff69b4 indianred cd5c5c
indigo 4b0082 ivory fffff0 khaki f0e68c lavender e6e6fa lavenderblush fff0f5 lawngreen 7cfc00
lemonchiffon fffacd lightblue add8e6 lightcoral f08080 lightcyan e0ffff lightgoldenrodyellow fafad2
lightgray d3d3d3 lightgreen 90ee90 lightgrey d3d3d3 lightpink ffb6c1 lightsalmon ffa07a
lightseagreen 20b2aa lightskyblue 87cefa lightslategray 778899 lightslategrey 778899
lightsteelblue b0c4de lightyellow ffffe0 lime 00ff00 limegreen 32cd32 linen faf0e6 magenta ff00ff
maroon 800000 mediumaquamarine 66cdaa mediumblue 0000cd mediumorchid ba55d3 mediumpurple 9370db
mediumseagreen 3cb371 mediumslateblue 7b68ee mediumspringgreen 00fa9a mediumturquoise 48d1cc
mediumvioletred c71585 midnightblue 191970 mintcream f5fffa mistyrose ffe4e1 moccasin ffe4b5
navajowhite ffdead navy 000080 oldlace fdf5e6 olive 808000 olivedrab 6b8e23 orange ffa500
orangered ff4500 orchid da70d6 palegoldenrod eee8aa palegreen 98fb98 paleturquoise afeeee
palevioletred db7093 papayawhip ffefd5 peachpuff ffdab9 peru cd853f pink ffc0cb plum dda0dd
powderblue b0e0e6 purple 800080 red ff0000 rosybrown bc8f8f royalblue 4169e1 saddlebrown 8b4513
salmon fa8072 sandybrown f4a460 seagreen 2e8b57 seashell fff5ee sienna a0522d silver c0c0c0
skyblue 87ceeb slateblue 6a5acd slategray 708090 slategrey 708090 snow fffafa springgreen 00ff7f
steelblue 4682b4 tan d2b48c teal 008080 thistle d8bfd8 tomato ff6347 turquoise 40e0d0 violet ee82ee
wheat f5deb3 white ffffff whitesmoke f5f5f5 yellow ffff00 yellowgreen 9acd32`;

const COLORS = new Map();
{
  const tokens = COLOR_DATA.split(/\s+/);
  for (let i = 0; i < tokens.length; i += 2) {
    const h = tokens[i + 1];
    COLORS.set(tokens[i], [0, 2, 4].map((k) => parseInt(h.slice(k, k + 2), 16) / 255));
  }
}
const COLOR_NAMES = [...COLORS.keys()].sort();
COLORS.set("clear", [0, 0, 0, 0]);

/** Converts a color name or an [r, g, b] array into an array of numbers from 0.0 to 1.0. */
export function lookupColor3D(color) {
  if (typeof color === "string") {
    const c = COLORS.get(color.toLowerCase().replace(/ /g, ""));
    if (!c) fail("unknown color name: " + JSON.stringify(color));
    return c;
  }
  return Array.from(color, Number);
}

function rgba(color) {
  const c = lookupColor3D(color);
  return [c[0], c[1], c[2], c.length > 3 ? c[3] : 1];
}

export function getColorsList() { return COLOR_NAMES.slice(); }

///////////////////////////////////////////////////////////////////////////
// keys (codes are KeyboardEvent.code strings)

const KEY_LIST = [
  ["ArrowUp", ["up", "up arrow"]], ["ArrowDown", ["down", "down arrow"]],
  ["ArrowRight", ["right", "right arrow"]], ["ArrowLeft", ["left", "left arrow"]],
  ["Backspace", ["backspace"]], ["Space", ["space", " "]], ["Enter", ["enter", "return"]], ["Tab", ["tab"]],
  ["Escape", ["escape", "esc"]],
  ["Backquote", ["`", "backquote", "grave", "grave accent"]], ["Minus", ["-", "minus", "dash", "hyphen"]],
  ["Equal", ["=", "equals"]], ["BracketLeft", ["[", "left bracket"]], ["BracketRight", ["]", "right bracket"]],
  ["Backslash", ["backslash", "\\"]], ["Semicolon", [";", "semicolon"]], ["Quote", ["quote", "'"]],
  ["Comma", [",", "comma"]], ["Period", [".", "period"]], ["Slash", ["/", "slash", "divide"]],
  ["Delete", ["delete"]], ["Insert", ["insert"]], ["Help", ["help"]], ["Home", ["home"]], ["End", ["end"]],
  ["PageUp", ["page up"]], ["PageDown", ["page down"]], ["NumLock", ["clear", "numlock"]],
  ["ShiftRight", ["right shift"]], ["ShiftLeft", ["left shift"]],
  ["ControlRight", ["right ctrl"]], ["ControlLeft", ["left ctrl"]],
  ["AltRight", ["right alt"]], ["AltLeft", ["left alt"]],
  ["MetaRight", ["right command", "right windows"]], ["MetaLeft", ["left command", "left windows"]],
  ["CapsLock", ["capslock"]], ["ScrollLock", ["scrollock"]], ["Pause", ["pause", "break"]],
  ["PrintScreen", ["print", "print screen", "prtsc", "sysrq"]], ["ContextMenu", ["menu"]],
  ["NumpadDecimal", ["keypad period"]], ["NumpadDivide", ["keypad divide"]],
  ["NumpadMultiply", ["keypad multiply"]], ["NumpadSubtract", ["keypad minus"]],
  ["NumpadAdd", ["keypad plus"]], ["NumpadEqual", ["keypad equals"]], ["NumpadEnter", ["keypad enter"]],
  // keys that browsers never report: they have names but are never pressed
  ["G3DMode", ["mode"]], ["Power", ["power"]], ["G3DEuro", ["euro"]],
];
for (const ch of "abcdefghijklmnopqrstuvwxyz") KEY_LIST.push(["Key" + ch.toUpperCase(), [ch]]);
for (const ch of "0123456789") { KEY_LIST.push(["Digit" + ch, [ch]]); KEY_LIST.push(["Numpad" + ch, ["keypad " + ch]]); }
for (let i = 1; i <= 15; i++) KEY_LIST.push(["F" + i, ["f" + i]]);

const KEY2NAME = new Map(KEY_LIST.map(([code, names]) => [code, names[0]]));
const NAME2KEY = new Map();
for (const [code, names] of KEY_LIST) for (const name of names) NAME2KEY.set(name, code);

export function getKeyCode(key) {
  if (key === null || key === undefined) return null;
  key = String(key);
  if (KEY2NAME.has(key)) return key;
  return NAME2KEY.get(key) ?? NAME2KEY.get(key.toLowerCase()) ?? null;
}

export function getKeyName(key) { return KEY2NAME.get(key) ?? null; }

function keyCodeOrFail(key) {
  const code = getKeyCode(key);
  if (code === null) fail("unknown key name: " + key);
  return code;
}

export function sameKeys(key1, key2) { return keyCodeOrFail(key1) === keyCodeOrFail(key2); }
export function isKeyPressed(key) { return G.keys.get(keyCodeOrFail(key)) === true; }
export function onKeyPress(listenerFunction, key) { G.listeners.set("keydown:" + keyCodeOrFail(key), listenerFunction); }
export function onAnyKeyPress(listenerFunction) { G.listeners.set("keydown", listenerFunction); }
export function onKeyRelease(listenerFunction, key) { G.listeners.set("keyup:" + keyCodeOrFail(key), listenerFunction); }
export function onAnyKeyRelease(listenerFunction) { G.listeners.set("keyup", listenerFunction); }

///////////////////////////////////////////////////////////////////////////
// mouse

export function onMousePress(listenerFunction) { G.listeners.set("mousedown", listenerFunction); }
export function onMouseRelease(listenerFunction) { G.listeners.set("mouseup", listenerFunction); }
export function onWheelForward(listenerFunction) { G.listeners.set("wheelforward", listenerFunction); }
export function onWheelBackward(listenerFunction) { G.listeners.set("wheelbackward", listenerFunction); }
export function onMouseMotion(listenerFunction) { G.listeners.set("mousemotion", listenerFunction); }
export function getMousePosition() { return [G.mouse[0], G.mouse[1]]; }
export function getMouseButton(button) { return G.buttons[button] === true; }
export function hideMouse() { if (G.canvas) G.canvas.style.cursor = "none"; }
export function showMouse() { if (G.canvas) G.canvas.style.cursor = ""; }

let warnedMoveMouse = false;
/** Browsers do not let a page move the mouse pointer, so this does nothing. See lockMouse(). */
export function moveMouse(x, y) {
  if (!warnedMoveMouse) {
    warnedMoveMouse = true;
    console.warn("graphics3d: browsers cannot move the mouse pointer; use lockMouse() for mouse-look instead");
  }
}

/** Captures the mouse (after a click) so onMouseMotion keeps reporting movement with no pointer or edges. */
export function lockMouse() { if (G.canvas && G.canvas.requestPointerLock) G.canvas.requestPointerLock(); }
export function unlockMouse() { if (document.exitPointerLock) document.exitPointerLock(); }

///////////////////////////////////////////////////////////////////////////
// window and event loop

function call(name, ...args) {
  const fn = G.listeners.get(name);
  if (fn) fn(G.world, ...args);
}

function keyEvent(code, down) {
  if (down) {
    if (G.keys.get(code)) return;
    G.keys.set(code, true);
    if (G.listeners.has("keydown:" + code)) G.listeners.get("keydown:" + code)(G.world);
    else call("keydown", code);
  } else {
    if (!G.keys.get(code)) return;
    G.keys.set(code, false);
    if (G.listeners.has("keyup:" + code)) G.listeners.get("keyup:" + code)(G.world);
    else call("keyup", code);
  }
}

function guard(fn) {
  // an error in a listener stops the animation instead of repeating every frame
  return (event) => {
    try { fn(event); } catch (error) { G.running = false; throw error; }
  };
}

function mousePoint(event) {
  const rect = G.canvas.getBoundingClientRect();
  const x = Math.floor((event.clientX - rect.left) * G.width / (rect.width || 1));
  const y = Math.floor((event.clientY - rect.top) * G.height / (rect.height || 1));
  return [x, y];
}

const SCROLL_KEYS = new Set(["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Space", "Tab", "PageUp", "PageDown", "Home", "End"]);

function installListeners(canvas) {
  if (G.abort) G.abort.abort();
  G.abort = new AbortController();
  const signal = G.abort.signal;
  const typing = (e) => e.target instanceof HTMLElement && (e.target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName));
  window.addEventListener("keydown", guard((e) => {
    if (!G.running || typing(e) || e.metaKey) return;
    if (SCROLL_KEYS.has(e.code)) e.preventDefault();
    if (e.code === "Escape") { endGraphics(); return; }
    if (!e.repeat) keyEvent(e.code, true);
  }), { signal });
  window.addEventListener("keyup", guard((e) => { if (G.running) keyEvent(e.code, false); }), { signal });
  window.addEventListener("blur", guard(() => {
    for (const [code, down] of G.keys) if (down && G.running) keyEvent(code, false);
  }), { signal });
  canvas.addEventListener("mousedown", guard((e) => {
    const [x, y] = mousePoint(e);
    G.mouse = [x, y];
    const button = [1, 2, 3][e.button];
    if (!button || !G.running) return;
    G.buttons[button] = true;
    call("mousedown", x, y, button);
  }), { signal });
  window.addEventListener("mouseup", guard((e) => {
    const button = [1, 2, 3][e.button];
    if (!button || !G.buttons[button]) return;
    G.buttons[button] = false;
    if (G.running) call("mouseup", ...mousePoint(e), button);
  }), { signal });
  window.addEventListener("mousemove", guard((e) => {
    const [x, y] = mousePoint(e);
    const inside = x >= 0 && y >= 0 && x < G.width && y < G.height;
    const locked = document.pointerLockElement === canvas;
    const dragging = G.buttons[1] || G.buttons[2] || G.buttons[3];
    if (!(inside || locked || dragging)) return;
    if (!locked) G.mouse = [x, y];
    const dx = Math.round(e.movementX), dy = Math.round(e.movementY);
    if (G.running && (dx !== 0 || dy !== 0)) {
      call("mousemotion", G.mouse[0], G.mouse[1], dx, dy, G.buttons[1], G.buttons[2], G.buttons[3]);
    }
  }), { signal });
  canvas.addEventListener("wheel", guard((e) => {
    if (!G.running) return;
    e.preventDefault();
    const [x, y] = mousePoint(e);
    if (e.deltaY < 0) call("wheelforward", x, y);
    else if (e.deltaY > 0) call("wheelbackward", x, y);
  }), { signal, passive: false });
  canvas.addEventListener("contextmenu", (e) => e.preventDefault(), { signal });
  if (G.fullscreen) window.addEventListener("resize", () => resize(window.innerWidth, window.innerHeight), { signal });
}

function resize(width, height) {
  G.width = Math.max(1, Math.floor(width));
  G.height = Math.max(1, Math.floor(height));
  G.scale = window.devicePixelRatio || 1;
  const limit = G.device.limits.maxTextureDimension2D;
  G.pw = Math.min(limit, Math.max(1, Math.round(G.width * G.scale)));
  G.ph = Math.min(limit, Math.max(1, Math.round(G.height * G.scale)));
  G.canvas.width = G.pw;
  G.canvas.height = G.ph;
  G.canvas.style.width = G.width + "px";
  G.canvas.style.height = G.height + "px";
  G.mainVP.width = G.width;
  G.mainVP.height = G.height;
  for (const t of [G.colorMS, G.depthMS]) if (t) t.destroy();
  const target = (format) => G.device.createTexture({
    size: [G.pw, G.ph], sampleCount: SAMPLES, format, usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  G.colorMS = target(G.format);
  G.depthMS = target("depth32float");
  G.colorView = G.colorMS.createView();
  G.depthView = G.depthMS.createView();
}

/**
 * Creates the canvas that everything is drawn on. Call this first, with await.
 * Options: canvas (an existing <canvas> to use) and parent (the element to add a new canvas to).
 */
export async function makeGraphicsWindow(...args) {
  const a = parseArgs(args, { width: 800, height: 600, fullscreen: false, canvas: null, parent: null });
  if (!navigator.gpu) fail("this browser does not support WebGPU");
  if (!G.device) {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) fail("no WebGPU adapter is available on this computer");
    G.adapterInfo = adapter.info || {};
    G.device = await adapter.requestDevice();
    G.format = navigator.gpu.getPreferredCanvasFormat();
    initRenderer();
  }
  if (G.canvas && G.ownCanvas) G.canvas.remove();
  G.fullscreen = !!a.fullscreen;
  G.ownCanvas = !a.canvas;
  const canvas = a.canvas || document.createElement("canvas");
  if (G.ownCanvas) {
    canvas.style.display = "block";
    if (G.fullscreen) { canvas.style.position = "fixed"; canvas.style.left = "0"; canvas.style.top = "0"; }
    (a.parent || document.body).appendChild(canvas);
  }
  canvas.tabIndex = 0;
  canvas.style.outline = "none";
  G.canvas = canvas;
  G.context = canvas.getContext("webgpu");
  G.context.configure({ device: G.device, format: G.format, alphaMode: "opaque" });
  if (G.fullscreen) resize(window.innerWidth, window.innerHeight);
  else resize(a.width, a.height);
  installListeners(canvas);
  if (G.title !== null) document.title = G.title;
  canvas.focus({ preventScroll: true });
}

export const setGraphicsMode = makeGraphicsWindow;

function initRenderer() {
  const dev = G.device;
  const module = dev.createShaderModule({ code: SHADER });
  G.layout0 = dev.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
    ],
  });
  G.layout1 = dev.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: {} },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
    ],
  });
  const layout = dev.createPipelineLayout({ bindGroupLayouts: [G.layout0, G.layout1] });
  const pipeline = (topology, depth) => dev.createRenderPipeline({
    layout,
    vertex: {
      module, entryPoint: "vmain",
      buffers: [{
        arrayStride: 48,
        attributes: [
          { shaderLocation: 0, offset: 0, format: "float32x3" },
          { shaderLocation: 1, offset: 12, format: "float32x3" },
          { shaderLocation: 2, offset: 24, format: "float32x2" },
          { shaderLocation: 3, offset: 32, format: "float32x4" },
        ],
      }],
    },
    fragment: {
      module, entryPoint: "fmain",
      targets: [{
        format: G.format,
        blend: {            // premultiplied alpha
          color: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
          alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
        },
      }],
    },
    primitive: { topology, cullMode: "none" },
    depthStencil: { format: "depth32float", depthWriteEnabled: depth, depthCompare: depth ? "less" : "always" },
    multisample: { count: SAMPLES },
  });
  G.pipelines = [pipeline("triangle-list", true), pipeline("triangle-list", false), pipeline("line-list", true)];
  G.samplers = [
    dev.createSampler({ addressModeU: "repeat", addressModeV: "repeat", magFilter: "linear", minFilter: "linear", mipmapFilter: "linear", maxAnisotropy: 8 }),
    dev.createSampler({ addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge", magFilter: "linear", minFilter: "linear" }),
  ];
  G.frameBuffer = dev.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  G.drawBuffer = null;
  G.white = new Texture();
  const pixel = dev.createTexture({ size: [1, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  dev.queue.writeTexture({ texture: pixel }, new Uint8Array([255, 255, 255, 255]), {}, [1, 1]);
  G.white._set(pixel, 1, 1);
  const quad = [];
  for (const [x, y] of [[0, 0], [0, 1], [1, 1], [0, 0], [1, 1], [1, 0]]) quad.push(x, y, 0, 0, 0, 1, x, y, 1, 1, 1, 1);
  G.quadVB = vertexBuffer(new Float32Array(quad));
}

function finishRun() {
  G.running = false;
  if (G.raf) cancelAnimationFrame(G.raf);
  G.raf = 0;
  if (G.music) G.music.stop();
  if (document.pointerLockElement === G.canvas) unlockMouse();
  const done = G.finish;
  G.finish = null;
  if (done) done();
}

/**
 * Runs the animation until endGraphics is called or Esc is pressed.
 * The start function may be async. Returns a promise that resolves when the animation ends.
 */
export function runGraphics(startFunction, updateFunction, drawFunction) {
  if (!G.canvas) fail("you must call  await makeGraphicsWindow(...)  before runGraphics");
  if (G.running) finishRun();
  G.world = new World();
  G.startTime = performance.now();
  G.drawFunction = drawFunction;
  G.running = true;
  return new Promise((resolve, reject) => {
    G.finish = resolve;
    let fpsFrames = 0, fpsTime = performance.now(), reportTime = fpsTime, lastTick = -Infinity;
    const frame = (now) => {
      if (!G.running) { finishRun(); return; }
      G.raf = requestAnimationFrame(frame);
      const interval = 1000 / Math.max(G.frameRate, 1);
      if (now - lastTick < interval - 1.5) return;
      lastTick = now - lastTick > 2 * interval ? now : lastTick + interval;
      try {
        for (const timer of G.timers) {
          if (now >= timer.next) { timer.next = Math.max(timer.next + timer.interval, now); timer.fn(G.world); }
        }
        pollGameControllers();
        updateFunction(G.world);
        if (!G.running) { finishRun(); return; }
        render();
      } catch (error) {
        finishRun();
        reject(error);
        throw error;
      }
      fpsFrames++;
      if (now - fpsTime >= 500) { G.actualFPS = fpsFrames * 1000 / (now - fpsTime); fpsFrames = 0; fpsTime = now; }
      if (G.fpsInterval > 0 && now - reportTime >= G.fpsInterval * 1000) {
        console.log("FPS: " + G.actualFPS.toFixed(1));
        reportTime = now;
      }
    };
    Promise.resolve().then(() => startFunction(G.world)).then(() => {
      if (G.running) G.raf = requestAnimationFrame(frame); else finishRun();
    }).catch((error) => { finishRun(); reject(error); });
  });
}

export function endGraphics() { G.running = false; }
export function getWorld() { return G.world; }

///////////////////////////////////////////////////////////////////////////
// time

export function onTimer(listenerFunction, interval) {
  G.timers.push({ fn: listenerFunction, interval, next: performance.now() + interval });
}
export function removeTimerListener(listenerFunction) { G.timers = G.timers.filter((t) => t.fn !== listenerFunction); }
export function removeAllTimerListeners() { G.timers = []; }
export function getElapsedTime() { return Math.floor(performance.now() - G.startTime); }
export function resetTime() { G.startTime = performance.now(); }
export function setFrameRate(frameRate) { G.frameRate = frameRate; }
export function displayFPS(interval) { G.fpsInterval = interval; }
export function getActualFrameRate() { return G.actualFPS; }

///////////////////////////////////////////////////////////////////////////
// window information and appearance

export function getWindowWidth() { return G.width; }
export function getWindowHeight() { return G.height; }
export function getViewportWidth() { return G.drawVP.width; }
export function getViewportHeight() { return G.drawVP.height; }
export function getScreenSize() { return G.canvas ? [G.width, G.height] : [screen.width, screen.height]; }
export function getAllScreenSizes() { return [[screen.width, screen.height]]; }
export function setBackground(background) { G.background = lookupColor3D(background).slice(0, 3); }
export function setWindowTitle(title) { G.title = String(title); document.title = G.title; }
export function getOpenGLVersion() {
  const info = G.adapterInfo || {};
  const name = [info.vendor, info.architecture, info.description].filter(Boolean).join(" ");
  return `WebGPU (${name || "unknown adapter"}) - graphics3d ${version}`;
}
export function setFieldOfView(fieldOfView) { G.fov = Number(fieldOfView); }
export function setClipRange(...args) {
  const a = parseArgs(args, { nearClip: null, farClip: null });
  if (a.nearClip !== null) G.near = Number(a.nearClip);
  if (a.farClip !== null) G.far = Number(a.farClip);
}
export function setProjection(...args) {
  const a = parseArgs(args, { fieldOfView: null, nearClip: null, farClip: null });
  if (a.fieldOfView !== null) G.fov = Number(a.fieldOfView);
  setClipRange(a.nearClip, a.farClip);
}
/** WebGPU draws wire frame lines one pixel wide, so the width is accepted but not used. */
export function setWireFrame(wireframe, width = 1) { G.wire = !!wireframe; }

///////////////////////////////////////////////////////////////////////////
// lighting and fog

export function addLight(...args) {
  const a = parseArgs(args, { x: 0, y: 0, z: 0, intensity: 1 });
  G.lighting = true;
  if (G.lights.length >= MAX_LIGHTS) fail(`at most ${MAX_LIGHTS} lights are supported`);
  G.lights.push([a.x, a.y, a.z, a.intensity]);
}
export function setAmbientLight(intensity = 0.3) { G.lighting = true; G.ambient = intensity; }
export function removeAllLights() { G.lights = []; }
export function enableLighting() { G.lighting = true; }
export function disableLighting() { G.lighting = false; }
export function makeFog(...args) {
  const a = parseArgs(args, { density: 0.05, color: [1, 1, 1], mode: 1 });
  if (a.mode !== 1 && a.mode !== 2) fail("the fog mode must be 1 or 2");
  G.fogDensity = a.density; G.fogColor = lookupColor3D(a.color).slice(0, 3); G.fogMode = a.mode;
}
export function removeFog() { G.fogMode = 0; }
export function getFogRange(visibility = 0.005) {
  if (G.fogMode === 0) return 1e100;
  if (G.fogMode === 1) return -Math.log(visibility) / G.fogDensity;
  return Math.sqrt(-Math.log(visibility)) / G.fogDensity;
}

///////////////////////////////////////////////////////////////////////////
// matrices (4x4, column-major arrays of 16 numbers)

function mul(a, b) {
  const out = new Array(16);
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4], b1 = b[c * 4 + 1], b2 = b[c * 4 + 2], b3 = b[c * 4 + 3];
    out[c * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

function translation(x, y, z) { return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1]; }

function rotation(angle, x, y, z) {
  const length = Math.hypot(x, y, z);
  if (length === 0) return IDENTITY;
  x /= length; y /= length; z /= length;
  const c = Math.cos(angle * RAD), s = Math.sin(angle * RAD), t = 1 - c;
  return [t * x * x + c, t * x * y + s * z, t * x * z - s * y, 0,
          t * x * y - s * z, t * y * y + c, t * y * z + s * x, 0,
          t * x * z + s * y, t * y * z - s * x, t * z * z + c, 0,
          0, 0, 0, 1];
}

function invert(m) {
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3], a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11], a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!det) return null;
  det = 1 / det;
  return [
    (a11 * b11 - a12 * b10 + a13 * b09) * det, (a02 * b10 - a01 * b11 - a03 * b09) * det,
    (a31 * b05 - a32 * b04 + a33 * b03) * det, (a22 * b04 - a21 * b05 - a23 * b03) * det,
    (a12 * b08 - a10 * b11 - a13 * b07) * det, (a00 * b11 - a02 * b08 + a03 * b07) * det,
    (a32 * b02 - a30 * b05 - a33 * b01) * det, (a20 * b05 - a22 * b02 + a23 * b01) * det,
    (a10 * b10 - a11 * b08 + a13 * b06) * det, (a01 * b08 - a00 * b10 - a03 * b06) * det,
    (a30 * b04 - a31 * b02 + a33 * b00) * det, (a21 * b02 - a20 * b04 - a23 * b00) * det,
    (a11 * b07 - a10 * b09 - a12 * b06) * det, (a00 * b09 - a01 * b07 + a02 * b06) * det,
    (a31 * b01 - a30 * b03 - a32 * b00) * det, (a20 * b03 - a21 * b01 + a22 * b00) * det,
  ];
}

function viewState(vp) {
  // the view-projection matrix of a viewport, cached until its camera or the projection changes
  const cam = vp.camera;
  const key = [cam.x, cam.y, cam.z, cam.heading, cam.pitch, cam.roll, G.fov, G.near, G.far, vp.x, vp.y, vp.width, vp.height, G.scale].join();
  if (vp._key === key) return vp._state;
  const view = mul(mul(mul(rotation(-cam.roll, 0, 0, 1), rotation(-cam.pitch, 1, 0, 0)),
                       rotation(-cam.heading, 0, 1, 0)), translation(-cam.x, -cam.y, -cam.z));
  const f = 1 / Math.tan(G.fov * RAD / 2), near = G.near, far = G.far;
  const proj = [f / (vp.width / vp.height), 0, 0, 0, 0, f, 0, 0, 0, 0, far / (near - far), -1, 0, 0, near * far / (near - far), 0];
  const matrix = mul(proj, view);
  const s = G.scale;
  vp._key = key;
  vp._state = {
    matrix, inverse: null, eye: [cam.x, cam.y, cam.z], near, far,
    rect: [vp.x * s, vp.y * s, vp.width * s, vp.height * s], css: [vp.x, vp.y, vp.width, vp.height],
  };
  return vp._state;
}

///////////////////////////////////////////////////////////////////////////
// drawing and transformations

function uniformRow() {
  const i = G.ucount;
  if ((i + 1) * UFLOATS > G.udata.length) {
    const bigger = new Float32Array(G.udata.length * 2);
    bigger.set(G.udata);
    G.udata = bigger;
  }
  G.ucount = i + 1;
  return i;
}

function command(buffer, count, texture, index, view, kind, part) {
  // consecutive draws of the same thing become one instanced draw call
  const last = G.cmds[G.cmds.length - 1];
  if (last && last.buffer === buffer && last.texture === texture && last.kind === kind && last.view === view &&
      last.index + last.instances === index) {
    last.instances++;
    return;
  }
  G.cmds.push({ buffer, count, texture, index, view, kind, part, instances: 1 });
}

/** Draws a 3D model at (x, y, z), rotated by the given angles in degrees. */
export function draw3D(model, ...args) {
  if (!(model instanceof Shape3D)) fail("draw3D needs a 3D model, but was given " + model);
  if (!G.canvas) return;
  const a = parseArgs(args, { x: 0, y: 0, z: 0, anglex: 0, angley: 0, anglez: 0, scale: 1 });
  const s = a.scale;
  // the model matrix: translate * rotateY * rotateX * rotateZ * scale
  let m;
  if (a.anglex === 0 && a.angley === 0 && a.anglez === 0) {
    m = [s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, a.x, a.y, a.z, 1];
  } else {
    const ca = Math.cos(a.anglex * RAD), sa = Math.sin(a.anglex * RAD);
    const cb = Math.cos(a.angley * RAD), sb = Math.sin(a.angley * RAD);
    const cc = Math.cos(a.anglez * RAD), sc = Math.sin(a.anglez * RAD);
    m = [(cb * cc + sb * sa * sc) * s, ca * sc * s, (cb * sa * sc - sb * cc) * s, 0,
         (sb * sa * cc - cb * sc) * s, ca * cc * s, (sb * sc + cb * sa * cc) * s, 0,
         sb * ca * s, -sa * s, cb * ca * s, 0,
         a.x, a.y, a.z, 1];
  }
  if (G.stack.length > 1) m = mul(G.stack[G.stack.length - 1], m);
  const view = viewState(G.drawVP);
  let selectionID = 0;
  if (model._label !== null && model._label !== undefined) {
    G.labels.push(model._label);
    selectionID = G.labels.length;
  }
  for (const part of model._parts) {
    const i = uniformRow();
    const u = G.udata, o = i * UFLOATS;
    u.set(view.matrix, o);
    u.set(m, o + 16);
    u[o + 32] = view.eye[0]; u[o + 33] = view.eye[1]; u[o + 34] = view.eye[2]; u[o + 35] = 1;
    const texture = part.texture;
    const isLine = part.lineWidth !== null;
    u[o + 36] = G.lighting && !isLine ? 1 : 0;
    u[o + 37] = texture ? 1 : 0;
    u[o + 38] = isLine ? 1 : 0;
    u[o + 39] = selectionID;
    u[o + 40] = view.rect[2]; u[o + 41] = view.rect[3];
    u[o + 42] = isLine ? part.lineWidth * G.scale : 0;
    u[o + 43] = view.near;
    u[o + 44] = texture ? texture.tiles[0] : 1;
    u[o + 45] = texture ? texture.tiles[1] : 1;
    if (G.wire && !isLine) command(part.wireBuffer(), part.count * 2, texture, i, view, 2, part);
    else command(part.buffer, part.count, texture, i, view, 0, part);
  }
}

/** Draws a 2D canvas on the screen with its top-left corner at (x, y). */
export function draw2D(canvas, x, y) {
  if (!G.canvas) return;
  const vp = G.drawVP;
  x += vp.x; y += vp.y;
  const w = G.width, h = G.height;
  const i = uniformRow();
  const u = G.udata, o = i * UFLOATS;
  u.fill(0, o, o + 48);
  u[o] = 2 * canvas.width / w; u[o + 5] = -2 * canvas.height / h; u[o + 10] = 1;
  u[o + 12] = 2 * x / w - 1; u[o + 13] = 1 - 2 * y / h; u[o + 15] = 1;
  u.set(IDENTITY, o + 16);
  u[o + 37] = 1;
  u[o + 40] = G.pw; u[o + 41] = G.ph; u[o + 43] = G.near;
  u[o + 44] = 1; u[o + 45] = 1;
  command(G.quadVB, 6, canvas._texture(), i, G.fullView, 1, null);
}

export function rotateXAxis(angle) { G.stack.push(mul(G.stack[G.stack.length - 1], rotation(angle, 1, 0, 0))); }
export function rotateYAxis(angle) { G.stack.push(mul(G.stack[G.stack.length - 1], rotation(angle, 0, 1, 0))); }
export function rotateZAxis(angle) { G.stack.push(mul(G.stack[G.stack.length - 1], rotation(angle, 0, 0, 1))); }
export function rotateAroundVector(angle, x, y, z) { G.stack.push(mul(G.stack[G.stack.length - 1], rotation(angle, x, y, z))); }
export function translateAxes(...args) {
  const a = parseArgs(args, { x: 0, y: 0, z: 0 });
  G.stack.push(mul(G.stack[G.stack.length - 1], translation(a.x, a.y, a.z)));
}
export function endTransformation() { if (G.stack.length > 1) G.stack.pop(); }

function encode(cmds) {
  const dev = G.device;
  const encoder = dev.createCommandEncoder();
  const pass = encoder.beginRenderPass({
    colorAttachments: [{
      view: G.colorView, resolveTarget: G.context.getCurrentTexture().createView(),
      clearValue: { r: G.background[0], g: G.background[1], b: G.background[2], a: 1 },
      loadOp: "clear", storeOp: "discard",
    }],
    depthStencilAttachment: { view: G.depthView, depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "discard" },
  });
  pass.setBindGroup(0, G.bindGroup0);
  let lastView = null, lastKind = -1, lastBuffer = null, lastTexture = null;
  for (const cmd of cmds) {
    if (cmd.view !== lastView) {
      const r = cmd.view.rect;
      const x = Math.max(0, Math.min(r[0], G.pw - 1)), y = Math.max(0, Math.min(r[1], G.ph - 1));
      pass.setViewport(x, y, Math.max(1, Math.min(r[2], G.pw - x)), Math.max(1, Math.min(r[3], G.ph - y)), 0, 1);
      lastView = cmd.view;
    }
    if (cmd.kind !== lastKind) {
      pass.setPipeline(G.pipelines[cmd.kind]);
      lastKind = cmd.kind;
      lastTexture = null;
    }
    if (cmd.buffer !== lastBuffer) { pass.setVertexBuffer(0, cmd.buffer); lastBuffer = cmd.buffer; }
    const texture = cmd.texture || G.white;
    if (texture !== lastTexture) {
      pass.setBindGroup(1, texture._bindGroup(cmd.kind === 1 ? 1 : 0));
      lastTexture = texture;
    }
    pass.draw(cmd.count, cmd.instances, 0, cmd.index);
  }
  pass.end();
  dev.queue.submit([encoder.finish()]);
}

function render() {
  G.frame++;
  G.cmds = []; G.ucount = 0; G.labels = [];
  G.stack = [IDENTITY];
  G.drawVP = G.mainVP;
  G.fullView = { rect: [0, 0, G.pw, G.ph], css: [0, 0, G.width, G.height] };
  G.drawFunction(G.world);
  G.stack = [IDENTITY];

  const dev = G.device;
  const n = Math.max(G.ucount, 1);
  if (!G.drawBuffer || G.drawBuffer.size < n * UFLOATS * 4) {
    if (G.drawBuffer) G.drawBuffer.destroy();
    G.drawBuffer = dev.createBuffer({ size: G.udata.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    G.bindGroup0 = dev.createBindGroup({
      layout: G.layout0,
      entries: [{ binding: 0, resource: { buffer: G.frameBuffer } }, { binding: 1, resource: { buffer: G.drawBuffer } }],
    });
  }
  dev.queue.writeBuffer(G.drawBuffer, 0, G.udata, 0, n * UFLOATS);
  const frameU = new Float32Array(40);
  frameU.set([G.ambient, G.lights.length, G.fogMode, G.fogDensity], 0);
  frameU.set(G.fogColor, 4);
  G.lights.forEach((light, i) => frameU.set(light, 8 + 4 * i));
  dev.queue.writeBuffer(G.frameBuffer, 0, frameU);
  encode(G.cmds);
  G.last = { cmds: G.cmds, labels: G.labels };
}

///////////////////////////////////////////////////////////////////////////
// feedback and selection

function castRay(x, y) {
  // finds what the last frame drew at a pixel by intersecting a ray with the models' triangles
  if (!G.last) return null;
  let best = null;
  const u = G.udata;
  for (const cmd of G.last.cmds) {
    if (cmd.kind === 1 || !cmd.part || cmd.part.lineWidth !== null) continue;
    const view = cmd.view, [vx, vy, vw, vh] = view.css;
    if (x < vx || y < vy || x >= vx + vw || y >= vy + vh) continue;
    if (!view.inverse) view.inverse = invert(view.matrix);
    const inv = view.inverse;
    if (!inv) continue;
    const nx = ((x + 0.5 - vx) / vw) * 2 - 1, ny = 1 - ((y + 0.5 - vy) / vh) * 2;
    const unproject = (z) => {
      const w = inv[3] * nx + inv[7] * ny + inv[11] * z + inv[15];
      return [(inv[0] * nx + inv[4] * ny + inv[8] * z + inv[12]) / w,
              (inv[1] * nx + inv[5] * ny + inv[9] * z + inv[13]) / w,
              (inv[2] * nx + inv[6] * ny + inv[10] * z + inv[14]) / w];
    };
    const p0 = unproject(0), p1 = unproject(1);          // on the near and far clip planes
    const dir = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    const part = cmd.part, pos = part.positions, [cx, cy, cz] = part.center, r2 = part.radius * part.radius;
    for (let k = 0; k < cmd.instances; k++) {
      const o = (cmd.index + k) * UFLOATS + 16;
      const mi = invert(u.subarray(o, o + 16));
      if (!mi) continue;
      // the ray in the model's own coordinates; t runs from 0 (near plane) to 1 (far plane)
      const ox = mi[0] * p0[0] + mi[4] * p0[1] + mi[8] * p0[2] + mi[12];
      const oy = mi[1] * p0[0] + mi[5] * p0[1] + mi[9] * p0[2] + mi[13];
      const oz = mi[2] * p0[0] + mi[6] * p0[1] + mi[10] * p0[2] + mi[14];
      const dx = mi[0] * dir[0] + mi[4] * dir[1] + mi[8] * dir[2];
      const dy = mi[1] * dir[0] + mi[5] * dir[1] + mi[9] * dir[2];
      const dz = mi[2] * dir[0] + mi[6] * dir[1] + mi[10] * dir[2];
      const lx = cx - ox, ly = cy - oy, lz = cz - oz;
      const dd = dx * dx + dy * dy + dz * dz, ld = lx * dx + ly * dy + lz * dz;
      if (lx * lx + ly * ly + lz * lz - ld * ld / dd > r2) continue;       // misses the bounding sphere
      for (let i = 0; i < pos.length; i += 9) {
        const e1x = pos[i + 3] - pos[i], e1y = pos[i + 4] - pos[i + 1], e1z = pos[i + 5] - pos[i + 2];
        const e2x = pos[i + 6] - pos[i], e2y = pos[i + 7] - pos[i + 1], e2z = pos[i + 8] - pos[i + 2];
        const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x;
        const det = e1x * px + e1y * py + e1z * pz;
        if (det > -1e-12 && det < 1e-12) continue;
        const f = 1 / det, tx = ox - pos[i], ty = oy - pos[i + 1], tz = oz - pos[i + 2];
        const bu = (tx * px + ty * py + tz * pz) * f;
        if (bu < 0 || bu > 1) continue;
        const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x;
        const bv = (dx * qx + dy * qy + dz * qz) * f;
        if (bv < 0 || bu + bv > 1) continue;
        const t = (e2x * qx + e2y * qy + e2z * qz) * f;
        if (t < 0 || t > 1) continue;
        // depth along the view direction (the clip-space w of the hit point)
        const hx = p0[0] + dir[0] * t, hy = p0[1] + dir[1] * t, hz = p0[2] + dir[2] * t;
        const m = view.matrix;
        const depth = m[3] * hx + m[7] * hy + m[11] * hz + m[15];
        if (!best || depth < best.depth) best = { depth, id: Math.round(u[(cmd.index + k) * UFLOATS + 39]) };
      }
    }
  }
  return best;
}

/** Returns the selection label of the model drawn at a pixel, or null. */
export function getSelectedObject(x, y) {
  const hit = castRay(x, y);
  if (!hit || hit.id < 1 || hit.id > G.last.labels.length) return null;
  return G.last.labels[hit.id - 1];
}

/** Returns the distance from the camera to whatever was drawn at a pixel in the last frame. */
export function getPixelDistance(x, y) {
  const hit = castRay(x, y);
  return hit ? hit.depth : G.far;
}

export function enableSelection() { G.selection = true; }
export function disableSelection() { G.selection = false; }
export function setSelectionLabel(model, label) { model._label = label; }

let readCanvas = null;

/** Returns the [r, g, b] color (0 to 255) of a pixel in the last rendered frame. */
export function getPixelColor(x, y) {
  if (!G.last || x < 0 || y < 0 || x >= G.width || y >= G.height) return [0, 0, 0];
  encode(G.last.cmds);                    // draw the last frame again so the canvas can be read
  if (!readCanvas) readCanvas = new OffscreenCanvas(1, 1).getContext("2d", { willReadFrequently: true });
  readCanvas.clearRect(0, 0, 1, 1);
  readCanvas.drawImage(G.canvas, Math.floor(x * G.scale), Math.floor(y * G.scale), 1, 1, 0, 0, 1, 1);
  const d = readCanvas.getImageData(0, 0, 1, 1).data;
  return [d[0], d[1], d[2]];
}

function download(canvas, filename) {
  const type = /\.jpe?g$/i.test(filename) ? "image/jpeg" : "image/png";
  const link = document.createElement("a");
  link.download = filename;
  link.href = canvas.toDataURL(type);
  link.click();
}

/** Downloads the last rendered frame as a .png or .jpg file. */
export function saveScreenShot(filename = "screenshot.png") {
  if (!G.last) fail("nothing has been drawn yet");
  encode(G.last.cmds);
  const copy = document.createElement("canvas");
  copy.width = G.pw; copy.height = G.ph;
  copy.getContext("2d").drawImage(G.canvas, 0, 0);
  download(copy, filename);
}

///////////////////////////////////////////////////////////////////////////
// viewports and camera

export function createViewport(label, x, y, width, height) { G.viewports.set(label, new Viewport(label, x, y, width, height)); }
function findViewport(label) {
  if (!G.viewports.has(label)) fail("there is no viewport named " + JSON.stringify(label));
  return G.viewports.get(label);
}
export function useViewportCamera(label) { G.camVP = findViewport(label); }
export function useViewport(label) { G.drawVP = findViewport(label); }
export function getCurrentViewport() { return G.drawVP; }

export function getCameraPosition() { const c = G.camVP.camera; return [c.x, c.y, c.z]; }
export function setCameraPosition(x, y, z) { const c = G.camVP.camera; c.x = x; c.y = y; c.z = z; }
export function adjustCameraPosition(x, y, z) { const c = G.camVP.camera; c.x += x; c.y += y; c.z += z; }
export function getCameraRotation() { const c = G.camVP.camera; return [c.heading, c.pitch, c.roll]; }
export function setCameraRotation(heading, pitch, roll) { const c = G.camVP.camera; c.heading = heading; c.pitch = pitch; c.roll = roll; }
export function adjustCameraRotation(heading, pitch, roll) { const c = G.camVP.camera; c.heading += heading; c.pitch += pitch; c.roll += roll; }

export function moveCamera(...args) {
  const a = parseArgs(args, { distance: 0, headingOffset: 0, pitchOffset: 0, flat: false });
  const c = G.camVP.camera;
  const heading = c.heading + a.headingOffset, pitch = c.pitch + a.pitchOffset;
  if (a.flat) {
    const [dx, dz] = convertToComponents2D(heading, a.distance);
    adjustCameraPosition(dx, 0, dz);
  } else {
    adjustCameraPosition(...convertToComponents3D(heading, pitch, a.distance));
  }
}
function flatArg(args) { return parseArgs(args, { distance: 0, flat: false }); }
export function moveCameraForward(...args) { const a = flatArg(args); moveCamera(a.distance, 0, 0, a.flat); }
export function moveCameraBackward(...args) { const a = flatArg(args); moveCamera(-a.distance, 0, 0, a.flat); }
export function strafeCameraLeft(...args) { const a = flatArg(args); moveCamera(a.distance, 90, 0, a.flat); }
export function strafeCameraRight(...args) { const a = flatArg(args); moveCamera(a.distance, -90, 0, a.flat); }

///////////////////////////////////////////////////////////////////////////
// math

export function convertToComponents3D(heading, pitch, length) {
  const p = pitch * RAD, h = heading * RAD;
  return [length * Math.cos(p) * -Math.sin(h), length * Math.sin(p), length * Math.cos(p) * -Math.cos(h)];
}
export function convertToAngles3D(x, y, z) {
  return [Math.atan2(-x, -z) / RAD, Math.atan2(y, Math.hypot(x, z)) / RAD];
}
export function convertToComponents2D(heading, length) {
  const h = heading * RAD;
  return [length * -Math.sin(h), length * -Math.cos(h)];
}
export function convertToAngle2D(x, z) { return Math.atan2(-x, -z) / RAD; }

///////////////////////////////////////////////////////////////////////////
// images and textures

function scratch(w, h) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  return c;
}

class Texture {
  constructor(tiles = [1, 1]) {
    this.gpu = null; this.view = null; this.width = 1; this.height = 1; this.tiles = tiles;
    this._groups = [null, null];
    this.ready = Promise.resolve(this);
  }
  _set(gpu, width, height) {
    this.gpu = gpu; this.view = gpu.createView(); this.width = width; this.height = height;
    this._groups = [null, null];
  }
  _bindGroup(samplerIndex) {
    if (!this.gpu) return G.white._bindGroup(samplerIndex);         // still loading
    if (!this._groups[samplerIndex]) {
      this._groups[samplerIndex] = G.device.createBindGroup({
        layout: G.layout1,
        entries: [{ binding: 0, resource: this.view }, { binding: 1, resource: G.samplers[samplerIndex] }],
      });
    }
    return this._groups[samplerIndex];
  }
  /** Copies an image, canvas or ImageBitmap into the texture, with mipmaps. */
  _upload(source, w, h) {
    const dev = needDevice();
    const limit = dev.limits.maxTextureDimension2D;
    w = Math.max(1, Math.min(limit, Math.round(w)));
    h = Math.max(1, Math.min(limit, Math.round(h)));
    const levels = Math.floor(Math.log2(Math.max(w, h))) + 1;
    if (!this.gpu || this.width !== w || this.height !== h) {
      const old = this.gpu;
      this._set(dev.createTexture({
        size: [w, h], format: "rgba8unorm", mipLevelCount: levels,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      }), w, h);
      if (old) setTimeout(() => old.destroy(), 1000);
    }
    let level = scratch(w, h);
    level.getContext("2d").drawImage(source, 0, 0, w, h);
    for (let i = 0; i < levels; i++) {
      dev.queue.copyExternalImageToTexture({ source: level }, { texture: this.gpu, mipLevel: i, premultipliedAlpha: true },
                                           [level.width, level.height]);
      if (i + 1 < levels) {
        const next = scratch(Math.max(1, level.width >> 1), Math.max(1, level.height >> 1));
        const ctx = next.getContext("2d");
        ctx.imageSmoothingQuality = "high";
        ctx.drawImage(level, 0, 0, next.width, next.height);
        level = next;
      }
    }
  }
}

function loadBitmap(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("graphics3d: cannot load the image " + JSON.stringify(url)));
    img.src = url;
  });
}

function fillTexture(texture, source, scale) {
  // returns a promise for the texture once its image has been uploaded
  if (source instanceof Canvas2D) {
    texture._upload(source._canvas, source._canvas.width, source._canvas.height);
    return Promise.resolve(texture);
  }
  const image = source instanceof G3DImage ? source.ready.then((im) => im._source) : loadBitmap(source);
  const promise = image.then((el) => {
    const w = scale ? scale[0] : el.naturalWidth || el.width, h = scale ? scale[1] : el.naturalHeight || el.height;
    texture._upload(el, w, h);
    return texture;
  });
  promise.catch((error) => console.error(error.message));
  return promise;
}

/**
 * Loads a texture from an image file so it can be applied to models.
 * The image loads in the background: models are white until it arrives. `await texture.ready` to wait.
 */
export function loadTexture(textureName, ...args) {
  const a = parseArgs(args, { alias: null, scale: null, tiles: null });
  const texture = new Texture(a.tiles ? Array.from(a.tiles) : [1, 1]);
  texture.ready = fillTexture(texture, textureName, a.scale);
  if (typeof textureName === "string") G.textures.set(textureName, texture);
  if (a.alias !== null) G.textures.set(a.alias, texture);
  return texture;
}

function getTexture(name) {
  if (name === null || name === undefined || name instanceof Texture) return name ?? null;
  if (name instanceof Canvas2D || name instanceof G3DImage) return loadTexture(name);
  if (G.textures.has(name)) return G.textures.get(name);
  if (typeof name === "string") return loadTexture(name);
  fail("unknown texture: " + name);
}

export function setTexture(model, textureName) { model.setTexture(textureName); }

/** Replaces the image of a model's texture (for every model that shares that texture). */
export function updateTexture(model, texture) {
  let current = model._parts.length ? model._parts[0].texture : null;
  if (!current) { current = new Texture(); model.setTexture(current); }
  current.ready = fillTexture(current, texture, null);
}

class G3DImage {
  constructor(promise) {
    this._source = null; this.width = 0; this.height = 0;
    this.ready = promise.then((source) => {
      this._source = source;
      this.width = source.naturalWidth || source.width;
      this.height = source.naturalHeight || source.height;
      return this;
    });
    this.ready.catch((error) => console.error(error.message));
  }
}

/** Loads an image in the background. Its size is 0 until it arrives; `await image.ready` to wait. */
export function loadImage(filename) { return new G3DImage(loadBitmap(filename)); }
export function getImageWidth(image) { return image.width; }
export function getImageHeight(image) { return image.height; }
export function resizeImage(image, width, height) {
  const out = new G3DImage(image.ready.then((im) => {
    const c = scratch(Math.round(width), Math.round(height));
    const ctx = c.getContext("2d");
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(im._source, 0, 0, c.width, c.height);
    return c;
  }));
  return out;
}
/** Downloads an image as a .png or .jpg file. */
export function saveImage(image, filename) {
  image.ready.then((im) => {
    const c = scratch(im.width, im.height);
    c.getContext("2d").drawImage(im._source, 0, 0);
    download(c, filename);
  });
}

///////////////////////////////////////////////////////////////////////////
// 2D canvases

function css(c) {
  return `rgba(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)},${c[3]})`;
}

class Canvas2D {
  constructor(width, height, opacity) {
    this.width = Math.floor(width); this.height = Math.floor(height); this.opacity = opacity;
    const s = G.scale || window.devicePixelRatio || 1;
    this._canvas = scratch(Math.max(1, Math.round(this.width * s)), Math.max(1, Math.round(this.height * s)));
    this._ctx = this._canvas.getContext("2d");
    this._ctx.scale(s, s);
    this._ctx.textBaseline = "top";
    this.dirty = true;
    this._pool = []; this._poolIndex = 0; this._frame = -1; this._current = null;
  }
  lookupColor(color) {
    const c = lookupColor3D(color ?? "white");
    return [c[0], c[1], c[2], c.length > 3 ? c[3] : this.opacity];
  }
  _shape(color) {
    const style = css(this.lookupColor(color));
    this._ctx.fillStyle = style;
    this._ctx.strokeStyle = style;
    this.dirty = true;
    return this._ctx;
  }
  _texture() {
    // a canvas may be changed and drawn several times in one frame, so each
    // distinct image drawn during a frame gets its own texture
    if (this.dirty || !this._current) {
      if (this._frame !== G.frame) { this._poolIndex = 0; this._frame = G.frame; } else this._poolIndex++;
      if (this._poolIndex >= this._pool.length) {
        const t = new Texture();
        t._set(G.device.createTexture({
          size: [this._canvas.width, this._canvas.height], format: "rgba8unorm",
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
        }), this._canvas.width, this._canvas.height);
        this._pool.push(t);
      }
      this._current = this._pool[this._poolIndex];
      G.device.queue.copyExternalImageToTexture({ source: this._canvas }, { texture: this._current.gpu, premultipliedAlpha: true },
                                                [this._canvas.width, this._canvas.height]);
      this.dirty = false;
    }
    return this._current;
  }
}

/** Creates a two-dimensional overlay that is drawn in front of the 3D scene with draw2D. */
function makeCanvas2D(...args) {
  const a = parseArgs(args, { width: 100, height: 100, opacity: 0.8, frameRate: 0 });
  needDevice();
  return new Canvas2D(a.width, a.height, a.opacity);
}
export { makeCanvas2D as Canvas2D };

export function clearCanvas2D(canvas, color = "clear") {
  canvas._ctx.clearRect(0, 0, canvas.width, canvas.height);
  canvas._shape(color).fillRect(0, 0, canvas.width, canvas.height);
}
export function drawPoint2D(canvas, x, y, color = null) { canvas._shape(color).fillRect(x, y, 1, 1); }
export function drawLine2D(canvas, x1, y1, x2, y2, color = null, thickness = 1) {
  const ctx = canvas._shape(color);
  ctx.lineWidth = thickness;
  ctx.lineCap = thickness > 2 ? "round" : "butt";
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
}
export function drawEllipse2D(canvas, x, y, width, height, color = null, thickness = 1) {
  const ctx = canvas._shape(color);
  ctx.lineWidth = thickness;
  ctx.beginPath();
  ctx.ellipse(x, y, Math.max(width - thickness, 0) / 2, Math.max(height - thickness, 0) / 2, 0, 0, 2 * Math.PI);
  ctx.stroke();
}
export function fillEllipse2D(canvas, x, y, width, height, color = null) {
  const ctx = canvas._shape(color);
  ctx.beginPath(); ctx.ellipse(x, y, width / 2, height / 2, 0, 0, 2 * Math.PI); ctx.fill();
}
export function drawCircle2D(canvas, x, y, radius, color = null, thickness = 1) { drawEllipse2D(canvas, x, y, radius * 2, radius * 2, color, thickness); }
export function fillCircle2D(canvas, x, y, radius, color = null) { fillEllipse2D(canvas, x, y, radius * 2, radius * 2, color); }
export function drawRectangle2D(canvas, x, y, width, height, color = null, thickness = 1) {
  const ctx = canvas._shape(color), t = thickness / 2;
  ctx.lineWidth = thickness;
  ctx.strokeRect(x + t, y + t, Math.max(width - thickness, 0), Math.max(height - thickness, 0));
}
export function fillRectangle2D(canvas, x, y, width, height, color = null) { canvas._shape(color).fillRect(x, y, width, height); }
function polygonPath(ctx, points) {
  ctx.beginPath();
  points.forEach(([px, py], i) => (i ? ctx.lineTo(px, py) : ctx.moveTo(px, py)));
  ctx.closePath();
}
export function drawPolygon2D(canvas, pointlist, color = null, thickness = 1) {
  const ctx = canvas._shape(color);
  ctx.lineWidth = thickness;
  polygonPath(ctx, pointlist);
  ctx.stroke();
}
export function fillPolygon2D(canvas, pointlist, color = null) {
  const ctx = canvas._shape(color);
  polygonPath(ctx, pointlist);
  ctx.fill();
}

const TEXT_SPEC = { size: null, color: null, bold: false, italic: false, font: null };
let measureCtx = null;

function fontString(a) {
  const size = a.size || G.defaultFontSize;                  // the text is `size` pixels tall
  const family = a.font || G.defaultFont;
  const quoted = family ? `"${family}", ` : "";
  return `${a.italic ? "italic " : ""}${a.bold ? "bold " : ""}${size / 1.15}px ${quoted}Helvetica, Arial, sans-serif`;
}

/** Draws text with its top-left corner at (x, y); returns its [width, height]. */
export function drawString2D(canvas, text, x, y, ...args) {
  const a = parseArgs(args, TEXT_SPEC);
  const ctx = canvas._shape(a.color);
  ctx.font = fontString(a);
  ctx.textBaseline = "top";
  const size = a.size || G.defaultFontSize;
  ctx.fillText(String(text), x, y + size * 0.1);
  return [Math.ceil(ctx.measureText(String(text)).width), Math.ceil(size)];
}
export function sizeString(text, ...args) {
  const a = parseArgs(args, { size: null, bold: false, italic: false, font: null });
  if (!measureCtx) measureCtx = scratch(1, 1).getContext("2d");
  measureCtx.font = fontString(a);
  return [Math.ceil(measureCtx.measureText(String(text)).width), Math.ceil(a.size || G.defaultFontSize)];
}
/** Browsers cannot list installed fonts, so this returns fonts that are available almost everywhere. */
export function getFontList() {
  return ["Arial", "Courier New", "Georgia", "Helvetica", "Impact", "Times New Roman", "Trebuchet MS", "Verdana",
          "serif", "sans-serif", "monospace", "cursive", "fantasy"];
}
export function setDefaultFont(font, size = null) { G.defaultFont = font; if (size !== null) G.defaultFontSize = size; }

/** Draws an image centered on (x, y). Images that have not finished loading are skipped. */
export function drawImage2D(canvas, image, x, y, ...args) {
  const a = parseArgs(args, { rotate: 0, scale: 1, flipHorizontal: false, flipVertical: false });
  if (!image._source) return;
  const ctx = canvas._ctx;
  ctx.save();
  ctx.globalAlpha = canvas.opacity;
  ctx.translate(x, y);
  ctx.rotate(-a.rotate * RAD);
  ctx.scale(a.flipHorizontal ? -a.scale : a.scale, a.flipVertical ? -a.scale : a.scale);
  ctx.drawImage(image._source, -image.width / 2, -image.height / 2, image.width, image.height);
  ctx.restore();
  canvas.dirty = true;
}

///////////////////////////////////////////////////////////////////////////
// sound

class Sound {
  constructor(filename, volume) {
    this.audio = new Audio(filename);
    this.audio.preload = "auto";
    this.audio.volume = Math.max(0, Math.min(1, volume));
    this.audio.addEventListener("error", () => console.error("graphics3d: cannot play the sound " + JSON.stringify(filename)));
  }
  play(repeat) {
    this.audio.loop = !!repeat;
    this.audio.currentTime = 0;
    const result = this.audio.play();
    if (result) result.catch(() => console.warn("graphics3d: the browser blocks sound until the page has been clicked"));
  }
  stop() { this.audio.pause(); }
}

export function loadSound(filename, volume = 1) { return new Sound(filename, volume); }
export function playSound(sound, repeat = false) { sound.play(repeat); }
export function stopSound(sound) { sound.stop(); }
export function loadMusic(filename, volume = 1) { if (G.music) G.music.stop(); G.music = new Sound(filename, volume); }
export function playMusic(repeat = false) { if (G.music) G.music.play(repeat); }
export function stopMusic() { if (G.music) G.music.stop(); }

///////////////////////////////////////////////////////////////////////////
// game controllers (the browser Gamepad API; press a button on the controller to wake it up)

function gamepads() { return navigator.getGamepads ? Array.from(navigator.getGamepads()).filter(Boolean) : []; }
function gamepad(device) { return gamepads()[device] || null; }
function padAxes(pad) { return pad.axes.map((v) => (Math.abs(v) < G.deadZone ? 0 : v)); }
function padDPad(pad) {
  const b = (i) => (pad.buttons[i] && pad.buttons[i].pressed ? 1 : 0);
  return [b(15) - b(14), b(12) - b(13)];
}

function pollGameControllers() {
  if (!["stickmotion", "dpadmotion", "joybuttondown", "joybuttonup"].some((k) => G.listeners.has(k))) return;
  gamepads().forEach((pad, device) => {
    const state = { axes: padAxes(pad), buttons: pad.buttons.map((b) => b.pressed), dpad: padDPad(pad) };
    const old = G.padState.get(device) || { axes: [], buttons: [], dpad: [0, 0] };
    G.padState.set(device, state);
    state.axes.forEach((v, axis) => { if (v !== (old.axes[axis] || 0)) call("stickmotion", device, axis, v); });
    state.buttons.forEach((v, i) => { if (v !== !!old.buttons[i]) call(v ? "joybuttondown" : "joybuttonup", device, i + 1); });
    if (state.dpad[0] !== old.dpad[0] || state.dpad[1] !== old.dpad[1]) call("dpadmotion", device, 0, state.dpad[0], state.dpad[1]);
  });
}

export function numGameControllers() { return gamepads().length; }
export function gameControllerNumStickAxes(device = 0) { const p = gamepad(device); return p ? p.axes.length : 0; }
export function gameControllerGetStickAxesNames(device = 0) { return (G.axisNames.get(device) || ["X", "Y", "X2", "Y2"]).slice(); }
export function gameControllerSetStickAxesNames(axesList, device = 0) { G.axisNames.set(device, Array.from(axesList)); }
export function gameControllerStickAxis(axis, device = 0) {
  const pad = gamepad(device);
  if (!pad) return 0;
  if (typeof axis === "string") {
    const names = gameControllerGetStickAxesNames(device);
    if (!names.includes(axis)) fail("unknown game controller axis: " + JSON.stringify(axis));
    axis = names.indexOf(axis);
  }
  return padAxes(pad)[axis] || 0;
}
export function gameControllerSetDeadZone(deadzone) { G.deadZone = deadzone; }
export function gameControllerNumButtons(device = 0) { const p = gamepad(device); return p ? p.buttons.length : 0; }
export function gameControllerButton(button, device = 0) {
  const pad = gamepad(device);
  return !!(pad && pad.buttons[button - 1] && pad.buttons[button - 1].pressed);
}
export function gameControllerNumDPads(device = 0) { return gamepad(device) ? 1 : 0; }
export function gameControllerDPadX(dpad = 0, device = 0) { const p = gamepad(device); return p ? padDPad(p)[0] : 0; }
export function gameControllerDPadY(dpad = 0, device = 0) { const p = gamepad(device); return p ? padDPad(p)[1] : 0; }
export function onGameControllerStick(listenerFunction) { G.listeners.set("stickmotion", listenerFunction); }
export function onGameControllerDPad(listenerFunction) { G.listeners.set("dpadmotion", listenerFunction); }
export function onGameControllerButtonPress(listenerFunction) { G.listeners.set("joybuttondown", listenerFunction); }
export function onGameControllerButtonRelease(listenerFunction) { G.listeners.set("joybuttonup", listenerFunction); }

///////////////////////////////////////////////////////////////////////////
// 3D models

function vertexBuffer(data) {
  const buffer = needDevice().createBuffer({ size: Math.max(data.byteLength, 48), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  G.device.queue.writeBuffer(buffer, 0, data);
  return buffer;
}

class Part {
  // pos and nrm are flat arrays of xyz, uv of pairs, col of rgba (or null for white)
  constructor(pos, nrm, uv, col, texture, lineWidth) {
    const n = pos.length / 3;
    const data = new Float32Array(n * 12);
    for (let i = 0; i < n; i++) {
      const o = i * 12;
      data[o] = pos[i * 3]; data[o + 1] = pos[i * 3 + 1]; data[o + 2] = pos[i * 3 + 2];
      data[o + 3] = nrm[i * 3]; data[o + 4] = nrm[i * 3 + 1]; data[o + 5] = nrm[i * 3 + 2];
      if (uv) { data[o + 6] = uv[i * 2]; data[o + 7] = uv[i * 2 + 1]; }
      if (col) { data[o + 8] = col[i * 4]; data[o + 9] = col[i * 4 + 1]; data[o + 10] = col[i * 4 + 2]; data[o + 11] = col[i * 4 + 3]; }
      else { data[o + 8] = data[o + 9] = data[o + 10] = data[o + 11] = 1; }
    }
    this.data = data;
    this.buffer = vertexBuffer(data);
    this.count = n;
    this.texture = texture;
    this.lineWidth = lineWidth;
    this.positions = Float32Array.from(pos);         // kept for getSelectedObject
    let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < pos.length; i += 3) {
      minX = Math.min(minX, pos[i]); maxX = Math.max(maxX, pos[i]);
      minY = Math.min(minY, pos[i + 1]); maxY = Math.max(maxY, pos[i + 1]);
      minZ = Math.min(minZ, pos[i + 2]); maxZ = Math.max(maxZ, pos[i + 2]);
    }
    this.center = [(minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2];
    this.radius = Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) / 2 + 1e-6;
    this._wire = null;
  }
  wireBuffer() {
    // the edges of every triangle, for wire frame mode
    if (!this._wire) {
      const d = this.data, out = new Float32Array(d.length * 2);
      let o = 0;
      for (let t = 0; t + 36 <= d.length; t += 36) {
        for (const [a, b] of [[0, 1], [1, 2], [2, 0]]) {
          out.set(d.subarray(t + a * 12, t + a * 12 + 12), o); o += 12;
          out.set(d.subarray(t + b * 12, t + b * 12 + 12), o); o += 12;
        }
      }
      this._wire = vertexBuffer(out);
    }
    return this._wire;
  }
}

/** Base class of every 3D model. */
export class Shape3D {
  constructor() {
    this._parts = [];
    this._label = null;
    this.ready = Promise.resolve(this);      // resolves once a model loaded from a file has arrived
  }
  _add(pos, nrm, uv = null, col = null, texture = null, lineWidth = null) {
    if (pos.length > 0) this._parts.push(new Part(pos, nrm, uv, col, getTexture(texture), lineWidth));
  }
  setTexture(texture) {
    texture = getTexture(texture);
    for (const part of this._parts) if (part.lineWidth === null) part.texture = texture;
    this._pendingTexture = texture;
  }
  setSelectionID(selectionID) { this._label = selectionID; }
}

function flatNormals(pos) {
  const out = new Array(pos.length);
  for (let i = 0; i < pos.length; i += 9) {
    const ax = pos[i + 3] - pos[i], ay = pos[i + 4] - pos[i + 1], az = pos[i + 5] - pos[i + 2];
    const bx = pos[i + 6] - pos[i], by = pos[i + 7] - pos[i + 1], bz = pos[i + 8] - pos[i + 2];
    let nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len; ny /= len; nz /= len;
    for (let k = 0; k < 9; k += 3) { out[i + k] = nx; out[i + k + 1] = ny; out[i + k + 2] = nz; }
  }
  return out;
}

const BW = ["black", "white"];
const RGB = ["red", "green", "blue"];
const GRID_SPEC = { colors: BW, texture: null, textureTiles: false };

function gridShape(rows, cols, vertex, a) {
  // a surface made from a grid of (rows x cols) four-sided tiles; vertex(row, col) returns [position, normal, uv]
  const shape = new Shape3D();
  const grid = [];
  for (let r = 0; r <= rows; r++) {
    const line = [];
    for (let c = 0; c <= cols; c++) {
      const v = vertex(r, c);
      const len = Math.hypot(...v[1]) || 1;
      v[1] = v[1].map((n) => n / len);
      line.push(v);
    }
    grid.push(line);
  }
  const palette = a.colors.map(rgba);
  const tile = [[1, 0], [0, 0], [0, 1], [1, 1]];
  const pos = [], nrm = [], uv = [], col = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const corners = [grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]];
      const color = palette[(r % palette.length + c) % palette.length];
      for (const k of [0, 1, 2, 0, 2, 3]) {
        pos.push(...corners[k][0]);
        nrm.push(...corners[k][1]);
        uv.push(...(a.textureTiles ? tile[k] : corners[k][2]));
        col.push(...color);
      }
    }
  }
  shape.rows = rows; shape.cols = cols;
  shape._add(pos, nrm, uv, col, a.texture);
  return shape;
}

function ellipsoid(xr, yr, zr, rows, cols, span, a) {
  return gridShape(rows, cols, (row, col) => {
    const slice = row * (span / rows), wedge = col * (2 * Math.PI / cols);
    const ux = Math.sin(slice) * Math.cos(wedge), uy = Math.cos(slice), uz = Math.sin(slice) * Math.sin(wedge);
    return [[ux * xr, uy * yr, uz * zr], [ux / xr, uy / yr, uz / zr], [(cols - col) / cols, row / rows]];
  }, a);
}

export function Sphere3D(radius, ...args) {
  const a = parseArgs(args, { detailLevel: 12, ...GRID_SPEC });
  const shape = ellipsoid(radius, radius, radius, a.detailLevel, a.detailLevel * 2, Math.PI, a);
  shape.radius = radius;
  return shape;
}

/** The upper half of a sphere. */
export function Hemisphere3D(radius, ...args) {
  const a = parseArgs(args, { detailLevel: 12, ...GRID_SPEC });
  const shape = ellipsoid(radius, radius, radius, Math.max(a.detailLevel >> 1, 1), a.detailLevel * 2, Math.PI / 2, a);
  shape.radius = radius;
  return shape;
}

export function Ellipsoid3D(xradius, yradius, zradius, ...args) {
  const a = parseArgs(args, { detailLevel: 12, ...GRID_SPEC });
  return ellipsoid(xradius, yradius, zradius, a.detailLevel, a.detailLevel * 2, Math.PI, a);
}

/** A hollow cylinder around the Y axis, centered on the origin. */
export function Cylinder3D(height, radius, ...args) {
  const a = parseArgs(args, { slices: 6, wedges: 12, ...GRID_SPEC });
  return gridShape(a.slices, a.wedges, (row, col) => {
    const wedge = col * (2 * Math.PI / a.wedges);
    return [[radius * Math.cos(wedge), height / 2 - row * (height / a.slices), radius * Math.sin(wedge)],
            [Math.cos(wedge), 0, Math.sin(wedge)], [(a.wedges - col) / a.wedges, row / a.slices]];
  }, a);
}

/** A hollow cone around the Y axis, with its point at the origin and its open end at y = height. */
export function Cone3D(height, radius, ...args) {
  const a = parseArgs(args, { slices: 6, wedges: 12, ...GRID_SPEC });
  return gridShape(a.slices, a.wedges, (row, col) => {
    const wedge = col * (2 * Math.PI / a.wedges), r = radius - row * (radius / a.slices);
    return [[r * Math.cos(wedge), height - row * (height / a.slices), r * Math.sin(wedge)],
            [height * Math.cos(wedge), -radius, height * Math.sin(wedge)], [(a.wedges - col) / a.wedges, row / a.slices]];
  }, a);
}

/** A hollow ring that lies flat in the XZ plane. */
export function Torus3D(majorRadius, minorRadius, ...args) {
  const a = parseArgs(args, { slices: 12, wedges: 8, ...GRID_SPEC });
  return gridShape(a.slices, a.wedges, (row, col) => {
    const slice = row * (2 * Math.PI / a.slices), wedge = col * (2 * Math.PI / a.wedges);
    const n = [Math.cos(slice) * Math.cos(wedge), Math.sin(wedge), Math.sin(slice) * Math.cos(wedge)];
    return [[majorRadius * Math.cos(slice) + n[0] * minorRadius, n[1] * minorRadius, majorRadius * Math.sin(slice) + n[2] * minorRadius],
            n, [col / a.wedges, 1 - row / a.slices]];
  }, a);
}

/** A flat rectangle in the XY plane, centered on the origin. */
export function Rect3D(...args) {
  const a = parseArgs(args, { width: 1, height: 1, colors: BW, texture: null, textureRepeat: 1 });
  let rows, cols;
  if (a.width === a.height) rows = cols = a.textureRepeat;
  else if (a.width > a.height) { cols = a.textureRepeat; rows = Math.ceil(a.height / (a.width / a.textureRepeat)); }
  else { rows = a.textureRepeat; cols = Math.ceil(a.width / (a.height / a.textureRepeat)); }
  return gridShape(rows, cols, (row, col) => [
    [col * (a.width / cols) - a.width / 2, row * (a.height / rows) - a.height / 2, 0], [0, 0, 1], [col, rows - row],
  ], { colors: a.colors, texture: a.texture, textureTiles: false });
}

/** A six sided box centered on the origin. Colors go top, bottom, front, right, back, left. */
export function Box3D(...args) {
  const a = parseArgs(args, { width: 1, height: 1, depth: 1, colors: ["red", "green", "blue", "yellow", "magenta", "cyan"], texture: null });
  const w = a.width / 2, h = a.height / 2, d = a.depth / 2;
  const quads = [[-w, h, -d], [-w, h, d], [w, h, d], [w, h, -d],          // top
                 [-w, -h, d], [-w, -h, -d], [w, -h, -d], [w, -h, d],      // bottom
                 [-w, h, d], [-w, -h, d], [w, -h, d], [w, h, d],          // front
                 [w, h, d], [w, -h, d], [w, -h, -d], [w, h, -d],          // right
                 [w, h, -d], [w, -h, -d], [-w, -h, -d], [-w, h, -d],      // back
                 [-w, h, -d], [-w, -h, -d], [-w, -h, d], [-w, h, d]];     // left
  const normals = [[0, 1, 0], [0, -1, 0], [0, 0, 1], [1, 0, 0], [0, 0, -1], [-1, 0, 0]];
  const corners = [[0, 0], [0, 1], [1, 1], [1, 0]];
  const palette = a.colors.map(rgba);
  const pos = [], nrm = [], uv = [], col = [];
  for (let side = 0; side < 6; side++) {
    for (const k of [0, 1, 2, 0, 2, 3]) {
      pos.push(...quads[side * 4 + k]); nrm.push(...normals[side]); uv.push(...corners[k]); col.push(...palette[side % palette.length]);
    }
  }
  const shape = new Shape3D();
  shape.width = a.width; shape.height = a.height; shape.depth = a.depth;
  shape._add(pos, nrm, uv, col, a.texture);
  return shape;
}

/** A series of separate straight line segments: two [x, y, z] vertices per segment. */
export function Lines3D(vertices, ...args) {
  const a = parseArgs(args, { color: "white", width: 1 });
  if (vertices.length % 2 === 1) fail("the number of vertices in your lines must be even");
  const color = rgba(a.color);
  const pos = [], other = [], uv = [], col = [];
  for (let i = 0; i < vertices.length; i += 2) {
    const p = vertices[i], q = vertices[i + 1];
    // each segment is a quad: (this end, other end, side, which end)
    for (const [s, e, side, end] of [[p, q, 1, 0], [p, q, -1, 0], [q, p, 1, 1], [p, q, -1, 0], [q, p, -1, 1], [q, p, 1, 1]]) {
      pos.push(...s); other.push(...e); uv.push(side, end); col.push(...color);
    }
  }
  const shape = new Shape3D();
  shape.width = a.width;
  shape._add(pos, other, uv, col, null, a.width);
  return shape;
}

function planarCoords(polygon) {
  // rotates a 3D polygon onto a plane, returning 2D coordinates for texturing
  const sub = (p, q) => [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
  const cross = (p, q) => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
  const unit = (p) => { const l = Math.hypot(...p) || 1; return p.map((v) => v / l); };
  const dot = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
  const normal = unit(cross(sub(polygon[1], polygon[0]), sub(polygon[2], polygon[0])));
  const locx = unit(sub(polygon[1], polygon[0])), locy = cross(normal, locx);
  return polygon.map((p) => [dot(sub(p, polygon[0]), locx), dot(sub(p, polygon[0]), locy)]);
}

function rescale(uv) {
  // stretches texture coordinates (pairs) to cover 0 to 1
  let minU = Infinity, minV = Infinity, maxU = -Infinity, maxV = -Infinity;
  for (const [s, t] of uv) { minU = Math.min(minU, s); maxU = Math.max(maxU, s); minV = Math.min(minV, t); maxV = Math.max(maxV, t); }
  const du = maxU - minU || 1, dv = maxV - minV || 1;
  const out = [];
  for (const [s, t] of uv) out.push((s - minU) / du, 1 - (t - minV) / dv);
  return out;
}

/** A model made from polygons: a list of vertices and a list of faces (lists of vertex indices). */
export function CustomPolygons3D(vertices, faces, ...args) {
  const a = parseArgs(args, { colors: RGB, texture: null });
  const byEdges = !Array.isArray(a.colors);
  const palette = byEdges ? null : a.colors.map(rgba);
  const pos = [], uv = [], col = [];
  faces.forEach((face, index) => {
    const vface = Array.from(face, (i) => vertices[i]);
    const flat = planarCoords(vface);
    let color;
    if (byEdges) {
      if (!(vface.length in a.colors)) fail(`no color was given for faces with ${vface.length} edges`);
      color = rgba(a.colors[vface.length]);
    } else color = palette[index % palette.length];
    for (let i = 2; i < vface.length; i++) {
      for (const k of [0, i - 1, i]) { pos.push(...vface[k]); uv.push(flat[k]); col.push(...color); }
    }
  });
  const shape = new Shape3D();
  shape.numPolygons = pos.length / 9;
  shape._add(pos, flatNormals(pos), rescale(uv), col, a.texture);
  return shape;
}

/** A model made from raw triangles: three [x, y, z] vertices per triangle. */
export function Triangles3D(vertices, ...args) {
  const a = parseArgs(args, { colors: RGB, texture: null });
  if (vertices.length % 3 !== 0) fail("the number of vertices in your triangles must be a multiple of 3");
  const palette = a.colors.map(rgba);
  const pos = [], uv = [], col = [];
  for (let i = 0; i < vertices.length; i += 3) {
    const tri = [vertices[i], vertices[i + 1], vertices[i + 2]];
    uv.push(...planarCoords(tri));
    for (const p of tri) { pos.push(...p); col.push(...palette[(i / 3) % palette.length]); }
  }
  const shape = new Shape3D();
  shape._add(pos, flatNormals(pos), rescale(uv), col, a.texture);
  return shape;
}

/** An uneven surface built from a grid of heights, where heights[x][z] is the height at (x, z). */
export function Terrain3D(heights, ...args) {
  const a = parseArgs(args, { cellSize: 1, colors: BW, texture: null, textureRepeat: 1 });
  const nx = heights.length - 1, nz = heights[0].length - 1;
  const cellsX = Math.max(Math.floor(nx / a.textureRepeat), 1), cellsZ = Math.max(Math.floor(nz / a.textureRepeat), 1);
  const palette = a.colors.map(rgba);
  const pos = [], uv = [], col = [];
  const tex = (coord, offset, cells) => {
    const c = (coord + offset) % cells;
    return c === 0 && offset === 1 ? 1 : c / cells;
  };
  let triangle = 0;
  for (let x = 0; x < nx; x++) {
    for (let z = 0; z < nz; z++) {
      for (const tri of [[[0, 0], [0, 1], [1, 1]], [[0, 0], [1, 1], [1, 0]]]) {
        const color = palette[triangle++ % palette.length];
        for (const [dx, dz] of tri) {
          pos.push((x + dx - (nx >> 1)) * a.cellSize, heights[x + dx][z + dz], (z + dz - (nz >> 1)) * a.cellSize);
          uv.push(tex(x, dx, cellsX), 1 - tex(z, dz, cellsZ));
          col.push(...color);
        }
      }
    }
  }
  const shape = new Shape3D();
  shape.heights = heights; shape.cellSize = a.cellSize; shape.size = nx;
  shape._add(pos, flatNormals(pos), uv, col, a.texture);
  return shape;
}

///////////////////////////////////////////////////////////////////////////
// uniform polyhedra (vertices are [x, y, z]; 3x3 matrices are arrays of three rows)

const v3 = {
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  len: (a) => Math.hypot(a[0], a[1], a[2]),
  unit: (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; },
  mean: (points) => {
    const m = [0, 0, 0];
    for (const p of points) { m[0] += p[0]; m[1] += p[1]; m[2] += p[2]; }
    return m.map((v) => v / points.length);
  },
};
const m3 = {
  mul: (a, b) => a.map((row) => [0, 1, 2].map((c) => row[0] * b[0][c] + row[1] * b[1][c] + row[2] * b[2][c])),
  apply: (m, v) => m.map((row) => v3.dot(row, v)),
  det: (m) => v3.dot(m[0], v3.cross(m[1], m[2])),
  solve: (m, d) => {            // Cramer's rule
    const det = m3.det(m);
    return [0, 1, 2].map((c) => m3.det(m.map((row, r) => row.map((v, k) => (k === c ? d[r] : v)))) / det);
  },
};
const roundKey = (values) => values.map((v) => (Math.round(v * 1e6) / 1e6 + 0).toFixed(6)).join();

function sortedAround(vertices, indices, axis) {
  // sorts vertex indices counter-clockwise around an axis (seen looking back down the axis)
  axis = v3.unit(axis);
  const t1 = v3.unit(v3.cross(axis, Math.abs(axis[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]));
  const t2 = v3.cross(axis, t1);
  const center = v3.mean(indices.map((i) => vertices[i]));
  const angle = (i) => { const rel = v3.sub(vertices[i], center); return Math.atan2(v3.dot(rel, t2), v3.dot(rel, t1)); };
  return indices.slice().sort((p, q) => angle(p) - angle(q));
}

function neighbors(vertices) {
  const n = vertices.length;
  let shortest = Infinity;
  const d = vertices.map((p) => vertices.map((q) => v3.len(v3.sub(p, q))));
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) shortest = Math.min(shortest, d[i][j]);
  return vertices.map((p, i) => {
    const near = [];
    for (let j = 0; j < n; j++) if (i !== j && d[i][j] < shortest * 1.001) near.push(j);
    return sortedAround(vertices, near, p);
  });
}

function hullFaces(vertices) {
  // faces of a convex polyhedron whose edges all have the same (shortest) length
  const order = neighbors(vertices);
  const used = new Set(), faces = [];
  for (let u = 0; u < vertices.length; u++) {
    for (const v of order[u]) {
      if (used.has(u + "," + v)) continue;
      const face = [];
      let a = u, b = v;
      while (!used.has(a + "," + b)) {
        used.add(a + "," + b);
        face.push(a);
        const ring = order[b];
        const next = ring[(ring.indexOf(a) - 1 + ring.length) % ring.length];
        a = b; b = next;
      }
      faces.push(face);
    }
  }
  return faces;
}

function reflectionGroup(p, q) {
  const y = -Math.cos(Math.PI / q) / Math.sin(Math.PI / p);
  const normals = [[1, 0, 0], [-Math.cos(Math.PI / p), Math.sin(Math.PI / p), 0], [0, y, Math.sqrt(1 - y * y)]];
  const identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const mirrors = normals.map((n) => identity.map((row, r) => row.map((v, c) => v - 2 * n[r] * n[c])));
  const group = new Map([[roundKey(identity.flat()), identity]]);
  let frontier = [identity];
  while (frontier.length) {
    const fresh = [];
    for (const g of frontier) {
      for (const m of mirrors) {
        const h = m3.mul(m, g), key = roundKey(h.flat());
        if (!group.has(key)) { group.set(key, h); fresh.push(h); }
      }
    }
    frontier = fresh;
  }
  return { normals, mirrors, group: [...group.values()] };
}

function orbit(group, point) {
  const points = new Map();
  for (const g of group) {
    const v = m3.apply(g, point), key = roundKey(v);
    if (!points.has(key)) points.set(key, v);
  }
  return [...points.values()];
}

function wythoff(p, q, rings) {
  const { normals, group } = reflectionGroup(p, q);
  return orbit(group, v3.unit(m3.solve(normals, rings)));
}

function snub(p, q) {
  const { normals, mirrors, group } = reflectionGroup(p, q);
  const rotations = group.filter((g) => m3.det(g) > 0);
  const turns = [m3.mul(mirrors[0], mirrors[1]), m3.mul(mirrors[1], mirrors[2]), m3.mul(mirrors[0], mirrors[2])];
  const point = (a, b) => v3.unit(m3.solve(normals, [1, Math.exp(a), Math.exp(b)]));
  const error = (a, b) => {
    const v = point(a, b);
    const e = turns.map((t) => v3.len(v3.sub(v, m3.apply(t, v))));
    return (e[0] - e[1]) ** 2 + (e[1] - e[2]) ** 2;
  };
  let a = 0, b = 0, step = 0.5, best = error(0, 0);
  for (let i = 0; i < 20000 && step >= 1e-13; i++) {
    let improved = false;
    for (const [da, db] of [[step, 0], [-step, 0], [0, step], [0, -step]]) {
      const e = error(a + da, b + db);
      if (e < best) { a += da; b += db; best = e; improved = true; break; }
    }
    if (!improved) step /= 2;
  }
  return orbit(rotations, point(a, b));
}

function prism(n, twist) {
  const side = 2 * Math.sin(Math.PI / n), chord = twist ? 2 * Math.sin(Math.PI / (2 * n)) : 0;
  const h = Math.sqrt(side * side - chord * chord) / 2;
  const points = [];
  for (let i = 0; i < n; i++) {
    const a = 2 * Math.PI * i / n, b = a + (twist ? Math.PI / n : 0);
    points.push([Math.cos(a), h, Math.sin(a)], [Math.cos(b), -h, Math.sin(b)]);
  }
  return points;
}

function ringFaces(vertices, faces, n) {
  // for each n-sided face, the polygon through the 2n vertices of the next layer down
  const kept = [], rings = [];
  for (const face of faces) {
    if (face.length !== n) continue;
    const axis = v3.mean(face.map((i) => vertices[i]));
    const heights = vertices.map((v) => Math.round(v3.dot(v, axis) * 1e6) / 1e6);
    const levels = [...new Set(heights)].sort((p, q) => q - p);
    const ring = heights.map((h, i) => (h === levels[1] ? i : -1)).filter((i) => i >= 0);
    if (ring.length === 2 * n) { kept.push(face); rings.push(sortedAround(vertices, ring, axis)); }
  }
  return [kept, rings];
}

const convex = (vertices) => [vertices, hullFaces(vertices)];
const wythoffSolid = (p, q, rings) => () => convex(wythoff(p, q, rings));

const POLYHEDRA = {
  "tetrahedron": wythoffSolid(3, 3, [1, 0, 0]),
  "truncated tetrahedron": wythoffSolid(3, 3, [1, 1, 0]),
  "cube": wythoffSolid(4, 3, [1, 0, 0]),
  "octahedron": wythoffSolid(4, 3, [0, 0, 1]),
  "cuboctahedron": wythoffSolid(4, 3, [0, 1, 0]),
  "truncated cube": wythoffSolid(4, 3, [1, 1, 0]),
  "truncated octahedron": wythoffSolid(4, 3, [0, 1, 1]),
  "rhombicuboctahedron": wythoffSolid(4, 3, [1, 0, 1]),
  "truncated cuboctahedron": wythoffSolid(4, 3, [1, 1, 1]),
  "snub cube": () => convex(snub(4, 3)),
  "dodecahedron": wythoffSolid(5, 3, [1, 0, 0]),
  "icosahedron": wythoffSolid(5, 3, [0, 0, 1]),
  "icosidodecahedron": wythoffSolid(5, 3, [0, 1, 0]),
  "truncated dodecahedron": wythoffSolid(5, 3, [1, 1, 0]),
  "truncated icosahedron": wythoffSolid(5, 3, [0, 1, 1]),
  "rhombicosidodecahedron": wythoffSolid(5, 3, [1, 0, 1]),
  "truncated icosidodecahedron": wythoffSolid(5, 3, [1, 1, 1]),
  "snub dodecahedron": () => convex(snub(5, 3)),
  "pentagonal prism": () => convex(prism(5, false)),
  "pentagonal antiprism": () => convex(prism(5, true)),
  "great dodecahedron": () => { const v = wythoff(5, 3, [0, 0, 1]); return [v, neighbors(v)]; },
  "octahemioctahedron": () => {
    const [vertices, faces] = convex(wythoff(4, 3, [0, 1, 0]));
    const triangles = faces.filter((f) => f.length === 3);
    const result = triangles.slice(), axes = [];
    for (const f of triangles) {
      const axis = v3.unit(v3.mean(f.map((i) => vertices[i])));
      if (axes.some((other) => Math.abs(Math.abs(v3.dot(axis, other)) - 1) < 1e-6)) continue;
      axes.push(axis);
      const middle = vertices.map((v, i) => (Math.abs(v3.dot(v, axis)) < 1e-6 ? i : -1)).filter((i) => i >= 0);
      result.push(sortedAround(vertices, middle, axis));
    }
    return [vertices, result];
  },
  "small cubicuboctahedron": () => {
    const [vertices, faces] = convex(wythoff(4, 3, [1, 0, 1]));
    const [squares, octagons] = ringFaces(vertices, faces, 4);
    return [vertices, [...faces.filter((f) => f.length === 3), ...squares, ...octagons]];
  },
  "small dodecicosidodecahedron": () => {
    const [vertices, faces] = convex(wythoff(5, 3, [1, 0, 1]));
    const [pentagons, decagons] = ringFaces(vertices, faces, 5);
    return [vertices, [...faces.filter((f) => f.length === 3), ...pentagons, ...decagons]];
  },
};
const polyhedraCache = new Map();

export function getPolyhedraList() { return Object.keys(POLYHEDRA).sort(); }

function polyhedron(name) {
  const key = String(name).toLowerCase().replace(/_/g, " ").trim();
  if (!(key in POLYHEDRA)) fail(name + " is not a known polyhedron (see getPolyhedraList())");
  if (!polyhedraCache.has(key)) {
    let [vertices, faces] = POLYHEDRA[key]();
    const radius = Math.max(...vertices.map(v3.len));
    vertices = vertices.map((v) => v.map((c) => c / radius));
    // make every face counter-clockwise when seen from outside
    faces = faces.map((face) => {
      const [a, b, c] = face.map((i) => vertices[i]);
      const outward = v3.dot(v3.cross(v3.sub(b, a), v3.sub(c, a)), v3.mean(face.map((i) => vertices[i])));
      return outward >= 0 ? face : face.slice().reverse();
    });
    polyhedraCache.set(key, [vertices, faces]);
  }
  return polyhedraCache.get(key);
}

/** A uniform polyhedron with a circumscribed radius of 1. See getPolyhedraList() for names. */
export function Polyhedron3D(name, ...args) {
  const a = parseArgs(args, { colors: RGB, texture: null });
  const [vertices, faces] = polyhedron(name);
  const shape = CustomPolygons3D(vertices, faces, a.colors, a.texture);
  shape.name = name;
  return shape;
}

///////////////////////////////////////////////////////////////////////////
// models loaded from files

function printStats(name, pos) {
  if (pos.length === 0) { console.log(name + ": no vertices"); return; }
  const lines = [`${name}: ${pos.length / 3} vertices, ${pos.length / 9} triangles`];
  "xyz".split("").forEach((label, axis) => {
    let min = Infinity, max = -Infinity, sum = 0;
    for (let i = axis; i < pos.length; i += 3) { min = Math.min(min, pos[i]); max = Math.max(max, pos[i]); sum += pos[i]; }
    lines.push(`  ${label}: min ${min.toFixed(3)}  max ${max.toFixed(3)}  mean ${(sum / (pos.length / 3)).toFixed(3)}`);
  });
  console.log(lines.join("\n"));
}

async function fetchText(url) {
  const response = await fetch(url);
  if (!response.ok) fail("cannot load the file " + JSON.stringify(String(url)));
  return response.text();
}

function loadInto(shape, work) {
  // runs an async loader for a model; the model is empty until it finishes
  shape.ready = work().then(() => {
    if (shape._pendingTexture) shape.setTexture(shape._pendingTexture);
    return shape;
  });
  shape.ready.catch((error) => console.error(error.message || error));
  return shape;
}

function parseMTL(text, base, materials) {
  let current = null;
  for (const line of text.split("\n")) {
    const words = line.trim().split(/\s+/);
    if (!words[0] || words[0].startsWith("#")) continue;
    if (words[0] === "newmtl") { current = {}; materials.set(words.slice(1).join(" "), current); }
    else if (!current) continue;
    else if (words[0] === "Kd" && words.length >= 4) current.color = words.slice(1, 4).map(Number);
    else if (words[0] === "map_Kd") current.texture = new URL(words[words.length - 1].replace(/\\/g, "/"), base).href;
  }
}

/**
 * A model loaded from a Wavefront .obj file (with its .mtl materials and textures).
 * It loads in the background and is invisible until it arrives; `await model.ready` to wait.
 */
export function ObjModel3D(filename, ...args) {
  const a = parseArgs(args, { color: "gray", translate: [0, 0, 0], stats: true });
  needDevice();
  const shape = new Shape3D();
  return loadInto(shape, async () => {
    const base = new URL(filename, document.baseURI);
    const text = await fetchText(base);
    const v = [], vt = [], vn = [], materials = new Map(), groups = new Map();
    const group = (name) => { if (!groups.has(name)) groups.set(name, { pos: [], uv: [], nrm: [] }); return groups.get(name); };
    let current = group(null);
    const pending = [];
    const index = (list, i) => list[i > 0 ? i - 1 : list.length + i];
    for (const line of text.split("\n")) {
      const words = line.trim().split(/\s+/);
      const kind = words[0];
      if (kind === "v") v.push([+words[1], +words[2], +words[3]]);
      else if (kind === "vt") vt.push([+words[1], words.length > 2 ? 1 - +words[2] : 0]);
      else if (kind === "vn") vn.push([+words[1], +words[2], +words[3]]);
      else if (kind === "f") {
        const corners = words.slice(1).map((word) => {
          const f = word.split("/");
          return [index(v, +f[0]), f[1] && vt.length ? index(vt, +f[1]) : [0, 0], f[2] && vn.length ? index(vn, +f[2]) : null];
        });
        for (let i = 2; i < corners.length; i++) {
          const tri = [corners[0], corners[i - 1], corners[i]];
          let normals = tri.map((c) => c[2]);
          if (normals.includes(null)) {
            const n = v3.cross(v3.sub(tri[1][0], tri[0][0]), v3.sub(tri[2][0], tri[0][0]));
            normals = [n, n, n];
          }
          tri.forEach((c, k) => {
            current.pos.push(c[0][0] + a.translate[0], c[0][1] + a.translate[1], c[0][2] + a.translate[2]);
            current.uv.push(...c[1]);
            current.nrm.push(...normals[k]);
          });
        }
      } else if (kind === "usemtl") current = group(words.slice(1).join(" "));
      else if (kind === "mtllib") {
        const url = new URL(words.slice(1).join(" "), base);
        pending.push(fetchText(url).then((mtl) => parseMTL(mtl, url, materials), () => console.warn("ObjModel3D: cannot load " + url)));
      }
    }
    await Promise.all(pending);
    const everything = [];
    for (const [name, g] of groups) {
      if (!g.pos.length) continue;
      everything.push(...g.pos);
      const material = materials.get(name) || {};
      const color = rgba(material.color || a.color), col = [];
      for (let i = 0; i < g.pos.length / 3; i++) col.push(...color);
      shape._add(g.pos, g.nrm, g.uv, col, material.texture || null);
    }
    if (a.stats) printStats(String(filename).split("/").pop(), everything);
  });
}

const kids = (element, name) => Array.from(element.children).filter((c) => c.localName === name);
const kid = (element, name) => kids(element, name)[0] || null;
const below = (element, name) => Array.from(element.getElementsByTagName("*")).filter((c) => c.localName === name);
const numbers = (element) => (element.textContent || "").trim().split(/\s+/).filter(Boolean).map(Number);
const ref = (element, attribute) => (element.getAttribute(attribute) || "").replace(/^#/, "");

/**
 * A model loaded from a Collada .dae file.
 * It loads in the background and is invisible until it arrives; `await model.ready` to wait.
 */
export function ColladaModel3D(filename, ...args) {
  const a = parseArgs(args, { stats: false });
  needDevice();
  const shape = new Shape3D();
  return loadInto(shape, async () => {
    const base = new URL(filename, document.baseURI);
    const root = new DOMParser().parseFromString(await fetchText(base), "application/xml").documentElement;
    if (below(root, "parsererror").length) fail("cannot read the Collada file " + JSON.stringify(filename));
    const up = below(root, "up_axis")[0];
    const zUp = !!up && up.textContent.trim() === "Z_UP";

    const images = new Map();
    for (const image of below(root, "image")) {
      const init = below(image, "init_from")[0];
      if (init && init.textContent.trim()) images.set(image.getAttribute("id"), init.textContent.trim());
    }
    const effects = new Map();
    for (const effect of below(root, "effect")) {
      const result = {};
      const params = new Map(below(effect, "newparam").map((p) => [p.getAttribute("sid"), p]));
      const diffuse = below(effect, "diffuse")[0];
      if (diffuse) {
        const color = kid(diffuse, "color"), texture = kid(diffuse, "texture");
        if (color) result.color = numbers(color).slice(0, 3);
        if (texture) {
          let name = texture.getAttribute("texture");
          for (let i = 0; i < 3 && !images.has(name) && params.has(name); i++) {       // sampler -> surface -> image
            const inner = below(params.get(name), "source")[0] || below(params.get(name), "init_from")[0];
            if (!inner) break;
            name = inner.textContent.trim();
          }
          if (images.has(name)) result.texture = new URL(images.get(name).replace(/^file:\/\//, ""), base).href;
        }
      }
      effects.set(effect.getAttribute("id"), result);
    }
    const materials = new Map();
    for (const material of below(root, "material")) {
      const instance = kid(material, "instance_effect");
      if (instance) materials.set(material.getAttribute("id"), effects.get(ref(instance, "url")) || {});
    }
    const geometries = new Map(below(root, "geometry").map((g) => [g.getAttribute("id"), g]));
    const nodes = new Map(below(root, "node").map((n) => [n.getAttribute("id"), n]));
    const groups = new Map();        // color + texture -> { color, texture, pos, uv, nrm }

    const readGeometry = (geometry, matrix, bindings) => {
      const mesh = kid(geometry, "mesh");
      if (!mesh) return;
      const sources = new Map();
      for (const source of kids(mesh, "source")) {
        const array = kid(source, "float_array"), accessor = below(source, "accessor")[0];
        if (array) sources.set(source.getAttribute("id"), { data: numbers(array), stride: accessor ? +(accessor.getAttribute("stride") || 3) : 3 });
      }
      const vertexInputs = new Map();
      for (const vertices of kids(mesh, "vertices")) {
        vertexInputs.set(vertices.getAttribute("id"), kids(vertices, "input").map((i) => [i.getAttribute("semantic"), ref(i, "source")]));
      }
      for (const primitive of Array.from(mesh.children)) {
        const kind = primitive.localName;
        if (!["triangles", "polylist", "polygons"].includes(kind)) continue;
        const offsets = {};
        let stride = 0;
        for (const input of kids(primitive, "input")) {
          const offset = +(input.getAttribute("offset") || 0);
          stride = Math.max(stride, offset + 1);
          const semantic = input.getAttribute("semantic"), source = ref(input, "source");
          if (semantic === "VERTEX") {
            for (const [inner, innerSource] of vertexInputs.get(source) || []) if (!(inner in offsets)) offsets[inner] = [offset, innerSource];
          } else offsets[semantic] = [offset, source];
        }
        if (!offsets.POSITION || !sources.has(offsets.POSITION[1])) continue;
        const polygons = [];
        const split = (list) => { const out = []; for (let i = 0; i + stride <= list.length; i += stride) out.push(list.slice(i, i + stride)); return out; };
        if (kind === "polygons") {
          for (const p of kids(primitive, "p")) polygons.push(split(numbers(p)));
        } else {
          const p = kid(primitive, "p");
          if (!p) continue;
          const indices = split(numbers(p));
          const vcount = kid(primitive, "vcount");
          const counts = kind === "triangles" ? new Array(Math.floor(indices.length / 3)).fill(3) : vcount ? numbers(vcount) : [];
          let start = 0;
          for (const count of counts) { polygons.push(indices.slice(start, start + count)); start += count; }
        }
        const symbol = primitive.getAttribute("material");
        const material = materials.get(bindings.get(symbol) || symbol) || {};
        const color = material.color || [0.5, 0.5, 0.5], key = color.join() + "|" + (material.texture || "");
        if (!groups.has(key)) groups.set(key, { color, texture: material.texture || null, pos: [], uv: [], nrm: [] });
        const g = groups.get(key);
        const fetchVec = (semantic, corner, size) => {
          const s = sources.get(offsets[semantic][1]), i = corner[offsets[semantic][0]] * s.stride;
          return s.data.slice(i, i + size);
        };
        const point = (p) => [matrix[0] * p[0] + matrix[4] * p[1] + matrix[8] * p[2] + matrix[12],
                              matrix[1] * p[0] + matrix[5] * p[1] + matrix[9] * p[2] + matrix[13],
                              matrix[2] * p[0] + matrix[6] * p[1] + matrix[10] * p[2] + matrix[14]];
        const direction = (p) => [matrix[0] * p[0] + matrix[4] * p[1] + matrix[8] * p[2],
                                  matrix[1] * p[0] + matrix[5] * p[1] + matrix[9] * p[2],
                                  matrix[2] * p[0] + matrix[6] * p[1] + matrix[10] * p[2]];
        const hasNormals = offsets.NORMAL && sources.has(offsets.NORMAL[1]);
        const hasUV = offsets.TEXCOORD && sources.has(offsets.TEXCOORD[1]);
        for (const polygon of polygons) {
          for (let i = 2; i < polygon.length; i++) {
            const corners = [polygon[0], polygon[i - 1], polygon[i]];
            const tri = corners.map((c) => point(fetchVec("POSITION", c, 3)));
            const flat = v3.cross(v3.sub(tri[1], tri[0]), v3.sub(tri[2], tri[0]));
            corners.forEach((c, k) => {
              g.pos.push(...tri[k]);
              g.nrm.push(...(hasNormals ? direction(fetchVec("NORMAL", c, 3)) : flat));
              if (hasUV) { const t = fetchVec("TEXCOORD", c, 2); g.uv.push(t[0], 1 - t[1]); } else g.uv.push(0, 0);
            });
          }
        }
      }
    };

    const readNode = (node, parent) => {
      let matrix = parent;
      for (const child of Array.from(node.children)) {
        const values = ["matrix", "translate", "rotate", "scale"].includes(child.localName) ? numbers(child) : [];
        if (child.localName === "matrix" && values.length === 16) {
          const t = [];                                  // Collada matrices are written row by row
          for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) t.push(values[r * 4 + c]);
          matrix = mul(matrix, t);
        } else if (child.localName === "translate" && values.length === 3) matrix = mul(matrix, translation(...values));
        else if (child.localName === "rotate" && values.length === 4) matrix = mul(matrix, rotation(values[3], values[0], values[1], values[2]));
        else if (child.localName === "scale" && values.length === 3) matrix = mul(matrix, [values[0], 0, 0, 0, 0, values[1], 0, 0, 0, 0, values[2], 0, 0, 0, 0, 1]);
      }
      for (const instance of kids(node, "instance_geometry")) {
        const geometry = geometries.get(ref(instance, "url"));
        if (!geometry) continue;
        const bindings = new Map(below(instance, "instance_material").map((b) => [b.getAttribute("symbol"), ref(b, "target")]));
        readGeometry(geometry, matrix, bindings);
      }
      for (const instance of kids(node, "instance_node")) {
        const target = nodes.get(ref(instance, "url"));
        if (target) readNode(target, matrix);
      }
      for (const child of kids(node, "node")) readNode(child, matrix);
    };

    const start = zUp ? [1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1] : IDENTITY;
    const scenes = below(root, "visual_scene");
    if (scenes.length) for (const scene of scenes) for (const node of kids(scene, "node")) readNode(node, start);
    else for (const geometry of geometries.values()) readGeometry(geometry, start, new Map());

    const everything = [];
    for (const g of groups.values()) {
      everything.push(...g.pos);
      const color = rgba(g.color), col = [];
      for (let i = 0; i < g.pos.length / 3; i++) col.push(...color);
      shape._add(g.pos, g.nrm, g.uv, col, g.texture);
    }
    if (a.stats) printStats(String(filename).split("/").pop(), everything);
  });
}

///////////////////////////////////////////////////////////////////////////
// make every function a global, like Python's "from graphics3d import *"

if (!globalThis.GRAPHICS3D_NO_GLOBALS) {
  for (const [name, value] of Object.entries(api)) globalThis[name] = value;
}
