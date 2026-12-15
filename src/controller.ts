// Runs the simulation for the page: picks an engine (WebGPU if possible, else WebGL2), keeps it
// in step with the display, applies the settings from the controls and publishes the statistics.
// The Vue components only read `settings` / `hud` and call the methods.

import { nextTick, reactive, watch } from 'vue';
import { deviceTarget, initDeviceTilt, tilt } from './deviceTilt';
import { FollowerDrive, WebGLSim, WebGPUSim, interfacialOmega, timeStepLimits, type Solver, type SimParams, type ViewMode, type Look } from './sim';

export type Motion = 'sway' | 'roll';
export type PresetName = 'mix' | 'violent' | 'sway' | 'gentle' | 'tilt';

export const PRESETS: Record<PresetName, { label: string; motion: Motion; swayAmp?: number; rollAmp?: number; initTilt: number }> = {
  mix:     { label: 'Rocking 2°: billows and breaking waves', motion: 'roll', rollAmp: 2, initTilt: 0 },
  violent: { label: 'Rocking 4°: violent mixing', motion: 'roll', rollAmp: 4, initTilt: 0 },
  sway:    { label: 'Swaying 10 cm: slow build-up', motion: 'sway', swayAmp: 0.10, initTilt: 0 },
  gentle:  { label: 'Swaying 2 cm: gentle sloshing', motion: 'sway', swayAmp: 0.02, initTilt: 0 },
  tilt:    { label: 'Release from 8° tilt (no forcing)', motion: 'sway', swayAmp: 0, initTilt: 8 },
};
const PRESET_LIQUIDS = { mu2: 0.030, rho2: 850, sigma: 0.05, L: 1.0, H: 0.25 };

/** What the controls show. Amplitudes are kept per motion type so switching back restores them. */
export const settings = reactive({
  preset: 'mix' as PresetName,
  motion: 'roll' as Motion,
  amp: { sway: 0.05, roll: 2 },
  period: 6.5,
  mu2: 0.030, rho2: 850, sigma: 0.05,
  L: 1.0, H: 0.25, nx: 512,
  initTilt: 0,
  view: 0 as ViewMode,
  look: 'classic' as Look,
  shafts: 0.2,
  speed: 1,
  /** time-step limits: advective Courant number, and factor on the capillary limit */
  cfl: 0.5, capf: 1.41,
  running: true,
});

/** Read-outs under the simulation. */
export const hud = reactive({
  time: 0, waterDrift: 0, oilDrift: 0, maxSpeed: 0,
  speedRatio: 1, fps: 0, stepsPerFrame: 0,
  /** last time step (s) and the limit that set it */
  dt: 0, dtLimit: '–',
  grid: '–', engine: '–',
  error: '',
  /** changing it makes the stage render a new <canvas> element */
  canvasKey: 0,
  profile: '',
  profiling: false,
});

let sim: Solver | null = null;      // deliberately not reactive: it holds GPU objects
let canvas: HTMLCanvasElement;
let getCanvas: () => HTMLCanvasElement;

// ---------- parameters ----------

/**
 * Tank motion from the device's motion sensors, used instead of the sway and roll when on. The
 * tank turns 1:1 with the device, so the liquids feel Earth's gravity (9.81 m/s²) from the
 * direction the device measures. The turn is smoothed over about a second and the rotation's own
 * inertial forces are left out (see drive.ts for why).
 */
const deviceDrive = new FollowerDrive(4, 20, false);


/**
 * Period of the lowest internal wave from linear theory, lengthened by 1.2% for the viscous
 * boundary layers (measured in this solver).
 */
export function resonantPeriod(): number {
  const Hs = sim ? sim.Hs : settings.H;
  const w = interfacialOmega(Math.PI / settings.L, { rho1: 998, rho2: settings.rho2, h1: Hs / 2, h2: Hs / 2, sigma: settings.sigma, g: 9.81 });
  return 2 * Math.PI / w * 1.012;
}
const tunedPeriod = () => Math.round(resonantPeriod() * 10) / 10;

/** Parameters that may change while the simulation runs. */
function liveParams(): Partial<SimParams> {
  return {
    rho2: settings.rho2, mu2: settings.mu2, sigma: settings.sigma, period: settings.period,
    cfl: settings.cfl, capf: settings.capf,
    swayAmp: tilt.active ? 0 : settings.motion === 'sway' ? settings.amp.sway : 0,
    rollAmp: tilt.active ? 0 : settings.motion === 'roll' ? settings.amp.roll : 0,
    drive: tilt.active ? deviceDrive : null,
  };
}
/** All parameters; tank size, resolution and the initial state need a reset. */
function allParams(): Partial<SimParams> {
  // ?coarse=N in the address sets the WebGPU coarsest multigrid level size (for profiling)
  const coarse = Number(new URLSearchParams(location.search).get('coarse'));
  return { ...liveParams(), ...(coarse > 0 ? { coarseCells: coarse } : {}), L: settings.L, H: settings.H, nx: settings.nx, init: 'flat', initTilt: settings.initTilt, initWaveAmp: 0, ramp: 0 };
}

function applyLive(): void { if (sim) Object.assign(sim.p, liveParams()); }

export function restart(): void {
  if (!sim) return;
  sim.reset(allParams());
  hud.grid = sim.nx + ' × ' + sim.ny;
  hud.engine = sim.backend === 'webgpu' ? 'WebGPU' : 'WebGL2';
}

/** Reset to the initial state (a level interface). */
export function resetFlat(): void {
  settings.initTilt = 0;
  restart();
}

export function tuneToResonance(): void { settings.period = tunedPeriod(); }

export function applyPreset(name: PresetName): void {
  const p = PRESETS[name];
  settings.preset = name;
  settings.motion = p.motion;
  if (p.swayAmp !== undefined) settings.amp.sway = p.swayAmp;
  if (p.rollAmp !== undefined) settings.amp.roll = p.rollAmp;
  Object.assign(settings, PRESET_LIQUIDS, { initTilt: p.initTilt });
  restart();
  settings.period = tunedPeriod();   // after the reset, so it uses the simulated tank height
}

// Device control: once the first reading arrives, start again with the interface level with the
// real world, so switching on does not overturn the liquids (initTilt is limited to ±60°).
watch(() => tilt.ready, ready => {
  if (!ready || !sim) return;
  const th = deviceTarget().th;
  settings.initTilt = Math.max(-60, Math.min(60, -th * 180 / Math.PI));
  applyLive();
  restart();
  deviceDrive.hold(sim.time, th);
});
watch(() => tilt.active, on => {
  if (!on) settings.initTilt = 0;
  applyLive();
});

watch(() => [settings.motion, settings.amp.sway, settings.amp.roll, settings.period, settings.mu2, settings.rho2, settings.sigma, settings.cfl, settings.capf], applyLive);
watch(() => [settings.L, settings.H, settings.nx], (now, before) => {
  if (now.every((v, i) => v === before[i])) return;
  restart();
  settings.period = tunedPeriod();
});

// ---------- main loop ----------
// Each frame advances the simulation by the elapsed real time × playback speed, but never by more
// than `cap` steps. The cap adapts so the page stays responsive (about 30 fps or better).

const loop = {
  last: 0,
  cap: 4,                 // max steps per frame (WebGL) or per batch (WebGPU)
  inflight: 0,            // WebGPU batches submitted but not finished
  frames: 0, fpsStart: 0, fpsFrames: 0,
  stepsAvg: 0, speedAvg: 1,
};

function advanceWebGPU(s: WebGPUSim, target: number): number {
  // WebGPU never blocks the page, so limit the queued work ourselves: at most two batches in
  // flight, each sized so the GPU finishes it in about 25 ms.
  if (loop.inflight >= 2) return 0;
  s.computeStatsAsync();
  const n = s.advance(target, loop.cap);
  loop.inflight++;
  const submitted = performance.now();
  s.dev.queue.onSubmittedWorkDone().catch(() => {}).then(() => {
    loop.inflight = Math.max(0, loop.inflight - 1);
    const ms = performance.now() - submitted;
    if (ms > 45 && loop.cap > 1) loop.cap = Math.max(1, Math.floor(loop.cap * 0.8));
    else if (ms < 25 && n >= loop.cap && loop.cap < 60) loop.cap++;
  });
  return n;
}

function advanceWebGL(s: Solver, target: number, frameMs: number): number {
  s.computeStatsAsync();
  const n = s.advance(target, loop.cap);
  // WebGL also runs asynchronously, so judge the load by the real time between frames
  // (which includes GPU time), not by how long the CPU took to queue the work.
  if (frameMs > 45 && loop.cap > 1) loop.cap = Math.max(1, Math.floor(loop.cap * 0.8));
  else if (frameMs < 30 && n >= loop.cap && loop.cap < 40) loop.cap++;
  return n;
}

function fitCanvas(): void {
  // the layout size, not getBoundingClientRect(): the stage may be rotated by CSS on phones
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
}

/** Scale so the tank fits at its largest roll angle and sway, centred on the pivot. */
function draw(s: Solver): void {
  fitCanvas();
  const p = s.p, m = s.motion(s.time);
  const margin = 0.04 * p.L, maxRoll = p.rollAmp * Math.PI / 180;
  const halfW = p.L / 2 * Math.cos(maxRoll) + s.Hs / 2 * Math.sin(maxRoll) + Math.abs(p.swayAmp) + margin;
  const halfH = s.Hs / 2 * Math.cos(maxRoll) + p.L / 2 * Math.sin(maxRoll) + margin;
  // the acrylic looks draw a floor under the tank: leave room for it below
  const floor = settings.look !== 'classic' && settings.view === 0 ? 0.06 * p.L : 0;
  const scale = Math.max(2 * halfW / canvas.width, (2 * halfH + floor) / canvas.height);   // metres per pixel
  s.render({
    res: [canvas.width, canvas.height], view: [-canvas.width * scale / 2, -canvas.height * scale / 2 - floor / 2, scale],
    X: m.X, th: m.th, mode: settings.view, wall: Math.max(3 * scale, 0.008 * p.L),
    look: settings.look, shafts: settings.shafts,
  });
}

function publishStats(s: Solver, now: number): void {
  loop.fpsFrames++;
  if (now - loop.fpsStart >= 500) {
    hud.fps = loop.fpsFrames * 1000 / (now - loop.fpsStart);
    loop.fpsFrames = 0; loop.fpsStart = now;
  }
  if (++loop.frames % 6) return;   // the read-outs need not change every frame
  const st = s.stats, cells = s.nx * s.ny;
  hud.time = s.time;
  hud.waterDrift = (st.vol1 - st.vol0) / st.vol0;
  hud.oilDrift = ((cells - st.vol1) - (cells - st.vol0)) / (cells - st.vol0);
  hud.maxSpeed = st.umax;
  hud.dt = s.dtLast;
  // the tightest limit (steps are a little shorter: a frame's time is split into equal steps)
  const l = timeStepLimits(s.p, s.h, st.umax), m = Math.min(l.capillary, l.viscous, l.advective);
  hud.dtLimit = m === l.advective ? 'flow speed (CFL)' : m === l.capillary ? 'capillary' : 'viscous';
  hud.stepsPerFrame = settings.running ? loop.stepsAvg : 0;
  hud.speedRatio = loop.speedAvg;
}

function frame(now: number): void {
  try {
    const frameMs = now - loop.last;
    loop.last = now;
    if (sim && tilt.active) { const d = deviceTarget(); deviceDrive.setTarget(sim.time, d.th, d.accel); }
    if (sim && settings.running && !hud.profiling) {
      const target = Math.min(0.05, frameMs / 1000) * settings.speed;   // at most 50 ms of real time per frame
      const t0 = sim.time;
      const n = sim instanceof WebGPUSim ? advanceWebGPU(sim, target) : advanceWebGL(sim, target, frameMs);
      loop.stepsAvg = 0.9 * loop.stepsAvg + 0.1 * n;
      loop.speedAvg = 0.9 * loop.speedAvg + 0.1 * (sim.time - t0) / Math.max(frameMs / 1000, 1e-3);
    }
    // a blown-up flow (NaN or infinite speeds) would stop the clock for good: start again
    if (sim && (!Number.isFinite(sim.time) || !Number.isFinite(sim.stats.umax))) {
      console.warn('The simulation became unstable; restarting.');
      hud.error = '';
      restart();
      if (tilt.active) { const d = deviceTarget(); deviceDrive.hold(sim.time, d.th); }
    }
    if (sim) { draw(sim); publishStats(sim, now); }
  } catch (e) { console.error(e); }
  requestAnimationFrame(frame);
}

// ---------- profiling ----------

export async function runProfile(): Promise<void> {
  if (!sim || hud.profiling) return;
  hud.profiling = true;
  try {
    if (sim instanceof WebGPUSim) await sim.dev.queue.onSubmittedWorkDone();
    const r = await sim.profile(20);
    const ms = (x: number) => x.toFixed(2);
    hud.profile = [
      'GPU: ' + r.renderer,
      'grid ' + r.grid + ', dt ' + (r.dt * 1000).toFixed(2) + ' ms',
      'per step ≈ ' + ms(r.perStepEstimateMs) + ' ms, ' + r.passesPerStep + ' passes',
      '  interface (VOF): ' + ms(r.vof.ms) + ' ms / ' + r.vof.passes + ' passes',
      '  curvature: ' + ms(r.curvature.ms) + ' ms / ' + r.curvature.passes,
      '  coefficients: ' + ms(r.coefficients.ms) + ' ms / ' + r.coefficients.passes,
      '  momentum ×2: ' + ms(r.momentum.ms) + ' ms / ' + r.momentum.passes + ' each',
      '  multigrid V-cycle ×3: ' + ms(r.vcycle.ms) + ' ms / ' + r.vcycle.passes + ' each',
      '  correction ×2: ' + ms(r.correction.ms) + ' ms / ' + r.correction.passes + ' each',
      'smoothing sweep per level (ms): ' + r.smoothPerLevel.map(l => l.level + ' ' + ms(l.msPerSweep)).join(', '),
      'empty pass: ' + r.emptyPassUs.toFixed(1) + ' µs, full-grid pass: ' + r.fullGridPassUs.toFixed(1) + ' µs',
    ].join('\n');
  } catch (e) {
    hud.profile = String(e);
  } finally {
    hud.profiling = false;
    loop.last = performance.now();
  }
}

// ---------- start-up ----------

export const usingWebGLOnly = () => location.hash === '#webgl';

/** Switch engines by reloading with or without #webgl. */
export function toggleEngine(): void {
  location.hash = usingWebGLOnly() ? '' : 'webgl';
  location.reload();
}

/** A canvas that has had a WebGPU context cannot get a WebGL one, so ask for a new element. */
async function freshCanvas(): Promise<void> {
  hud.canvasKey++;
  await nextTick();
  canvas = getCanvas();
}

async function startWebGL(): Promise<Solver | null> {
  for (let attempt = 0; attempt < 6; attempt++) {   // the browser may need a moment to restart its GPU process
    await freshCanvas();
    const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, preserveDrawingBuffer: false });
    if (gl) {
      hud.error = '';
      try { return new WebGLSim(gl, allParams()); }
      catch (e) { hud.error = 'This simulation needs WebGL2 with floating-point render targets. ' + (e as Error).message; throw e; }
    }
    await new Promise(r => setTimeout(r, 1000));
  }
  hud.error = 'This simulation needs WebGPU or WebGL2, which this browser does not provide.';
  return null;
}

/**
 * Start on the stage's canvas: WebGPU compute when available (add #webgl to the address to force
 * WebGL2), otherwise WebGL2. If the WebGPU device is lost or reports an error later, continue on
 * WebGL2 from a fresh start.
 */
export async function start(canvasElement: () => HTMLCanvasElement): Promise<void> {
  getCanvas = canvasElement;
  canvas = getCanvas();
  initDeviceTilt();
  fitCanvas();
  if (navigator.gpu && !usingWebGLOnly()) {
    try { sim = await WebGPUSim.create(allParams(), canvas); }
    catch (e) { console.warn('WebGPU unavailable, using WebGL2:', e); sim = null; }
  }
  if (sim instanceof WebGPUSim) {
    let switched = false;
    const fallBack = (why: string) => {
      if (switched) return;
      switched = true;
      console.warn('WebGPU failed, switching to WebGL2:', why);
      sim = null; loop.inflight = 0;
      startWebGL().then(s => { if (s) { sim = s; restart(); } });
    };
    sim.dev.lost.then(info => fallBack(info.message));
    sim.dev.onuncapturederror = e => fallBack(e.error.message);
  } else {
    sim = await startWebGL();
    if (!sim) return;
  }
  applyPreset(settings.preset);
  loop.last = loop.fpsStart = performance.now();
  requestAnimationFrame(frame);
  (window as unknown as { __sim: () => Solver | null }).__sim = () => sim;   // for debugging from the console
}
