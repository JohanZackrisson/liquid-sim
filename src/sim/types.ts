// What the page needs from a solver; implemented by WebGLSim and WebGPUSim.

import type { SimParams, TankMotion } from './physics';
import type { Look } from './acrylic';

/** Totals over the whole tank, in cell units: vol1 = water cells now, vol0 = at the start. */
export interface SimStats {
  vol1: number; vol0: number;
  /** kinetic energy per unit depth (J/m) */
  ke: number;
  /** largest face speed (m/s) */
  umax: number;
  /** worst amount by which a volume fraction left [0, 1] */
  over: number;
}

/** 0: liquids, 1: vorticity overlay, 2: speed overlay */
export type ViewMode = 0 | 1 | 2;

export interface RenderView {
  /** canvas size in pixels */
  res: [number, number];
  /** lab position of pixel (0, 0), and metres per pixel */
  view: [x0: number, y0: number, scale: number];
  /** sway displacement (m) and roll angle (rad) to draw the tank at */
  X: number; th: number;
  mode: ViewMode;
  /** drawn wall thickness (m) */
  wall: number;
  /** how the liquids are drawn (default 'classic'); the overlays always use the classic look */
  look?: Look;
  /** strength of the light shafts in the acrylic look, 0–1 */
  shafts?: number;
}

export type FieldName = 'F' | 'U' | 'V' | 'P' | 'K';
export interface Field { data: Float32Array; w: number; h: number; rgba: Float32Array | null }

export interface PhaseTiming { ms: number; passes: number }
export interface ProfileResult {
  vof: PhaseTiming; curvature: PhaseTiming; coefficients: PhaseTiming;
  momentum: PhaseTiming; vcycle: PhaseTiming; correction: PhaseTiming;
  smoothPerLevel: { level: string; msPerSweep: number }[];
  emptyPassUs: number; fullGridPassUs: number;
  perStepEstimateMs: number; passesPerStep: number;
  grid: string; dt: number; renderer: string;
}

export interface Solver {
  readonly backend: 'webgl2' | 'webgpu';
  /** current parameters; the forcing and liquid properties may be changed between steps */
  p: SimParams;
  nx: number; ny: number; h: number; Hs: number;
  time: number; steps: number;
  /** length of the last step (s) */
  dtLast: number;
  stats: SimStats;
  reset(opts?: Partial<SimParams>): void;
  step(dt: number): void;
  /** run equal stable steps covering T seconds (at most maxSteps); returns the number taken */
  advance(T: number, maxSteps?: number): number;
  maxStableDt(): number;
  motion(t: number): TankMotion;
  /** starts a statistics readback and returns the latest finished one, without waiting */
  computeStatsAsync(): SimStats;
  computeStats(): SimStats | Promise<SimStats>;
  readField(name: FieldName): Field | Promise<Field>;
  render(view: RenderView): void;
  profile(n?: number): ProfileResult | Promise<ProfileResult>;
}
