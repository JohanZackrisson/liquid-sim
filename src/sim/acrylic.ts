// Settings shared by both engines for the "acrylic" look: a clear acrylic block, translucent
// dyed water and clear oil, lit by a lamp above the tank.
//
// The lighting is computed every frame in three steps:
//   1. smooth the volume fraction a little, so interface normals are not stair-stepped, and find
//      per column the band of rows where the two liquids mix (rays skip straight through the rest);
//   2. for each texel of a light texture, trace `rays` rays back towards the lamp: each ray bends at
//      the oil/water boundary (Snell's law, Fresnel loss, total internal reflection), is absorbed by
//      the blue dye, and leaves through the flat lid into air. The light is the sum over rays of the
//      lamp's brightness in the exit direction, so where the boundary bends many rays onto the lamp
//      the light is focused into caustics, and under drops and overhangs it is shadowed;
//   3. blur that texture very slightly, then shade every pixel: the backdrop seen through the
//      liquids (Beer-Lambert) plus the lamp light scattered by the dye, and a thin meniscus line.

export type Look = 'classic' | 'acrylic' | 'acrylic-dark';

export const ACRYLIC = {
  /** angular radius of the lamp (rad) and half-width of the fan of rays traced towards it */
  lampSigma: 0.05, spread: 0.35, rays: 32,
  /** share of the light from a broad, even sky (fills the lamp's shadows) */
  fill: 0.4,
  /** the real oil/water index difference makes a very weak lens; this exaggerates it */
  refractionBoost: 2.0,
  /** tilt of the boundary normal from unresolved capillary ripples */
  ripple: 0.1,
  /** final blur of the light texture, in texels */
  soften: 0.6,
  /** how much of the lamp light the dye scatters towards the viewer, grey / dark backdrop */
  scatter: { light: 0.25, dark: 0.9 },
  /** acrylic wall thickness as a fraction of the tank length */
  wall: 0.012,
};

/** Light texture size: twice the grid resolution for coarse grids, the grid itself above 256 cells. */
export function lightGridSize(nx: number, ny: number): [number, number] {
  const s = nx <= 256 ? 2 : 1;
  return [nx * s, ny * s];
}

/**
 * Height (lab frame, origin at the pivot) of the floor drawn under the tank: just below the lowest
 * point the base reaches at the largest tilt (degrees), so the rocking tank never touches it.
 */
export function floorLevel(L: number, Hs: number, pivotY: number, tiltDeg: number, metresPerPixel: number): number {
  const r = Math.abs(tiltDeg) * Math.PI / 180;
  return -(pivotY * Hs * Math.cos(r) + L / 2 * Math.sin(r)) - Math.max(ACRYLIC.wall * L, 3 * metresPerPixel) - 0.012 * L;
}
