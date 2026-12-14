// Settings shared by both engines for the "acrylic" look: a clear acrylic block, translucent
// dyed water and clear oil, lit by a lamp above the tank.
//
// The lighting is computed every frame in three steps:
//   1. smooth the volume fraction a little, so interface normals are not stair-stepped (into a
//      half-float texture, which the rays read through the texture unit's bilinear filter); find
//      per column the band of rows where the two liquids mix (rays skip straight through the rest);
//      and per cell how far a ray can go without meeting the oil/water boundary (the Chebyshev
//      distance to the nearest cell it passes within half a cell of), so that rays cross clear
//      liquid in long steps and take half-cell steps only next to the boundary;
//   2. for each texel of a light texture, trace `rays` rays back towards the lamp: each ray bends at
//      the oil/water boundary (Snell's law, Fresnel loss, total internal reflection) and is absorbed
//      by the blue dye. Where it meets the acrylic (lid, side walls or base) it splits: the part the
//      slab lets through (liquid → acrylic → air, Fresnel at both faces, total internal reflection)
//      looks out into the room in the direction Snell's law gives, and the rest is reflected back
//      into the liquid and traced on. The light is the sum of the lamp's brightness over all the
//      exit directions, so where the boundary bends many rays onto the lamp the light is focused
//      into caustics, and under drops and overhangs it is shadowed. (Lamp light that enters through
//      a side wall arrives at grazing incidence and is mostly reflected: a separate fan of rays for
//      it changed the picture by under 1/255 on average and tripled the cost, so it is left out.)
//      A ray stops after its fourth meeting with the acrylic, when under 10% of it is left, or after
//      150 steps (only rays trapped by total internal reflection get that far, and they carry next
//      to no light out); extra rows of the same texture hold the floor under the tank: from each
//      floor point a fan of rays goes up, refracts into the base (air → acrylic → liquid) and is
//      traced on, and rays that enter under a side wall are piped up inside the acrylic by total
//      internal reflection and leave through the top of the wall. The rays from all floor points
//      that enter the tank at the same point of the base, at the same angle, carry the same light,
//      so they are traced once, into a table of (point along the base) × (angle), which the floor
//      points then read;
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
  /** floor rows in the light texture, the deepest drop below the base they cover (× L), and the
   *  floor's extent beyond each end of the tank (× L) */
  floorRows: 16, floorDepth: 0.12, floorMargin: 0.05,
  /** rays per floor point, over ± this angle (rad) round straight up */
  floorRays: 64, floorSpread: 1.2,
};

/** Light texture size: twice the grid resolution for coarse grids, the grid itself above 256 cells.
 *  The texture has ACRYLIC.floorRows more rows above these, for the floor. */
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
