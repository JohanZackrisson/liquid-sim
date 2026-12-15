// The externally driven tank motion (phone tilt) in src/sim/drive.ts and its hook in physics.ts.
import { describe, expect, it } from 'vitest';
import { FollowerDrive } from '../../src/sim/drive';
import { DEFAULTS, bodyForcing, tankMotion } from '../../src/sim/physics';

const deg = Math.PI / 180;

describe('FollowerDrive', () => {
  it('gives plain gravity at rest', () => {
    const d = new FollowerDrive();
    const f = d.forcing(1);
    expect(f.G[0]).toBeCloseTo(0, 12);
    expect(f.G[1]).toBeCloseTo(-9.81, 12);
    expect(f.thd).toBe(0);
    expect(f.thdd).toBe(0);
  });

  it('settles on the target angle and gravity turns with it', () => {
    const d = new FollowerDrive(12);
    d.setTarget(0, 20 * deg);
    expect(d.angleAt(0)).toBeCloseTo(0, 12);
    expect(d.angleAt(2)).toBeCloseTo(20 * deg, 6);
    const f = d.forcing(2);
    expect(f.G[0]).toBeCloseTo(-9.81 * Math.sin(20 * deg), 5);
    expect(f.G[1]).toBeCloseTo(-9.81 * Math.cos(20 * deg), 5);
  });

  it('reports rate and acceleration that match the angle (finite differences)', () => {
    const d = new FollowerDrive(9);
    d.setTarget(0, 0.4);
    d.setTarget(0.1, -0.3);   // re-targeting mid-motion keeps angle and rate continuous
    for (const t of [0.11, 0.17, 0.4, 1]) {
      const e = 1e-5, f = d.forcing(t);
      const rate = (d.angleAt(t + e) - d.angleAt(t - e)) / (2 * e);
      const acc = (d.forcing(t + e).thd - d.forcing(t - e).thd) / (2 * e);
      expect(f.thd).toBeCloseTo(rate, 5);
      expect(f.thdd).toBeCloseTo(acc, 3);
    }
  });

  it('takes the short way round across ±180°', () => {
    const d = new FollowerDrive();
    d.hold(0, 170 * deg);
    d.setTarget(0, -170 * deg);
    expect(d.angleAt(5)).toBeCloseTo(190 * deg, 6);
  });

  it('adds the shaking force with a short lag', () => {
    const d = new FollowerDrive(12, 40);
    d.setTarget(0, 0, [3, -1]);
    expect(d.forcing(0).G[0]).toBeCloseTo(0, 12);
    expect(d.forcing(1).G[0]).toBeCloseTo(3, 6);
    expect(d.forcing(1).G[1]).toBeCloseTo(-10.81, 6);
  });

  it('leaves out the rotation terms when asked, keeping gravity turning', () => {
    const d = new FollowerDrive(4, 20, false);
    d.setTarget(0, 0.5);
    const f = d.forcing(0.3);
    expect(f.thd).toBe(0);
    expect(f.thdd).toBe(0);
    const th = d.angleAt(0.3);
    expect(th).toBeGreaterThan(0);
    expect(f.G[0]).toBeCloseTo(-9.81 * Math.sin(th), 12);
  });

  it('survives a restart of the simulation clock', () => {
    const d = new FollowerDrive();
    d.setTarget(5, 0.2);
    d.setTarget(0, 0.2);
    expect(Number.isFinite(d.forcing(0.5).G[0])).toBe(true);
  });
});

describe('physics with a drive', () => {
  it('takes the body forces from the drive and draws the tank still', () => {
    const d = new FollowerDrive();
    d.hold(0, 10 * deg);
    const p = { ...DEFAULTS, rollAmp: 4, swayAmp: 0.1, drive: d };
    const f = bodyForcing(p, 0.25, 1.3);
    expect(f.G[0]).toBeCloseTo(-9.81 * Math.sin(10 * deg), 12);
    expect(f.pivot).toEqual([p.L / 2, p.pivotY * 0.25]);
    expect(tankMotion(p, 1.3)).toEqual({ X: 0, Xdd: 0, th: 0, thd: 0, thdd: 0 });
  });

  it('matches the sinusoidal roll for the same angle', () => {
    // a drive held at the roll's angle gives the same gravity as the roll at that instant
    const p = { ...DEFAULTS, rollAmp: 3, period: 4 };
    const t = 1, m = tankMotion(p, t), roll = bodyForcing(p, 0.25, t);
    const d = new FollowerDrive();
    d.hold(0, m.th);
    const driven = bodyForcing({ ...p, drive: d }, 0.25, t);
    expect(driven.G[0]).toBeCloseTo(roll.G[0], 12);
    expect(driven.G[1]).toBeCloseTo(roll.G[1], 12);
  });
});
