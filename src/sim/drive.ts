// Tank motion that follows a target set from outside (a phone's tilt and shaking).
//
// The target is updated once per display frame, but the solvers need the forcing at any time
// inside the frame, together with the rotation rate and angular acceleration (for the Euler,
// centrifugal and Coriolis terms). So the tank angle follows the target as a critically damped
// second-order system and the extra acceleration (shaking) follows its target with a first-order
// lag. Between updates the target is constant, and both responses are known in closed form, so
// forcing(t) is smooth and exact at any t.
//
// The phone turns far faster than a 1 m tank ever would: a flick of the wrist through 30° in a
// fifth of a second gives the ends of a 1 m tank several g of angular acceleration. Worse, the
// follower runs in simulated time, and the violent flow shortens the time step, so the simulation
// falls behind real time and every hand movement reaches it faster still, until it all but stops.
// So for the phone the follower is slow (omega 4/s, about 1.2 s to settle) and the rotation's own
// inertial terms (Euler, centrifugal, Coriolis) can be left out (`inertia: false`): the liquids
// then feel gravity turning, as in a tank turned slowly.

import type { Drive } from './physics';

export class FollowerDrive implements Drive {
  /** angle (rad, counter-clockwise), rate and target at time t0 */
  private th0 = 0; private thd0 = 0; private thT = 0;
  /** extra body force (m/s², tank frame) at time t0, and its target */
  private a0: [number, number] = [0, 0]; private aT: [number, number] = [0, 0];
  private t0 = 0;

  /**
   * @param omega natural frequency of the angle's response (rad/s): about 4.7/omega seconds to settle
   * @param k rate of the shaking's first-order response (1/s)
   * @param inertia include the rotation's inertial forces (report the rotation rate and acceleration)
   * @param g gravity (m/s²)
   */
  constructor(public omega = 12, public k = 40, public inertia = true, public g = 9.81) {}

  private angle(t: number): { th: number; thd: number; thdd: number } {
    const w = this.omega, tau = Math.max(0, t - this.t0), e0 = this.th0 - this.thT;
    const c = this.thd0 + w * e0, ex = Math.exp(-w * tau);
    return {
      th: this.thT + (e0 + c * tau) * ex,
      thd: (this.thd0 - w * c * tau) * ex,
      thdd: (w * w * c * tau - w * c - w * this.thd0) * ex,
    };
  }

  private extra(t: number): [number, number] {
    const f = Math.exp(-this.k * Math.max(0, t - this.t0));
    return [this.aT[0] + (this.a0[0] - this.aT[0]) * f, this.aT[1] + (this.a0[1] - this.aT[1]) * f];
  }

  /** Current tank angle (rad), e.g. for display. */
  angleAt(t: number): number { return this.angle(t).th; }

  /**
   * From time t on, follow tank angle `th` (rad, counter-clockwise relative to gravity) and the
   * extra body force `accel` (tank frame, m/s²; minus the tank's own acceleration).
   */
  setTarget(t: number, th: number, accel: [number, number] = [0, 0]): void {
    if (t < this.t0) this.t0 = t;   // the simulation was restarted: carry the state over
    const s = this.angle(t);
    this.a0 = this.extra(t);
    this.th0 = s.th; this.thd0 = s.thd; this.t0 = t;
    // take the target the short way round
    this.thT = th + 2 * Math.PI * Math.round((s.th - th) / (2 * Math.PI));
    this.aT = [accel[0], accel[1]];
  }

  /** Jump straight to a state at rest at angle th. */
  hold(t: number, th: number): void {
    this.t0 = t; this.th0 = this.thT = th; this.thd0 = 0; this.a0 = [0, 0]; this.aT = [0, 0];
  }

  forcing(t: number): { G: [number, number]; thd: number; thdd: number } {
    // gravity seen from a tank rotated counter-clockwise by th, plus the extra force
    const a = this.angle(t), x = this.extra(t), s = Math.sin(a.th), c = Math.cos(a.th);
    return { G: [-this.g * s + x[0], -this.g * c + x[1]], thd: this.inertia ? a.thd : 0, thdd: this.inertia ? a.thdd : 0 };
  }
}
