// Tilting and shaking the tank with a phone or tablet.
//
// The tank is treated as if it were inside the device: it is drawn still on the screen, and the
// device's measured specific force (DeviceMotionEvent.accelerationIncludingGravity, projected onto
// the screen) gives the gravity direction and the shaking the liquids feel. Tilt the phone to the
// right and the liquids stay level with the real world, running to the right-hand end.
//
// Browsers differ:
//   - iOS / iPadOS Safari only send motion events after DeviceMotionEvent.requestPermission(),
//     which must be called from a tap.
//   - Android browsers send them without asking (on a secure https:// page).
//   - Desktop browsers usually have no sensors; some send an event with null readings.
//   - Some older iOS versions reported accelerationIncludingGravity with the opposite sign to the
//     specification. The sign is checked against DeviceOrientationEvent's beta/gamma angles, which
//     all browsers agree on.

import { reactive } from 'vue';

type PermissionFn = () => Promise<'granted' | 'denied'>;
type WithPermission<T> = T & { requestPermission?: PermissionFn };

const G0 = 9.81;
/** below this in-plane gravity (phone lying nearly flat) the tilt direction is unreliable and held */
const MIN_INPLANE = 0.25 * G0;
/** time constant (s) separating the slow gravity direction from the quick shaking */
const GRAVITY_TAU = 0.15;

export const tilt = reactive({
  /** the device seems to have motion sensors, so the option is shown */
  available: false,
  /** the tank follows the device */
  active: false,
  /** include the device's shaking, not only its tilt */
  shake: true,
  /**
   * the tank turns by this fraction of the device's tilt: a 1 m tank tilted 15° or more overturns
   * at nearly 1 m/s, which needs time steps too short for real time
   */
  gain: 0.25,
  /** latest error or hint for the user */
  message: '',
  /** current device tilt relative to the level set by the user (degrees), for display */
  angle: 0,
  /** extra rotation (degrees, clockwise) of the drawn stage relative to the screen, set by the full-screen code */
  viewRotation: 0,
  /** the in-plane part of gravity is too small to tell a direction (device lying flat) */
  flat: false,
  /** zero point (rad), set by "Set level" */
  offset: 0,
});

const MotionEvt = (typeof window !== 'undefined' ? window.DeviceMotionEvent : undefined) as WithPermission<typeof DeviceMotionEvent> | undefined;
const OrientationEvt = (typeof window !== 'undefined' ? window.DeviceOrientationEvent : undefined) as WithPermission<typeof DeviceOrientationEvent> | undefined;
const needsPermission = typeof MotionEvt?.requestPermission === 'function';
/** Safari on iPhone / iPad (iPadOS reports itself as a Mac), where nothing arrives before permission */
const appleTouch = () => /iPhone|iPad|Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1;

// ---------- state from the sensors (device coordinates: x right, y up, z out of the screen) ----------

let last = 0;                         // time of the last motion event (ms)
const lp: [number, number, number] = [0, 0, 0];   // low-passed specific force = up direction × g
let lpReady = false;
const raw: [number, number, number] = [0, 0, 0];
let sign = 1;                         // +1: readings follow the specification (point up at rest)
let signVotes = 0;
let upFromAngles: [number, number, number] | null = null;
let th = 0;                           // tank angle relative to gravity (rad), before the offset

function screenAngle(): number {
  const so = screen.orientation?.angle;
  const a = typeof so === 'number' ? so : (window as unknown as { orientation?: number }).orientation ?? 0;
  return ((a + tilt.viewRotation) % 360) * Math.PI / 180;
}

/** Device x, y → the drawn tank's x (right) and y (up). */
function toTank(x: number, y: number): [number, number] {
  const a = screenAngle(), c = Math.cos(a), s = Math.sin(a);
  return [x * c - y * s, x * s + y * c];
}

let lastOrientation = 0;               // time of the last orientation event (ms)
/** take the first reading after switching on as level, so the tank does not lurch */
let levelPending = false;

function onOrientation(e: DeviceOrientationEvent): void {
  if (e.beta == null || e.gamma == null) return;
  const b = e.beta * Math.PI / 180, g = e.gamma * Math.PI / 180;
  // the "up" direction in device coordinates for the Z-X'-Y'' angles of the specification
  upFromAngles = [-Math.cos(b) * Math.sin(g), Math.sin(b), Math.cos(b) * Math.cos(g)];
  lastOrientation = performance.now();
}

function onMotion(e: DeviceMotionEvent): void {
  const a = e.accelerationIncludingGravity;
  if (!a || a.x == null || a.y == null || a.z == null) return;
  if (!tilt.available) tilt.available = true;
  if (!tilt.active) return;
  raw[0] = a.x; raw[1] = a.y; raw[2] = a.z;
  const now = performance.now();
  const angles = upFromAngles && now - lastOrientation < 500 ? upFromAngles : null;

  // check the sign against the orientation angles while the device is fairly still
  if (angles && Math.abs(signVotes) < 30) {
    const mag = Math.hypot(a.x, a.y, a.z);
    if (Math.abs(mag - G0) < 2) {
      const d = (a.x * angles[0] + a.y * angles[1] + a.z * angles[2]) / mag;
      if (Math.abs(d) > 0.7) signVotes += d > 0 ? 1 : -1;
      const s = signVotes < 0 ? -1 : 1;
      if (s !== sign) { sign = s; lpReady = false; }   // the average so far had the wrong sign
    }
  }

  const dt = last ? Math.min(0.2, (now - last) / 1000) : 0;
  last = now;
  const f = Math.max(0, Math.min(1, dt / GRAVITY_TAU));
  for (let i = 0; i < 3; i++) {
    const v = sign * raw[i];
    lp[i] = lpReady ? lp[i] + f * (v - lp[i]) : v;
  }
  lpReady = true;
  // Which way is up: from the orientation angles where they arrive (they need no sign check and
  // are not disturbed by shaking), otherwise from the averaged accelerometer reading.
  const [ux, uy] = angles ? toTank(G0 * angles[0], G0 * angles[1]) : toTank(lp[0], lp[1]);
  tilt.flat = Math.hypot(ux, uy) < MIN_INPLANE;
  // the tank, at angle th counter-clockwise, sees "up" at (sin th, cos th)
  if (!tilt.flat) {
    th = Math.atan2(ux, uy);
    if (levelPending) { tilt.offset = th; levelPending = false; }
  }
  tilt.angle = Math.round(wrap(th - tilt.offset) * 180 / Math.PI);
}

const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

/** Target tank angle (rad) and extra body force (m/s², tank frame) for the simulation now. */
export function deviceTarget(): { th: number; accel: [number, number] } {
  let accel: [number, number] = [0, 0];
  if (tilt.shake && lpReady) {
    // shaking: minus the quick part of the measured force, limited to 1 g (stronger shakes make
    // the flow so fast that the time step, and with it the simulation, crawls)
    const [dx, dy] = toTank(sign * raw[0] - lp[0], sign * raw[1] - lp[1]);
    const m = Math.hypot(dx, dy), lim = G0, k = m > lim ? lim / m : 1;
    accel = [-dx * k, -dy * k];
  }
  return { th: levelPending ? 0 : tilt.gain * wrap(th - tilt.offset), accel };
}

/** Take the device's present tilt as level, or (`real`) level with the real world. */
export function setLevel(real = false): void {
  tilt.offset = real ? 0 : th;
  tilt.angle = Math.round(wrap(th - tilt.offset) * 180 / Math.PI);
}

/** Turn device control on (call from a tap: iOS asks for permission) or off. */
export async function setTiltActive(on: boolean): Promise<void> {
  if (!on) { tilt.active = false; return; }
  tilt.message = '';
  if (needsPermission) {
    try {
      // both prompts in the same tap; iOS shows one dialog for motion and orientation
      const [m] = await Promise.all([MotionEvt!.requestPermission!(), OrientationEvt?.requestPermission?.().catch(() => 'denied')]);
      if (m !== 'granted') {
        tilt.message = appleTouch()
          ? 'Motion access was refused. Close and reopen the tab (or allow it in Settings › Apps › Safari › Motion & Orientation Access) and try again.'
          : 'Motion sensor access was refused. Allow "Motion sensors" in the site settings and try again.';
        return;
      }
    } catch (e) {
      tilt.message = 'Could not get motion access: ' + (e as Error).message;
      return;
    }
  }
  lpReady = false; last = 0; levelPending = true;
  tilt.active = true;
  // no events within a second: probably a desktop browser without sensors, or an insecure page
  setTimeout(() => {
    if (tilt.active && !lpReady) {
      tilt.active = false;
      tilt.message = window.isSecureContext ? 'No motion readings from this device.' : 'Motion sensors need a secure (https://) page.';
    }
  }, 1500);
}

/** Start listening; shows the option once a real reading arrives (or at once where iOS must ask first). */
export function initDeviceTilt(): void {
  if (!MotionEvt) return;
  // iOS sends nothing before permission, so offer the option on touch devices that can ask
  if (needsPermission && appleTouch()) tilt.available = true;
  window.addEventListener('devicemotion', onMotion);
  window.addEventListener('deviceorientation', onOrientation);
}
