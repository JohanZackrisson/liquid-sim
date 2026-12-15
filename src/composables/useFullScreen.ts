// Full screen for one element. Uses the Fullscreen API where it exists; iPhone Safari (and pages
// inside frames that may not go full screen) get a fallback that makes the element fill the
// browser window instead (the `.pfs` class, styled in style.css).
//
// The tank is long and low, so on phones full screen also turns it sideways:
//   - With the Fullscreen API, the screen is locked to landscape (Screen Orientation API; Chrome
//     and Firefox on Android allow this only in full screen). This also stops the screen turning
//     while the phone is tilted to steer the tank.
//   - Safari on iPhone and iPad has no orientation lock. If the window is portrait there, the
//     stage is turned 90° with CSS (`.rot`) instead, so with the phone's own rotation lock on, the
//     tank fills the screen lengthwise and stays put.

import { computed, onBeforeUnmount, onMounted, ref, watch, type Ref } from 'vue';
import { tilt } from '../deviceTilt';

type WebkitDocument = Document & {
  webkitFullscreenElement?: Element | null;
  webkitFullscreenEnabled?: boolean;
  webkitExitFullscreen?: () => void;
};
type WebkitElement = HTMLElement & { webkitRequestFullscreen?: () => void };
type LockableOrientation = ScreenOrientation & { lock?: (o: string) => Promise<void> };

const touchDevice = () => matchMedia('(pointer: coarse)').matches;

/** Lock the screen to landscape (keeping the current landscape side). Resolves to whether it worked. */
async function lockLandscape(): Promise<boolean> {
  const o = screen.orientation as LockableOrientation | undefined;
  if (!o?.lock) return false;
  try {
    await o.lock(o.type.startsWith('landscape') ? o.type : 'landscape-primary');
    return true;
  } catch {
    return false;   // not supported, not in full screen, or a large-screen device that refuses
  }
}

export function useFullScreen(target: Ref<HTMLElement | null>) {
  const doc = document as WebkitDocument;
  const fillingWindow = ref(false);
  const apiFullScreen = ref(false);
  const isFull = computed(() => fillingWindow.value || apiFullScreen.value);
  /** the screen orientation is locked (only possible in API full screen) */
  const orientationLocked = ref(false);
  const portrait = ref(false);
  /** the stage is turned sideways with CSS (window-filling full screen on a portrait phone) */
  const rotated = computed(() => fillingWindow.value && portrait.value && touchDevice());
  watch(rotated, r => { tilt.viewRotation = r ? 90 : 0; }, { immediate: true });
  const portraitQuery = matchMedia('(orientation: portrait)');
  const onPortrait = () => { portrait.value = portraitQuery.matches; };
  onPortrait();

  const fillWindow = (on: boolean) => {
    fillingWindow.value = on;
    document.body.classList.toggle('pfs-on', on);
  };

  function toggle(): void {
    const el = target.value as WebkitElement | null;
    if (!el) return;
    if (fillingWindow.value) return fillWindow(false);
    if (document.fullscreenElement) { document.exitFullscreen().catch(() => {}); return; }
    if (doc.webkitFullscreenElement) { doc.webkitExitFullscreen?.(); return; }
    const request: (() => Promise<void> | void) | null = el.requestFullscreen ? () => el.requestFullscreen()
      : el.webkitRequestFullscreen ? () => el.webkitRequestFullscreen!() : null;
    if (!request || !(document.fullscreenEnabled || doc.webkitFullscreenEnabled)) return fillWindow(true);
    try {
      const result = request();
      if (result) result.catch(() => fillWindow(true));
    } catch {
      fillWindow(true);
    }
  }

  const onChange = () => {
    apiFullScreen.value = !!(document.fullscreenElement || doc.webkitFullscreenElement);
    if (!apiFullScreen.value) orientationLocked.value = false;   // leaving full screen unlocks it
    else if (touchDevice()) lockLandscape().then(ok => { orientationLocked.value = ok && apiFullScreen.value; });
  };
  const onKey = (e: KeyboardEvent) => {
    if (e.key === 'Escape' && fillingWindow.value) fillWindow(false);
    const tag = (e.target as HTMLElement).tagName;
    if ((e.key === 'f' || e.key === 'F') && !/INPUT|SELECT|TEXTAREA/.test(tag)) toggle();
  };
  onMounted(() => {
    document.addEventListener('fullscreenchange', onChange);
    document.addEventListener('webkitfullscreenchange', onChange);
    document.addEventListener('keydown', onKey);
    portraitQuery.addEventListener('change', onPortrait);
  });
  onBeforeUnmount(() => {
    document.removeEventListener('fullscreenchange', onChange);
    document.removeEventListener('webkitfullscreenchange', onChange);
    document.removeEventListener('keydown', onKey);
    portraitQuery.removeEventListener('change', onPortrait);
  });

  return { toggle, fillingWindow, isFull, rotated, orientationLocked };
}
