// Full screen for one element. Uses the Fullscreen API where it exists; iPhone Safari (and pages
// inside frames that may not go full screen) get a fallback that makes the element fill the
// browser window instead (the `.pfs` class, styled in style.css).

import { computed, onBeforeUnmount, onMounted, ref, type Ref } from 'vue';

type WebkitDocument = Document & {
  webkitFullscreenElement?: Element | null;
  webkitFullscreenEnabled?: boolean;
  webkitExitFullscreen?: () => void;
};
type WebkitElement = HTMLElement & { webkitRequestFullscreen?: () => void };

export function useFullScreen(target: Ref<HTMLElement | null>) {
  const doc = document as WebkitDocument;
  const fillingWindow = ref(false);
  const apiFullScreen = ref(false);
  const isFull = computed(() => fillingWindow.value || apiFullScreen.value);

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

  const onChange = () => { apiFullScreen.value = !!(document.fullscreenElement || doc.webkitFullscreenElement); };
  const onKey = (e: KeyboardEvent) => {
    if (e.key === 'Escape' && fillingWindow.value) fillWindow(false);
    const tag = (e.target as HTMLElement).tagName;
    if ((e.key === 'f' || e.key === 'F') && !/INPUT|SELECT|TEXTAREA/.test(tag)) toggle();
  };
  onMounted(() => {
    document.addEventListener('fullscreenchange', onChange);
    document.addEventListener('webkitfullscreenchange', onChange);
    document.addEventListener('keydown', onKey);
  });
  onBeforeUnmount(() => {
    document.removeEventListener('fullscreenchange', onChange);
    document.removeEventListener('webkitfullscreenchange', onChange);
    document.removeEventListener('keydown', onKey);
  });

  return { toggle, fillingWindow, isFull };
}
