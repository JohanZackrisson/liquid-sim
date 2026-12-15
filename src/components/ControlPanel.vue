<script setup lang="ts">
// All controls in the side panel. They edit `settings`; the controller applies the changes.
import { computed, ref } from 'vue';
import {
  PRESETS, applyPreset, hud, resetFlat, resonantPeriod, runProfile, settings, toggleEngine,
  tuneToResonance, usingWebGLOnly, type Motion, type PresetName,
} from '../controller';
import type { Look, ViewMode } from '../sim';
import { setLevel, setTiltActive, tilt } from '../deviceTilt';
import RangeControl from './RangeControl.vue';
import SegmentedControl from './SegmentedControl.vue';

const presets = Object.entries(PRESETS) as [PresetName, (typeof PRESETS)[PresetName]][];
const motions: { value: Motion; label: string }[] = [{ value: 'sway', label: 'Sway' }, { value: 'roll', label: 'Roll' }];
const views: { value: ViewMode; label: string }[] = [
  { value: 0, label: 'Liquids' }, { value: 1, label: 'Vorticity' }, { value: 2, label: 'Speed' },
];
const looks: { value: Look; label: string }[] = [
  { value: 'classic', label: 'Classic' }, { value: 'acrylic', label: 'Acrylic' }, { value: 'acrylic-dark', label: 'Acrylic, dark' },
];
const resolutions = [
  { value: 256, label: 'Fast (256 cells long)' },
  { value: 512, label: 'Detailed (512)' },
  { value: 768, label: 'Fine (768)' },
  { value: 1024, label: 'Very fine (1024, needs a strong GPU)' },
];

// the amplitude slider edits the amplitude of the selected motion type
const amplitude = computed({
  get: () => settings.amp[settings.motion],
  set: v => { settings.amp[settings.motion] = v; },
});
const ampRange = computed(() => settings.motion === 'sway'
  ? { min: 0, max: 0.15, step: 0.0025, format: (v: number) => (v * 100).toFixed(1) + ' cm' }
  : { min: 0, max: 10, step: 0.25, format: (v: number) => v.toFixed(2) + '°' });
// oil viscosity is shown and set in mPa·s
const oilViscosity = computed({ get: () => settings.mu2 * 1000, set: v => { settings.mu2 = v / 1000; } });

const resonance = computed(() => {
  void [settings.L, settings.H, settings.rho2, settings.sigma, hud.grid];   // dependencies of resonantPeriod()
  const T = resonantPeriod();
  return { T, ratio: settings.period / T };
});

const shakeOptions = [{ value: false, label: 'Tilt only' }, { value: true, label: 'Tilt and shake' }];
// Android browsers can lock the orientation in full screen; Safari cannot lock it at all
const canLock = typeof (screen.orientation as { lock?: unknown } | undefined)?.lock === 'function'
  && !/iPhone|iPad|Macintosh/.test(navigator.userAgent);
const lockHint = canLock
  ? 'Full screen locks the screen in landscape, so it will not turn while you tilt.'
  : 'This browser cannot lock the screen orientation: turn on the phone\'s rotation lock. In full screen, a portrait-locked phone shows the tank sideways.';

const copied = ref(false);
function copyProfile() {
  navigator.clipboard.writeText(hud.profile).then(() => { copied.value = true; }, () => {});
}
</script>

<template>
  <aside>
    <div class="row">
      <button id="play" :aria-pressed="settings.running" @click="settings.running = !settings.running">
        {{ settings.running ? 'Pause' : 'Play' }}
      </button>
      <button @click="resetFlat">Reset</button>
    </div>
    <label>Preset
      <select :value="settings.preset" style="grid-column:1/-1" @change="applyPreset(($event.target as HTMLSelectElement).value as PresetName)">
        <option v-for="[name, p] in presets" :key="name" :value="name">{{ p.label }}</option>
      </select>
    </label>

    <fieldset v-if="tilt.available || tilt.message">
      <legend>Phone tilt</legend>
      <button :aria-pressed="tilt.active" @click="setTiltActive(!tilt.active)">
        {{ tilt.active ? 'Stop following the phone' : 'Tilt the tank with this phone' }}
      </button>
      <template v-if="tilt.active">
        <SegmentedControl v-model="tilt.shake" :options="shakeOptions" label="Motion" />
        <p class="note">
          The tank is inside your phone. It starts level however you hold the phone; tilt it and
          the liquids run downhill{{ tilt.shake ? ', shake it and they slosh' : '' }}.
          Tilt now <b>{{ tilt.angle }}°</b>. The tank turns by the tilt scale times the phone's tilt: at 100% a big tilt makes fast flow that slows the simulation to a crawl.
        </p>
        <RangeControl v-model="tilt.gain" label="Tilt scale" :min="0.1" :max="1" :step="0.05" :format="v => (v * 100).toFixed(0) + '%'" />
        <div class="row">
          <button @click="setLevel()">Level here</button>
          <button @click="setLevel(true)">Real-world level</button>
        </div>
        <p class="note">{{ lockHint }}</p>
      </template>
      <p v-if="tilt.message" class="note">{{ tilt.message }}</p>
    </fieldset>

    <fieldset :disabled="tilt.active">
      <legend>Forcing{{ tilt.active ? ' (off while the phone steers)' : '' }}</legend>
      <SegmentedControl v-model="settings.motion" :options="motions" label="Motion type" />
      <RangeControl v-model="amplitude" label="Amplitude" v-bind="ampRange" />
      <RangeControl v-model="settings.period" label="Period" :min="1.5" :max="20" :step="0.1" :format="v => v.toFixed(1) + ' s'" />
      <p class="note" id="res">
        Lowest internal wave mode: <b>{{ resonance.T.toFixed(2) }} s</b>.
        Forcing at {{ resonance.ratio.toFixed(2) }}× that period.
      </p>
      <button @click="tuneToResonance">Tune period to resonance</button>
    </fieldset>

    <fieldset>
      <legend>Liquids</legend>
      <RangeControl v-model="oilViscosity" label="Oil viscosity" :min="2" :max="150" :step="1" :format="v => v.toFixed(0) + ' mPa·s'" />
      <RangeControl v-model="settings.rho2" label="Oil density" :min="780" :max="960" :step="5" :format="v => v + ' kg/m³'" />
      <RangeControl v-model="settings.sigma" label="Interfacial tension" :min="0" :max="0.07" :step="0.002" :format="v => v.toFixed(3) + ' N/m'" />
    </fieldset>

    <fieldset>
      <legend>Tank (resets)</legend>
      <RangeControl v-model="settings.L" label="Length" :min="0.3" :max="2" :step="0.05" :format="v => v.toFixed(2) + ' m'" lazy />
      <RangeControl v-model="settings.H" label="Height" :min="0.1" :max="0.5" :step="0.01" :format="v => v.toFixed(2) + ' m'" lazy />
      <label>Resolution
        <select v-model.number="settings.nx" style="grid-column:1/-1">
          <option v-for="r in resolutions" :key="r.value" :value="r.value">{{ r.label }}</option>
        </select>
      </label>
    </fieldset>

    <fieldset>
      <legend>View</legend>
      <SegmentedControl v-model="settings.view" :options="views" label="View" />
      <SegmentedControl v-model="settings.look" :options="looks" label="Look" />
      <RangeControl v-if="settings.look !== 'classic'" v-model="settings.shafts" label="Light shafts" :min="0" :max="1" :step="0.05" :format="v => (v * 100).toFixed(0) + '%'" />
      <RangeControl v-model="settings.speed" label="Playback speed" :min="0.25" :max="4" :step="0.25" :format="v => v + '×'" />
    </fieldset>

    <fieldset>
      <legend>Time step</legend>
      <RangeControl v-model="settings.cfl" label="CFL number" :min="0.1" :max="0.8" :step="0.05" :format="v => v.toFixed(2)" />
      <RangeControl v-model="settings.capf" label="Capillary limit" :min="0.5" :max="2" :step="0.05" :format="v => v.toFixed(2) + '×'" />
      <p class="note">
        Larger values take longer steps, so violent scenes run faster. The interface scheme is
        designed for CFL up to 0.5 (OpenFOAM's interFoam uses 0.5); 1.41× on the capillary limit
        matches Basilisk.
      </p>
      <button @click="settings.cfl = 0.5; settings.capf = 1.41">Default (0.5, 1.41×)</button>
      <button @click="settings.cfl = 0.3; settings.capf = 1">Cautious (0.3, 1×)</button>
    </fieldset>

    <fieldset>
      <legend>Performance</legend>
      <button @click="runProfile">{{ hud.profiling ? 'Profiling…' : 'Profile GPU' }}</button>
      <button @click="toggleEngine">{{ usingWebGLOnly() ? 'Use WebGPU engine' : 'Use WebGL2 engine' }}</button>
      <template v-if="hud.profile">
        <pre class="note profile">{{ hud.profile }}</pre>
        <button @click="copyProfile">{{ copied ? 'Copied' : 'Copy profile' }}</button>
      </template>
    </fieldset>
  </aside>
</template>
