<script setup lang="ts">
// The simulation canvas, the full-screen button and the read-outs underneath.
import { computed, onMounted, ref } from 'vue';
import { hud, settings, start } from '../controller';
import { useFullScreen } from '../composables/useFullScreen';
import { setTiltActive, tilt } from '../deviceTilt';

const stage = ref<HTMLElement | null>(null);
const canvas = ref<HTMLCanvasElement | null>(null);
const { toggle, fillingWindow, isFull, rotated } = useFullScreen(stage);
const fullLabel = computed(() => isFull.value ? 'Exit full screen' : 'Full screen');

onMounted(() => { start(() => canvas.value!).catch(e => console.error(e)); });

const exp = (x: number) => x.toExponential(1);
</script>

<template>
  <div id="stage" ref="stage" :class="{ pfs: fillingWindow, rot: rotated }">
    <canvas :key="hud.canvasKey" ref="canvas" aria-label="Simulation of water and oil in a moving tank"></canvas>
    <div v-if="hud.error" class="error">{{ hud.error }}</div>
    <div id="stagebtns">
      <button v-if="tilt.available" :aria-pressed="tilt.active" title="Tilt and shake the tank with this device" @click="setTiltActive(!tilt.active)">
        {{ tilt.active ? 'Phone tilt: on' : 'Phone tilt' }}
      </button>
      <button id="fs" title="Full screen (F)" @click="toggle">{{ fullLabel }}</button>
    </div>
    <div v-if="tilt.active && tilt.flat" class="hint">Hold the device upright: lying flat, it cannot tell which way is down.</div>
    <div id="hud">
      <span>time <b>{{ hud.time.toFixed(1) }} s</b></span>
      <span>water volume drift <b>{{ exp(hud.waterDrift) }}</b></span>
      <span>oil volume drift <b>{{ exp(hud.oilDrift) }}</b></span>
      <span>max speed <b>{{ (hud.maxSpeed * 100).toFixed(1) }} cm/s</b></span>
      <span>speed vs real time <b>{{ settings.running ? hud.speedRatio.toFixed(2) + '×' : 'paused' }}</b></span>
      <span>fps <b>{{ hud.fps.toFixed(0) }}</b></span>
      <span>steps/frame <b>{{ hud.stepsPerFrame.toFixed(1) }}</b></span>
      <span>step <b>{{ (hud.dt * 1000).toFixed(2) }} ms</b> ({{ hud.dtLimit }})</span>
      <span>grid <b>{{ hud.grid }}</b></span>
      <span>engine <b>{{ hud.engine }}</b></span>
    </div>
  </div>
</template>
