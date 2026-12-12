<script setup lang="ts">
// A labelled slider with its value shown on the right.
// With `lazy`, the model only changes when the slider is released (for settings that reset the
// simulation); the label still follows the slider while dragging.
import { ref, watch } from 'vue';

const props = defineProps<{
  label: string;
  min: number; max: number; step: number;
  format: (value: number) => string;
  lazy?: boolean;
}>();
const model = defineModel<number>({ required: true });
const shown = ref(model.value);
watch(model, v => { shown.value = v; });

function onInput(e: Event) {
  shown.value = +(e.target as HTMLInputElement).value;
  if (!props.lazy) model.value = shown.value;
}
function onChange() { model.value = shown.value; }
</script>

<template>
  <label>
    {{ label }} <output>{{ format(shown) }}</output>
    <input type="range" :min="min" :max="max" :step="step" :value="shown" @input="onInput" @change="onChange">
  </label>
</template>
