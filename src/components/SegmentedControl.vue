<script setup lang="ts" generic="T extends string | number | boolean">
// A row of toggle buttons where exactly one is selected.
defineProps<{ options: { value: T; label: string }[]; label: string }>();
const model = defineModel<T>({ required: true });
</script>

<template>
  <div class="seg" role="group" :aria-label="label">
    <button v-for="o in options" :key="String(o.value)" :aria-pressed="model === o.value" @click="model = o.value">
      {{ o.label }}
    </button>
  </div>
</template>
