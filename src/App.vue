<script setup lang="ts">
import SimulationStage from './components/SimulationStage.vue';
import ControlPanel from './components/ControlPanel.vue';
import InfoCards from './components/InfoCards.vue';
</script>

<template>
  <header>
    <h1>Oil over water, in a slowly rocking tank</h1>
    <p>
      A sealed tank, completely full: half water, half light mineral oil, rocking 2° every 6.6 s.
      Driven at its internal resonance, the interface steepens, breaks and rolls up into turbulent
      billows within about 15 seconds.
    </p>
  </header>
  <main>
    <div><SimulationStage /></div>
    <ControlPanel />
  </main>
  <InfoCards />
</template>
