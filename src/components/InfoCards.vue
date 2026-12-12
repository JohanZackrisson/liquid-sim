<template>
  <!-- what the simulation solves and how it was validated -->
  <section class="info">
    <div class="card">
      <h2>What is solved</h2>
      <ul>
        <li>Full incompressible Navier–Stokes for two immiscible liquids with their real densities and viscosities, in the tank's own frame: gravity plus the inertial forces of swaying (translation) or rolling (Euler, centrifugal and Coriolis).</li>
        <li>Interface tracked with geometric volume-of-fluid (PLIC, mixed Youngs-centred normals, Weymouth–Yue conservative split), so each liquid's volume is conserved to round-off.</li>
        <li>Surface tension from height-function curvature with balanced-force CSF; variable-density pressure projection by GPU multigrid; 3rd-order upwind momentum transport, SSP-RK2 time stepping; no-slip walls.</li>
      </ul>
    </div>
    <div class="card">
      <h2>How it was checked</h2>
      <div class="vals">
        <div><span class="big">0.2%</span><br>mode-1 wave period vs two-layer linear theory (inviscid limit, grid-extrapolated)</div>
        <div><span class="big">0.3%</span><br>Laplace pressure of a static drop vs σ/R</div>
        <div><span class="big">1e-5 m/s</span><br>spurious currents around a static drop after 2 s</div>
        <div><span class="big">&lt;1e-6</span><br>relative volume drift of each liquid over long violent runs</div>
      </div>
    </div>
    <div class="card">
      <h2>Good to know</h2>
      <p>Water 998 kg/m³, 1.0 mPa·s; light mineral oil 850 kg/m³, 30 mPa·s; interfacial tension 0.05 N/m. The small density difference makes internal waves slow (periods of several seconds), and shear between the layers drives Kelvin–Helmholtz roll-ups. The flow is two-dimensional, so the "turbulence" is 2D: real tanks add 3D break-up of the billows. Thin filaments smaller than a grid cell break into droplets, so finer grids show more detail.</p>
    </div>
  </section>
</template>
