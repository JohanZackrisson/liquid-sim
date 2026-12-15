# Oil and water sloshing tank

A real-time simulation of a sealed, completely full tank, half water and half light mineral oil,
that sways or rolls slowly. Driven near its internal resonance, the interface between the
liquids steepens, breaks and rolls up into turbulent billows. It runs in the browser on the GPU,
with WebGPU where available and WebGL2 otherwise.

Written in TypeScript with Vue 3, built with Vite.

## Getting started

```
npm install
npm run dev        # development server with hot reload, at http://localhost:5173
npm run build      # type-check, then write the self-contained page dist/index.html
npm run preview    # serve the built page
npm run typecheck  # type-check only
```

`dist/index.html` is a single file with everything inlined, so it can be opened straight from
disk or sent to someone. Add `#webgl` to the address to force the WebGL2 engine.

### On a phone or tablet

Devices with motion sensors get a **Phone tilt** button: the tank then behaves as if it were inside
the device. It is drawn still on the screen while the measured gravity direction (and, with
"Tilt and shake", the device's own acceleration) drives the liquids, so tilting the phone makes
them run downhill. The tank starts level however the phone is held ("Real-world level" makes the
liquids stay level with the real world instead). The phone's tilt turns gravity smoothly (over
about a second) and leaves out the inertial forces of the rotation itself: turned at the speed of a
hand, a 1 m tank would get several g at its ends, and the resulting flow shortened the time step
until the simulation all but stopped. Even without them, a 1 m tank tilted 15° or more overturns
at close to 1 m/s, which needs time steps far too short for real time, so by default the tank
turns by a quarter of the phone's tilt ("Tilt scale" in the panel). Shaking is limited to 1 g. iPhone and iPad ask for motion
access the first time. Motion sensors only work on an `https://` page.

Full screen on a phone shows the tank sideways. Android browsers lock the screen in landscape
there (the Screen Orientation API only allows a lock in full screen). Safari on iPhone and iPad
cannot lock the orientation; with the phone's own rotation lock on, full screen turns the tank
sideways with CSS instead.

## Project layout

```
index.html                  page shell (Vite entry)
src/
  main.ts                   creates the Vue app
  App.vue                   page layout
  style.css                 page styles
  controller.ts             runs the simulation for the page: engine choice, main loop,
                            settings → solver, statistics for the read-outs, profiling
  deviceTilt.ts             phone tilt: motion sensors → target tank angle and shaking
  composables/
    useFullScreen.ts        full screen, with a fill-the-window fallback for iPhone Safari,
                            and landscape (orientation lock, or CSS rotation) on phones
  components/
    SimulationStage.vue     canvas, full-screen button, read-outs
    ControlPanel.vue        all controls
    RangeControl.vue        labelled slider
    SegmentedControl.vue    row of toggle buttons
    InfoCards.vue           "what is solved / how it was checked" text
  sim/                      the solver, independent of Vue
    index.ts                everything the solver exports
    types.ts                the Solver interface both engines implement
    physics.ts              parameters, tank motion, time-step limit, grid, initial interface, theory
    drive.ts                FollowerDrive: smooth tank motion that follows the phone
    webgl/shaders.ts        GLSL kernels
    webgl/kernels.ts        small WebGL2 helper (textures, running a shader)
    webgl/solver.ts         WebGLSim: one time step, multigrid, statistics, drawing
    webgpu/kernels.ts       WGSL kernels and the drawing shader
    webgpu/solver.ts        WebGPUSim: the same solver on compute shaders
    acrylic.ts              settings of the ray-traced "acrylic" look
    webgl/acrylic.ts        its GLSL passes;  webgpu/acrylic.ts  its WGSL passes and pipelines
tests/
  unit/                     tests of the physics helpers (Node)
  gpu/                      tests of both solvers (headless Chrome)
experiments/                longer accuracy studies (npm run experiment)
vitest.config.ts            test set-up
```

## The method

Two-phase incompressible Navier–Stokes in the tank's own frame (gravity plus the inertial forces
of sway and roll: Euler, centrifugal and Coriolis), on a staggered (MAC) grid:

- **Interface:** geometric volume-of-fluid with PLIC reconstruction (mixed Youngs-centred normals)
  and the Weymouth–Yue conservative direction-split advection, so each liquid's volume is
  conserved to round-off.
- **Surface tension:** height-function curvature with balanced-force CSF.
- **Momentum:** SSP-RK2, 3rd-order upwind advection, variable-viscosity stress, no-slip walls.
- **Pressure:** variable-density projection solved by geometric multigrid (red-black Gauss–Seidel,
  direct solve of the coarsest level). On a real GPU each pass costs about the same however small
  its grid, so the WebGPU engine stops the multigrid at the first level of at most 576 cells
  (48×12 at nx 768; `?coarse=N` in the address changes it, up to 2,304) and solves it with
  red-black SOR in one workgroup, in a single dispatch, and it fuses passes that do not depend on
  each other (both velocity components, the correction with the pressure update, the
  coefficients of both directions, each VOF sweep's fluxes with its update). That cuts its passes
  per step from 216 to about 135 at nx 768. The single-workgroup solve runs on one group of GPU
  cores, so it must stay small: at 2,304 cells it cost about 1 ms on an Apple GPU.

**Time step.** Each step is as long as the tightest of three limits allows: the shortest capillary
wave (√(ρ̄h³/2πσ), times a factor; Basilisk's limit is 1.41× this), explicit viscosity, and the
advective CFL condition (CFL·h/umax). In violent flow the CFL limit wins, so the step shrinks as
the liquids speed up. Both factors can be set under *Time step*; the defaults are CFL 0.5 and 1.41×. On the 4° rocking
preset at nx 512 (15 s), these took 34% fewer steps than the earlier, more cautious 0.3 with 1×, with the
same volume conservation, F kept within [0, 1], and kinetic energy and mixing within 2%. CFL 0.8
took 49% fewer, but F overshot [0, 1] by up to 4%: the interface scheme needs CFL ≤ 0.5.

**Rendering.** Besides the classic flat colours, the *Acrylic* looks draw a clear acrylic block
with translucent dyed water and clear oil, lit by a small lamp above the tank. Every frame a
light pass traces 32 rays per light texel back towards the lamp: each ray refracts at the
oil/water boundary (Snell's law with Fresnel loss and total internal reflection; the index
difference is exaggerated 2× because the real one makes a very weak lens) and is absorbed by the
dye. At the acrylic (n = 1.49) each ray splits: the share that crosses the wall into air (Fresnel
at both faces, total internal reflection) looks out in the direction Snell's law gives, and the
reflected rest is traced on. Extra rows of the light texture hold the floor under the tank: rays go
up from each floor point, refract into the base and are traced through the liquids, and rays that
enter under a side wall are piped up it by total internal reflection. Where the waves bend many rays onto the lamp the light is focused
into caustics; drops and overhangs cast shadows. Fine capillary ripples the grid cannot resolve are
added to the boundary normal in this pass only. See `src/sim/acrylic.ts`.

The light pass is most of the frame, so it is kept lean: rays cross clear liquid in long steps,
as far as a per-cell distance to the boundary allows, and take half-cell steps only next to it;
they read the smoothed volume fraction through the texture unit's bilinear filter, and the step
distance and the mixing band with one more read; the floor's rays are traced once per point of the
base and angle, not once per floor point; and a ray gives up after 150 steps. On a turbulent scene
(rolled-up billows and 90 drops, 512 × 128) this made the pass 3× faster on SwiftShader, and the
steps of the slowest of each 32 rays (what a GPU waits for) fell from 182 to 82, each with 2
texture reads instead of 9; the picture changed by 0.13 of an 8-bit level on average. `npx vitest
run --project gpu tests/gpu/acrylic-bench.test.ts` with `VITE_ACRYLIC_BENCH=1` times it (see the
file).

Both engines do the same arithmetic in the same order, except for the coarsest multigrid level
(see above), where the results differ only by the solver tolerance and the pressure by a constant. Units are SI. In the code, liquid 1 is
water and liquid 2 is oil, and `F` is the water fraction of a cell. The header comment of
`src/sim/webgl/solver.ts` describes one time step in detail.

## Tests

```
npm test              # everything (about 2 minutes)
npm run test:unit     # physics helpers only, in Node (under a second)
npm run test:gpu      # both solvers in headless Chrome
npm run test:small-dt # the same at the shorter, more cautious time steps (CFL 0.3, capillary limit 1×)
npm run test:watch    # re-run the unit tests on every change
```

The GPU tests run every check on both engines (WebGL2 and WebGPU). They use your installed
Google Chrome through Playwright (set `CHROME` to another browser executable if needed) and run on
SwiftShader, Chrome's CPU implementation of WebGL2/WebGPU, so they give the same results on every
machine. Set `HARDWARE_GPU=1` to run them on the graphics card instead.

| File | What it checks |
|---|---|
| `tests/unit/physics.test.ts` | PLIC cut volumes, initial interface volumes, grid and multigrid layout, tank-motion derivatives, forcing, time-step limit, step splitting, two-layer wave theory |
| `tests/gpu/conservation.test.ts` | each liquid's volume is conserved (drift < 1e-5) and F stays in [0, 1] while the interface overturns |
| `tests/gpu/rest.test.ts` | a level interface stays at rest, with the right hydrostatic pressure gradient in each layer |
| `tests/gpu/surface-tension.test.ts` | a static drop has the Laplace pressure jump σ/R (within 1.5%), and spurious currents stay below 5e-5 m/s |
| `tests/gpu/interfacial-wave.test.ts` | a standing wave oscillates within 3% of linear theory (slightly slower, from viscosity) and decays slowly |
| `tests/gpu/engines-agree.test.ts` | WebGL2 and WebGPU give the same fields (pressure up to a constant) after 300 steps of violent forcing |
| `tests/gpu/acrylic.test.ts` | the traced light fades with depth in the dye (within Beer–Lambert) and is bent by a drop; the floor is blue under the water and white (piped, with Fresnel losses) under the walls; the step field matches a brute-force distance to the boundary; WebGL2 and WebGPU draw the same acrylic picture |
| `tests/gpu/acrylic-bench.test.ts` | (skipped unless `VITE_ACRYLIC_BENCH` is set) times the acrylic look on a turbulent scene, per pass on WebGL2, and compares the picture with a saved reference |
| `tests/gpu/solver.test.ts` | reset, changing the grid, changing parameters while running, the CFL time-step limit |

The tests were checked against deliberate mistakes: removing the conservative dilation term,
weakening the surface tension by 10%, and weakening gravity by 5% in the WebGPU engine. Each was
caught by at least one test.

## Experiments

Longer accuracy studies that print numbers or save pictures instead of passing or failing:

```
npm run experiment -- wave-period NX=256 T=8   # wave period vs theory; try NX=64, 128, 256 to see it converge
npm run experiment -- sloshing ROLL=2 T=20     # pictures of a forced run in experiments/out/
```

Add `--engine webgpu` to run one on the WebGPU solver.

Results so far: the wave period converges to within 0.2% of theory as the grid is refined (with
reduced viscosity), the drop's pressure jump is within 0.3% of σ/R, spurious currents fall to about
1e-5 m/s, and each liquid's volume drifts by less than 1e-6 over long violent runs.
