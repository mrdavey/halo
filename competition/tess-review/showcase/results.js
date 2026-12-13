"use strict";

(() => {
  const one = (selector) => document.querySelector(selector);
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  const buttons = (group) => Array.from(group.querySelectorAll("button"));
  function select(group, button) {
    for (const option of buttons(group)) option.setAttribute("aria-pressed", String(option === button));
  }

  const choice = one("#window");
  const windows = Array.from(choice.options);
  const upcoming = windows.find((item) => Date.parse(item.dataset.start) > Date.now());
  if (upcoming) choice.value = upcoming.value;
  function showWindow() {
    const { start, end } = choice.selectedOptions[0].dataset;
    const fmt = new Intl.DateTimeFormat("en-GB", {
      timeZone: "UTC",
      day: "numeric",
      month: "short",
      hour: "2-digit",
      minute: "2-digit",
    });
    const interval = fmt.formatRange(new Date(start), new Date(end));
    one("#window-times").textContent = "Observe " + interval + " UTC";
  }
  choice.addEventListener("change", showWindow);
  showWindow();
  choice.parentElement.hidden = false;

  const picker = one("#review-picker");
  const queue = one(".queue");
  const reviewTable = one("#weaker");
  const planetTotal = Number(reviewTable.dataset.planets);
  const binaryTotal = Number(reviewTable.dataset.binaries);
  let animateQueue = () => {};
  function readReview(button) {
    const row = reviewTable.tBodies[0].rows[Number(button.dataset.row)];
    const [planet, binary] = Array.from(row.cells)
      .slice(1)
      .map((cell) => Number(cell.textContent));
    return { label: row.cells[0].textContent, planet, binary };
  }
  function review(button) {
    const model = readReview(button);
    const { planet, binary } = model;
    select(picker, button);
    one("#queue-title").textContent = model.label;
    one("#kept").textContent = planet + " / " + planetTotal;
    one("#passed").textContent = binary + " / " + binaryTotal;
    one("#planet-bar").style.width = (100 * planet) / planetTotal + "%";
    one("#binary-bar").style.width = (100 * binary) / binaryTotal + "%";
    animateQueue(model);
  }
  for (const button of buttons(picker)) button.onclick = () => review(button);
  review(buttons(picker)[1]);
  picker.hidden = queue.hidden = false;

  const events = one(".events");
  function showEvent(button) {
    select(events, button);
    const { time, depth, sap } = button.dataset;
    one("#event-readout").textContent =
      "Dip " +
      button.textContent.trim() +
      " · Predicted time " +
      time +
      " BTJD · Measured depth " +
      Math.round(depth).toLocaleString("en-US") +
      " ppm (detrended), " +
      Math.round(sap).toLocaleString("en-US") +
      " ppm (aperture flux).";
  }
  for (const button of buttons(events)) button.onclick = () => showEvent(button);
  showEvent(buttons(events)[0]);
  one(".event-panel").hidden = false;

  // A single frozen phase controls the sky position and the brightness trace.
  const radius = 0.21,
    impact = 0.18,
    phaseInput = one("#phase"),
    play = one("#play");
  let phase = Number(phaseInput.value) / 1000;
  let playing = !reduce.matches;
  let inView = true,
    frame = 0,
    last = 0;
  const xAt = (t) => (t - 0.5) * 4.7;
  function blocked(t) {
    const d = Math.hypot(xAt(t), impact);
    if (d >= 1 + radius) return 0;
    if (d <= 1 - radius) return 1;
    const ang = Math.acos((d * d + radius * radius - 1) / (2 * d * radius));
    const other = Math.acos((d * d + 1 - radius * radius) / (2 * d));
    const segment = Math.sqrt((-d + radius + 1) * (d + radius - 1) * (d - radius + 1) * (d + radius + 1));
    return (radius * radius * ang + other - segment / 2) / (Math.PI * radius * radius);
  }
  function trace() {
    const canvas = one("#lightcurve"),
      w = Math.max(1, canvas.clientWidth),
      h = canvas.clientHeight;
    const scale = Math.min(devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(w * scale) || canvas.height !== Math.round(h * scale)) {
      canvas.width = Math.round(w * scale);
      canvas.height = Math.round(h * scale);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const pos = (t) => [5 + t * (w - 10), 12 + blocked(t) * (h - 25)];
    ctx.strokeStyle = "#577078";
    ctx.setLineDash([2, 4]);
    ctx.beginPath();
    ctx.moveTo(5, 12);
    ctx.lineTo(w - 5, 12);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.strokeStyle = "#a5dccb";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (let i = 0; i <= 120; i++) {
      const xy = pos(i / 120);
      if (i === 0) ctx.moveTo(...xy);
      else ctx.lineTo(...xy);
    }
    ctx.stroke();
    const [x, y] = pos(phase);
    ctx.fillStyle = "#ffd29a";
    ctx.beginPath();
    ctx.arc(x, y, 3.8, 0, 2 * Math.PI);
    ctx.fill();
  }

  // Simple HTML and CSS illustrations stay available without WebGL.
  function viewport(host) {
    if (!window.THREE) return null;
    const T = window.THREE;
    let renderer;
    try {
      renderer = new T.WebGLRenderer({
        alpha: true,
        antialias: true,
        powerPreference: "low-power",
      });
    } catch {
      return null;
    }
    renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.65));
    renderer.setClearColor(0, 0);
    renderer.domElement.setAttribute("aria-hidden", "true");
    host.append(renderer.domElement);
    const fallback = host.querySelector("div,i");
    fallback.hidden = true;
    const scene = new T.Scene(),
      camera = new T.OrthographicCamera(-3, 3, 1.42, -1.42, 0.1, 20);
    camera.position.z = 6;
    let lost = false;
    function draw() {
      if (lost || !host.clientWidth || !host.clientHeight) return;
      const w = host.clientWidth,
        h = host.clientHeight;
      if (
        renderer.domElement.clientWidth !== w ||
        renderer.domElement.width !== Math.floor(w * renderer.getPixelRatio()) ||
        renderer.domElement.height !== Math.floor(h * renderer.getPixelRatio())
      ) {
        renderer.setSize(w, h, false);
      }
      camera.right = (1.42 * w) / h;
      camera.left = -camera.right;
      camera.updateProjectionMatrix();
      renderer.render(scene, camera);
    }
    renderer.domElement.addEventListener("webglcontextlost", (event) => {
      event.preventDefault();
      lost = true;
      fallback.hidden = false;
    });
    renderer.domElement.addEventListener("webglcontextrestored", () => {
      lost = false;
      fallback.hidden = true;
      draw();
    });
    new ResizeObserver(draw).observe(host);
    return { scene, draw, camera };
  }
  function glow(T, size, materialColor) {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 128;
    const ctx = canvas.getContext("2d"),
      grad = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
    for (const [at, alpha] of [
      [0, 1],
      [0.28, 0.83],
      [0.46, 0.42],
      [0.6, 0.12],
      [0.78, 0.035],
      [1, 0],
    ])
      grad.addColorStop(at, "rgba(255,255,255," + alpha + ")");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 128, 128);
    const obj = new T.Sprite(
      new T.SpriteMaterial({
        map: new T.CanvasTexture(canvas),
        color: materialColor,
        transparent: true,
        depthWrite: false,
        blending: T.AdditiveBlending,
      }),
    );
    obj.scale.set(size, size, 1);
    return obj;
  }
  const orbitHost = one("#orbit-stage"),
    orbit = viewport(orbitHost);
  let planet, star;
  if (orbit) {
    const T = window.THREE;
    const corona = glow(T, 4.7, 0xff9348);
    corona.position.z = -0.6;
    orbit.scene.add(corona);
    const surface = new T.ShaderMaterial({
      vertexShader: `varying vec3 v;varying vec3 n;void main(){v=position;n=normalMatrix*normal;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader: `varying vec3 v;varying vec3 n;
      float hash(vec3 p){p=fract(p*.3183099+vec3(.11,.23,.37));p*=17.;return fract(p.x*p.y*p.z*(p.x+p.y+p.z));}
      float noise(vec3 p){vec3 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
      return mix(mix(mix(hash(i),hash(i+vec3(1,0,0)),f.x),mix(hash(i+vec3(0,1,0)),hash(i+vec3(1,1,0)),f.x),f.y),
      mix(mix(hash(i+vec3(0,0,1)),hash(i+vec3(1,0,1)),f.x),mix(hash(i+vec3(0,1,1)),hash(i+vec3(1,1,1)),f.x),f.y),f.z);}
      void main(){float a=.50*noise(v*9.)+.31*noise(v*29.)+.19*noise(v*82.);
      vec3 c=mix(vec3(.86,.30,.11),vec3(1.,.89,.59),smoothstep(.15,.83,a));
      c*=.77+.23*max(normalize(n).z,0.);gl_FragColor=vec4(c,1.);}`,
    });
    star = new T.Mesh(new T.SphereGeometry(1, 72, 48), surface);
    orbit.scene.add(star);
    planet = new T.Mesh(
      new T.SphereGeometry(radius, 40, 28),
      new T.ShaderMaterial({
        vertexShader:
          "varying vec3 n;void main(){n=normalMatrix*normal;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",
        fragmentShader:
          "varying vec3 n;void main(){float rim=pow(1.-max(normalize(n).z,0.),2.5);gl_FragColor=vec4(mix(vec3(.021,.071,.089),vec3(.44,.55,.49),rim),1.);}",
      }),
    );
    orbit.scene.add(planet);
    const path = new T.BufferGeometry().setFromPoints([
      new T.Vector3(-3.2, impact, -1.1),
      new T.Vector3(3.2, impact, -1.1),
    ]);
    const line = new T.Line(
      path,
      new T.LineDashedMaterial({
        color: 0x688483,
        dashSize: 0.08,
        gapSize: 0.1,
        transparent: true,
        opacity: 0.65,
      }),
    );
    line.computeLineDistances();
    orbit.scene.add(line);
  }
  function drawPhase() {
    if (orbit) {
      planet.position.set(xAt(phase), impact, 1.15);
      star.rotation.y = phase * 0.18;
      orbit.draw();
    }
    orbitHost.style.setProperty("--planet-x", 50 + (phase - 0.5) * 68 + "%");
    trace();
    phaseInput.setAttribute("aria-valuetext", Math.round(100 * phase) + " percent of crossing");
  }
  function updateButton() {
    play.textContent = playing ? "Pause crossing" : "Play crossing";
  }
  function animate(now) {
    frame = 0;
    if (!playing || !inView || document.hidden) return;
    if (last) phase = (phase + Math.min(now - last, 80) / 9600) % 1;
    last = now;
    phaseInput.value = Math.round(phase * 1000);
    drawPhase();
    frame = requestAnimationFrame(animate);
  }
  function schedule() {
    cancelAnimationFrame(frame);
    last = 0;
    if (playing && inView && !document.hidden) frame = requestAnimationFrame(animate);
  }
  phaseInput.oninput = () => {
    playing = false;
    phase = Number(phaseInput.value) / 1000;
    updateButton();
    schedule();
    drawPhase();
  };
  play.onclick = () => {
    playing = !playing;
    updateButton();
    schedule();
  };
  one(".sim-controls").hidden = false;
  one(".orbit-note").hidden = false;
  new IntersectionObserver(([entry]) => {
    inView = entry.isIntersecting;
    schedule();
  }).observe(orbitHost);
  document.addEventListener("visibilitychange", schedule);
  new ResizeObserver(drawPhase).observe(one(".trace"));
  updateButton();
  drawPhase();
  schedule();

  const sourceHost = one("#source-stage"),
    source = viewport(sourceHost);
  let bright,
    neighbor,
    resolution = 0,
    target = 0,
    sourceFrame = 0;
  if (source) {
    const T = window.THREE;
    bright = glow(T, 3.2, 0xffde9b);
    neighbor = glow(T, 1.6, 0xb3dedf);
    bright.position.set(-0.3, -0.06, 0);
    neighbor.position.set(0.56, 0.23, 0.1);
    source.scene.add(bright, neighbor);
  }
  function drawSource() {
    if (source) {
      bright.scale.setScalar(3.2 - 1.6 * resolution);
      neighbor.scale.setScalar(1.7 - 0.64 * resolution);
      neighbor.material.opacity = 0.46 + 0.48 * resolution;
      source.draw();
    }
    sourceHost.style.setProperty("--blur", 8 * (1 - resolution) + "px");
  }
  const group = one("#resolution");
  function resolveTo(i) {
    select(group, buttons(group)[i]);
    target = i;
    cancelAnimationFrame(sourceFrame);
    one("#resolution-description").textContent = i
      ? "Sharper images can reveal which source loses light during the predicted dip."
      : "Blur can merge a bright star and its faint neighbor into one spot.";
    function step() {
      resolution = reduce.matches ? target : resolution + (target - resolution) * 0.19;
      if (Math.abs(resolution - target) < 0.006) resolution = target;
      drawSource();
      if (resolution !== target) sourceFrame = requestAnimationFrame(step);
    }
    step();
  }
  buttons(group).forEach((btn, i) => (btn.onclick = () => resolveTo(i)));
  group.hidden = false;
  drawSource();
  // The dots are the same cohort as the table; their colour encodes assignment,
  // not host identity or a probability. The extra scenes only render on demand.
  const queueMap = one("#queue-map");
  const queueHost = one("#queue-stage");
  const T = window.THREE;
  const palette = [0x537078, 0x8be4c6, 0xffc583];
  let currentQueue = readReview(buttons(picker)[1]);
  let field = null,
    fieldVisible = false;
  function tween(draw, canAnimate) {
    let raf = 0;
    return (smooth = true) => {
      cancelAnimationFrame(raf);
      const start = performance.now();
      if (!smooth || reduce.matches || document.hidden || !canAnimate()) {
        draw(1);
        return;
      }
      function tick(now) {
        const t = Math.min(1, (now - start) / 580);
        draw(1 - (1 - t) ** 3);
        if (t < 1 && canAnimate() && !document.hidden && !reduce.matches) raf = requestAnimationFrame(tick);
        else if (t < 1) draw(1);
      }
      raf = requestAnimationFrame(tick);
    };
  }
  function setQueue(model) {
    currentQueue = model;
    queueMap.dataset.reviewer = model.label;
    queueMap.dataset.queued = String(model.planet + model.binary);
    if (field) field.update();
  }
  animateQueue = setQueue;
  // CSS/bars and the table remain the fallback if WebGL is not available.
  if (T) {
    queueMap.hidden = false;
    const queueObserver = new IntersectionObserver(([entry]) => {
      fieldVisible = entry.isIntersecting;
      if (!fieldVisible || field) return;
      const view = viewport(queueHost);
      if (!view) {
        queueMap.hidden = true;
        queueObserver.disconnect();
        return;
      }
      const total = planetTotal + binaryTotal;
      const dust = new T.InstancedMesh(new T.SphereGeometry(0.055, 9, 7), new T.MeshBasicMaterial(), total);
      dust.frustumCulled = false;
      const orb = new T.Object3D();
      const colors = palette.map((c) => new T.Color(c));
      const from = Array.from({ length: total }, () => new T.Color());
      const shown = Array.from({ length: total }, () => new T.Color());
      const category = (i) =>
        i < planetTotal ? (i < currentQueue.planet ? 1 : 0) : i - planetTotal < currentQueue.binary ? 2 : 0;
      view.scene.add(dust);
      function draw(progress) {
        const unit = Math.min(1, (2.53 * queueHost.clientWidth) / Math.max(1, queueHost.clientHeight) / 5.2);
        for (let i = 0; i < total; i++) {
          const col = i % 23,
            row = Math.floor(i / 23);
          const kind = category(i);
          const lift = Math.sin(progress * Math.PI) * (kind ? 0.13 : 0.035);
          orb.position.set((col - 11) * 0.218 * unit, (4 - row) * 0.24 * unit + lift, kind ? 0.08 : 0);
          orb.scale.setScalar(kind ? 1.13 : 0.72);
          orb.updateMatrix();
          dust.setMatrixAt(i, orb.matrix);
          shown[i].copy(from[i]).lerp(colors[kind], progress);
          dust.setColorAt(i, shown[i]);
        }
        dust.instanceMatrix.needsUpdate = true;
        if (dust.instanceColor) dust.instanceColor.needsUpdate = true;
        view.draw();
      }
      const move = tween(draw, () => fieldVisible);
      function update(smooth = true) {
        from.forEach((c, i) => c.copy(shown[i]));
        move(smooth);
      }
      field = { update };
      update(false);
      new ResizeObserver(() => update(false)).observe(queueHost);
    });
    queueObserver.observe(queueHost);
  }
  setQueue(currentQueue);

  // The orbit sequence is a schematic chronology, not a reconstruction or a
  // second source of evidence. Stage labels stay readable without graphics.
  const story = one("#forecast-story");
  const steps = one("#forecast-steps");
  const storyHost = one("#story-stage");
  const notes = Array.from(story.querySelectorAll("ol li"));
  let currentStep = 0,
    storyView = null,
    storyVisible = false;
  function goToStep(i, smooth = true) {
    currentStep = i;
    select(steps, buttons(steps)[i]);
    storyHost.dataset.step = String(i);
    notes.forEach((note, j) => {
      if (j === i) note.setAttribute("aria-current", "step");
      else note.removeAttribute("aria-current");
    });
    storyView?.update(smooth);
  }
  steps.hidden = storyHost.hidden = false;
  goToStep(0, false);
  buttons(steps).forEach((button, i) => {
    button.addEventListener("click", () => goToStep(i));
  });
  const storyObserver = new IntersectionObserver(([entry]) => {
    storyVisible = entry.isIntersecting;
    if (!storyVisible || storyView || !T) return;
    const view = viewport(storyHost);
    if (!view) {
      storyObserver.disconnect();
      return;
    }
    const distance = 1.68;
    const x = (stage) => (stage - 1) * distance;
    const rings = [];
    const marks = new T.Group();
    view.scene.add(marks);
    const line = new T.Line(
      new T.BufferGeometry().setFromPoints([new T.Vector3(x(0), 0, 0), new T.Vector3(x(2), 0, 0)]),
      new T.LineBasicMaterial({ color: 0x557078 }),
    );
    marks.add(line);
    for (let i = 0; i < 3; i++) {
      const col = [0xb4e4d6, 0xffcb82, 0xa2e1ff][i];
      const symbol = new T.Group();
      const centre = new T.Mesh(new T.SphereGeometry(0.13, 18, 12), new T.MeshBasicMaterial({ color: col }));
      const ring = new T.Mesh(
        new T.TorusGeometry(0.33, 0.018, 8, 48),
        new T.MeshBasicMaterial({ color: col, transparent: true }),
      );
      ring.rotation.x = 0.28;
      centre.position.z = 0.04;
      symbol.add(ring, centre);
      symbol.position.x = x(i);
      if (i !== 1) {
        const n = i === 0 ? 9 : 10;
        const dots = new T.Group();
        for (let j = 0; j < n; j++) {
          const angle = (j / n) * Math.PI * 2;
          const dot = new T.Mesh(new T.SphereGeometry(0.022, 7, 5), centre.material);
          dot.position.set(Math.cos(angle) * 0.53, Math.sin(angle) * 0.53, -0.02);
          dots.add(dot);
        }
        symbol.add(dots);
      }
      marks.add(symbol);
      rings.push(ring);
    }
    const marker = glow(T, 1.25, 0x78dbc4);
    marker.material.opacity = 0.68;
    marker.position.set(x(currentStep), 0, -0.23);
    marks.add(marker);
    let at = x(currentStep),
      from = at;
    function draw(progress) {
      at = from + (x(currentStep) - from) * progress;
      marks.scale.setScalar(
        Math.min(1, (2.62 * storyHost.clientWidth) / Math.max(1, storyHost.clientHeight) / 4.7),
      );
      marker.position.x = at;
      rings.forEach((ring, i) => {
        ring.material.opacity = i === currentStep ? 1 : 0.42;
        ring.rotation.y = i === currentStep ? (1 - progress) * 1.1 : 0;
      });
      view.draw();
    }
    const move = tween(draw, () => storyVisible);
    function update(smooth = true) {
      from = at;
      move(smooth);
    }
    storyView = { update };
    update(false);
    new ResizeObserver(() => update(false)).observe(storyHost);
  });
  storyObserver.observe(storyHost);
  const sky = one(".sky");
  let skyFrame = 0;
  function depth() {
    skyFrame = 0;
    sky.style.setProperty("--drift", reduce.matches ? "0px" : Math.min(42, scrollY * 0.09) + "px");
  }
  addEventListener(
    "scroll",
    () => {
      if (!reduce.matches && !skyFrame && scrollY < innerHeight * 2) skyFrame = requestAnimationFrame(depth);
    },
    { passive: true },
  );
  reduce.addEventListener("change", () => {
    if (reduce.matches) {
      playing = false;
      updateButton();
      schedule();
    }
    depth();
  });
})();
