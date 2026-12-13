"use strict";
(() => {
  const scores = JSON.parse(document.querySelector("#rankings").textContent);
  const controls = document.querySelector("#explore");
  const canvas = document.querySelector("#grid");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const value = (id) => document.querySelector("#" + id);
  const fmt = new Intl.NumberFormat("en-US");
  function draw() {
    const mode = controls.elements.mode.value;
    const arm = controls.elements.arm.value;
    const { planets, binaries } = scores[mode][arm];
    const counts = [0, 0, 0];
    for (const [row, p] of planets.entries()) {
      for (const [column, b] of binaries.entries()) {
        const outcome = p > b ? 0 : p === b ? 1 : 2;
        counts[outcome]++;
        ctx.fillStyle = ["#90ebcb", "#ffbf72", "#567488"][outcome];
        ctx.fillRect(column * 18 + 1, row * 18 + 1, 15, 15);
      }
    }
    ["wins", "ties", "losses"].forEach((key, i) => (value(key).textContent = fmt.format(counts[i])));
    value("auc").textContent = ((counts[0] + counts[1] / 2) / 1024).toFixed(4);
    value("result-label").textContent =
      (arm === "trained" ? "Tuned" : "Base") + " · " + (mode === "charts" ? "Charts" : "Numbers");
  }
  controls.addEventListener("change", draw);
  controls.hidden = false;
  draw();
})();
