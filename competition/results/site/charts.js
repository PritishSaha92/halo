"use strict";

const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");

function replay(figure, select) {
  const control = figure.querySelector(".pause");
  const dwell = [4000, 3700, 4800];
  let playing = !reduced.matches;
  let visible = false;
  let timer, started, remaining;

  function step(index) {
    clearTimeout(timer);
    timer = undefined;
    select(String(index));
    remaining = dwell[index];
    sync();
  }

  function sync() {
    if (timer !== undefined) {
      clearTimeout(timer);
      remaining = Math.max(0, remaining - (performance.now() - started));
      timer = undefined;
    }
    const active = playing && visible && !document.hidden;
    figure.classList.toggle("running", active);
    control.classList.toggle("playing", playing);
    control.textContent = playing ? "Pause" : "Play";
    if (active) {
      started = performance.now();
      timer = setTimeout(() => step((Number(figure.dataset.state) + 1) % dwell.length), remaining);
    }
  }

  control.addEventListener("click", () => {
    playing = !playing;
    sync();
  });
  reduced.addEventListener("change", () => {
    playing = false;
    step(2);
  });
  new IntersectionObserver(([entry]) => {
    visible = entry.intersectionRatio >= 0.3;
    sync();
  }, { threshold: [0, 0.3] }).observe(figure);
  document.addEventListener("visibilitychange", sync);
  step(playing ? 0 : 2);

  return (index) => {
    playing = false;
    step(Number(index));
  };
}

function pricing(figure, select) {
  const input = figure.querySelector("input");
  const output = figure.querySelector("output");
  const series = JSON.parse(input.dataset.series);
  const presets = Array.from(figure.querySelectorAll(".switch button"), b => Number(b.textContent));
  const dot = figure.querySelector(".price-dot");
  const line = figure.querySelector(".rule");
  const signed = value => (value >= 0 ? "+" : "−") + Math.abs(value).toFixed(5);
  function update() {
    const [price, value, low, high] = series[Math.round(input.valueAsNumber / Number(input.step))];
    select(String(presets.indexOf(price)));
    const x = price * 100;
    const y = 150 - 1250 * value;
    dot.setAttribute("cx", x);
    dot.setAttribute("cy", y);
    line.setAttribute("y1", y);
    line.setAttribute("x1", x);
    line.setAttribute("x2", x);
    output.value = "Penalty " + price.toFixed(2) + " · " + signed(value) +
      " utility per decision (95% interval " + signed(low) + " to " + signed(high) + ")";
  }
  input.addEventListener("input", update);
  update();
  return index => {
    input.value = presets[index];
    update();
  };
}

for (const group of document.querySelectorAll(".switch")) {
  const figure = group.closest("figure");
  const buttons = group.querySelectorAll("button");
  const options = figure.querySelectorAll("[data-option]");
  function select(index) {
    const previous = figure.dataset.state;
    figure.dataset.state = index;
    for (const button of buttons) {
      button.setAttribute("aria-pressed", String(button.dataset.view === index));
    }
    for (const option of options) option.hidden = option.dataset.option !== index;
    if (figure.classList.contains("norm") && previous !== index && !reduced.matches) {
      const before = options[previous].querySelectorAll(".vector i");
      options[index].querySelectorAll(".vector i").forEach((bar, i) => {
        const start = before[i].style;
        bar.animate([{ left: start.left, width: start.width },
          { left: bar.style.left, width: bar.style.width }], {duration: 420, easing: "ease-out"});
      });
    }
  }
  let choose = select;
  if (figure.classList.contains("pathway")) choose = replay(figure, select);
  else if (figure.classList.contains("pricing")) choose = pricing(figure, select);
  else select(figure.dataset.state);
  for (const button of buttons) {
    button.addEventListener("click", () => choose(button.dataset.view));
  }
}

function revealAnchor() {
  const target = document.getElementById(location.hash.slice(1));
  if (!target || !target.closest("details")) return;
  for (let node = target; node; node = node.parentElement) {
    if (node.tagName === "DETAILS") node.open = true;
  }
  target.scrollIntoView();
}
window.addEventListener("hashchange", revealAnchor);
revealAnchor();
document.documentElement.classList.add("js");
