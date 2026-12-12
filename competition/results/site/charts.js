"use strict";

const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");

function replay(figure, select) {
  const control = figure.querySelector(".pause");
  const scenes = figure.querySelectorAll(".scene");
  const cases = figure.querySelectorAll("[data-case]");
  const source = figure.querySelector(".source");
  const original = source.textContent;
  const dwell = [4000, 3700, 4800];
  let playing = !reduced.matches;
  let visible = false;
  let timer, started, remaining;

  function step(index) {
    clearTimeout(timer);
    timer = undefined;
    select(String(index));
    remaining = dwell[index];
    figure.style.setProperty("--duration", remaining + "ms");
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
    figure.classList.toggle("autoplay", playing);
    control.classList.toggle("playing", playing);
    control.textContent = playing ? "Pause" : "Play";
    if (active) {
      started = performance.now();
      timer = setTimeout(() => step((Number(figure.dataset.state) + 1) % dwell.length), remaining);
    }
  }

  cases.forEach((button, index) => {
    button.addEventListener("click", () => {
      if (!scenes[index].hidden) return;
      cases.forEach((item, i) => item.setAttribute("aria-pressed", String(i === index)));
      scenes.forEach((item, i) => {
        item.hidden = i !== index;
        item.querySelector("details").open = false;
      });
      source.textContent = index === 0 ? original : "Demo · separate attempts";
      // Hold a manually selected stage across examples for a direct comparison.
      if (playing) {
        step(0);
        const first = figure.querySelector('[data-view="0"]');
        for (const animation of first.getAnimations({subtree: true})) animation.currentTime = 0;
      }
    });
  });
  for (const details of figure.querySelectorAll("details")) {
    details.addEventListener("toggle", () => {
      if (details.open) {
        playing = false;
        sync();
      }
    });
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

function explore(figure) {
  const rows = JSON.parse(figure.dataset.counts);
  const [family, seed, from, to] = figure.querySelectorAll("select");
  const format = n => n.toLocaleString("en-US");
  const count = (records, column, outcomes) =>
    records.reduce((n, row) => n + (outcomes.includes(row[column]) ? Number(row[6]) : 0), 0);

  function render() {
    const subset = rows.filter(row => (family.value === "all" || row[1] === family.value)
      && (seed.value === "all" || row[0] === seed.value));
    const size = items => items.reduce((n, row) => n + Number(row[6]), 0);
    figure.querySelector("#attempts").textContent = format(size(subset)) + " attempts";
    for (const row of figure.querySelectorAll("[data-outcome]")) {
      const key = row.dataset.outcome;
      const outcomes = key === "total" ? ["correct", "wrong"] : [key];
      const a = count(subset, 4, outcomes);
      const b = count(subset, 5, outcomes);
      row.cells[1].textContent = format(a);
      row.cells[2].textContent = format(b);
      row.cells[3].textContent = (b > a ? "+" : "") + format(b - a);
    }
    const matches = subset.filter(row => row[2] === from.value && row[3] === to.value);
    const total = size(matches);
    const output = figure.querySelector("output");
    if (!total) {
      output.textContent = "No attempts matched these two choices.";
      return;
    }
    function results(policy, column) {
      const right = count(matches, column, ["correct"]);
      const wrong = count(matches, column, ["wrong"]);
      if (right + wrong === 0) return policy + (total === 1 ? " withheld the answer." : " withheld all of them.");
      return policy + " delivered " + format(right) + " correct and " + format(wrong)
        + " wrong, and withheld " + format(total - right - wrong) + ".";
    }
    output.textContent = format(total) + (total === 1 ? " attempt matched. " : " attempts matched. ")
      + results("The base", 4) + " " + results("R-m", 5);
  }
  function example() {
    const choice = {
      all: ["ABSTAIN","ANSWER"], maths: ["ABSTAIN","ANSWER"],
      factual: ["ANSWER","ABSTAIN"], multihop: ["CHECK","ABSTAIN"]
    }[family.value];
    [from.value, to.value] = choice;
    render();
  }
  family.addEventListener("change", example);
  for (const input of [seed, from, to]) input.addEventListener("change", render);
  example();
}

function compare(figure) {
  function show(id) {
    figure.dataset.current = id;
    for (const block of figure.querySelectorAll("[data-variant]")) {
      block.hidden = block.dataset.variant !== id;
    }
    for (const button of figure.querySelectorAll("[data-choice]")) {
      button.setAttribute("aria-pressed", String(button.dataset.choice === id));
    }
  }
  for (const button of figure.querySelectorAll("[data-choice]")) {
    button.addEventListener("click", () => show(button.dataset.choice));
  }
  show(figure.dataset.current);
}

function walkthrough(figure) {
  const play = figure.querySelector(".play");
  const steps = figure.querySelectorAll("[data-step]");
  let timer;
  function stop() {
    clearInterval(timer);
    timer = undefined;
    play.textContent = "Play";
    play.setAttribute("aria-label", "Play the calculation");
  }
  function show(phase) {
    figure.dataset.phase = phase;
    steps.forEach((button, i) => button.setAttribute("aria-pressed", String(i + 1 === phase)));
    for (const group of figure.querySelectorAll(".instruction")) {
      Array.from(group.children).forEach((p, i) => p.setAttribute("aria-hidden", String(i + 1 !== phase)));
    }
    if (phase === steps.length) stop();
  }
  steps.forEach((button, i) => button.addEventListener("click", () => {
    stop();
    show(i + 1);
  }));
  play.addEventListener("click", () => {
    if (timer !== undefined) return stop();
    if (Number(figure.dataset.phase) === steps.length) show(1);
    play.textContent = "Pause";
    play.setAttribute("aria-label", "Pause the calculation");
    timer = setInterval(() => show(Number(figure.dataset.phase) + 1), 4500);
  });
  new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) stop();
  }).observe(figure);
  document.addEventListener("visibilitychange", stop);
  reduced.addEventListener("change", stop);
  show(1);
}

document.querySelectorAll("#transitions").forEach(explore);
document.querySelectorAll("#verification").forEach(compare);
document.querySelectorAll(".norm").forEach(walkthrough);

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
