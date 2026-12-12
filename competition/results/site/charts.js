"use strict";
for (const group of document.querySelectorAll(".switch")) {
  const figure = group.closest("figure");
  function select(index) {
    figure.dataset.state = index;
    for (const button of group.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.view === index));
    }
    for (const option of figure.querySelectorAll("[data-option]")) {
      option.hidden = option.dataset.option !== index;
    }
    if (figure.classList.contains("pathway")) {
      figure.querySelector(".focus-note").textContent = [
        "Both policies saw Babylon and a stated confidence of 0.78. The first-answer curve mapped that to 0.136.",
        "Checking produced the same answer. Searching let the reader consult a passage about Telescope Hill.",
        "The tick marks the 0.75 threshold. The system released only Brookhaven."
      ][index];
    }
    if (figure.classList.contains("pricing")) {
      const x = [150, 300, 600][index];
      const y = 150 - 1250 * Number(figure.querySelector("[data-value]:not([hidden])").dataset.value);
      const dot = figure.querySelector(".price-dot");
      dot.setAttribute("cx", x);
      dot.setAttribute("cy", y);
      const line = figure.querySelector(".rule");
      line.setAttribute("y1", y);
      line.setAttribute("x1", x);
      line.setAttribute("x2", x);
    }
  }
  for (const button of group.querySelectorAll("button")) {
    button.addEventListener("click", () => select(button.dataset.view));
  }
  select(figure.dataset.state);
}
document.documentElement.classList.add("js");
