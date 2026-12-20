"use strict";

if (window.STUDY) {
  const { code, holdout } = window.STUDY;
  document.querySelector("#position").textContent = code.position;
  for (const version of ["flawed", "fixed"]) {
    const line = code["known_at_" + version].split("\n").find(line => line.includes("tz_localize"));
    if (line) {
      const [date, zone] = line.trim().split(".dt.");
      document.getElementById(version).replaceChildren(date, document.createElement("wbr"), ".dt." + zone);
    }
  }
  for (const [label, value] of [["before", holdout.flawed_decision], ["after", holdout.fixed_decision]]) {
    const result = document.getElementById(label);
    result.textContent = value + " of " + holdout.checks;
    result.previousElementSibling.firstElementChild.style.width = (100 * value / holdout.checks) + "%";
  }
}
