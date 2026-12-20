"use strict";

(() => {
  const root = document.documentElement;
  const key = "weir-replay-theme";
  function readTheme() {
    try {
      return localStorage.getItem(key) === "light" ? "light" : "dark";
    } catch {
      return root.dataset.theme || "dark";
    }
  }

  // Apply the stored preference before either page paints.
  root.dataset.theme = readTheme();
  document.addEventListener("DOMContentLoaded", () => {
    const button = document.querySelector("#theme-toggle");
    function apply(theme) {
      root.dataset.theme = theme;
      const label = theme === "dark" ? "Switch to light mode" : "Switch to dark mode";
      button.title = label;
      button.setAttribute("aria-label", label);
    }
    apply(root.dataset.theme);
    button.hidden = false;
    button.addEventListener("click", () => {
      apply(root.dataset.theme === "dark" ? "light" : "dark");
      try {
        localStorage.setItem(key, root.dataset.theme);
      } catch {
        // The current page can still switch themes when storage is unavailable.
      }
    });
    window.addEventListener("pageshow", event => {
      if (event.persisted) apply(readTheme());
    });
    window.addEventListener("storage", event => {
      if (event.key === key) apply(readTheme());
    });
  });
})();
