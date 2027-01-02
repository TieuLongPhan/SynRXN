/* Light and dark theme, shared with the web explorer when it serves these docs at /docs/. */
(() => {
  const root = document.documentElement;
  const besideExplorer = location.pathname.startsWith("/docs/");
  const EXPLORER_KEY = "synrxn_theme";

  function apply(theme) {
    root.dataset.mode = theme;
    root.dataset.theme = theme;
    try {
      localStorage.setItem("mode", theme);
      localStorage.setItem("theme", theme);
      if (besideExplorer) localStorage.setItem(EXPLORER_KEY, theme);
    } catch (_) { /* storage is unavailable: the choice lasts for this page */ }
  }

  if (besideExplorer) {
    try {
      const saved = localStorage.getItem(EXPLORER_KEY);
      if (saved === "light" || saved === "dark") apply(saved);
    } catch (_) { /* as above */ }
  }

  // Switch between two states; the theme's own button also steps through "auto".
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".theme-switch-button")) return;
    event.stopImmediatePropagation();
    apply(root.dataset.theme === "dark" ? "light" : "dark");
  }, true);

  document.addEventListener("DOMContentLoaded", () => {
    if (!besideExplorer) return;
    document.querySelectorAll(".synrxn-explorer-link").forEach((item) => { item.hidden = false; });
  });
})();
