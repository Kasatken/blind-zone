import { defineConfig } from "vite";

// GitHub Pages serves the site from /blind-zone/. The path must be absolute: the search runs in a
// worker, and a relative one would resolve against the worker's own folder.
export default defineConfig(({ command, isPreview }) => ({
  base: command === "build" || isPreview ? "/blind-zone/" : "/",
  build: { rolldownOptions: { input: ["index.html", "spirals/index.html"] } },      // two pages, one site
}));
