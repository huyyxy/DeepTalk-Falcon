async function start() {
  const sw = navigator.serviceWorker;
  if (
    location.hostname.endsWith(".github.io") &&
    !crossOriginIsolated &&
    sw &&
    !sw.controller
  ) {
    try {
      const controlled = new Promise((resolve) =>
        sw.addEventListener("controllerchange", () => resolve(true), {
          once: true,
        }),
      );
      const install = sw.register("./isolation.js").then(() => controlled);
      if (
        (await Promise.race([
          install,
          new Promise((resolve) => setTimeout(() => resolve(false), 5000)),
        ])) &&
        sw.controller
      ) {
        location.reload();
        return;
      }
    } catch (error) {
      console.warn("Using single-threaded WASM", error);
    }
  }
  await import("./app.js");
}
start();
