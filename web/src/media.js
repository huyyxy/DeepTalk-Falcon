export const abort = () => new DOMException("Stopped", "AbortError");
export class Channel {
  constructor(path) {
    this.worker = new Worker(path, { type: "module" });
    this.worker.onerror = (e) => this.fail(Error(e.message || path));
    this.worker.onmessage = ({ data }) => {
      const op = this.op;
      this.op = null;
      if (data.error) op.reject(Error(data.error));
      else op.resolve(data.result);
    };
  }
  fail(error) {
    this.failed = error;
    this.op?.reject(error);
    this.op = null;
  }
  call(data, transfer = []) {
    if (this.failed) throw this.failed;
    if (this.op) throw Error("Worker busy");
    return new Promise((resolve, reject) => {
      this.op = { resolve, reject };
      this.worker.postMessage(data, transfer);
    });
  }
  close() {
    this.fail(abort());
    this.worker.terminate();
  }
}
export function detect(worker, canvas, at) {
  const { width: w, height: h } = canvas;
  const rgba = canvas.getContext("2d").getImageData(0, 0, w, h).data;
  return worker.call({ rgba, w, h, at }, [rgba.buffer]);
}
let patch;
export function crop(canvas, [x, y, d]) {
  patch ??= new OffscreenCanvas(96, 96).getContext("2d", {
    willReadFrequently: true,
  });
  patch.clearRect(0, 0, 96, 96);
  patch.drawImage(canvas, x - d / 2, y - d / 2, d, d, 0, 0, 96, 96);
  const pixels = patch.getImageData(0, 0, 96, 96).data,
    gray = new Uint8Array(9216);
  for (let i = 0; i < 9216; i++)
    gray[i] = Math.round(
      0.299 * pixels[i * 4] +
        0.587 * pixels[i * 4 + 1] +
        0.114 * pixels[i * 4 + 2],
    );
  return gray;
}
