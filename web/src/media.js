export const abort = () => new DOMException("Stopped", "AbortError");
export class Channel {
  constructor(path, onProgress) {
    this.onProgress = onProgress;
    this.worker = new Worker(path, { type: "module" });
    this.worker.onerror = (e) => this.fail(Error(e.message || path));
    this.worker.onmessage = ({ data }) => {
      if (data.progress) {
        this.onProgress?.(data.progress);
        return;
      }
      const op = this.op;
      this.op = null;
      if (data.error) op?.reject(Error(data.error));
      else op?.resolve(data.result);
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
export async function fetchBytes(url, onProgress, expectedBytes = 0) {
  const res = await fetch(url);
  if (!res.ok) throw Error("Failed to load " + url);
  const headerTotal = Number(res.headers.get("content-length")) || 0;
  const encoded = !!res.headers.get("content-encoding");
  const baseTotal = encoded
    ? expectedBytes
    : headerTotal || expectedBytes;
  if (!res.body) {
    const buf = new Uint8Array(await res.arrayBuffer());
    onProgress?.(buf.byteLength, buf.byteLength);
    return buf;
  }
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  onProgress?.(0, baseTotal);
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress?.(loaded, baseTotal ? Math.max(baseTotal, loaded) : 0);
  }
  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  onProgress?.(loaded, loaded);
  return out;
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
