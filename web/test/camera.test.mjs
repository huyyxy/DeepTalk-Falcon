import test from "node:test";
import assert from "node:assert/strict";
import { drawCameraFrame } from "../src/live.js";

test("camera preview draws the full frame across aspect and orientation changes", () => {
  let draw;
  const canvas = {
    getContext: () => ({ drawImage: (...args) => (draw = args) }),
  };
  for (const [source, w, h] of [
    [{ displayWidth: 1280, displayHeight: 720 }, 720, 405],
    [{ displayWidth: 960, displayHeight: 720 }, 720, 540],
    [{ displayWidth: 720, displayHeight: 1280 }, 720, 1280],
    [{ videoWidth: 640, videoHeight: 480 }, 640, 480],
  ]) {
    assert.ok(drawCameraFrame(canvas, source));
    assert.deepEqual([canvas.width, canvas.height], [w, h]);
    assert.deepEqual(draw, [source, 0, 0, w, h]);
  }
  assert.equal(
    drawCameraFrame(canvas, { videoWidth: 0, videoHeight: 0 }),
    false,
  );
});
