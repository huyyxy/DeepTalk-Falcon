"""Local camera demo. Capture and playback callbacks never run model inference."""

import argparse
import time
import wave
from collections import deque
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from .face import SR
from .offline import FalconExtractorFactory


class Monitor:
    """Discard stale audio at the device callback, including partial chunks."""

    def __init__(self, session):
        self.session = session
        self.blocks = deque(maxlen=3)
        self.current = None
        self.index = 0

    def play(self, outdata, frames, timing, status):
        outdata.fill(0)
        pos = 0
        while pos < frames:
            if self.current is None:
                try:
                    self.current = self.blocks.popleft()
                except IndexError:
                    break
                self.index = 0
            if self.current.generation != self.session.generation:
                self.current = None
                continue
            pcm = self.current.pcm
            n = min(frames - pos, len(pcm) - self.index)
            outdata[pos : pos + n, 0] = np.clip(pcm[self.index : self.index + n], -1, 1)
            self.index += n
            pos += n
            if self.index == len(pcm):
                self.current = None


class Recorder:
    """Record consecutive chunks in one file per explicit selection."""

    def __init__(self, folder):
        self.folder = folder
        self.track = None
        self.count = 0
        self.files = ExitStack()

    def close(self):
        self.files.close()
        self.track = None

    def select(self, target):
        self.close()
        if self.folder is None or target is None:
            return
        self.count += 1
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{self.count:03d}_face_{target}.wav"
        file = self.files.enter_context(path.open("xb"))
        self.track = self.files.enter_context(wave.open(file, "wb"))  # noqa: SIM115 - closed on each selection by ExitStack
        self.track.setparams((1, 2, SR, 0, "NONE", ""))
        self.started = False
        print("Recording", path)

    def write(self, chunk):
        if self.track is None:
            return
        if not self.started and chunk.status == "gap":
            return
        self.started = True
        self.track.writeframesraw(
            np.rint(np.clip(chunk.pcm, -1, 1) * 32767).astype("<i2").tobytes()
        )


def main():
    parser = argparse.ArgumentParser(
        description="Click a face to extract speech. C clears selection. Q quits."
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--mic", type=int)
    parser.add_argument(
        "--monitor", action="store_true", help="Listen through headphones"
    )
    parser.add_argument("--record", type=Path, help="New directory for WAV recordings")
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    if args.record and args.record.exists():
        parser.error("Use a new recording directory")
    import sounddevice as sd

    title = "DeepTalk-Falcon"
    clicks = deque(maxlen=1)
    captured = deque(maxlen=100)

    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            hits = [
                f
                for f in displayed
                if f.box[0] <= x < f.box[2] and f.box[1] <= y < f.box[3]
            ]
            if hits:
                clicks.append(
                    min(
                        hits,
                        key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]),
                    ).id
                )

    rate = int(sd.query_devices(args.mic, "input")["default_samplerate"])
    anchor = None

    def receive(data, frames, timing, status):
        nonlocal anchor
        if anchor is None:
            anchor = time.monotonic() - timing.currentTime
        captured.append(
            (data.copy(), anchor + timing.inputBufferAdcTime + frames / rate)
        )

    engine = FalconExtractorFactory(model_dir=args.model_dir).create()
    with ExitStack() as devices:
        stream = devices.enter_context(engine.open_stream())
        camera = cv2.VideoCapture(args.camera)
        devices.callback(camera.release)
        if not camera.isOpened():
            raise RuntimeError("Cannot open camera")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        displayed = []
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        devices.callback(cv2.destroyWindow, title)
        cv2.setMouseCallback(title, mouse)
        monitor = Monitor(stream)
        recorder = Recorder(args.record)
        devices.callback(recorder.close)
        if args.monitor:
            devices.enter_context(
                sd.OutputStream(
                    samplerate=SR,
                    channels=1,
                    dtype="float32",
                    callback=monitor.play,
                    blocksize=320,
                )
            )
        mic = devices.enter_context(
            sd.InputStream(
                device=args.mic,
                samplerate=rate,
                channels=1,
                blocksize=round(rate * 0.02),
                dtype="float32",
                callback=receive,
            )
        )

        def feed():
            while captured:
                pcm, stamp = captured.popleft()
                stream.append_audio(pcm, create_time=stamp, sample_rate=rate)

        def drain():
            while (chunk := stream.read_audio(timeout=0)) is not None:
                if args.monitor and chunk.status == "ok":
                    monitor.blocks.append(chunk)
                recorder.write(chunk)

        while True:
            ok, frame = camera.read()
            stamp = time.monotonic()
            if not ok or not mic.active:
                raise RuntimeError("Camera or microphone stopped")
            feed()
            displayed = stream.append_video(frame, create_time=stamp)
            drain()
            if clicks:
                target = clicks.popleft()
                if (
                    any(f.id == target for f in displayed)
                    and target != stream.stats["face_id"]
                ):
                    stream.select_face(target)
                    recorder.select(target)
            stats = stream.stats
            for f in displayed:
                x, y, r, b = f.box
                color = (80, 235, 85) if f.id == stats["face_id"] else (255, 180, 50)
                cv2.rectangle(frame, (x, y), (r, b), color, 2)
                cv2.putText(frame, f"#{f.id}", (x, max(18, y - 5)), 0, 0.65, color, 2)
            label = f"Click face | C clear | Q quit | {stats['state']} #{stats['face_id']} | {stats['last_inference_ms']:.0f} ms | skipped {stats['skipped_windows']}"
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 32), (30, 30, 30), -1)
            cv2.putText(frame, label, (8, 22), 0, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(title, frame)
            key = cv2.waitKey(1) & 255
            if key == ord("c"):
                stream.clear_selection()
                recorder.select(None)
            if (
                key in (27, ord("q"))
                or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
            ):
                break
        mic.stop()
        feed()
        stream.flush()
        drain()
        print(stream.stats)


if __name__ == "__main__":
    main()
