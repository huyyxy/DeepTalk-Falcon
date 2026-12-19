---
license: apache-2.0
base_model: JusperLee/Falcon
tags:
  - audio-visual-target-speaker-extraction
  - av-tse
  - target-speaker-extraction
  - speech-separation
  - audio-visual
  - onnx
  - audio-visual-speech-separation
  - onnxruntime
---
# DeepTalk-Falcon · Audio-Visual Target Speaker Extraction (ONNX)

**Pick anyone on camera to tune out the room and hear just their voice.**  
**点选画面中的某个人，过滤周围杂音，在耳机里只听清 TA 的声音。**

DeepTalk-Falcon packages [Falcon Small](https://github.com/JusperLee/Falcon) as standalone **ONNX (opset 17, FP32)** graphs with zero PyTorch dependency, powering both local Python workflows and an in-browser live voice focus demo.

[Live Web Demo](https://huyyxy.github.io/DeepTalk-Falcon/) · [GitHub Repo](https://github.com/huyyxy/DeepTalk-Falcon) · [ONNX Model Guide](https://github.com/huyyxy/DeepTalk-Falcon/blob/main/docs/onnx.md) · [Python CLI & SDK](https://github.com/huyyxy/DeepTalk-Falcon/blob/main/docs/python-sdk.md)

## Files & Tensor Specs

Each inference processes a **2-second** synchronized window (`16 kHz` mono audio + `25 fps` grayscale mouth crops). STFT/iSTFT and mouth cropping are performed outside the ONNX graphs.

| File | Role | Inputs → Outputs (FP32) |
| --- | --- | --- |
| `falcon_visual.onnx` | Visual mouth encoder (44.8 MB) | `mouth [1,1,50,88,88]` → `visual [1,512,50]` |
| `falcon_separator.onnx` | Audio-visual voice separator (2.6 MB) | `spectrum [1,3,251,129]`, `visual [1,512,50]` → `target [1,2,252,129]` |
| `Pikachu` | InspireFace face tracking pack (16.8 MB) | Used by Python & Web apps for face tracking |
| `manifest.json` | Tensor specs, preprocessing constants & SHA-256 | — |

See the [ONNX Model Guide](https://github.com/huyyxy/DeepTalk-Falcon/blob/main/docs/onnx.md) for exact STFT/iSTFT parameters, mouth normalization `(pixel / 255 - 0.421) / 0.165`, and minimal ONNX Runtime code.

## Quick Start (Python)

```bash
git clone https://github.com/huyyxy/DeepTalk-Falcon.git
cd DeepTalk-Falcon
uv venv --python 3.11
uv pip install -e .
python3 tools/download_models.py
.venv/bin/deeptalk-falcon meeting.mp4 --choose --out result
```

## License & Citation

Converted from [JusperLee/Falcon](https://huggingface.co/JusperLee/Falcon) under [Apache 2.0](https://huggingface.co/huyyxy/DeepTalk-Falcon/blob/main/v0.0.1/LICENSE-Falcon). Third-party notices for InspireFace / Pikachu are listed in [`web/notices/SOURCES.txt`](https://github.com/huyyxy/DeepTalk-Falcon/blob/main/web/notices/SOURCES.txt).

```bibtex
@inproceedings{sang2026falcon,
  title     = {Efficient Streaming Audio-Visual Target Speaker Extraction for Real-World Acoustic Scenes},
  author    = {Sang, Wendi and Li, Kai and Li, Yifan and Huang, Jianqiang and Hu, Xiaolin},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}

@misc{jusperlee_falcon,
  author = {Sang, Wendi and Li, Kai and Li, Yifan and Huang, Jianqiang and Hu, Xiaolin},
  title  = {{Falcon}: Streaming Audio-Visual Target Speaker Extraction},
  url    = {https://github.com/JusperLee/Falcon},
  note   = {Pretrained weights: https://huggingface.co/JusperLee/Falcon}
}

@misc{hyperinspire_inspireface,
  author = {{HyperInspire}},
  title  = {{InspireFace}: Cross-Platform Face Recognition SDK},
  url    = {https://github.com/HyperInspire/InspireFace}
}

@misc{hyperinspire_pikachu,
  author = {{HyperInspire}},
  title  = {{Pikachu}: Model Pack for {InspireFace}},
  url    = {https://github.com/HyperInspire/InspireFace#preparation},
  note   = {Model pack version 4.0}
}
```
