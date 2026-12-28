# Local RIFE Weights Directory

Place your MIT-licensed Practical-RIFE weight files (`.pth`, `.pkl`, `.safetensors`, or `.onnx`) in this directory, for example:

- `rife422_lite.pth`
- `rife426.pth`
- `rife426_heavy.pth`

All weight files (`*.pth`, `*.pkl`, `*.safetensors`, `*.onnx`) are ignored by `.gitignore` and are never bundled into Git commits or PyPI wheels. Both the test suite (`tests/`) and the ComfyUI node (`NeoRifeVFI`) automatically discover weights placed here.
