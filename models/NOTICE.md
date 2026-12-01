# Model files

Unofficial ONNX conversion of the open BEN3 model published by Prama LLC.
Not affiliated with or endorsed by Prama LLC.

## Source

- Model: https://huggingface.co/PramaLLC/BEN3
- Revision: `8fcb663279a0865e4a038defec02d1c84dc7f4c5`
- Checkpoint: `ben3.pth`, sha256 `9cdac727cb8df75158fc996af8c311b5f61590e638710b6b8af3c6eee4f90e97`

## What was changed

1. Exported with `torch.onnx.export` (opset 18, static shapes) at 1024, 768
   and 512 pixels. Normalisation, sigmoid and selection of the best of the three
   candidate masks are part of the graph.
2. The last encoder block is absent. The upstream code never reads its output,
   so the exporter drops it. Results are unaffected.
3. Simplified with `onnxslim`.
4. Weights converted to float16 in two flavours: `fp16` computes in float16,
   `fp16w` stores float16 and widens to float32 when the model loads.
5. Weights moved to one shared external-data file per flavour, split into
   32 MiB pieces. `manifest.json` lists the pieces and the sha256 of the whole.

The scripts are in `../tools/`.

## Licences

- BEN3: the model card states MIT, "subject to applicable third-party
  licensing terms". Copyright Prama LLC. The upstream repository has no
  separate licence file.
- The encoder is DINOv3 ViT-B/16 from Meta. The DINOv3 License is in
  `../LICENSE-DINOv3.md` and carries use restrictions. Read it before using
  these weights in a product.
