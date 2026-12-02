# models

Os pesos ficam fora do git (são grandes). A procedência de cada um fica registrada no
`run.json` da execução que o gerou ou usou.

| Arquivo | Origem |
|---|---|
| `pluma_yolo.pt` | `python -m pluma train` (D-Fire + anotações próprias) |
| `pluma_yolo_sintetico.pt` | `python -m pluma train --config configs/synthetic.yaml` |
| `mobile_sam.pt` | baixado automaticamente pelo Ultralytics (MobileSAM) |
| `yoloe-11s-seg.pt`, `mobileclip_blt.ts` | baixados pelo Ultralytics (pré-anotação zero-shot) |
| `realesr-general-x4v3.pth` | Real-ESRGAN, baixado de github.com/xinntao/Real-ESRGAN (releases v0.2.5.0) |
