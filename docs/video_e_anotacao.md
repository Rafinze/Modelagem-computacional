# Como obter o vídeo, documentá-lo e anotá-lo

## Exigência mínima

O vídeo precisa ter **local, data e hora** conhecidos. Sem isso não há como cruzar com o ERA5.

## Opção A: gravar o próprio vídeo (recomendado)

Bastam de 30 a 60 s com o celular, numa janela curta (fim de semana ou começo da manhã).

1. **Localização ativada** antes de gravar: o celular grava as coordenadas e o horário no
   próprio arquivo.
2. **Celular apoiado** (num muro, num carro ou num tripé). Câmera parada deixa a análise de
   deslocamento muito mais limpa. O código compensa o tremor, mas tem limite.
3. **Pluma vista de lado**, com céu ao fundo e a fonte dentro do quadro.
4. **Anote a direção para onde a câmera aponta** (bússola do celular, ou o Google Maps marcando
   um ponto de referência). Esse é o `camera.azimuth_deg`, e sem ele a comparação com o vento
   fica inconclusiva.
5. Se der, grave também 10 s **sem pluma** (só céu e nuvens). São exemplos negativos.
6. Fontes plausíveis: chaminé, churrasqueira, queima de folhas, escapamento de caminhão parado,
   vapor de chaminé industrial ao longe. Prefira **ao ar livre**: vapor dentro de casa não tem
   relação com o vento do ERA5.

Para ler as coordenadas e o horário do arquivo (a ferramenta usada é o `exiftool`):

```powershell
exiftool -GPSLatitude -GPSLongitude -CreateDate -n data/raw/MEU_VIDEO.mp4
```

No Android/iPhone, os detalhes da foto ou do vídeo na galeria também mostram local e hora.

## Opção B: vídeo público com local e hora documentados

| Fonte | Por que serve |
|---|---|
| **HPWREN / FIgLib** (hpwren.ucsd.edu, Fire Ignition Library) | câmeras fixas na Califórnia com coordenadas e horário de cada imagem; mostra o surgimento de plumas de fumaça |
| **Webcams de vulcões** (USGS Kīlauea, INGV Etna) | câmeras fixas, local conhecido, imagens com data e hora |
| **ALERTCalifornia** | rede de câmeras com timelapse e posição |

Cite a fonte no YAML (`source.type: terceiros`, `source.url`, `source.license`).

## Preencher os metadados

Copie `data/metadata/video_metadata.yaml` e troque todos os `TODO`.
Depois rode `python -m pluma extract`: o comando lista o que ainda falta.

## Anotação

Faça a anotação em duas camadas:

1. **Caixas para o detector:** `python -m pluma pre-annotate` gera caixas automáticas em
   `data/annotations/<video>/labels_pre/`. Abra os quadros (`data/interim/frames/<video>/`) num
   anotador:
   - [CVAT](https://app.cvat.ai), [Label Studio](https://labelstud.io) ou
     [Roboflow](https://roboflow.com);
   - classe única `pluma`;
   - exporte no formato **YOLO**.

   Salve os `.txt` em `data/annotations/<video>/labels/`, com o mesmo nome do quadro.
   - Anote também quadros **sem** pluma (arquivo `.txt` vazio).
   - Uns 30 a 60 quadros espalhados ao longo do vídeo bastam para avaliar.
2. **Máscaras de referência:** para uns 10 quadros, desenhe o contorno da pluma (CVAT, polígono)
   e exporte como PNG binário (255 = pluma) em `data/annotations/<video>/masks/<quadro>.png`.
   Essas máscaras são usadas para:
   - medir o IoU da segmentação automática (`python -m pluma evaluate`);
   - substituir a máscara automática no cálculo dos atributos.

## Dados públicos para treinar o detector

**D-Fire** (Venâncio et al., 2022, *Neural Computing and Applications*; licença CC0): mais de 21 mil
imagens de fumaça e fogo, já rotuladas no formato YOLO.
- Download: links no README de https://github.com/gaia-solutions-on-demand/DFireDataset
  (OneDrive) ou a versão no Kaggle.
- Depois de baixar e descompactar em `data/external/dfire/`:

```powershell
python -m pluma dataset --dfire data/external/dfire --dfire-max 3000 --smoke-class 0
python -m pluma train --epochs 50
```

Confira no arquivo de classes do download qual id corresponde a *smoke*: nas versões YOLO usuais
é o 0, mas o README do projeto não fixa esse número.
