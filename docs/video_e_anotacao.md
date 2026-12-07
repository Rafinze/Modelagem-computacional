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
   Essas máscaras servem para medir o IoU da segmentação automática (`python -m pluma evaluate`).
   Por padrão elas **não** substituem a máscara automática (`segmenter.use_manual_masks: false`);
   senão a avaliação compararia a máscara manual com ela mesma.

Quadros anotados que entraram no treino ou na validação do detector (lista em
`data/datasets/pluma/split.csv`) ficam fora da métrica de detecção
(`evaluation.exclude_training_frames`).

### Passo a passo no CVAT (video01)

Arquivos prontos em `data/interim/cvat/`:
- `1_imagens_video01.zip`: os 51 quadros (`data/annotations/video01/quadros_para_anotar.txt`);
- `2_pre_anotacao_yolo11.zip`: as caixas do YOLOE como ponto de partida;
- os 10 quadros para máscara estão em `data/annotations/video01/quadros_para_mascara.txt`.

1. Em https://app.cvat.ai, entre com sua conta (o plano gratuito basta) e crie uma
   **task** (*Tasks → + → Create a new task*).
   - Crie **um único rótulo**, `pluma` (tipo *Any*, para aceitar retângulo e polígono).
   - Em *Select files*, envie `1_imagens_video01.zip`.
2. Abra a task e importe o ponto de partida: *Actions → Upload annotations* → formato
   **YOLO 1.1** → `2_pre_anotacao_yolo11.zip`.
3. Revise quadro a quadro (setas `F` e `D`, ou `→` e `←`):
   - a caixa deve cobrir **toda a fumaça visível** e **excluir as chamas**;
   - se a fumaça encosta na borda, a caixa vai até a borda;
   - use **uma** caixa por massa de fumaça contínua e apague caixas duplicadas ou partidas;
   - desenhe a caixa que faltar com o retângulo (tecla `N`) e apague caixas erradas com `Del`;
   - num quadro sem fumaça, não deixe nenhuma caixa.
4. Nos 10 quadros de `quadros_para_mascara.txt`, desenhe também um **polígono** em volta da
   fumaça:
   - use a ferramenta de polígono, com uns 20 a 40 pontos seguindo a borda;
   - exclua as chamas e o que estiver na frente da fumaça;
   - termine o polígono com `N`.
5. Salve (`Ctrl+S`) e exporte duas vezes (*Actions → Export task dataset*, sem marcar
   "Save images"):
   - formato **YOLO 1.1** para as caixas;
   - formato **CVAT for images 1.1** para as máscaras: ele guarda os pontos dos polígonos.
     O formato "Segmentation mask 1.1" não serve aqui, porque pinta a caixa por cima do
     polígono e o contorno se perde.
6. Importe para o projeto:
   ```powershell
   python scripts/importar_cvat.py --caixas "<zip YOLO 1.1>" --mascaras "<zip CVAT for images 1.1>"
   ```
   O script grava `data/annotations/video01/labels/` e `.../masks/` (PNG com 255 = pluma) e
   confere nomes e tamanhos.

Se o export YOLO trouxer, nos quadros de máscara, uma segunda caixa quase igual à primeira
(gerada a partir do polígono), o script descarta a duplicata (IoU > 0,8 entre as caixas).
