# Detecção e análise espaço-temporal de plumas em vídeo

Trabalho da disciplina **Modelagem Computacional** (UNIFESP, Profa. Raquel Lobosco).

Alunos: Rafael Pires Moreira Silva e Yago Koki

Link do video explicativo: https://youtu.be/wjRiRQ5ZQWk


O pipeline faz o seguinte:
- detecta a pluma com **YOLO** e a segmenta com **SAM** (ou GrabCut);
- mede os atributos visuais da pluma e acompanha sua evolução no tempo, compensando o movimento da câmera;
- cruza o deslocamento observado com o vento do **ERA5**;
- liga a imagem à física pela **Lei de Beer-Lambert** e pelo **modelo de pluma gaussiana**.

Um vídeo **sintético**, gerado a partir do próprio modelo físico, serve de gabarito para medir o erro de cada etapa.

```
vídeo ──► quadros + UTC ──► YOLO ──► SAM ──► atributos ──► rastreamento ──► Δc (px/s)
            (metadados)                         │          (câmera compensada)    │
                                                ▼                                 ▼
                                      Beer-Lambert: τ = -ln(I/I0)        ERA5 u10,v10 → vento
                                      perfis gaussianos → σ(x) = a·x^b   projetado na imagem
```

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `src/pluma/` | código (um módulo por etapa, ver tabela abaixo) |
| `configs/` | `default.yaml` (vídeo real), `synthetic.yaml` (verificação), `video01_provisorio.yaml` (YOLOE zero-shot), `video01_dfire.yaml` (detector só D-Fire) |
| `data/metadata/` | metadados de cada vídeo (local, data, hora, câmera) |
| `data/raw/` | vídeos originais (fora do git) |
| `docs/` | [metodologia e equações](docs/metodologia.md), [como obter, documentar e anotar o vídeo](docs/video_e_anotacao.md) |
| `outputs/<video>/` | tabelas (CSV/JSON), figuras e `relatorio.md` gerado automaticamente |
| `runs/` | registro de cada execução: `config.yaml` + `run.json` + `experimentos.csv` |
| `tests/` | testes automatizados (`pytest`) |

| Módulo | Seção do guia | O que faz |
|---|---|---|
| `metadata.py`, `frames.py` | 3, 5 | metadados, conversão para UTC, extração de quadros com carimbo de tempo |
| `dataset.py` | 4 | divisão treino/val/teste **por grupo** (vídeo, bloco temporal, cenário) |
| `train.py`, `detect.py` | 6 | treino e avaliação do YOLO; YOLOE zero-shot só para pré-anotação |
| `segment.py`, `features.py` | 7 | SAM/GrabCut a partir das caixas; área, largura, altura, centroide, orientação |
| `camera_motion.py`, `tracking.py` | 8 | movimento da câmera (ORB + RANSAC), associação húngara, Δc, lacunas |
| `era5.py`, `wind.py` | 9 | ERA5 (CDS ou Open-Meteo) e substituto ECMWF IFS para datas recentes; convenções u/v, projeção do vento na imagem |
| `beer_lambert.py` | extra | profundidade óptica, perfis transversais, ajuste σ(x) |
| `superres.py` | 5 | experimento com Real-ESRGAN × bicúbica × baixa resolução |
| `synthetic.py` | verificação | vídeo e dataset sintéticos com gabarito |
| `explog.py`, `report.py` | 10 | registro de experimentos e relatório |

## Como rodar

O código foi testado com Python 3.13 em CPU (Windows).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
pytest -q
```

### 1. Verificação com o vídeo sintético (cerca de 15 min em CPU)

```powershell
python -m pluma synthetic --config configs/synthetic.yaml --n-images 400
python -m pluma dataset   --config configs/synthetic.yaml
python -m pluma train     --config configs/synthetic.yaml
python -m pluma run       --config configs/synthetic.yaml
python -m pluma superres  --config configs/synthetic.yaml
```

### 2. Vídeo real

1. Coloque o vídeo em `data/raw/` e preencha `data/metadata/video_metadata.yaml`: **local, data,
   hora, fuso** e, se possível, a direção da câmera. Ver [docs/video_e_anotacao.md](docs/video_e_anotacao.md).
2. Extraia os quadros e gere a pré-anotação:
   ```powershell
   python -m pluma extract
   python -m pluma pre-annotate
   ```
3. Revise as caixas num anotador (CVAT, Label Studio ou Roboflow) e salve em
   `data/annotations/<video>/labels/`. Para ~10 quadros, salve também máscaras em `.../masks/`.
4. Baixe o D-Fire, monte o dataset e treine:
   ```powershell
   python -m pluma dataset --dfire data/external/dfire
   python -m pluma train
   ```
5. Rode o pipeline completo e o experimento de super-resolução:
   ```powershell
   python -m pluma run
   python -m pluma superres
   ```

Cada etapa também pode ser chamada sozinha: `extract`, `detect`, `segment`, `track`, `era5`,
`beer-lambert`, `superres`, `evaluate` e `report`.

## Resultados

### Verificação com o vídeo sintético (gabarito conhecido)

Relatório completo em [outputs/synthetic/relatorio.md](outputs/synthetic/relatorio.md). As tabelas
de validação são geradas por `python scripts/validar_sintetico.py`.

| Etapa | Resultado | Gabarito / referência |
|---|---|---|
| Detector YOLOv8n (teste agrupado por cenário, 60 imagens) | mAP50 = 1,00; mAP50-95 = 0,79; P = 0,99; R = 1,00 | — |
| Detecção no vídeo (120 quadros) | P = R = 1,00; IoU médio das caixas = 0,88 | máscara verdadeira |
| Segmentação MobileSAM × GrabCut | IoU 0,64 × **0,86** | máscara verdadeira |
| Compensação da câmera (erro médio da posição) | 0,26 px (x), 0,10 px (y) | 5,4 / 6,9 px sem compensação |
| Deslocamento líquido do centroide | +155 px para a direita, em 8 s | a pluma avança para a direita |
| Vento × deslocamento | concordância de sinal 0,81 → **compatível** | vento de oeste, câmera apontando para o norte |
| Lei σ(x) = a·x^b com τ verdadeiro | b = **0,749** | b = 0,75 |
| Mesma lei com τ estimado da imagem (pipeline completo) | b = 0,63 a 0,65 | b = 0,75 |
| Super-resolução (redução ×4) | IoU da máscara: baixa resolução 0,90; bicúbica 0,88; Real-ESRGAN 0,73 | resolução original |

Leitura dos resultados:

- **Segmentação:** o SAM tende a recortar só o núcleo denso de uma pluma difusa (razão de área
  de cerca de 0,8). O GrabCut, inicializado pela caixa do YOLO, segue melhor as bordas difusas.
  No vídeo real é preciso revisar as máscaras nos dois casos.
- **Beer-Lambert:** o ajuste de perfis recupera b exatamente quando τ é o verdadeiro. O erro
  aparece na inversão τ = f(I, I₀), e o script de validação separa as duas causas:
  - o núcleo opaco **satura** (τ > 3 é lido como cerca de 2,7);
  - nas caudas, o fundo estimado sob nuvens **superestima** τ (0,07 é lido como 0,12).

  Modelar a radiância própria da fumaça (S) e excluir o núcleo saturado do ajuste sobe b de
  0,45 para cerca de 0,6. Esse é o limite do método com uma única câmera RGB.
- **Super-resolução:** numa pluma de bordas suaves, reduzir a resolução quase não muda o
  resultado. O Real-ESRGAN **piora** a máscara, porque inventa textura nas bordas. Isso confirma
  o alerta do guia: ampliar não recupera detalhe real.

### Vídeo real: incêndio em Copacabana (06/12/2026)

O vídeo é de **terceiros**: imagens de redes sociais divulgadas pelo O Globo, com uso autorizado
pela professora. Ele mostra um incêndio em prédio residencial na Rua Fernando Mendes, 28,
em Copacabana, Rio de Janeiro. O arquivo recebido por WhatsApp não traz data nem GPS, então o local e a hora vêm do
noticiário: bombeiros acionados às 16h06, horário adotado **16h15 ±30 min**, e coordenadas
geocodificadas no OpenStreetMap. Detalhes e fontes estão em
[data/metadata/video_metadata.yaml](data/metadata/video_metadata.yaml). O vídeo tem 42,5 s
(612×652, 30 fps), câmera na mão e zoom. Só se analisa até 40,5 s, porque depois vem a vinheta
(`video.end_s`).

**Referência anotada à mão** (CVAT, em `data/annotations/video01/`):
- caixas em 51 quadros espaçados ao longo do vídeo, revisadas pelo autor a partir da
  pré-anotação do YOLOE;
- contornos (polígonos) desenhados do zero em 9 quadros.

Os quadros anotados foram divididos **por blocos temporais de 3 s**, à parte do D-Fire, com
1 s de exclusão nas fronteiras. Resultado: 16 quadros de treino, 6 de validação e **12 de teste,
vindos de 6 blocos diferentes**. Os quadros de fronteira não entram nem no treino nem no teste.

**Detecção no vídeo (pergunta 1):**

| Detector | Quadros avaliados | P | R | F1 | IoU médio das caixas |
|---|---|---|---|---|---|
| YOLOv8n treinado só com D-Fire (nunca viu o vídeo) | 51 | — (nenhuma detecção) | **0,00** | — | — |
| YOLOE zero-shot ("smoke") | 51 | 0,90 | 0,90 | 0,90 | 0,94* |
| YOLOv8n treinado com D-Fire + 16 quadros do vídeo | **12 de teste** | **1,00** | **1,00** | **1,00** | 0,90 |

\* Inflado: a referência partiu das caixas do YOLOE (efeito de ancoragem).

No teste do D-Fire, o detector só D-Fire tem mAP50 de 0,65. O retreinado, avaliado no teste
combinado (D-Fire + vídeo), tem mAP50 de 0,68, mAP50-95 de 0,35, P de 0,70 e R de 0,64.

**Segmentação**, com as caixas anotadas à mão (`python scripts/validar_video.py`), em 9 quadros:

| Segmentador | IoU médio | IoU mediano | Dice médio | Razão de área |
|---|---|---|---|---|
| MobileSAM | **0,875** | 0,899 | 0,932 | 1,06 |
| GrabCut | 0,853 | 0,860 | 0,921 | 1,14 |

No pipeline completo, com as caixas do detector retreinado e o SAM, o IoU médio é 0,861. Parte
desses 9 quadros entrou no treino do detector, então o número que vale para o segmentador é o
da tabela acima.

**Demais etapas** (pipeline completo com o detector retreinado e o SAM):

| Etapa | Resultado |
|---|---|
| Detecção e rastreamento | fumaça em 406 de 406 quadros; 1 trilha cobrindo 100% do vídeo, sem lacunas |
| Movimento da câmera | registro em 100% dos pares (99,8% direto na referência) |
| Atributos | área aparente com CV de 0,20; desvio-padrão da orientação de 12° |
| Vento × deslocamento | **ECMWF IFS 0,25°** do mesmo dia e hora, como substituto do ERA5 ainda não publicado: 1,9 m/s vindo de 74° (ENE); o GFS concorda (2,0 m/s de 72°). Com a câmera olhando para 324° ±20°, o vento empurraria a fumaça para a **esquerda** da imagem. O deslocamento lateral observado vai para cada lado em cerca de metade dos 405 passos: concordância 0,51 → **misto**, em toda a faixa de 304° a 344° |
| Beer-Lambert, σ(x) = a·x^b | só 38 de 120 perfis são gaussianos; b = −0,13 com R² log-log = 0,03 (com as máscaras do YOLOE: b = 0,58, R² = 0,26). **Instável: não mede dispersão** |
| Super-resolução (redução ×4, 15 quadros) | taxa de detecção: baixa resolução 1,00; bicúbica 0,60; Real-ESRGAN 1,00. IoU da máscara: 0,89, 0,91 e 0,92 |

Leitura:

- **Generalização do detector (pergunta 1):** treinado só com o D-Fire, o detector não acha
  a fumaça do vídeo em nenhum quadro. O D-Fire tem fumaça clara e distante; o vídeo, fumaça
  preta e próxima. Bastaram 16 quadros anotados do vídeo no treino para ele acertar todos os 12
  quadros de teste, que vêm de trechos do vídeo que ele não viu. O teste é pequeno (12 quadros,
  6 blocos) e de um único vídeo: isso mostra adaptação a esta cena, não generalização para
  outros incêndios.
- **Segmentação (pergunta 2):** com fumaça preta e densa, o SAM supera o GrabCut (IoU de 0,875
  contra 0,853). No sintético, com fumaça clara e difusa, foi o contrário (0,64 contra 0,86). A
  escolha do segmentador depende do tipo de fumaça.
- **Beer-Lambert:** o modelo de pluma gaussiana supõe uma pluma estacionária, transportada pelo
  vento e vista contra o céu. Aqui a fumaça sai em bolhas turbulentas, perto da fonte, e o fundo
  é em grande parte fachada de prédio. O expoente muda de sinal conforme a máscara usada, então
  o ajuste não é registrado como medida de dispersão, só como limitação do método nesta cena.
- **Vento:** não se usou vento de outro dia, porque ele não descreve as condições do evento.
  O substituto é o modelo operacional do ECMWF (IFS), o mesmo sistema que gera o ERA5, na
  mesma grade de 0,25°, para 06/12 às 19h UTC. A Open-Meteo devolve o ponto de grade
  (−22,75; −43,25), em terra, a cerca de 25 km.
- **Direção da câmera:** foi estimada só pela geometria fixa da cena, sem olhar para a fumaça.
  A marquise do Hotel Excelsior aparece à direita, e no mapa o hotel fica no lado nordeste da
  Rua Fernando Mendes, perto da Av. Atlântica. Então a câmera olha para o noroeste, ao longo da
  rua (324° ±20°). Detalhes em `data/metadata/video_metadata.yaml`.
- **Vento × fumaça (pergunta 4):** o deslocamento lateral da fumaça não segue o vento do
  modelo; não há deriva consistente para nenhum lado. Isso é plausível:
  - o vento era fraco (1,9 m/s);
  - perto da fonte, a fumaça quente sobe por empuxo, e a subida domina o movimento;
  - entre prédios altos (um cânion urbano), o vento local é canalizado e não reproduz o vento
    regional de uma célula de 28 km;
  - a câmera na mão, com zoom, deixa resíduos de compensação da mesma ordem que o deslocamento.

  O resultado vale como **falta de evidência de associação**, não como refutação do vento.
- **Super-resolução (pergunta 5):** a fumaça deste vídeo é grande e de alto contraste. Com o
  detector retreinado, reduzir a resolução 4 vezes quase não muda o resultado, e as diferenças
  de IoU entre as três versões (0,89 a 0,92) são pequenas para 15 quadros. A bicúbica perde
  detecções (0,60), e o Real-ESRGAN não piorou as máscaras aqui, ao contrário do sintético.
  Com o detector zero-shot o quadro foi outro: sem ampliar, ele não detectava nada. Ou seja, o
  efeito da super-resolução depende do detector e do tipo de fumaça, e não há ganho claro.

Para reproduzir, depois de colocar o vídeo em `data/raw/Video.mp4` e as anotações em
`data/annotations/video01/` (ver [docs/video_e_anotacao.md](docs/video_e_anotacao.md)):

```powershell
python -m pluma dataset --dfire data/external/dfire --dfire-max 3000 --smoke-class 0 --no-synthetic
python -m pluma train                    # detector D-Fire + quadros do vídeo
python -m pluma run                      # pipeline completo + avaliação nos quadros de teste
python -m pluma superres
python scripts/validar_video.py          # SAM × GrabCut com as caixas anotadas
python -m pluma run --config configs/video01_provisorio.yaml   # comparação: YOLOE zero-shot
```

A comparação com o detector treinado só com o D-Fire (`configs/video01_dfire.yaml`) usa os pesos
`models/pluma_yolo_dfire.pt`, gerados por `python -m pluma train` com um dataset montado antes
de existirem anotações do vídeo.

O D-Fire usado é parte do espelho público `badsaarow/d-fire` no Hugging Face: 2 de 9 partes do
treino e 1 de 3 do teste, convertidas para `train/` e `test/` com `images/` e `labels/`. Os
links oficiais em OneDrive estavam indisponíveis.

## Perguntas de pesquisa e como são respondidas

| Pergunta (guia, seção 2) | Evidência produzida |
|---|---|
| 1. O detector funciona em diferentes condições? | precisão, revocação e mAP no teste agrupado; quadros anotados do vídeo próprio (`evaluate`) |
| 2. A segmentação é consistente? | IoU e Dice contra máscaras de referência; SAM × GrabCut |
| 3. Como área, orientação e centroide variam? | `main_track.csv`, `series_temporais.png`, CV da área, desvio-padrão da orientação |
| 4. O deslocamento é compatível com o vento? | `wind_comparison.json`: concordância de sinal entre Δu e o vento projetado na imagem |
| 5. A super-resolução ajuda? | `superres_resumo.csv`: detecção, IoU e PSNR (baixa resolução × bicúbica × Real-ESRGAN) |

## Limitações (resumo)

- Todas as medidas são **aparentes** (em pixels). Sem calibração da câmera não há metros nem m/s.
- O ERA5 tem resolução de 0,25° e 1 h: descreve a média da célula, não o vento junto à pluma.
- Concordância entre direções é evidência de associação, não de causa.
- O τ de Beer-Lambert é relativo e depende do fundo estimado. Fumaça clara espalha luz.
- Os dados sintéticos verificam o código, não o desempenho em cenas reais.

## Referências

- Ultralytics YOLO e SAM/MobileSAM — https://docs.ultralytics.com
- Kirillov et al. (2023). *Segment Anything*. ICCV.
- Venâncio et al. (2022). *An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices* (D-Fire). Neural Computing and Applications.
- Hersbach et al. (2020). *The ERA5 global reanalysis*. QJRMS 146:1999–2049.
- Wang et al. (2021). *Real-ESRGAN*. ICCVW.
- Seinfeld & Pandis. *Atmospheric Chemistry and Physics* — modelo de pluma gaussiana e coeficientes de dispersão.
