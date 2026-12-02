# Metodologia

Este documento descreve as escolhas de modelagem de cada etapa e as equações implementadas.
A numeração das seções segue o guia da disciplina.

## 1. O que é considerado "pluma"

**Pluma** é a região contínua de fumaça ou vapor visível que sai de uma fonte localizada
(chaminé, foco de queimada, escapamento) e é transportada pelo ar. O que conta como pluma:

- a fumaça visível de ponta a ponta, da fonte até onde ainda se distingue do fundo (incluindo
  as bordas difusas);
- **não** contam as chamas, as nuvens, a neblina homogênea nem os reflexos.

Variações visuais incluídas: fumaça escura (absorvente) e clara (espalhadora), fundo de céu
limpo ou nublado, vegetação ao fundo e variação de distância.
Confusores registrados como negativos: nuvens, céu claro, postes e fios, chamas.

Classe única no detector: `pluma` (id 0).

## 3. Metadados

Cada vídeo tem um arquivo YAML (`data/metadata/`) com fonte, autor, data e hora local, fuso
IANA, coordenadas da câmera, incertezas (de tempo, em minutos; de posição, em metros),
dispositivo, resolução e condições. O horário de cada quadro é

$$t_{\text{UTC}}(k) = t_{0,\text{UTC}} + k / \text{fps}$$

`python -m pluma extract` avisa quando há campos obrigatórios vazios ou marcados `TODO`.

## 4. Divisão dos dados

A divisão é feita sobre **grupos**, não sobre imagens (`dataset.group_split`):

| Fonte | Grupo |
|---|---|
| vídeo próprio | blocos temporais de `block_seconds` (3 s), descartando `gap_seconds` (1 s) em cada fronteira |
| D-Fire | prefixo do arquivo + bloco de 200 números consecutivos (aproxima a sequência de origem) |
| sintético | cenário (fundo e parâmetros) |

Grupos inteiros são sorteados (com semente fixa) para treino, validação e teste, com proporção
aproximada de 70/15/15. Assim, quadros quase idênticos nunca ficam em lados opostos da divisão.
O arquivo `split.csv` registra a atribuição.

## 5. Pré-processamento e super-resolução

- A extração amostra 1 a cada `frame_step` quadros, salva em JPEG (qualidade 95) e,
  opcionalmente, redimensiona. Tudo fica registrado em `frames.csv`. O vídeo original não é
  alterado.
- **Experimento de super-resolução:** cada quadro original serve de referência. A partir dele:
  1. a resolução é reduzida por um fator 4;
  2. a imagem é recuperada por (a) interpolação bicúbica e (b) Real-ESRGAN `realesr-general-x4v3`;
  3. detecção e segmentação são repetidas e comparadas com a referência (IoU da caixa, IoU da
     máscara, razão de áreas, erro do centroide e PSNR).

  As imagens das três versões ficam salvas com o mesmo nome para inspeção visual de artefatos.

## 6. Detector YOLO

- Modelo base: YOLOv8n (Ultralytics). A versão, a semente, a resolução, as épocas e o aumento
  de dados ficam em `runs/train_*/run.json`.
- Aumento de dados só com variações plausíveis: brilho/saturação, pequena rotação (±3°),
  translação e escala, espelhamento horizontal. **Sem** espelhamento vertical, porque uma pluma
  de cabeça para baixo não é plausível.
- A avaliação usa o conjunto de **teste**, que nunca participou do ajuste. Saídas: mAP50,
  mAP50-95, precisão e revocação, mais imagens com anotações e predições lado a lado
  (`runs/train_*/teste/`).
- Os detectores sem treino (zero-shot: YOLOE e YOLO-World com o texto "smoke") servem só para
  **pré-anotar**. No vídeo de teste a confiança deles ficou abaixo de 0,15.

## 7. Segmentação e atributos

Prompt de caixa → MobileSAM (ou GrabCut) → limpeza morfológica → máscara.
Máscaras revisadas à mão em `data/annotations/<video>/masks/` **substituem** as automáticas.

Atributos (`features.mask_features`), todos em pixels:

| Atributo | Definição |
|---|---|
| área | número de pixels da máscara |
| largura, altura | extensão da caixa mínima da máscara |
| centroide $(u, v)$ | $(m_{10}/m_{00},\ m_{01}/m_{00})$ |
| orientação | $\theta = \tfrac12 \operatorname{atan2}(2\mu_{11}, \mu_{20}-\mu_{02})$, convertida para "y para cima", em (−90°, 90°] |
| eixos, excentricidade | autovalores da matriz de covariância da máscara |
| fração da imagem | área / (L·A) |

A conversão para metros só acontece se `camera.meters_per_pixel` for informado.

## 8. Análise temporal

1. **Associação:** algoritmo húngaro sobre o custo $d/D - 0{,}5\,\text{IoU}$, em que $d$ é a
   distância entre centroides e $D$ a diagonal da imagem. Um par só é aceito se a distância for
   menor que um limite ou se houver sobreposição mínima.
2. **Lacunas:** uma trilha sem detecção por mais de `max_gap_frames` termina. O passo seguinte é
   marcado como `gap` e **não** é interpolado.
3. **Movimento da câmera:** em vídeos filmados na mão, a câmera se move junto com a pluma. Para
   separar os dois, uma transformação de similaridade $M_t$ entre quadros consecutivos é estimada
   com pontos ORB **do fundo** (a máscara da pluma é excluída) e RANSAC. O centroide é levado ao
   referencial do primeiro quadro:
   $$\tilde{\mathbf c}_t = T_t^{-1}\mathbf c_t,\quad T_{t+1} = M_t T_t,\quad \Delta\mathbf c_t = \tilde{\mathbf c}_{t+1}-\tilde{\mathbf c}_t$$
   O deslocamento bruto (sem compensação) também é salvo, para comparação.
4. O deslocamento aparente é dado em px e px/s. Ele **não** é uma velocidade física.

## 9. ERA5

- Produto: *ERA5 hourly data on single levels* (Copernicus C3S); u10, v10 (m/s), t2m (K);
  grade de 0,25° (~28 km); resolução de 1 h.
- Acesso: API oficial (`cdsapi`, com chave) ou o mesmo ERA5 pela Open-Meteo (sem chave), que
  devolve o ponto de grade mais próximo.
- Associação: no espaço, o ponto de grade mais próximo (ou interpolação bilinear); no tempo,
  interpolação linear entre as horas.
- Convenções: $u>0$ sopra para leste e $v>0$ sopra para norte. A direção meteorológica (de onde
  o vento vem) é
  $$\phi = (270° - \operatorname{atan2}(v,u)) \bmod 360°$$
- **Projeção na imagem** para uma câmera que aponta para o azimute $\alpha$:
  $$w_r = u\cos\alpha - v\sin\alpha \quad(\text{para a direita da imagem}),\qquad w_f = u\sin\alpha + v\cos\alpha \quad(\text{afastando-se da câmera})$$
  Só $w_r$ produz deslocamento horizontal na imagem. O teste compara o sinal de $\Delta u$ com o
  sinal de $w_r$:
  - concordância ≥ 0,6: compatível;
  - concordância ≤ 0,4: incompatível;
  - $|w_r|/|w| < 0{,}3$ (vento quase paralelo à visada): inconclusivo.

  O deslocamento vertical na imagem não é comparado, porque é dominado pelo empuxo (a ascensão
  da pluma).
- Compatibilidade de direções é evidência de associação, não de causa.

## Beer-Lambert e modelo de pluma gaussiana

Lei de Beer-Lambert para a luz que atravessa a pluma:

$$I = I_0\,e^{-\tau},\qquad \tau = \int k\,c\,dl \;\Rightarrow\; \tau = -\ln\frac{I}{I_0}$$

- $I$ é a luminância **linearizada**: $I = \text{Y}\big((\text{RGB}/255)^{\gamma}\big)$, com $\gamma = 2{,}2$.
- $I_0$ é o fundo sem pluma, estimado por uma superfície polinomial ajustada num anel em volta
  da máscara (ou por inpainting, para fundos com textura).

Modelo de pluma gaussiana (fonte pontual contínua, vento $U$ ao longo de $x$):

$$C(x,y,z) = \frac{Q}{2\pi U\sigma_y\sigma_z}\exp\!\left(-\frac{y^2}{2\sigma_y^2}\right)\exp\!\left(-\frac{(z-H)^2}{2\sigma_z^2}\right)$$

Vista de lado pela câmera, a profundidade óptica é a integral ao longo da linha de visada ($y$):

$$\tau(x,z) \propto \frac{Q}{\sqrt{2\pi}\,U\,\sigma_z(x)}\exp\!\left(-\frac{(z-H)^2}{2\sigma_z(x)^2}\right)$$

Daqui saem duas previsões que o código testa:

1. **Forma:** cada corte transversal de $\tau$ é uma gaussiana de desvio-padrão $\sigma_z(x)$.
   A gaussiana é ajustada só às amostras *dentro* da máscara (gaussiana truncada). Se os zeros
   de fora da máscara entrassem no ajuste, $\sigma$ sairia subestimado onde a pluma é tênue.
2. **Conservação:** $\int\tau\,dz \propto Q/U$ não depende de $x$. O coeficiente de variação
   dessa integral mede quão bem o modelo descreve a pluma.

O crescimento da largura é ajustado por $\sigma(x) = a\,x^b$ (a forma das curvas de
Pasquill-Gifford). Também é ajustado $\sigma(x) = a\,(x+x_0)^b$, com origem virtual $x_0$, porque
a máscara raramente começa exatamente na fonte.

**Limitações:**
- $\tau$ é relativo ($k$ desconhecido);
- fumaça clara espalha luz e pode deixar $I > I_0$ (o código usa o módulo e registra o caso);
- vento ao longo da visada encurta a pluma na imagem;
- a pluma de uma queimada vem de uma fonte extensa, não pontual.

## Verificação com dados sintéticos

`python -m pluma synthetic` gera um vídeo sintético com estes ingredientes:
- a equação acima, com $\sigma_z = 0{,}6\,x^{0{,}75}$;
- a pluma avançando para a direita;
- vento de oeste com a câmera apontando para o norte (então o vento sopra para a direita da imagem);
- tremor de câmera;
- nuvens;
- ruído e compressão JPEG.

A máscara e o $\tau$ verdadeiros são salvos para cada quadro. Rodar o pipeline sobre esse vídeo
mede o erro de cada etapa contra valores conhecidos. O vídeo sintético **não substitui** o vídeo
real.

## 10. Reprodutibilidade

- Cada comando cria `runs/<etapa>_<data-hora>/` com `config.yaml` (cópia exata) e `run.json`
  (commit git, versões das bibliotecas, semente, parâmetros, métricas e arquivos gerados), e
  acrescenta uma linha em `runs/experimentos.csv`.
- Os pesos treinados são identificados pelo caminho registrado no `run.json` do treino.
- Os testes automatizados (`pytest`) verificam as partes determinísticas: convenções do vento,
  UTC, atributos, rastreamento, compensação de câmera, Beer-Lambert e divisão sem vazamento.
