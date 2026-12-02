# Relatório — synthetic

_Gerado automaticamente por `python -m pluma report`. Medidas em pixels são APARENTES._

## 1. Dados e metadados

| Campo | Valor |
|---|---|
| Fonte | sintético (modelo gaussiano + Beer-Lambert) |
| Início (UTC) | 2026-08-20T17:00:00+00:00 |
| Fuso original | America/Sao_Paulo |
| Local (lat, lon) | -23.2237, -45.9009 (± 0 m) |
| Câmera | sintética — 640×480 @ 15.0 fps |
| Duração | 8.0 s; 120 quadros analisados (1 a cada 1) |

## 2. Detecção e segmentação

- Detecção (IoU ≥ 0,5) em 120 quadros de referência: precisão **1.000**, revocação **1.000**, F1 **1.000**.
- Segmentação: IoU médio **0.633** (mediana 0.632), Dice médio 0.775, razão de área 0.80.

![segmentação](figs/segmentacao/synthetic_f000060.jpg)

## 3. Evolução temporal e deslocamento aparente

- Trilha principal: 120 observações (cobertura 100% dos quadros), 0 lacunas.
- Movimento de câmera estimado com sucesso em 100% dos pares.
- Velocidade aparente média do centroide (estabilizado): Δu = 19.5 px/s, Δv = 2.5 px/s (v positivo = para baixo).
- Deslocamento líquido: {"du_px": 154.8, "dv_px": 20.0, "direction_deg": -7.4, "frames": 119}
- Variabilidade: CV da área = 0.93, desvio-padrão da orientação = 4.1°.

![séries](figs/series_temporais.png)

![trajetória](figs/trajetoria.png)

## 4. Vento (ERA5) × deslocamento

- Produto: ERA5 SINTÉTICO (pluma.synthetic) - vento verdadeiro do cenário; ponto de grade {'lat': -23.25, 'lon': -46.0}.
- Vento a 10 m: 5.0 m/s vindo de 270° (u = 5.00, v = 0.00 m/s); T2m = 25.0 °C.
- Azimute da câmera: 0.0. Componente do vento para a direita da imagem: 5.00 m/s; ao longo da visada: 0.00 m/s.
- Concordância de sinal (Δu × vento): 0.81 em 119 passos → **compatível**.

![vento](figs/vento_vs_deslocamento.png)

## 5. Beer-Lambert e perfil gaussiano

- 111 de 120 perfis transversais bem descritos por uma gaussiana (R² mediano 0.95).
- Ajuste σ(x) = a·x^b: a = 0.995, **b = 0.634** (R² log-log 0.98).
- Coeficiente de variação de ∫τ ds ao longo de x: 0.23 (0 = conservação perfeita).
- Valor verdadeiro (sintético): a = 0.6, b = 0.75.

![sigma](figs/sigma_vs_x.png)

## 6. Super-resolução

| variant     |   deteccao |   box_iou |   mask_iou |   psnr |   conf |
|:------------|-----------:|----------:|-----------:|-------:|-------:|
| baixa_res   |          1 |     0.99  |      0.902 | 39.402 |  0.866 |
| bicubica    |          1 |     0.99  |      0.882 | 41.951 |  0.867 |
| real_esrgan |          1 |     0.923 |      0.728 | 39.642 |  0.845 |


## Limitações

- Medidas aparentes em pixels; sem calibração da câmera não há conversão para metros nem m/s.
- ERA5 tem resolução de 0,25° e 1 h; representa a média da célula, não o vento local da pluma.
- Compatibilidade de direções é evidência de associação, não prova de causalidade.
- τ obtido por Beer-Lambert é relativo (coeficiente de extinção desconhecido) e sensível ao fundo estimado.
