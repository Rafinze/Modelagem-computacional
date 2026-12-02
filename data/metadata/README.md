# data/metadata

Um arquivo YAML por vídeo, com os campos da seção 3 do guia:

- fonte;
- autor;
- data e hora **local** com o fuso IANA (o código converte para UTC);
- coordenadas da câmera e incerteza;
- direção para onde a câmera aponta (`camera.azimuth_deg`);
- dispositivo, resolução e fps;
- condições de captura e confusores presentes.

Campos obrigatórios para a integração com o ERA5: `recording.start_local`, `recording.timezone`,
`location.lat` e `location.lon`. Sem `camera.azimuth_deg`, a comparação de direção com o vento é
reportada como **inconclusiva**.
