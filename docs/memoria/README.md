# Memoria técnica (informe de 3 páginas)

Estructura, estilo tipográfico y guion de revisión salen de la plantilla
`plantilla_memoria`; `preambulo.tex`, `estilo_figuras.py` y `revisa_tex.py` son
copias suyas y no deben editarse aquí.

## Ficheros

| Fichero | Qué es |
|---|---|
| `main.tex` | Armazón: título, preámbulo y las cuatro secciones. |
| `sec_problema.tex` | Definición del problema y punto de partida (ARCA). |
| `sec_sistema.tex` | Diseño del sistema y decisiones de arquitectura. |
| `fig_arquitectura.tex` | Figura 1, dibujada en TikZ (no es una imagen). |
| `sec_experimentos.tex` | Sección 3: bancos, configuraciones C1–C4 y métricas. |
| `sec_resultados.tex` | Continuación de la sección 3: figura 2, análisis, fallos y limitaciones. |
| `figura_exactitud.py` | Genera `figuras/exactitud_90.png` leyendo `reports/`. |

## Compilar

```bash
python figura_exactitud.py     # regenera la figura 2 desde reports/
python revisa_tex.py .         # revisión estática, 0 errores antes de compilar
pdflatex main && pdflatex main
```

No lleva bibliografía: con el límite de páginas no cabe y el informe no cita
literatura.

## De dónde sale cada cifra

- ARCA fase 1, un Qwen3-0,6B sin herramientas (4/90 base, 13/90 SFT, 23/90 GRPO,
  y el reparto por tipo): `eval/plot_numeric.py`.
- Especialistas y monolítico sobre los 600, Wilson y McNemar:
  `reports/numeric_hf_t0_600_stats.json`.
- Tokens y latencias del 1,7B: `reports/numeric_hf_t0_600_{specialists,monolithic}.json`.
- Qwen3-27B sobre los 90: `reports/numeric_ep_t0.json` y `reports/numeric_ep_t1.json`.
- Sistema completo con router, C3 (89/90 en test, 598/600, routing 600/600, y
  150/150 en cuota y en TAE): corrida no publicada en `reports/`; los valores
  están escritos a mano en `figura_exactitud.py` y en el texto.
- ARCA fase 4, ya con Qwen3-1,7B y thinking (13 de 23; 6 de 23 en la primera
  ejecución y 2 de 23 con los modelos de 0,6B; el fallo del ratio que da 13,64 en
  vez de 27,79): todo ello sale del informe final de ARCA, no de este
  repositorio, y el propio informe advierte de que el 13 de 23 es optimista
  porque las correcciones se hicieron mirando ese mismo banco.
