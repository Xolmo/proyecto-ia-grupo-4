# Versión 2 — clima observado en ajuste, validación y prueba

Generado por `src/v2_reporte.py` a partir de `src/v2_experimento.py` (semilla 42).

## Datos y partición

- Ventana: 2001-2013, el periodo en que las estaciones SENAMHI tienen datos completos.
- Ajuste 2001-2008 · validación 2009-2010 · prueba 2011-2013 (reentrenamiento con 2001-2010 antes de la prueba).
- 42 distritos con al menos 50 casos hasta 2008. Se usan solo las filas con los 9 rezagos de clima observados: 5,786 de 6,552 (88.3%). Ninguna imputación.
- Filas: ajuste 3,569, validación 868, prueba 1,349. Solo casos y con clima usan exactamente las mismas filas.

| Año | Tramo | Filas | Con clima | % | Casos (todas las filas) |
|---|---:|---:|---:|---:|---:|
| 2001 | ajuste | 504 | 382 | 76% | 410 |
| 2002 | ajuste | 504 | 339 | 67% | 733 |
| 2003 | ajuste | 504 | 435 | 86% | 902 |
| 2004 | ajuste | 504 | 484 | 96% | 1027 |
| 2005 | ajuste | 504 | 479 | 95% | 880 |
| 2006 | ajuste | 504 | 475 | 94% | 641 |
| 2007 | ajuste | 504 | 497 | 99% | 644 |
| 2008 | ajuste | 504 | 478 | 95% | 476 |
| 2009 | validacion | 504 | 440 | 87% | 292 |
| 2010 | validacion | 504 | 428 | 85% | 493 |
| 2011 | prueba | 504 | 443 | 88% | 564 |
| 2012 | prueba | 504 | 464 | 92% | 270 |
| 2013 | prueba | 504 | 442 | 88% | 233 |

## Tabla comparativa (prueba)

| Origen | Modelo | Entradas | RMSE val. | RMSE | MAE | PR-AUC val. | PR-AUC | Alertas detectadas | Falsas alarmas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Equipo | Lineal | Solo casos | 1.187 | 1.154 | 0.823 | 0.104 | 0.068 | 2/31 | 13 |
| Equipo | Lineal | Casos + clima observado | 1.186 | 1.159 | 0.826 | 0.106 | 0.059 | 5/31 | 53 |
| Equipo | Árbol de decisión | Solo casos | 1.216 | 1.166 | 0.853 | 0.075 | 0.082 | 6/31 | 33 |
| Equipo | Árbol de decisión | Casos + clima observado | 1.216 | 1.177 | 0.858 | 0.036 | 0.062 | 10/31 | 119 |
| Equipo | Random Forest | Solo casos | 1.172 | 1.137 | 0.815 | 0.138 | 0.121 | 5/31 | 15 |
| Equipo | Random Forest | Casos + clima observado | 1.178 | 1.162 | 0.837 | 0.095 | 0.104 | 12/31 | 70 |
| Equipo | MLP | Solo casos | 1.184 | 1.140 | 0.827 | 0.161 | 0.087 | 5/31 | 16 |
| Equipo | MLP | Casos + clima observado | 1.178 | 1.152 | 0.821 | 0.113 | 0.073 | 8/31 | 59 |
| Equipo | CNN | Solo casos | 1.169 | 1.136 | 0.817 | 0.113 | 0.081 | 0/31 | 8 |
| Equipo | CNN | Casos + clima observado | 1.175 | 1.165 | 0.833 | 0.074 | 0.053 | 8/31 | 83 |
| Paper 1 | XGBoost · paper 1 | Solo casos | 1.189 | 1.132 | 0.857 | 0.094 | 0.098 | 8/31 | 33 |
| Paper 1 | XGBoost · paper 1 | Casos + clima observado | 1.193 | 1.149 | 0.865 | 0.083 | 0.107 | 6/31 | 24 |
| Paper 2 | SFNN1 · paper 2 | Solo casos | 1.180 | 1.152 | 0.820 | 0.059 | 0.067 | 8/31 | 58 |
| Paper 2 | SFNN1 · paper 2 | Casos + clima observado | 1.174 | 1.147 | 0.850 | 0.087 | 0.061 | 8/31 | 80 |
| Paper 2 | SFNN2 · paper 2 | Solo casos | 1.151 | 1.138 | 0.834 | 0.069 | 0.068 | 10/31 | 71 |
| Paper 2 | SFNN2 · paper 2 | Casos + clima observado | 1.165 | 1.143 | 0.843 | 0.062 | 0.066 | 2/31 | 24 |
| Paper 2 | DFNN · paper 2 | Solo casos | 1.162 | 1.107 | 0.820 | 0.064 | 0.073 | 1/31 | 16 |
| Paper 2 | DFNN · paper 2 | Casos + clima observado | 1.175 | 1.154 | 0.855 | 0.072 | 0.061 | 10/31 | 87 |
| Paper 4 | SARIMA del paper · paper 4 | Solo casos | 1.718 | 1.554 | 0.968 | 0.033 | 0.067 | 6/31 | 56 |
| Paper 4 | SARIMA por AIC · paper 4 | Solo casos | 1.494 | 1.232 | 0.843 | 0.024 | 0.045 | 6/31 | 106 |
| Referencia | Regla: último mes | — | — | 1.466 | 0.847 | — | — | — | — |
| Referencia | Regla: mismo mes año anterior | — | — | 1.673 | 1.001 | — | — | — | — |
| Referencia | Regla: siempre cero | — | — | 1.421 | 0.701 | — | — | — | — |
| Referencia | Clasificador al azar | — | — | — | — | — | 0.023 | — | — |

Redes del paper 2 con 5 semillas (RMSE de prueba): SFNN1 · paper 2 solo casos: 1.160 ± 0.034; SFNN1 · paper 2 casos + clima observado: 1.153 ± 0.038; SFNN2 · paper 2 solo casos: 1.129 ± 0.038; SFNN2 · paper 2 casos + clima observado: 1.152 ± 0.014; DFNN · paper 2 solo casos: 1.110 ± 0.009; DFNN · paper 2 casos + clima observado: 1.156 ± 0.033.

## Selección por validación

| Criterio | Tarea | Modelo | Entradas | Validación | RMSE prueba | PR-AUC prueba |
|---|---:|---:|---:|---:|---:|---:|
| global | alerta | MLP | Solo casos | 0.161 | — | 0.087 |
| mejor con_clima | alerta | MLP | Casos + clima observado | 0.113 | — | 0.073 |
| mejor solo_casos | alerta | MLP | Solo casos | 0.161 | — | 0.087 |
| global | casos | SFNN2 · paper 2 | Solo casos | 1.151 | 1.138 | — |
| mejor con_clima | casos | SFNN2 · paper 2 | Casos + clima observado | 1.165 | 1.143 | — |
| mejor solo_casos | casos | SFNN2 · paper 2 | Solo casos | 1.151 | 1.138 | — |

## ¿El clima ayuda? Bootstrap pareado por meses

Δ = con clima - solo casos, sobre las mismas filas. IC del 95 % con 2000 réplicas que remuestrean meses completos. «P mejora» = fracción de réplicas en que el clima mejora.

| Tarea | Modelo | Métrica | Solo casos | Con clima | Δ | IC 95 % | P mejora | Significativo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| casos | Lineal | RMSE | 1.154 | 1.159 | +0.0045 | [-0.0034, +0.0135] | 13% | no |
| casos | Árbol de decisión | RMSE | 1.166 | 1.177 | +0.0108 | [-0.0020, +0.0262] | 5% | no |
| casos | Random Forest | RMSE | 1.137 | 1.162 | +0.0254 | [+0.0129, +0.0398] | 0% | sí |
| casos | MLP | RMSE | 1.140 | 1.152 | +0.0121 | [-0.0018, +0.0269] | 5% | no |
| casos | CNN | RMSE | 1.136 | 1.165 | +0.0292 | [+0.0112, +0.0490] | 0% | sí |
| casos | XGBoost · paper 1 | RMSE | 1.132 | 1.149 | +0.0170 | [+0.0009, +0.0342] | 2% | sí |
| casos | SFNN1 · paper 2 | RMSE | 1.152 | 1.147 | -0.0050 | [-0.0215, +0.0106] | 73% | no |
| casos | SFNN2 · paper 2 | RMSE | 1.138 | 1.143 | +0.0042 | [-0.0122, +0.0197] | 32% | no |
| casos | DFNN · paper 2 | RMSE | 1.107 | 1.154 | +0.0474 | [+0.0273, +0.0673] | 0% | sí |
| alerta | Lineal | PR_AUC | 0.068 | 0.059 | -0.0085 | [-0.0296, +0.0048] | 15% | no |
| alerta | Árbol de decisión | PR_AUC | 0.082 | 0.062 | -0.0208 | [-0.0488, +0.0032] | 4% | no |
| alerta | Random Forest | PR_AUC | 0.121 | 0.104 | -0.0168 | [-0.0544, +0.0230] | 19% | no |
| alerta | MLP | PR_AUC | 0.087 | 0.073 | -0.0138 | [-0.0451, +0.0129] | 16% | no |
| alerta | CNN | PR_AUC | 0.081 | 0.053 | -0.0273 | [-0.0539, -0.0088] | 0% | sí |
| alerta | XGBoost · paper 1 | PR_AUC | 0.098 | 0.107 | +0.0093 | [-0.0191, +0.0247] | 74% | no |
| alerta | SFNN1 · paper 2 | PR_AUC | 0.067 | 0.061 | -0.0058 | [-0.0190, +0.0025] | 11% | no |
| alerta | SFNN2 · paper 2 | PR_AUC | 0.068 | 0.066 | -0.0021 | [-0.0086, +0.0092] | 36% | no |
| alerta | DFNN · paper 2 | PR_AUC | 0.073 | 0.061 | -0.0116 | [-0.0243, -0.0013] | 1% | sí |

### Sensibilidad: clima como anomalía

Mismos modelos, pero cada rezago de clima se resta de la mediana del mismo distrito y mes del año en el entrenamiento. Así el clima ya no identifica la zona: solo dice si ese año fue más lluvioso o más cálido de lo normal. Δ frente a solo casos, mismo bootstrap.

| Tarea | Modelo | Métrica | Solo casos | Con anomalías | Δ | IC 95 % | P mejora | Significativo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| casos | Lineal | RMSE | 1.154 | 1.150 | -0.0040 | [-0.0145, +0.0054] | 78% | no |
| casos | Árbol de decisión | RMSE | 1.166 | 1.161 | -0.0046 | [-0.0200, +0.0098] | 72% | no |
| casos | Random Forest | RMSE | 1.137 | 1.133 | -0.0036 | [-0.0253, +0.0198] | 61% | no |
| casos | MLP | RMSE | 1.140 | 1.169 | +0.0289 | [+0.0055, +0.0540] | 1% | sí |
| casos | CNN | RMSE | 1.136 | 1.193 | +0.0571 | [+0.0256, +0.0938] | 0% | sí |
| casos | XGBoost · paper 1 | RMSE | 1.132 | 1.134 | +0.0028 | [-0.0108, +0.0161] | 34% | no |
| alerta | Lineal | PR_AUC | 0.068 | 0.074 | +0.0065 | [-0.0117, +0.0352] | 78% | no |
| alerta | Árbol de decisión | PR_AUC | 0.082 | 0.064 | -0.0185 | [-0.0405, +0.0023] | 4% | no |
| alerta | Random Forest | PR_AUC | 0.121 | 0.155 | +0.0338 | [+0.0038, +0.0712] | 99% | sí |
| alerta | MLP | PR_AUC | 0.087 | 0.091 | +0.0039 | [-0.0392, +0.0519] | 52% | no |
| alerta | CNN | PR_AUC | 0.081 | 0.042 | -0.0387 | [-0.0723, +0.0337] | 6% | no |
| alerta | XGBoost · paper 1 | PR_AUC | 0.098 | 0.118 | +0.0201 | [-0.0236, +0.1563] | 77% | no |

## Origen móvil (2009-2013)

Cada año se predice con un modelo entrenado con todos los años anteriores (candidato elegido en la validación principal). Se cuenta en cuántos años el clima mejora.

| Tarea | Modelo | Años en que el clima mejora | Δ medio | 2009 | 2010 | 2011 | 2012 | 2013 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| casos | Lineal | 1/5 | +0.0018 | -0.003 | +0.001 | +0.001 | +0.009 | +0.002 |
| casos | Árbol de decisión | 0/5 | +0.0054 | +0.000 | +0.000 | +0.027 | +0.000 | +0.000 |
| casos | Random Forest | 0/5 | +0.0167 | +0.002 | +0.010 | +0.037 | +0.026 | +0.009 |
| casos | MLP | 2/5 | +0.0106 | -0.033 | +0.032 | -0.004 | +0.019 | +0.038 |
| casos | CNN | 0/5 | +0.0170 | +0.015 | +0.005 | +0.008 | +0.042 | +0.015 |
| casos | XGBoost · paper 1 | 1/5 | +0.0155 | -0.007 | +0.019 | +0.024 | +0.023 | +0.020 |
| alerta | Lineal | 3/5 | -0.0010 | +0.002 | +0.004 | -0.003 | -0.009 | +0.002 |
| alerta | Árbol de decisión | 1/5 | -0.0114 | -0.002 | -0.009 | -0.025 | -0.023 | +0.002 |
| alerta | Random Forest | 3/5 | +0.0102 | -0.000 | +0.014 | -0.025 | +0.055 | +0.006 |
| alerta | MLP | 1/5 | -0.0113 | -0.003 | -0.036 | -0.025 | -0.002 | +0.008 |
| alerta | CNN | 1/5 | -0.0297 | -0.007 | -0.090 | -0.037 | -0.018 | +0.004 |
| alerta | XGBoost · paper 1 | 3/5 | -0.0051 | -0.002 | +0.001 | +0.015 | -0.050 | +0.010 |

## Importancia de variables (Random Forest con clima)

Impureza = la medida que se citó en la v1 (cuánto usa el bosque cada variable al entrenar). Permutación = cuánto empeora la prueba si se desordena el bloque (lo que de verdad aporta).

| Tarea | Bloque | Impureza total | Empeora al desordenar |
|---|---:|---:|---:|
| casos | clima (9 rezagos) | 15.8% | -0.0072 ± 0.0070 RMSE |
| casos | casos (5 rezagos) | 80.3% | +0.2707 ± 0.0198 RMSE |
| casos | estacionalidad | 3.9% | +0.0312 ± 0.0056 RMSE |
| alerta | clima (9 rezagos) | 52.2% | +0.0076 ± 0.0225 PR-AUC |
| alerta | casos (5 rezagos) | 34.2% | +0.0699 ± 0.0058 PR-AUC |
| alerta | estacionalidad | 13.6% | +0.0055 ± 0.0259 PR-AUC |

## Señal del clima sin historia de casos

Si se quitan los rezagos de casos, ¿el clima predice mejor que solo el mes del año?

| Modelo | Entradas | RMSE | MAE |
|---|---:|---:|---:|
| Lineal | estacionalidad | 1.412 | 1.191 |
| Lineal | estacionalidad + clima | 1.411 | 1.186 |
| Random Forest | estacionalidad | 1.393 | 1.169 |
| Random Forest | estacionalidad + clima | 1.415 | 1.161 |

## Comparación con la versión 1

Δ RMSE = con clima - solo casos, en la prueba de cada protocolo. «% pred. con clima» = fracción de predicciones de prueba que de verdad usaron clima (el resto cayó al modelo de solo casos).

| Modelo | v1 oficial: Δ RMSE | v1 oficial: % pred. con clima | v1 histórico: Δ RMSE | v1 histórico: % pred. con clima | v2: Δ RMSE | v2: % pred. con clima |
|---|---:|---:|---:|---:|---:|---:|
| Lineal | -0.0002 | 18% | +0.0041 | 72% | +0.0045 | 100% |
| Árbol de decisión | +0.0023 | 18% | +0.0186 | 72% | +0.0108 | 100% |
| Random Forest | -0.0030 | 18% | +0.0134 | 72% | +0.0254 | 100% |
| MLP | -0.0032 | 18% | +0.0195 | 72% | +0.0121 | 100% |
| CNN | +0.0034 | 18% | +0.0228 | 72% | +0.0292 | 100% |
