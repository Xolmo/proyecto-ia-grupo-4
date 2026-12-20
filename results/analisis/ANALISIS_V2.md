# Versión 2 — ¿el clima ayuda cuando de verdad está disponible?

Rama `v2-clima-observado`. La versión 1 queda intacta: sus datos, resultados, notebooks y `report.pdf` no se modificaron.

## 1. El problema de la versión 1

En la v1 (protocolo oficial) se entrenó con 2001-2015, se validó con 2016-2018 y se probó con 2019-2024. Pero las estaciones SENAMHI de `data/raw/clima/cajamarca/` **terminan en 2014**: 23 de las 26 entre febrero y julio de 2014, y las otras 3 en octubre de 2015 (figura `results/plots/v2_cobertura_clima.png`).

| Tramo de la v1 | Años | ¿Clima observado? |
|---|---|---|
| Ajuste | 2001-2015 | Sí hasta 2013; parcial en 2014-2015 |
| Validación | 2016-2018 | **No** |
| Prueba | 2019-2024 | **No** |

Por eso el clima de validación y prueba se rellenó con el mismo mes de años anteriores (`estacional_52`). Aun así, solo el 18 % de las predicciones de prueba usó clima, y el resto cayó al modelo de solo casos. La comparación «con clima» vs «solo casos» casi no tenía clima en la prueba, así que no podía mostrar si el clima ayuda. Eso es lo que objetó la profesora: demasiados años imputados.

## 2. Qué cambia en la versión 2

| | v1 oficial | v2 |
|---|---|---|
| Ventana | 2001-2024 | **2001-2013** (último año completo de clima) |
| Partición | 2001-2015 / 2016-2018 / 2019-2024 | **2001-2008 / 2009-2010 / 2011-2013** |
| Imputación de clima | Mismo mes de años anteriores (52 %) | **Ninguna** |
| Filas evaluadas | Todas; si falta clima, se usa el modelo de solo casos | Solo filas con los 9 rezagos de clima observados (88 %) |
| Predicciones de prueba con clima | 18 % | **100 %** |
| Distritos | 57 (≥ 50 casos hasta 2015) | 42 (≥ 50 casos hasta 2008) |
| Filas de prueba / alertas reales | 4 104 / 120 | 1 349 / 31 |

Se mantiene todo lo demás de la v1: las 7 variables de casos, los 9 rezagos de clima (lluvia, Tmax y Tmin de 1 a 3 meses), la asignación de estaciones por cercanía, la alerta (media + 2 DE del distrito), la selección por validación y el reentrenamiento con ajuste + validación antes de la prueba. Los distritos, las estaciones y los umbrales se calculan solo con el tramo de ajuste.

Se entrenaron **todos los modelos** con y sin clima sobre las mismas filas:

- los 5 del equipo (lineal, árbol, Random Forest, MLP y CNN);
- XGBoost (paper 1), con los hiperparámetros que eligió su réplica;
- SFNN1, SFNN2 y DFNN (paper 2), con su cuadrícula y 5 semillas;
- SARIMA del paper y SARIMA por AIC (paper 4), que solo usan casos.

## 3. Resultados

### 3.1 Tabla principal (prueba 2011-2013, 1 349 filas, 42 distritos)

| Modelo | RMSE solo casos | RMSE con clima | PR-AUC solo casos | PR-AUC con clima |
|---|---:|---:|---:|---:|
| Lineal | 1,154 | 1,159 | 0,068 | 0,059 |
| Árbol de decisión | 1,166 | 1,177 | 0,082 | 0,062 |
| Random Forest | 1,137 | 1,162 | **0,121** | 0,104 |
| MLP | 1,140 | 1,152 | 0,087 | 0,073 |
| CNN | 1,136 | 1,165 | 0,081 | 0,053 |
| XGBoost · paper 1 | 1,132 | 1,149 | 0,098 | 0,107 |
| SFNN1 · paper 2 | 1,152 | 1,147 | 0,067 | 0,061 |
| SFNN2 · paper 2 | 1,138 | 1,143 | 0,068 | 0,066 |
| DFNN · paper 2 | **1,107** | 1,154 | 0,073 | 0,061 |
| SARIMA por AIC · paper 4 | 1,232 | — | 0,045 | — |
| Regla: siempre cero | 1,421 | — | — | — |
| Clasificador al azar | — | — | 0,023 | — |

- **Modelo elegido por validación (casos):** SFNN2 del paper 2 con solo casos (RMSE de validación 1,151; de prueba 1,138). El menor RMSE de prueba es el de la DFNN con solo casos (1,107; 1,110 ± 0,009 con 5 semillas).
- **Alertas:** por validación gana la MLP con solo casos (PR-AUC de prueba 0,087). En prueba, la mejor PR-AUC es la del Random Forest con solo casos (0,121, unas 5 veces la del azar).
- Los modelos del equipo y los de los papers 1 y 2 bajan el RMSE entre un 17 y un 22 % frente a «siempre cero». El SARIMA queda último, como en la v1: 1,232 por AIC y 1,554 con el orden del paper, peor que «siempre cero».
- En casos, el clima empeora 8 de los 9 modelos; en alertas, 8 de 9.

### 3.2 ¿La diferencia es real? Bootstrap pareado

Se remuestrearon los 36 meses de prueba (2000 réplicas, todos los distritos de un mes juntos) y se calculó Δ = con clima − solo casos.

- **Casos:** ningún modelo mejora de forma significativa con el clima. Cuatro **empeoran** de forma significativa: Random Forest (+0,025), CNN (+0,029), XGBoost (+0,017) y DFNN (+0,047). Los otros cinco no cambian.
- **Alertas:** ningún modelo mejora de forma significativa. La CNN y la DFNN empeoran de forma significativa.

Figura: `results/plots/v2_efecto_clima.png`.

### 3.3 ¿Pasa lo mismo todos los años? Origen móvil 2009-2013

Cada año se predijo con un modelo entrenado con todos los años anteriores. En casos, el clima mejora en 0 de 5 años al Random Forest, la CNN y el árbol; en 1 de 5 al lineal y a XGBoost; y en 2 de 5 a la MLP. La mediana de los 6 modelos empeora con clima en 4 de los 5 años (figura `results/plots/v2_origen_movil.png`). No depende de los años elegidos para la prueba.

### 3.4 La importancia del clima en el Random Forest

En la v1, el Random Forest le asignaba al clima un 14 % de la importancia. En la v2 le asigna un **15,8 %** de la importancia por impureza en casos (un 52 % en alertas). Esa medida dice cuánto **usa** el bosque cada variable al entrenar, no cuánto le sirve para predecir.

La importancia por permutación sí lo mide: se desordena el bloque de clima en la prueba y se ve cuánto empeora el error.

| Bloque | Impureza (casos) | Cambio del RMSE al desordenarlo |
|---|---:|---:|
| Casos (5 rezagos) | 80,3 % | +0,271 (empeora mucho) |
| Estacionalidad | 3,9 % | +0,031 |
| Clima (9 rezagos) | 15,8 % | **−0,007** (no empeora; mejora un poco) |

En alertas, desordenar el clima cambia la PR-AUC en +0,008 ± 0,023, una diferencia indistinguible de cero. El bosque usa el clima para dividir los datos de entrenamiento, pero esas divisiones no se repiten en años nuevos: es sobreajuste (figura `results/plots/v2_importancia.png`).

### 3.5 Controles adicionales

- **Clima sin historia de casos:** con solo el mes del año, el lineal obtiene un RMSE de 1,412; con el clima, 1,411. En el Random Forest, el clima empeora el RMSE de 1,393 a 1,415. El clima no tiene información útil más allá de la estacionalidad.
- **Clima como anomalía:** a cada rezago se le restó la mediana del mismo distrito y mes en el entrenamiento, para que el clima no sirva solo para identificar la zona. En casos queda neutro para el lineal, el árbol, el Random Forest y XGBoost (Δ entre −0,005 y +0,003, nada significativo) y empeora la MLP y la CNN. La única mejora significativa es la PR-AUC de alertas del Random Forest (0,121 → 0,155). Pero en validación ese modelo iba peor que el de solo casos (0,086 frente a 0,138), así que la regla de selección no lo habría elegido. Además, con 12 comparaciones se espera alguna significativa por azar. Es una pista para explorar, no una conclusión.

### 3.6 Comparación con la v1

Δ RMSE = con clima − solo casos (positivo = el clima empeora):

| Modelo | v1 oficial (18 % con clima) | v1 histórico (72 %) | v2 (100 %) |
|---|---:|---:|---:|
| Lineal | −0,0002 | +0,0041 | +0,0045 |
| Árbol de decisión | +0,0023 | +0,0186 | +0,0108 |
| Random Forest | −0,0030 | +0,0134 | +0,0254 |
| MLP | −0,0032 | +0,0195 | +0,0121 |
| CNN | +0,0034 | +0,0228 | +0,0292 |

En la v1 oficial las diferencias eran casi cero porque el clima casi no se usaba. Cuanto más clima observado tiene la prueba, más claro se ve que **no mejora y suele empeorar** la predicción.

## 4. Conclusión

La hipótesis era que el clima sí aportaba y que la v1 no lo mostró porque la prueba no tenía clima. La v2 corrige ese problema: usa solo clima observado en ajuste, validación y prueba, sin imputar nada. **Aun así, el clima no mejora la predicción de casos ni de alertas del mes siguiente.** En 4 de los 9 modelos la empeora de forma significativa, por sobreajuste.

La conclusión de la v1 cambia de «no se puede afirmar ni descartar el aporte del clima» a «**con el clima observado disponible, el clima rezagado de las estaciones SENAMHI no mejora la predicción a un mes por distrito**». El mejor predictor sigue siendo el historial reciente de casos (la media de los últimos 3 meses).

¿Por qué el clima no aporta, si la leishmaniosis depende del vector? Posibles razones, que conviene mencionar en el reporte:

1. **Escala espacial:** una estación representa a distritos que pueden estar a decenas de kilómetros y a otra altitud. El microclima de los valles donde vive el vector no es el de la estación.
2. **El historial de casos ya contiene el efecto del clima:** si la lluvia de hace 2 meses influye, ya se refleja en los casos del mes pasado, que el modelo conoce.
3. **Horizonte y rezagos:** a un mes, la persistencia domina. El efecto del clima podría verse a horizontes más largos (3-6 meses), donde los rezagos de casos informan menos.
4. **Pocos datos:** 42 distritos, conteos muy bajos (la mayoría de meses tiene 0 casos) y 31 alertas en la prueba. Un efecto pequeño del clima no se distingue del ruido.

## 5. Limitaciones de la v2

- Prueba más corta (3 años, 1 349 filas, 31 alertas): los intervalos de confianza son más anchos que con 2019-2024.
- El periodo 2001-2013 tiene más casos que 2019-2024 y 42 distritos en lugar de 57. Los números absolutos no se comparan directamente con la v1; las diferencias con y sin clima, sí.
- Se descarta el 12 % de las filas por falta de clima (sobre todo en 2001-2002 y en estaciones sin temperatura). Esas filas se excluyen de los dos modelos, así que la comparación sigue siendo pareada.
- Solo rezagos de 1 a 3 meses y predicción a 1 mes, como en la v1.

## 6. Siguiente paso recomendado

Para usar todo el periodo 2001-2024 **sin imputar**, el clima tendría que venir de una fuente que llegue hasta 2024, como precipitación satelital CHIRPS o temperatura de reanálisis ERA5, extraída en las coordenadas de cada distrito. Eso resolvería la objeción de la profesora en el protocolo oficial, y también el problema de escala espacial (punto 1).

## Reproducir

```bash
python src/v2_datos.py         # panel 2001-2013 con clima observado (data/processed/v2_clima_observado/)
python src/v2_experimento.py   # todos los modelos (~11 min en CPU); --sin-papers para ~2 min
python src/v2_reporte.py       # RESULTADOS.md, tabla_comparativa.csv y results/plots/v2_*.png
python -m unittest src/tests/test_v2.py -v
```

Tablas completas en `results/v2_clima_observado/RESULTADOS.md`. Notebook: `notebooks/08_v2_clima_observado.ipynb`.
