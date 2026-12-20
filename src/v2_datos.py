"""Versión 2 — datos: solo la ventana con clima SENAMHI observado, sin imputación.

Motivo
------
En la versión 1 (protocolo oficial) se entrenó con 2001-2015, se validó con
2016-2018 y se probó con 2019-2024. Pero las estaciones SENAMHI de
``data/raw/clima/cajamarca`` terminan entre febrero y julio de 2014 (23 de 26) o
en octubre de 2015 (3 de 26). Por eso la validación y la prueba de la v1 no
tenían clima observado: el clima se rellenó con el mismo mes de años
anteriores (``estacional_52``) y, aun así, solo el 18 % de las predicciones de
prueba usó clima. La comparación «con clima» vs «solo casos» no podía mostrar
un aporte del clima porque, en la práctica, el clima no estaba.

Qué hace la versión 2
---------------------
1. Recorta el panel distrito x mes a **2001-2013**: el último año completo en
   que todas las estaciones tienen datos (``cobertura_por_anio`` lo documenta).
2. **No imputa nada.** Se conservan solo las filas distrito x mes cuyos 9
   rezagos de clima (lluvia total, Tmax y Tmin de 1, 2 y 3 meses antes) están
   observados. Los modelos «solo casos» y «con clima» usan exactamente las
   mismas filas, así que la comparación es pareada.
3. Partición temporal dentro de esa ventana:
   ajuste 2001-2008, validación 2009-2010 y prueba 2011-2013
   (para la prueba se reentrena con 2001-2010, igual que en la v1).
4. Igual que en la v1, los distritos (>= 50 casos), la estación asignada a cada
   distrito y los umbrales de alerta se calculan solo con el tramo de ajuste.

El agregado mensual de cada estación es el de la v1 (``integracion_clima``): un
mes se acepta si tiene al menos 80 % de días con dato; si no, queda nulo. Eso
es un promedio de días observados, no una imputación.

Los archivos de la v1 no se modifican. Salida en
``data/processed/v2_clima_observado/``.

Uso (desde la raíz)::

    python src/v2_datos.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import integracion_clima as ic
import preprocessing as pp

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/datos_abiertos_vigilancia_leishmaniosis_2000_2024.csv"
EXTERNAL = ROOT / "data/raw/external"
CLIMA_DIR = ROOT / "data/raw/clima"
DATA = ROOT / "data/processed/v2_clima_observado"

CLIMATE = ["pp_total_mm", "tmax_media", "tmin_media"]
CF = [f"{v}_lag{k}" for v in CLIMATE for k in (1, 2, 3)]      # mismo orden que la v1
CASOS = list(pp.FEATURES)                                        # 7 variables de casos
VARIANTES = {"solo_casos": CASOS, "con_clima": CASOS + CF}

# inicio: primer año con lag12 de casos (los casos empiezan en 2000).
# end: último año completo con clima observado en todas las estaciones.
SPLIT = {"inicio": 2001, "fit": 2008, "val": 2010, "end": 2013}


def cobertura_por_anio(mensual: pd.DataFrame, desde: int = 1995, hasta: int = 2024) -> pd.DataFrame:
    """Fracción de meses-estación con lluvia y con temperatura observadas, por año.

    El denominador son todas las estaciones de Cajamarca x 12 meses, aunque la
    estación no tenga archivo para ese año (un año sin datos cuenta como 0 %).
    """
    n_est = mensual.codigo.nunique()
    m = mensual.assign(anio=mensual.fecha_mes.dt.year)
    filas = []
    for anio in range(desde, hasta + 1):
        g = m[m.anio == anio]
        filas.append(dict(anio=anio,
                          estaciones=n_est,
                          estaciones_con_lluvia=int(g.loc[g.pp_total_mm.notna(), "codigo"].nunique()),
                          estaciones_con_temperatura=int(g.loc[g.tmax_media.notna(), "codigo"].nunique()),
                          cobertura_lluvia=float(g.pp_total_mm.notna().sum() / (n_est * 12)),
                          cobertura_temperatura=float(g.tmax_media.notna().sum() / (n_est * 12))))
    return pd.DataFrame(filas)


def construir(guardar: bool = True) -> dict:
    """Construye el panel de la v2.

    Devuelve un diccionario con:
      panel        todas las filas distrito x mes 2001-2013 (con ``clima_completo``)
      dataset      solo las filas con los 9 rezagos de clima observados
      asignacion   estación de lluvia y de temperatura de cada distrito
      cobertura    cobertura anual de las estaciones (``cobertura_por_anio``)
    """
    casos = pp.clean_cases(pp.load_raw(RAW))
    casos = casos[casos.departamento == ic.REGION].copy()
    estaciones = pd.read_csv(EXTERNAL / "estaciones_senamhi.csv")
    ccpp = pd.read_csv(EXTERNAL / "centros_poblados_cajamarca.csv", dtype=str)
    distritos = pd.read_csv(EXTERNAL / "distritos_cajamarca.csv", dtype=str)
    mensual = ic.clima_mensual(ic.clima_diario(CLIMA_DIR, estaciones))

    corte = pd.Timestamp(f"{SPLIT['fit']}-12-31")
    # Distritos: >= 50 casos solo en el tramo de ajuste.
    elegibles = casos[casos.fecha <= corte].groupby("ubigeo").size()
    elegibles = elegibles[elegibles >= pp.UMBRAL_CASOS].index
    sel = casos[casos.ubigeo.isin(elegibles)].copy()

    # Estaciones: cobertura y pesos de casos solo con el tramo de ajuste.
    resumen = ic.resumen_estaciones(mensual[mensual.fecha_mes <= corte])
    previo = ic.TRAIN_END
    ic.TRAIN_END = str(corte.date())
    try:
        loc = ic.estacion_mas_cercana(
            ic.coordenadas_localidades(sel[sel.fecha <= corte], ccpp, distritos), resumen)
    finally:
        ic.TRAIN_END = previo
    asignacion = ic.asignar_distritos(loc)

    panel = ic.dataset_final(sel, mensual, asignacion, train_end=str(corte.date()))
    anio = panel.fecha_mes.dt.year
    panel = panel[(anio >= SPLIT["inicio"]) & (anio <= SPLIT["end"])].copy()
    # La etiqueta de alerta se recalcula en cada corte con evaluation.labels.
    panel = panel.drop(columns=["umbral", "alerta", "es_train"], errors="ignore")
    panel["clima_completo"] = panel[CF].notna().all(axis=1)
    panel = panel.sort_values(["fecha_mes", "ubigeo"]).reset_index(drop=True)
    dataset = panel[panel.clima_completo].reset_index(drop=True)

    # Invariantes: sin nulos en las entradas y ningún valor fuera de la ventana.
    assert not dataset[CASOS + CF].isna().any().any()
    assert dataset.fecha_mes.dt.year.between(SPLIT["inicio"], SPLIT["end"]).all()

    cobertura = cobertura_por_anio(mensual)
    if guardar:
        DATA.mkdir(parents=True, exist_ok=True)
        panel.to_csv(DATA / "panel_2001_2013.csv", index=False)
        asignacion.to_csv(DATA / "asignacion_estaciones.csv", index=False)
        cobertura.to_csv(DATA / "cobertura_clima_por_anio.csv", index=False)
    return dict(panel=panel, dataset=dataset, asignacion=asignacion, cobertura=cobertura)


def cargar() -> dict:
    """Lee el panel guardado por ``construir`` (lo construye si no existe)."""
    path = DATA / "panel_2001_2013.csv"
    if not path.exists():
        return construir()
    panel = pd.read_csv(path, dtype={"ubigeo": str, "codigo_pp": str, "codigo_t": str},
                        parse_dates=["fecha_mes"], low_memory=False)
    return dict(panel=panel, dataset=panel[panel.clima_completo].reset_index(drop=True),
                asignacion=pd.read_csv(DATA / "asignacion_estaciones.csv", dtype={"ubigeo": str}),
                cobertura=pd.read_csv(DATA / "cobertura_clima_por_anio.csv"))


def particion(d: pd.DataFrame) -> dict:
    """Partición temporal de la v2 (nunca aleatoria).

    tr: ajuste 2001-2008 · va: validación 2009-2010 · full: 2001-2010 (reentrenamiento)
    te: prueba 2011-2013.
    """
    d = d.sort_values(["fecha_mes", "ubigeo"]).reset_index(drop=True)
    y = d.fecha_mes.dt.year
    return dict(tr=d[y <= SPLIT["fit"]], va=d[(y > SPLIT["fit"]) & (y <= SPLIT["val"])],
                full=d[y <= SPLIT["val"]], te=d[(y > SPLIT["val"]) & (y <= SPLIT["end"])])


def resumen_filas(panel: pd.DataFrame) -> pd.DataFrame:
    """Filas por año: totales, con clima completo y tramo de la partición."""
    y = panel.fecha_mes.dt.year
    tramo = np.select([y <= SPLIT["fit"], y <= SPLIT["val"]], ["ajuste", "validacion"], "prueba")
    out = (panel.assign(anio=y, tramo=tramo)
           .groupby(["anio", "tramo"])
           .agg(filas=("clima_completo", "size"), filas_con_clima=("clima_completo", "sum"),
                casos=("casos", "sum"), casos_filas_con_clima=("casos", lambda s: s[panel.loc[s.index, "clima_completo"]].sum()))
           .reset_index())
    out["fraccion_con_clima"] = out.filas_con_clima / out.filas
    return out


if __name__ == "__main__":
    r = construir()
    p, d = r["panel"], r["dataset"]
    print(f"panel 2001-2013: {len(p):,} filas, {p.ubigeo.nunique()} distritos")
    print(f"con los 9 rezagos de clima observados: {len(d):,} filas ({len(d) / len(p):.1%})")
    print(resumen_filas(p).to_string(index=False))
