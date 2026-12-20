"""Versión 2 — experimento: todos los modelos con clima observado (2001-2013).

Responde la pregunta que la v1 no pudo contestar: ¿el clima mejora la
predicción cuando de verdad está disponible en ajuste, validación y prueba?

Partición (ver ``v2_datos``): ajuste 2001-2008, validación 2009-2010, prueba
2011-2013, con reentrenamiento en 2001-2010 antes de la prueba. Solo filas con
los 9 rezagos de clima observados; ninguna imputación. Cada modelo se entrena
dos veces, con las mismas filas:

- ``solo_casos``: las 7 variables de casos del equipo.
- ``con_clima``: esas 7 + lluvia, Tmax y Tmin de 1, 2 y 3 meses antes.

Modelos (los mismos de la v1):

- Equipo: lineal, árbol, Random Forest, MLP y CNN (``models.py``, 2 candidatos).
- Paper 1: XGBoost con las variables del equipo (2 candidatos: los
  hiperparámetros E1a y E1b que la réplica del paper 1 eligió con Optuna).
- Paper 2: redes SFNN1, SFNN2 y DFNN (cuadrícula de ``modelo_paper2``, 5 semillas).
- Paper 4: SARIMA del paper y SARIMA por AIC (solo casos, como el paper).
- Referencias: último mes, mismo mes del año anterior, siempre cero y azar.

Además del resultado puntual, mide si la diferencia del clima es real:

- ``efecto_clima.csv``: bootstrap pareado por bloques de meses (2000 réplicas)
  de RMSE(con clima) - RMSE(solo casos) y de la diferencia de PR-AUC.
- ``origen_movil.csv``: se repite la prueba año por año (2009-2013), entrenando
  siempre con los años anteriores.
- ``importancia_variables.csv`` y ``importancia_bloques.csv``: importancia del
  Random Forest por impureza (la que se citó en la v1) y por permutación en la
  prueba, que mide cuánto empeora el error si se desordena el clima.
- ``senal_clima.csv``: el clima sin historia de casos, frente a solo la estacionalidad.
- ``sensibilidad_anomalias.csv``: los modelos tabulares con el clima expresado como
  anomalía (valor - mediana del distrito y mes en el entrenamiento), para
  descartar que el clima solo funcione como identificador de la zona.

Uso (desde la raíz)::

    python src/v2_experimento.py                 # todo (~10-15 min en CPU)
    python src/v2_experimento.py --sin-papers    # solo equipo + XGBoost (~2 min)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, mean_squared_error
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

import v2_datos as vd
from evaluation import choose_threshold, labels, metrics
from models import MODELS, SEED, TemporalCNN, make_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/v2_clima_observado"
CF, CASOS, VARIANTES = vd.CF, vd.CASOS, vd.VARIANTES
TAREAS = ("casos", "alerta")
FAMILIAS = list(MODELS) + ["xgboost"]
ORIGEN = {**{f: "Equipo" for f in MODELS}, "xgboost": "Paper 1",
          "SFNN1": "Paper 2", "SFNN2": "Paper 2", "DFNN": "Paper 2",
          "SARIMA_paper": "Paper 4", "SARIMA_AIC": "Paper 4"}
N_BOOT = 2000
N_REPEATS = 30

# Hiperparámetros de XGBoost elegidos por la réplica del paper 1 (Optuna) en la v1:
# E1a (7 variables, un entrenamiento) y E1b (método del paper, un modelo para todos).
XGB_CANDIDATOS = [
    dict(n_estimators=150, max_depth=6, learning_rate=0.01199397059963834, subsample=0.9511527469558052,
         colsample_bytree=0.6364588880982462, min_child_weight=2.1212267196606205, reg_lambda=1.4064878257140152),
    dict(n_estimators=100, max_depth=2, learning_rate=0.028145092716060652, subsample=0.762378215816119,
         colsample_bytree=0.7159725093210578, min_child_weight=2.3927528765580632, reg_lambda=1.673808578875213),
]


# --------------------------------------------------------------------------
# Modelos tabulares (equipo + XGBoost)
# --------------------------------------------------------------------------
def crear(familia: str, tarea: str, candidato: int, clima: bool, y):
    if familia != "xgboost":
        return make_model(familia, tarea, candidato, clima)
    import xgboost as xgb
    comunes = dict(tree_method="hist", n_jobs=2, random_state=SEED, **XGB_CANDIDATOS[candidato])
    if tarea == "casos":
        return xgb.XGBRegressor(objective="reg:squarederror", **comunes)
    pos = max(float(np.sum(y)), 1.)
    return xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                             scale_pos_weight=(len(y) - pos) / pos, **comunes)


def ajustar(familia, tarea, candidato, variante, X, y):
    m = crear(familia, tarea, candidato, variante == "con_clima", y)
    if familia == "mlp" and tarea == "alerta":
        m.fit(X, y, mlpclassifier__sample_weight=compute_sample_weight("balanced", y))
    else:
        m.fit(X, y)
    return m


def puntuar(m, X, tarea):
    if isinstance(m, TemporalCNN):
        p = m.predict_score(X).astype(float)
    elif tarea == "alerta":
        p = m.predict_proba(X)[:, 1]
    else:
        p = m.predict(X)
    return np.maximum(p, 0) if tarea == "casos" else np.asarray(p, float)


def objetivo(tarea, d, train):
    """Conteos o etiqueta de brote (media + 2 DE del distrito en ``train``)."""
    return labels(d, train) if tarea == "alerta" else d.casos.to_numpy()


def puntaje(tarea, y, p):
    """Criterio de validación: RMSE (menor es mejor) o PR-AUC (mayor es mejor)."""
    if tarea == "alerta":
        return float(average_precision_score(y, p)) if y.sum() else np.nan
    return float(np.sqrt(mean_squared_error(y, p)))


def mejor(opciones, tarea):
    """(puntaje, candidato, pred) con mejor validación; empates al candidato menor."""
    return sorted(opciones, key=lambda z: ((-z[0] if tarea == "alerta" else z[0]), z[1]))[0]


class Registro:
    """Acumula métricas, validación y predicciones con el mismo formato para todos."""

    def __init__(self, S):
        self.S = S
        self.scale = max(float((S["full"].casos - S["full"].lag12).abs().mean()), 1e-12)
        self.metricas, self.validacion, self.predicciones = [], [], []

    def agregar(self, modelo, variante, tarea, candidato, val, pv, p, extra=None):
        S = self.S
        yv, yt = objetivo(tarea, S["va"], S["tr"]), objetivo(tarea, S["te"], S["full"])
        umbral = choose_threshold(yv, pv) if tarea == "alerta" else np.nan
        self.metricas.append(dict(
            origen=ORIGEN.get(modelo, "Referencia"), modelo=modelo, variante=variante, tarea=tarea,
            candidato=candidato, puntaje_validacion=val, umbral=umbral,
            n_ajuste=len(S["full"]), n_prueba=len(S["te"]), distritos=S["te"].ubigeo.nunique(),
            **metrics(tarea, yt, p, umbral, self.scale), **(extra or {})))
        self.predicciones.append(S["te"][["ubigeo", "fecha_mes"]].assign(
            origen=ORIGEN.get(modelo, "Referencia"), modelo=modelo, variante=variante, tarea=tarea,
            observado=yt, predicho=p, umbral=umbral))


def modelos_tabulares(reg: Registro, familias=FAMILIAS):
    S = reg.S
    elegidos = {}
    for familia in familias:
        for variante, cols in VARIANTES.items():
            for tarea in TAREAS:
                t0 = time.time()
                ytr, yv = objetivo(tarea, S["tr"], S["tr"]), objetivo(tarea, S["va"], S["tr"])
                opciones = []
                for cand in (0, 1):
                    m = ajustar(familia, tarea, cand, variante, S["tr"][cols], ytr)
                    pv = puntuar(m, S["va"][cols], tarea)
                    val = puntaje(tarea, yv, pv)
                    reg.validacion.append(dict(origen=ORIGEN[familia], modelo=familia, variante=variante,
                                               tarea=tarea, candidato=cand, puntaje_validacion=val))
                    opciones.append((val, cand, pv))
                val, cand, pv = mejor(opciones, tarea)
                m = ajustar(familia, tarea, cand, variante, S["full"][cols], objetivo(tarea, S["full"], S["full"]))
                p = puntuar(m, S["te"][cols], tarea)
                reg.agregar(familia, variante, tarea, cand, val, pv, p)
                elegidos[familia, variante, tarea] = cand
                print(f"{familia:14s} {variante:10s} {tarea:6s} cand {cand} val {val:.4f} "
                      f"({time.time() - t0:.0f} s)", flush=True)
    return elegidos


# --------------------------------------------------------------------------
# Papers 2 (redes) y 4 (SARIMA)
# --------------------------------------------------------------------------
def redes_paper2(reg: Registro):
    import modelo_paper2 as p2
    S = reg.S
    yv_al = objetivo("alerta", S["va"], S["tr"])
    for variante, cols in VARIANTES.items():
        for modelo in p2.NEURONS:
            t0, opciones = time.time(), []
            for params in p2.grid(modelo):
                pv = p2.FeedForward(**params, seed=SEED).fit(S["tr"][cols], S["tr"].casos).predict(S["va"][cols])
                val = puntaje("casos", S["va"].casos.to_numpy(), pv)
                reg.validacion.append(dict(origen="Paper 2", modelo=modelo, variante=variante, tarea="casos",
                                           candidato=json.dumps(params), puntaje_validacion=val))
                opciones.append((val, json.dumps(params), pv))
            val, cand, pv = min(opciones, key=lambda z: z[0])
            params = json.loads(cand)
            preds = [p2.FeedForward(**params, seed=s).fit(S["full"][cols], S["full"].casos).predict(S["te"][cols])
                     for s in p2.SEEDS]
            rmse_s = [puntaje("casos", S["te"].casos.to_numpy(), q) for q in preds]
            extra = dict(RMSE_semillas_media=float(np.mean(rmse_s)), RMSE_semillas_sd=float(np.std(rmse_s, ddof=1)))
            reg.agregar(modelo, variante, "casos", cand, val, pv, preds[0], extra)
            # El paper solo hace regresión: la alerta usa los casos predichos como puntaje.
            reg.agregar(modelo, variante, "alerta", cand, puntaje("alerta", yv_al, pv), pv, preds[0])
            print(f"{modelo:14s} {variante:10s} val {val:.4f} prueba {rmse_s[0]:.4f} "
                  f"({np.mean(rmse_s):.4f} ± {np.std(rmse_s, ddof=1):.4f}) {params} ({time.time() - t0:.0f} s)",
                  flush=True)


def sarima_paper4(reg: Registro, panel: pd.DataFrame, n_jobs: int = 4):
    """SARIMA por distrito sobre la serie completa 2001-2013; se evalúa en las mismas filas."""
    from joblib import Parallel, delayed
    import modelo_paper4 as p4
    S, cfg = reg.S, {k: vd.SPLIT[k] for k in ("fit", "val", "end")}
    series = {u: g.set_index("fecha_mes").casos.asfreq("MS") for u, g in panel.groupby("ubigeo")}
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = Parallel(n_jobs=n_jobs)(delayed(p4.district)(u, y, cfg) for u, y in series.items())
    print(f"SARIMA: {len(res)} distritos en {time.time() - t0:.0f} s", flush=True)
    ordenes = pd.DataFrame([r[2] for r in res])
    yv_al = objetivo("alerta", S["va"], S["tr"])
    for nombre in ("SARIMA_paper", "SARIMA_AIC"):
        val_map, te_map = {}, {}
        for u, out, _ in res:
            _, pv, pt = out[nombre]
            idx = series[u].index
            val_map.update(zip(((u, t) for t in idx[(idx.year > cfg["fit"]) & (idx.year <= cfg["val"])]), pv))
            te_map.update(zip(((u, t) for t in idx[(idx.year > cfg["val"]) & (idx.year <= cfg["end"])]), pt))
        pv = np.array([val_map[k] for k in zip(S["va"].ubigeo, S["va"].fecha_mes)])
        p = np.array([te_map[k] for k in zip(S["te"].ubigeo, S["te"].fecha_mes)])
        orden = p4.order_label(p4.PAPER_ORDER) if nombre == "SARIMA_paper" else "menor AIC por distrito"
        val = puntaje("casos", S["va"].casos.to_numpy(), pv)
        reg.agregar(nombre, "solo_casos", "casos", orden, val, pv, p)
        reg.agregar(nombre, "solo_casos", "alerta", orden, puntaje("alerta", yv_al, pv), pv, p)
        print(f"{nombre}: val {val:.4f}", flush=True)
    return ordenes


def referencias(reg: Registro):
    S = reg.S
    te = S["te"]
    for nombre, p in [("ultimo_mes", te.lag1), ("estacional", te.lag12), ("cero", te.casos * 0)]:
        reg.agregar(nombre, "referencia", "casos", None, np.nan, np.zeros(len(S["va"])), p.to_numpy(float))
    # Clasificador al azar: su PR-AUC esperada es la prevalencia de alertas en la prueba.
    yt = objetivo("alerta", te, S["full"])
    reg.metricas.append(dict(origen="Referencia", modelo="azar", variante="referencia", tarea="alerta",
                             n_ajuste=len(S["full"]), n_prueba=len(te), distritos=te.ubigeo.nunique(),
                             PR_AUC=float(yt.mean()), true_alerts=int(yt.sum())))


def seleccionar(metricas: pd.DataFrame) -> pd.DataFrame:
    """Selección exclusivamente por validación (mismo criterio que la v1).

    Casos: menor RMSE de validación. Alerta: mayor PR-AUC de validación.
    Se informa el ganador global y el mejor de cada variante (solo casos / con clima).
    """
    filas = []
    modelos = metricas[metricas.variante != "referencia"]
    for tarea, g in modelos.groupby("tarea"):
        orden = dict(by="puntaje_validacion", ascending=tarea == "casos", kind="stable")
        filas.append(dict(criterio="global", **g.sort_values(**orden).iloc[0].to_dict()))
        for variante, gv in g.groupby("variante"):
            filas.append(dict(criterio=f"mejor {variante}", **gv.sort_values(**orden).iloc[0].to_dict()))
    return pd.DataFrame(filas)


# --------------------------------------------------------------------------
# ¿El clima ayuda de verdad?
# --------------------------------------------------------------------------
def efecto_clima(pred: pd.DataFrame, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Bootstrap pareado por meses de prueba: Δ = con clima - solo casos.

    Se remuestrean meses completos (todos los distritos de un mes juntos) para
    respetar la correlación entre distritos del mismo mes. Mismas filas en ambas
    variantes, así que la diferencia es pareada.
    """
    rng = np.random.default_rng(SEED)
    filas = []
    for (modelo, tarea), g in pred[pred.variante.isin(list(VARIANTES))].groupby(["modelo", "tarea"], sort=False):
        if g.variante.nunique() < 2:
            continue
        a = g[g.variante == "solo_casos"].sort_values(["fecha_mes", "ubigeo"]).reset_index(drop=True)
        b = g[g.variante == "con_clima"].sort_values(["fecha_mes", "ubigeo"]).reset_index(drop=True)
        assert a[["ubigeo", "fecha_mes"]].equals(b[["ubigeo", "fecha_mes"]]), "variantes con filas distintas"
        meses = a.fecha_mes.unique()
        grupos = [np.flatnonzero(a.fecha_mes.to_numpy() == m) for m in meses]
        draws = rng.integers(0, len(meses), size=(n_boot, len(meses)))
        y = a.observado.to_numpy()
        if tarea == "casos":
            sse_a = np.array([((y[i] - a.predicho.to_numpy()[i]) ** 2).sum() for i in grupos])
            sse_b = np.array([((y[i] - b.predicho.to_numpy()[i]) ** 2).sum() for i in grupos])
            n = np.array([len(i) for i in grupos])
            ra = np.sqrt(sse_a[draws].sum(1) / n[draws].sum(1))
            rb = np.sqrt(sse_b[draws].sum(1) / n[draws].sum(1))
            obs_a, obs_b = np.sqrt(sse_a.sum() / n.sum()), np.sqrt(sse_b.sum() / n.sum())
            metrica, mejora = "RMSE", lambda d: d < 0
        else:
            ra, rb = np.full(n_boot, np.nan), np.full(n_boot, np.nan)
            pa, pb = a.predicho.to_numpy(), b.predicho.to_numpy()
            for k in range(n_boot):
                i = np.concatenate([grupos[j] for j in draws[k]])
                if y[i].sum():
                    ra[k], rb[k] = average_precision_score(y[i], pa[i]), average_precision_score(y[i], pb[i])
            obs_a, obs_b = average_precision_score(y, pa), average_precision_score(y, pb)
            metrica, mejora = "PR_AUC", lambda d: d > 0
        delta = rb - ra
        filas.append(dict(origen=ORIGEN.get(modelo), modelo=modelo, tarea=tarea, metrica=metrica,
                          solo_casos=float(obs_a), con_clima=float(obs_b), delta=float(obs_b - obs_a),
                          delta_relativo=float((obs_b - obs_a) / obs_a),
                          ic95_inf=float(np.nanpercentile(delta, 2.5)), ic95_sup=float(np.nanpercentile(delta, 97.5)),
                          prob_mejora=float(np.nanmean(mejora(delta))), n_meses=len(meses), n_filas=len(a),
                          replicas=int(np.isfinite(delta).sum())))
    out = pd.DataFrame(filas)
    out["significativo"] = (out.ic95_inf > 0) | (out.ic95_sup < 0)
    return out


def origen_movil(d: pd.DataFrame, elegidos: dict, familias=FAMILIAS) -> pd.DataFrame:
    """Prueba año por año (2009-2013): entrena con todos los años anteriores."""
    filas = []
    y = d.fecha_mes.dt.year
    for anio in range(vd.SPLIT["fit"] + 1, vd.SPLIT["end"] + 1):
        train, test = d[y < anio], d[y == anio]
        yt_al = objetivo("alerta", test, train)
        base = dict(anio=anio, n_ajuste=len(train), n_prueba=len(test), alertas=int(yt_al.sum()))
        for nombre, p in [("cero", test.casos * 0), ("ultimo_mes", test.lag1)]:
            filas.append(dict(base, modelo=nombre, variante="referencia", tarea="casos",
                              valor=puntaje("casos", test.casos.to_numpy(), p.to_numpy(float))))
        filas.append(dict(base, modelo="azar", variante="referencia", tarea="alerta", valor=float(yt_al.mean())))
        for familia in familias:
            for variante, cols in VARIANTES.items():
                for tarea in TAREAS:
                    m = ajustar(familia, tarea, elegidos[familia, variante, tarea], variante,
                                train[cols], objetivo(tarea, train, train))
                    yt = objetivo(tarea, test, train)
                    filas.append(dict(base, modelo=familia, variante=variante, tarea=tarea,
                                      valor=puntaje(tarea, yt, puntuar(m, test[cols], tarea))))
        print(f"origen móvil {anio}: listo", flush=True)
    return pd.DataFrame(filas)


def grupo(variable: str) -> str:
    return "clima" if variable in CF else "estacionalidad" if variable.startswith("mes_") else "casos"


def importancias(S, elegidos) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random Forest con clima: impureza (como en la v1) y permutación en la prueba."""
    cols = CASOS + CF
    var_rows, bloque_rows = [], []
    rng = np.random.default_rng(SEED)
    bloques = {"clima (9 rezagos)": CF, "casos (5 rezagos)": [c for c in CASOS if not c.startswith("mes_")],
               "estacionalidad": ["mes_sin", "mes_cos"]}
    for tarea in TAREAS:
        cand = elegidos["random_forest", "con_clima", tarea]
        m = ajustar("random_forest", tarea, cand, "con_clima", S["full"][cols], objetivo(tarea, S["full"], S["full"]))
        X, y = S["te"][cols], objetivo(tarea, S["te"], S["full"])
        scoring = "neg_root_mean_squared_error" if tarea == "casos" else "average_precision"
        pi = permutation_importance(m, X, y, scoring=scoring, n_repeats=N_REPEATS, random_state=SEED, n_jobs=1)
        for i, c in enumerate(cols):
            var_rows.append(dict(tarea=tarea, variable=c, grupo=grupo(c), impureza=float(m.feature_importances_[i]),
                                 permutacion_media=float(pi.importances_mean[i]),
                                 permutacion_sd=float(pi.importances_std[i])))
        base = puntaje(tarea, y, puntuar(m, X, tarea))
        for nombre, bcols in bloques.items():
            caidas = []
            for _ in range(N_REPEATS):
                Xp = X.copy()
                Xp[bcols] = X[bcols].to_numpy()[rng.permutation(len(X))]   # desordena el bloque junto
                s = puntaje(tarea, y, puntuar(m, Xp, tarea))
                caidas.append(s - base if tarea == "casos" else base - s)     # >0 = el bloque ayuda
            bloque_rows.append(dict(tarea=tarea, bloque=nombre, metrica="RMSE" if tarea == "casos" else "PR_AUC",
                                    base=base, empeora_media=float(np.mean(caidas)), empeora_sd=float(np.std(caidas)),
                                    impureza_total=float(m.feature_importances_[[cols.index(c) for c in bcols]].sum())))
    return pd.DataFrame(var_rows), pd.DataFrame(bloque_rows)


def anomalias(d: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Clima como anomalía: valor - mediana del mismo distrito y mes del año en ``train``.

    Quita el clima «medio» de cada estación, que también identifica la zona del
    distrito; queda solo si ese año llovió o hizo más calor de lo normal. La
    climatología se calcula solo con el tramo de entrenamiento.
    """
    out = d[CASOS + CF].copy()
    clave = [d.ubigeo, d.fecha_mes.dt.month]
    for c in CF:
        por_distrito = train.groupby([train.ubigeo, train.fecha_mes.dt.month])[c].median()
        por_mes = train.groupby(train.fecha_mes.dt.month)[c].median()
        centro = pd.Series(list(zip(*clave)), index=d.index).map(por_distrito)
        centro = centro.fillna(d.fecha_mes.dt.month.map(por_mes))
        out[c] = d[c] - centro
    return out


def sensibilidad_anomalias(S, pred: pd.DataFrame, familias=FAMILIAS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Repite los modelos tabulares con anomalías de clima y compara con solo casos (bootstrap)."""
    filas, preds = [], []
    xtr, xva = anomalias(S["tr"], S["tr"]), anomalias(S["va"], S["tr"])
    xfull, xte = anomalias(S["full"], S["full"]), anomalias(S["te"], S["full"])
    for familia in familias:
        for tarea in TAREAS:
            ytr, yv = objetivo(tarea, S["tr"], S["tr"]), objetivo(tarea, S["va"], S["tr"])
            opciones = []
            for cand in (0, 1):
                pv = puntuar(ajustar(familia, tarea, cand, "con_clima", xtr, ytr), xva, tarea)
                opciones.append((puntaje(tarea, yv, pv), cand, pv))
            val, cand, _ = mejor(opciones, tarea)
            m = ajustar(familia, tarea, cand, "con_clima", xfull, objetivo(tarea, S["full"], S["full"]))
            preds.append(S["te"][["ubigeo", "fecha_mes"]].assign(
                modelo=familia, tarea=tarea, variante="con_clima", observado=objetivo(tarea, S["te"], S["full"]),
                predicho=puntuar(m, xte, tarea)))
            filas.append(dict(modelo=familia, tarea=tarea, candidato=cand, puntaje_validacion=val))
    base = pred[(pred.variante == "solo_casos") & pred.modelo.isin(familias)]
    ef = efecto_clima(pd.concat([base, *preds], ignore_index=True))
    return ef.merge(pd.DataFrame(filas), on=["modelo", "tarea"]), pd.concat(preds, ignore_index=True)


def senal_clima(S, elegidos) -> pd.DataFrame:
    """¿El clima tiene información por sí solo? Sin historia de casos.

    Compara Random Forest y lineal con solo estacionalidad (mes_sin, mes_cos)
    frente a estacionalidad + clima. Ojo: cada estación tiene su propio clima
    medio, así que aquí el clima también le dice al modelo de qué zona es el
    distrito, no solo cómo varió el tiempo.
    """
    entradas = {"estacionalidad": ["mes_sin", "mes_cos"], "estacionalidad + clima": ["mes_sin", "mes_cos"] + CF}
    filas = []
    for familia in ("lineal", "random_forest"):
        for nombre, cols in entradas.items():
            m = ajustar(familia, "casos", elegidos[familia, "con_clima", "casos"], "solo_casos",
                        S["full"][cols], S["full"].casos.to_numpy())
            p = puntuar(m, S["te"][cols], "casos")
            filas.append(dict(modelo=familia, entradas=nombre,
                              **metrics("casos", S["te"].casos.to_numpy(), p, np.nan, 1.0)))
    return pd.DataFrame(filas).drop(columns="MASE")


# --------------------------------------------------------------------------
# Ejecución
# --------------------------------------------------------------------------
def main(papers: bool = True, reconstruir: bool = False, n_jobs: int = 4):
    OUT.mkdir(parents=True, exist_ok=True)
    datos = vd.construir() if reconstruir else vd.cargar()
    panel, d = datos["panel"], datos["dataset"]
    S = vd.particion(d)
    print(f"v2: {len(d):,} filas con clima observado de {len(panel):,} ({d.ubigeo.nunique()} distritos); "
          f"ajuste {len(S['tr'])}, validación {len(S['va'])}, prueba {len(S['te'])}", flush=True)
    vd.resumen_filas(panel).to_csv(OUT / "filas_por_anio.csv", index=False)

    reg = Registro(S)
    t0 = time.time()
    elegidos = modelos_tabulares(reg)
    ordenes = None
    if papers:
        redes_paper2(reg)
        ordenes = sarima_paper4(reg, panel, n_jobs)
        ordenes.to_csv(OUT / "sarima_ordenes_por_distrito.csv", index=False)
    referencias(reg)

    metricas = pd.DataFrame(reg.metricas)
    pred = pd.concat(reg.predicciones, ignore_index=True)
    metricas.to_csv(OUT / "metricas.csv", index=False)
    pd.DataFrame(reg.validacion).to_csv(OUT / "validacion.csv", index=False)
    pred.to_csv(OUT / "predicciones.csv", index=False)

    seleccionar(metricas).to_csv(OUT / "seleccion_por_validacion.csv", index=False)

    efecto_clima(pred).to_csv(OUT / "efecto_clima.csv", index=False)
    origen_movil(d, elegidos).to_csv(OUT / "origen_movil.csv", index=False)
    var_imp, bloque_imp = importancias(S, elegidos)
    var_imp.to_csv(OUT / "importancia_variables.csv", index=False)
    bloque_imp.to_csv(OUT / "importancia_bloques.csv", index=False)
    senal_clima(S, elegidos).to_csv(OUT / "senal_clima.csv", index=False)
    sens, _ = sensibilidad_anomalias(S, pred)
    sens.to_csv(OUT / "sensibilidad_anomalias.csv", index=False)

    meta = dict(version="v2_clima_observado", semilla=SEED, particion=vd.SPLIT,
                filas_panel=len(panel), filas_con_clima=len(d), distritos=int(d.ubigeo.nunique()),
                filas=dict(ajuste=len(S["tr"]), validacion=len(S["va"]), reentrenamiento=len(S["full"]),
                           prueba=len(S["te"])),
                variables=VARIANTES, papers=papers, bootstrap=N_BOOT, repeticiones_permutacion=N_REPEATS,
                python=platform.python_version(), sklearn=sklearn.__version__, torch=torch.__version__,
                pandas=pd.__version__, numpy=np.__version__,
                raw_sha256=hashlib.sha256(vd.RAW.read_bytes()).hexdigest(),
                segundos=round(time.time() - t0))
    (OUT / "ejecucion.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"listo en {time.time() - t0:.0f} s -> {OUT}", flush=True)
    return metricas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sin-papers", action="store_true", help="omite las redes del paper 2 y el SARIMA del paper 4")
    parser.add_argument("--reconstruir-datos", action="store_true", help="regenera data/processed/v2_clima_observado")
    parser.add_argument("--n-jobs", type=int, default=4, help="procesos para el SARIMA")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    # sklearn 1.10 avisa que «C» de LogisticRegression cambiará de nombre; no altera resultados.
    warnings.filterwarnings("ignore", category=FutureWarning)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main(papers=not args.sin_papers, reconstruir=args.reconstruir_datos, n_jobs=args.n_jobs)
