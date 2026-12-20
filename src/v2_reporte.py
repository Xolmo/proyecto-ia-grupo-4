"""Versión 2 — gráficos y tabla de resultados.

Lee ``results/v2_clima_observado/`` (generado por ``v2_experimento.py``) y escribe:

- ``results/v2_clima_observado/RESULTADOS.md``: tablas de la v2 y comparación con la v1.
- ``results/v2_clima_observado/tabla_comparativa.csv``: una fila por modelo.
- ``results/plots/v2_*.png``:
  - v2_cobertura_clima.png       por qué la v1 no podía medir el clima y qué ventana usa la v2.
  - v2_error_por_modelo.png      RMSE y PR-AUC de prueba, solo casos vs con clima.
  - v2_efecto_clima.png          diferencia con clima - solo casos e intervalo de confianza del 95 %.
  - v2_origen_movil.png          la misma diferencia, año por año (2009-2013).
  - v2_importancia.png           Random Forest: importancia por impureza vs por permutación.
  - v2_observado_vs_predicho.png casos mensuales de la prueba, observados y predichos.

Uso (desde la raíz)::

    python src/v2_reporte.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/v2_clima_observado"
PLOTS = ROOT / "results/plots"
DATA = ROOT / "data/processed/v2_clima_observado"

# Paleta de referencia (validada): ranuras 1 y 2 para las dos variantes, tintas de texto neutras.
SOLO, CLIMA = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e3e3e3"
COLORES = {"solo_casos": SOLO, "con_clima": CLIMA}
VARIANTE = {"solo_casos": "Solo casos", "con_clima": "Casos + clima observado"}
NOMBRES = {"lineal": "Lineal", "arbol": "Árbol de decisión", "random_forest": "Random Forest",
           "mlp": "MLP", "cnn": "CNN", "xgboost": "XGBoost · paper 1",
           "SFNN1": "SFNN1 · paper 2", "SFNN2": "SFNN2 · paper 2", "DFNN": "DFNN · paper 2",
           "SARIMA_paper": "SARIMA del paper · paper 4", "SARIMA_AIC": "SARIMA por AIC · paper 4",
           "ultimo_mes": "Regla: último mes", "estacional": "Regla: mismo mes año anterior",
           "cero": "Regla: siempre cero", "azar": "Clasificador al azar"}
ORDEN = ["lineal", "arbol", "random_forest", "mlp", "cnn", "xgboost", "SFNN1", "SFNN2", "DFNN",
         "SARIMA_paper", "SARIMA_AIC"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.titlecolor": TEXT, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 150,
    "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def leer(nombre, **kw):
    return pd.read_csv(RES / nombre, **kw)


def fmt(x, d=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(cols))) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


# --------------------------------------------------------------------------
# Tabla comparativa
# --------------------------------------------------------------------------
def tabla(met: pd.DataFrame) -> pd.DataFrame:
    """Una fila por modelo y variante: validación, casos y alertas de prueba."""
    casos = met[met.tarea == "casos"].set_index(["modelo", "variante"])
    alerta = met[met.tarea == "alerta"].set_index(["modelo", "variante"])
    filas = []
    for (modelo, variante), r in casos.iterrows():
        a = alerta.loc[(modelo, variante)] if (modelo, variante) in alerta.index else None
        filas.append(dict(
            origen=r.origen, modelo=NOMBRES.get(modelo, modelo), clave=modelo,
            entradas=VARIANTE.get(variante, "—"), variante=variante,
            RMSE_validacion=r.puntaje_validacion, RMSE=r.RMSE, MAE=r.MAE, MASE=r.MASE,
            RMSE_semillas_media=r.get("RMSE_semillas_media", np.nan),
            RMSE_semillas_sd=r.get("RMSE_semillas_sd", np.nan),
            PR_AUC_validacion=None if a is None else a.puntaje_validacion,
            PR_AUC=None if a is None else a.PR_AUC, F1=None if a is None else a.F1,
            alertas_detectadas=None if a is None or not np.isfinite(a.get("recall", np.nan))
            else f"{int(round(a.recall * a.true_alerts))}/{int(a.true_alerts)}",
            falsas_alarmas=None if a is None or not np.isfinite(a.get("false_alerts", np.nan)) else int(a.false_alerts)))
    azar = met[(met.modelo == "azar")]
    if len(azar):
        filas.append(dict(origen="Referencia", modelo=NOMBRES["azar"], clave="azar", entradas="—",
                          variante="referencia", PR_AUC=float(azar.PR_AUC.iloc[0])))
    t = pd.DataFrame(filas)
    rank = {k: i for i, k in enumerate(ORDEN + ["ultimo_mes", "estacional", "cero", "azar"])}
    t["_r"] = t.clave.map(rank)
    t["_v"] = t.variante.map({"solo_casos": 0, "con_clima": 1}).fillna(2)
    return t.sort_values(["_r", "_v"]).drop(columns=["_r", "_v"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Gráficos
# --------------------------------------------------------------------------
def fig_cobertura(cob: pd.DataFrame, panel: pd.DataFrame):
    fig, (ax, axt) = plt.subplots(2, 1, figsize=(10, 5.4), height_ratios=[3, 1.35], sharex=True)
    x = cob.anio.to_numpy()
    w = .38
    ax.bar(x - w / 2, 100 * cob.cobertura_lluvia, w, color=SOLO, label="Lluvia", edgecolor="white", linewidth=.6)
    n_t = int(cob.loc[cob.anio.between(2001, 2013), "estaciones_con_temperatura"].max()) \
        if "estaciones_con_temperatura" in cob else None
    etiqueta_t = (f"Temperatura\n(solo {n_t} de {int(cob.estaciones.iloc[0])} estaciones la miden)"
                  if n_t else "Temperatura")
    ax.bar(x + w / 2, 100 * cob.cobertura_temperatura, w, color=CLIMA, label=etiqueta_t,
           edgecolor="white", linewidth=.6)
    ax.set_ylabel("% de meses-estación\ncon dato observado")
    ax.set_ylim(0, 105)
    ax.set_title("El clima SENAMHI termina en 2014: la prueba de la v1 (2019-2024) no tenía clima observado")
    ax.legend(loc="upper right", bbox_to_anchor=(1, .98), ncol=1, fontsize=9)
    last = int(cob.loc[cob.cobertura_lluvia > .9, "anio"].max())
    ax.text(last + 1.8, 58, f"Último año completo: {last}.\nEn 2014 terminan 23 de las 26 estaciones;\n"
            "las 3 restantes, en octubre de 2015.", color=TEXT2, fontsize=8.5, va="top")
    # Particiones v1 y v2 como líneas de tiempo.
    tramos = {"v1 (oficial)": [(2001, 2015, "Ajuste"), (2016, 2018, "Validación"), (2019, 2024, "Prueba")],
              "v2 (clima observado)": [(2001, 2008, "Ajuste"), (2009, 2010, "Val."), (2011, 2013, "Prueba")]}
    tonos = {"Ajuste": "#cce3fd", "Validación": "#84b9f3", "Val.": "#84b9f3", "Prueba": "#1b64be"}
    for i, (nombre, segs) in enumerate(tramos.items()):
        yy = 1 - i
        for a, b, lab in segs:
            axt.barh(yy, b - a + 1, left=a - .5, height=.55, color=tonos[lab], edgecolor="white", linewidth=2)
            axt.text((a + b) / 2, yy, lab, ha="center", va="center", fontsize=8.5,
                     color="white" if lab == "Prueba" else TEXT)
    axt.set_yticks([1, 0], list(tramos))
    axt.set_ylim(-.6, 1.6)
    axt.grid(False)
    axt.spines["left"].set_visible(False)
    axt.tick_params(axis="y", length=0)
    for a in (ax, axt):
        a.axvspan(2014.5, 2024.5, color="#efefef", zorder=0, lw=0)
    axt.text(2019.5, -.55, "sin clima observado", ha="center", va="bottom", fontsize=8.5, color=TEXT2)
    axt.set_xlim(x.min() - .7, x.max() + .7)
    axt.set_xticks(range(int(x.min()), int(x.max()) + 1, 2))
    fig.tight_layout()
    fig.savefig(PLOTS / "v2_cobertura_clima.png")
    plt.close(fig)


def _puntos_pareados(ax, t, columna, claves):
    """Gráfico de puntos pareados: un segmento une solo casos y con clima del mismo modelo.

    Se usan puntos y no barras porque el eje no empieza en cero (las diferencias son pequeñas).
    """
    y = np.arange(len(claves))
    vals = {v: t[t.variante == v].set_index("clave")[columna].reindex(claves).to_numpy() for v in COLORES}
    ax.hlines(y, np.fmin(vals["solo_casos"], vals["con_clima"]), np.fmax(vals["solo_casos"], vals["con_clima"]),
              color="#c9c9c9", lw=2, zorder=2)
    for variante, color in COLORES.items():
        ax.plot(vals[variante], y, "o", ms=9, color=color, mec="white", mew=2, zorder=3, label=VARIANTE[variante])
    ax.grid(axis="y", visible=False)
    return y


def fig_error(t: pd.DataFrame):
    tt = t[t.variante.isin(COLORES)]
    claves = [k for k in ORDEN if k in set(tt[tt.variante == "con_clima"].clave)]
    ref = t.set_index("clave")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    y = _puntos_pareados(a1, tt, "RMSE", claves)
    a1.set_xlabel("RMSE de prueba (casos por distrito y mes) · menor es mejor")
    a1.set_title("Casos del mes siguiente")
    a1.text(.99, .01, f"Regla «siempre cero»: {ref.loc['cero', 'RMSE']:.3f} · «último mes»: "
            f"{ref.loc['ultimo_mes', 'RMSE']:.3f} (fuera del eje)", transform=a1.transAxes, ha="right",
            va="bottom", fontsize=8, color=TEXT2)
    _puntos_pareados(a2, tt, "PR_AUC", claves)
    azar = ref.loc["azar", "PR_AUC"]
    a2.axvline(azar, color=TEXT2, lw=1.5, ls=(0, (6, 4)), zorder=1)
    a2.text(azar, len(claves) - .45, f" azar {azar:.3f}", fontsize=8, color=TEXT2, va="center")
    a2.set_xlim(0, None)
    a2.set_xlabel("PR-AUC de prueba · mayor es mejor")
    a2.set_title("Alerta de brote")
    a1.set_yticks(y, [NOMBRES[k] for k in claves])
    a1.set_ylim(len(claves) - .3, -.7)   # primer modelo arriba
    a1.legend(loc="lower left", bbox_to_anchor=(0, 1.06), ncol=2)
    fig.suptitle("v2 · prueba 2011-2013 con clima observado en todas las filas", x=.01, ha="left",
                 fontsize=12, fontweight="bold", y=.99)
    fig.tight_layout()
    fig.savefig(PLOTS / "v2_error_por_modelo.png")
    plt.close(fig)


def fig_efecto(ef: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, (tarea, titulo, eje) in zip(axes, [
            ("casos", "Casos: Δ RMSE (con clima - solo casos)", "Δ RMSE · negativo = el clima ayuda"),
            ("alerta", "Alertas: Δ PR-AUC (con clima - solo casos)", "Δ PR-AUC · positivo = el clima ayuda")]):
        e = ef[ef.tarea == tarea].set_index("modelo")
        claves = [k for k in ORDEN if k in e.index]
        y = np.arange(len(claves))
        d = e.loc[claves]
        ax.axvline(0, color=TEXT2, lw=1)
        ax.hlines(y, d.ic95_inf, d.ic95_sup, color=CLIMA, lw=2)
        ax.plot(d.delta, y, "o", ms=8, color=CLIMA, mec="white", mew=2)
        for yi, (_, r) in zip(y, d.iterrows()):
            ax.text(max(r.ic95_sup, 0) + (abs(d.ic95_sup).max() + abs(d.ic95_inf).max()) * .03, yi,
                    f"{r.delta:+.3f}  (P mejora {r.prob_mejora:.0%})", va="center", fontsize=8, color=TEXT2)
        ax.set_yticks(y, [NOMBRES[k] for k in claves])
        ax.set_ylim(len(claves) - .5, -.5)   # primer modelo arriba (eje y compartido: no invertir dos veces)
        ax.grid(axis="y", visible=False)
        lim = max(abs(d.ic95_inf).max(), abs(d.ic95_sup).max())
        ax.set_xlim(-lim * 1.15, lim * 2.1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_title(titulo)
        ax.set_xlabel(eje)
    fig.suptitle("Efecto del clima con intervalo de confianza del 95 % (bootstrap por meses, 2000 réplicas)",
                 x=.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS / "v2_efecto_clima.png")
    plt.close(fig)


def fig_origen(om: pd.DataFrame):
    fams = [k for k in ORDEN if k in set(om.modelo)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, tarea, eje in [(axes[0], "casos", "Δ RMSE (con clima - solo casos)"),
                           (axes[1], "alerta", "Δ PR-AUC (con clima - solo casos)")]:
        o = om[om.tarea == tarea].pivot_table(index=["anio", "modelo"], columns="variante", values="valor")
        o = (o["con_clima"] - o["solo_casos"]).unstack("modelo")[fams]
        anios = o.index.to_numpy()
        for k in fams:
            ax.plot(anios, o[k], color="#b5b5b5", lw=1.2, marker="o", ms=4)
        ax.plot(anios, o.median(axis=1), color=CLIMA, lw=2.5, marker="o", ms=8, mec="white", mew=2,
                label="Mediana de los 6 modelos")
        ax.axhline(0, color=TEXT2, lw=1)
        ax.set_xticks(anios)
        ax.set_ylabel(eje)
        ax.set_title("Casos" if tarea == "casos" else "Alertas")
        mejor = "negativo" if tarea == "casos" else "positivo"
        ax.text(.99, .02, f"{mejor} = el clima ayuda", transform=ax.transAxes, ha="right", fontsize=8.5, color=TEXT2)
    axes[0].legend(handles=[Line2D([], [], color="#b5b5b5", marker="o", ms=4, label="Cada modelo (equipo + XGBoost)"),
                            Line2D([], [], color=CLIMA, lw=2.5, marker="o", ms=7, label="Mediana")],
                   loc="upper left", fontsize=8.5)
    fig.suptitle("Origen móvil: cada año se predice entrenando con todos los años anteriores",
                 x=.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS / "v2_origen_movil.png")
    plt.close(fig)


def fig_importancia(iv: pd.DataFrame):
    d = iv[iv.tarea == "casos"].copy()
    d = d.sort_values("impureza")
    tono = {"casos": SOLO, "clima": CLIMA, "estacionalidad": "#9c9c9c"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True)
    y = np.arange(len(d))
    a1.barh(y, 100 * d.impureza, .7, color=d.grupo.map(tono))
    a1.set_yticks(y, d.variable)
    a1.set_xlabel("% de la importancia por impureza (entrenamiento)")
    clima = 100 * d.loc[d.grupo == "clima", "impureza"].sum()
    a1.set_title(f"Impureza: el clima suma {clima:.0f} %")
    a2.barh(y, d.permutacion_media, .7, color=d.grupo.map(tono), xerr=d.permutacion_sd,
            error_kw=dict(ecolor=TEXT2, lw=.8))
    a2.axvline(0, color=TEXT2, lw=1)
    a2.set_xlabel("Aumento del RMSE de prueba al desordenar la variable")
    a2.set_title("Permutación en la prueba 2011-2013")
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
    a1.legend(handles=[Patch(color=c, label=k.capitalize()) for k, c in tono.items()], loc="lower right")
    fig.suptitle("Random Forest con clima (casos): ¿qué variables usa y cuáles le sirven en la prueba?",
                 x=.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS / "v2_importancia.png")
    plt.close(fig)


def fig_serie(pred: pd.DataFrame, modelo: str):
    p = pred[(pred.modelo == modelo) & (pred.tarea == "casos")]
    s = p.groupby(["fecha_mes", "variante"]).agg(obs=("observado", "sum"), pred=("predicho", "sum")).reset_index()
    obs = s[s.variante == "solo_casos"].set_index("fecha_mes").obs
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(obs.index, obs, color=TEXT, lw=2, label="Observado")
    for variante, color in COLORES.items():
        q = s[s.variante == variante].set_index("fecha_mes").pred
        ax.plot(q.index, q, color=color, lw=2, label=f"{NOMBRES[modelo]} · {VARIANTE[variante].lower()}")
    ax.set_ylabel("Casos en el mes (suma de distritos)")
    ax.set_title(f"Prueba 2011-2013: casos observados y predichos por {NOMBRES[modelo]}")
    ax.legend(loc="upper right", ncol=3, fontsize=8.5)
    ax.set_ylim(0, None)
    fig.tight_layout()
    fig.savefig(PLOTS / "v2_observado_vs_predicho.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Comparación con la v1 y RESULTADOS.md
# --------------------------------------------------------------------------
def comparacion_v1(t2: pd.DataFrame) -> pd.DataFrame:
    """Δ RMSE del clima por modelo del equipo en v1 oficial, v1 histórico y v2."""
    v1 = pd.read_csv(ROOT / "results/experimento_clima/metricas.csv")
    v1 = v1[v1.task == "casos"]
    filas = []
    for k in ["lineal", "arbol", "random_forest", "mlp", "cnn"]:
        def r(protocolo, variante):
            g = v1[(v1.protocol == protocolo) & (v1.variant == variante) & (v1.family == k)]
            return float(g.RMSE.iloc[0]), float(g.climate_fraction.iloc[0])
        of_s, _ = r("oficial", "solo_casos")
        of_c, of_f = r("oficial", "estacional_52")
        hi_s, _ = r("historico", "solo_casos")
        hi_c, hi_f = r("historico", "sin_imputar")
        s2 = t2[(t2.clave == k) & (t2.variante == "solo_casos")].RMSE.iloc[0]
        c2 = t2[(t2.clave == k) & (t2.variante == "con_clima")].RMSE.iloc[0]
        filas.append({"Modelo": NOMBRES[k],
                      "v1 oficial: Δ RMSE": f"{of_c - of_s:+.4f}", "v1 oficial: % pred. con clima": f"{of_f:.0%}",
                      "v1 histórico: Δ RMSE": f"{hi_c - hi_s:+.4f}", "v1 histórico: % pred. con clima": f"{hi_f:.0%}",
                      "v2: Δ RMSE": f"{c2 - s2:+.4f}", "v2: % pred. con clima": "100%"})
    return pd.DataFrame(filas)


def escribir_md(t, ef, om, iv, ib, sc, sel, filas, meta, comp, sens=None):
    S = meta["particion"]
    lineas = [
        "# Versión 2 — clima observado en ajuste, validación y prueba",
        "",
        f"Generado por `src/v2_reporte.py` a partir de `src/v2_experimento.py` (semilla {meta['semilla']}).",
        "",
        "## Datos y partición",
        "",
        f"- Ventana: {S['inicio']}-{S['end']}, el periodo en que las estaciones SENAMHI tienen datos completos.",
        f"- Ajuste {S['inicio']}-{S['fit']} · validación {S['fit'] + 1}-{S['val']} · prueba {S['val'] + 1}-{S['end']}"
        f" (reentrenamiento con {S['inicio']}-{S['val']} antes de la prueba).",
        f"- {meta['distritos']} distritos con al menos 50 casos hasta {S['fit']}. "
        f"Se usan solo las filas con los 9 rezagos de clima observados: {meta['filas_con_clima']:,} de "
        f"{meta['filas_panel']:,} ({meta['filas_con_clima'] / meta['filas_panel']:.1%}). Ninguna imputación.",
        f"- Filas: ajuste {meta['filas']['ajuste']:,}, validación {meta['filas']['validacion']:,}, "
        f"prueba {meta['filas']['prueba']:,}. Solo casos y con clima usan exactamente las mismas filas.",
        "",
        md_table(filas.assign(fraccion_con_clima=filas.fraccion_con_clima.map(lambda x: f"{x:.0%}"))
                 [["anio", "tramo", "filas", "filas_con_clima", "fraccion_con_clima", "casos"]]
                 .rename(columns={"anio": "Año", "tramo": "Tramo", "filas": "Filas", "filas_con_clima": "Con clima",
                                  "fraccion_con_clima": "%", "casos": "Casos (todas las filas)"})),
        "",
        "## Tabla comparativa (prueba)",
        "",
    ]
    tt = t.copy()
    show = pd.DataFrame({
        "Origen": tt.origen, "Modelo": tt.modelo, "Entradas": tt.entradas,
        "RMSE val.": tt.RMSE_validacion.map(fmt), "RMSE": tt.RMSE.map(fmt), "MAE": tt.MAE.map(fmt),
        "PR-AUC val.": tt.PR_AUC_validacion.map(fmt), "PR-AUC": tt.PR_AUC.map(fmt),
        "Alertas detectadas": tt.alertas_detectadas.astype(object).fillna("—"),
        "Falsas alarmas": tt.falsas_alarmas.astype(object).map(lambda x: "—" if pd.isna(x) else int(x))})
    lineas += [md_table(show), ""]
    if tt.RMSE_semillas_media.notna().any():
        r = tt[tt.RMSE_semillas_media.notna()]
        lineas += ["Redes del paper 2 con 5 semillas (RMSE de prueba): " + "; ".join(
            f"{m} {e.lower()}: {a:.3f} ± {b:.3f}" for m, e, a, b in
            zip(r.modelo, r.entradas, r.RMSE_semillas_media, r.RMSE_semillas_sd)) + ".", ""]
    lineas += ["## Selección por validación", ""]
    s = sel.copy()
    lineas += [md_table(pd.DataFrame({
        "Criterio": s.criterio, "Tarea": s.tarea, "Modelo": s.modelo.map(lambda k: NOMBRES.get(k, k)),
        "Entradas": s.variante.map(lambda v: VARIANTE.get(v, v)), "Validación": s.puntaje_validacion.map(fmt),
        "RMSE prueba": s.RMSE.map(fmt), "PR-AUC prueba": s.PR_AUC.map(fmt)})), ""]
    lineas += ["## ¿El clima ayuda? Bootstrap pareado por meses", "",
               "Δ = con clima - solo casos, sobre las mismas filas. IC del 95 % con 2000 réplicas que remuestrean "
               "meses completos. «P mejora» = fracción de réplicas en que el clima mejora.", ""]
    e = ef.copy()
    e["orden"] = e.modelo.map({k: i for i, k in enumerate(ORDEN)})
    e = e.sort_values(["tarea", "orden"], ascending=[False, True])
    lineas += [md_table(pd.DataFrame({
        "Tarea": e.tarea, "Modelo": e.modelo.map(NOMBRES), "Métrica": e.metrica,
        "Solo casos": e.solo_casos.map(fmt), "Con clima": e.con_clima.map(fmt), "Δ": e.delta.map(lambda x: f"{x:+.4f}"),
        "IC 95 %": [f"[{a:+.4f}, {b:+.4f}]" for a, b in zip(e.ic95_inf, e.ic95_sup)],
        "P mejora": e.prob_mejora.map(lambda x: f"{x:.0%}"), "Significativo": e.significativo.map({True: "sí", False: "no"})})),
        ""]
    if sens is not None:
        s2 = sens.copy()
        s2["orden"] = s2.modelo.map({k: i for i, k in enumerate(ORDEN)})
        s2 = s2.sort_values(["tarea", "orden"], ascending=[False, True])
        lineas += ["### Sensibilidad: clima como anomalía", "",
                   "Mismos modelos, pero cada rezago de clima se resta de la mediana del mismo distrito y mes del año "
                   "en el entrenamiento. Así el clima ya no identifica la zona: solo dice si ese año fue más lluvioso "
                   "o más cálido de lo normal. Δ frente a solo casos, mismo bootstrap.", "",
                   md_table(pd.DataFrame({
                       "Tarea": s2.tarea, "Modelo": s2.modelo.map(NOMBRES), "Métrica": s2.metrica,
                       "Solo casos": s2.solo_casos.map(fmt), "Con anomalías": s2.con_clima.map(fmt),
                       "Δ": s2.delta.map(lambda x: f"{x:+.4f}"),
                       "IC 95 %": [f"[{a:+.4f}, {b:+.4f}]" for a, b in zip(s2.ic95_inf, s2.ic95_sup)],
                       "P mejora": s2.prob_mejora.map(lambda x: f"{x:.0%}"),
                       "Significativo": s2.significativo.map({True: "sí", False: "no"})})), ""]
    lineas += ["## Origen móvil (2009-2013)", "",
               "Cada año se predice con un modelo entrenado con todos los años anteriores (candidato elegido en la "
               "validación principal). Se cuenta en cuántos años el clima mejora.", ""]
    fam = [k for k in ORDEN if k in set(om.modelo)]
    resumen = []
    for tarea in ("casos", "alerta"):
        o = om[om.tarea == tarea].pivot_table(index=["anio", "modelo"], columns="variante", values="valor")
        dlt = (o["con_clima"] - o["solo_casos"]).unstack("modelo")[fam]
        for k in fam:
            mejora = (dlt[k] < 0) if tarea == "casos" else (dlt[k] > 0)
            resumen.append({"Tarea": tarea, "Modelo": NOMBRES[k], "Años en que el clima mejora": f"{int(mejora.sum())}/{len(dlt)}",
                            "Δ medio": f"{dlt[k].mean():+.4f}",
                            **{str(a): f"{v:+.3f}" for a, v in dlt[k].items()}})
    lineas += [md_table(pd.DataFrame(resumen)), ""]
    lineas += ["## Importancia de variables (Random Forest con clima)", "",
               "Impureza = la medida que se citó en la v1 (cuánto usa el bosque cada variable al entrenar). "
               "Permutación = cuánto empeora la prueba si se desordena el bloque (lo que de verdad aporta).", ""]
    lineas += [md_table(pd.DataFrame({
        "Tarea": ib.tarea, "Bloque": ib.bloque, "Impureza total": ib.impureza_total.map(lambda x: f"{x:.1%}"),
        "Empeora al desordenar": [f"{m:+.4f} ± {s:.4f} {'RMSE' if t == 'casos' else 'PR-AUC'}"
                                  for m, s, t in zip(ib.empeora_media, ib.empeora_sd, ib.tarea)]})), ""]
    lineas += ["## Señal del clima sin historia de casos", "",
               "Si se quitan los rezagos de casos, ¿el clima predice mejor que solo el mes del año?", "",
               md_table(pd.DataFrame({"Modelo": sc.modelo.map(NOMBRES), "Entradas": sc.entradas,
                                      "RMSE": sc.RMSE.map(fmt), "MAE": sc.MAE.map(fmt)})), "",
               "## Comparación con la versión 1", "",
               "Δ RMSE = con clima - solo casos, en la prueba de cada protocolo. «% pred. con clima» = fracción de "
               "predicciones de prueba que de verdad usaron clima (el resto cayó al modelo de solo casos).", "",
               md_table(comp), ""]
    (RES / "RESULTADOS.md").write_text("\n".join(lineas), encoding="utf-8")


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    met = leer("metricas.csv")
    pred = leer("predicciones.csv", dtype={"ubigeo": str}, parse_dates=["fecha_mes"])
    ef, om = leer("efecto_clima.csv"), leer("origen_movil.csv")
    iv, ib, sc = leer("importancia_variables.csv"), leer("importancia_bloques.csv"), leer("senal_clima.csv")
    sel, filas = leer("seleccion_por_validacion.csv"), leer("filas_por_anio.csv")
    meta = json.loads((RES / "ejecucion.json").read_text(encoding="utf-8"))
    cob = pd.read_csv(DATA / "cobertura_clima_por_anio.csv")
    panel = pd.read_csv(DATA / "panel_2001_2013.csv", usecols=["fecha_mes", "casos"], parse_dates=["fecha_mes"])

    t = tabla(met)
    t.to_csv(RES / "tabla_comparativa.csv", index=False)
    comp = comparacion_v1(t)
    comp.to_csv(RES / "comparacion_v1_v2.csv", index=False)
    fig_cobertura(cob, panel)
    fig_error(t)
    fig_efecto(ef)
    fig_origen(om)
    fig_importancia(iv)
    final = sel[(sel.criterio == "global") & (sel.tarea == "casos")].modelo.iloc[0]
    fig_serie(pred, final if final in set(pred[pred.variante == "con_clima"].modelo) else "random_forest")
    sens = leer("sensibilidad_anomalias.csv") if (RES / "sensibilidad_anomalias.csv").exists() else None
    escribir_md(t, ef, om, iv, ib, sc, sel, filas, meta, comp, sens)
    print(f"listo: {RES / 'RESULTADOS.md'} y results/plots/v2_*.png")


if __name__ == "__main__":
    main()
