"""Pruebas de la versión 2: ventana con clima observado, sin imputación y sin fuga temporal."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import v2_datos as vd
import v2_experimento as vx

PANEL = vd.DATA / "panel_2001_2013.csv"
MENSUAL = vd.ROOT / "data/processed/clima_mensual_cajamarca.csv"
PRED = vx.OUT / "predicciones.csv"


def panel_sintetico():
    fechas = pd.date_range("2001-01-01", "2013-12-01", freq="MS")
    d = pd.DataFrame([(u, f) for u in ("060101", "060102") for f in fechas], columns=["ubigeo", "fecha_mes"])
    d["casos"] = np.arange(len(d)) % 5
    return d


class ParticionTests(unittest.TestCase):
    def test_tramos_disjuntos_y_en_orden(self):
        S = vd.particion(panel_sintetico())
        anios = {k: set(v.fecha_mes.dt.year) for k, v in S.items()}
        self.assertEqual(anios["tr"], set(range(2001, 2009)))
        self.assertEqual(anios["va"], {2009, 2010})
        self.assertEqual(anios["te"], {2011, 2012, 2013})
        self.assertEqual(anios["full"], anios["tr"] | anios["va"])
        self.assertLess(S["full"].fecha_mes.max(), S["te"].fecha_mes.min())

    def test_variantes_solo_difieren_en_el_clima(self):
        self.assertEqual(vd.VARIANTES["con_clima"][:7], vd.VARIANTES["solo_casos"])
        self.assertEqual(vd.VARIANTES["con_clima"][7:], vd.CF)
        self.assertEqual(len(vd.CF), 9)


class EfectoClimaTests(unittest.TestCase):
    def pred(self, ruido_clima):
        rng = np.random.default_rng(0)
        d = panel_sintetico()
        d = d[d.fecha_mes.dt.year >= 2011].reset_index(drop=True)
        y = rng.poisson(2, len(d)).astype(float)
        base = y + rng.normal(0, 1.5, len(d))
        filas = []
        for variante, p in [("solo_casos", base), ("con_clima", y + ruido_clima * (base - y))]:
            filas.append(d[["ubigeo", "fecha_mes"]].assign(modelo="m", tarea="casos", variante=variante,
                                                            observado=y, predicho=p))
        return pd.concat(filas, ignore_index=True)

    def test_predicciones_identicas_dan_delta_cero(self):
        r = vx.efecto_clima(self.pred(1.0), n_boot=200).iloc[0]
        self.assertAlmostEqual(r.delta, 0.0)
        self.assertAlmostEqual(r.ic95_inf, 0.0)
        self.assertAlmostEqual(r.ic95_sup, 0.0)
        self.assertFalse(r.significativo)

    def test_mejora_clara_es_significativa(self):
        r = vx.efecto_clima(self.pred(0.2), n_boot=200).iloc[0]
        self.assertLess(r.delta, 0)
        self.assertLess(r.ic95_sup, 0)
        self.assertTrue(r.significativo)
        self.assertEqual(r.prob_mejora, 1.0)


@unittest.skipUnless(PANEL.exists(), "ejecutar primero: python src/v2_datos.py")
class DatosV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datos = vd.cargar()

    def test_sin_nulos_y_dentro_de_la_ventana(self):
        d = self.datos["dataset"]
        self.assertFalse(d[vd.CASOS + vd.CF].isna().any().any())
        self.assertTrue(d.fecha_mes.dt.year.between(2001, 2013).all())
        self.assertGreater(len(d), 0.8 * len(self.datos["panel"]))

    def test_clima_es_el_observado_sin_imputar(self):
        if not MENSUAL.exists():
            self.skipTest("falta data/processed/clima_mensual_cajamarca.csv")
        m = pd.read_csv(MENSUAL, parse_dates=["fecha_mes"]).set_index(["codigo", "fecha_mes"])
        d = self.datos["dataset"].sample(500, random_state=0)
        for k in (1, 2, 3):
            fuente = d.fecha_mes - pd.DateOffset(months=k)
            pp = m.pp_total_mm.reindex(list(zip(d.codigo_pp, fuente))).to_numpy()
            tx = m.tmax_media.reindex(list(zip(d.codigo_t, fuente))).to_numpy()
            np.testing.assert_allclose(d[f"pp_total_mm_lag{k}"], pp, atol=1e-2)
            np.testing.assert_allclose(d[f"tmax_media_lag{k}"], tx, atol=1e-2)

    def test_distritos_elegidos_solo_con_el_tramo_de_ajuste(self):
        casos = vd.pp.clean_cases(vd.pp.load_raw(vd.RAW))
        casos = casos[(casos.departamento == "CAJAMARCA") & (casos.fecha <= f"{vd.SPLIT['fit']}-12-31")]
        n = casos.groupby("ubigeo").size()
        esperados = set(n[n >= vd.pp.UMBRAL_CASOS].index)
        self.assertEqual(set(self.datos["panel"].ubigeo), esperados)
        self.assertEqual(set(self.datos["asignacion"].ubigeo), esperados)


@unittest.skipUnless(PRED.exists(), "ejecutar primero: python src/v2_experimento.py")
class ResultadosV2Tests(unittest.TestCase):
    def test_mismas_filas_en_ambas_variantes(self):
        p = pd.read_csv(PRED, dtype={"ubigeo": str}, parse_dates=["fecha_mes"])
        p = p[p.variante.isin(["solo_casos", "con_clima"])]
        for (modelo, tarea), g in p.groupby(["modelo", "tarea"]):
            if g.variante.nunique() < 2:
                continue
            a = g[g.variante == "solo_casos"].sort_values(["fecha_mes", "ubigeo"])[["ubigeo", "fecha_mes"]]
            b = g[g.variante == "con_clima"].sort_values(["fecha_mes", "ubigeo"])[["ubigeo", "fecha_mes"]]
            self.assertTrue(a.reset_index(drop=True).equals(b.reset_index(drop=True)), (modelo, tarea))
        self.assertTrue(p.fecha_mes.dt.year.between(2011, 2013).all())


if __name__ == "__main__":
    unittest.main()
