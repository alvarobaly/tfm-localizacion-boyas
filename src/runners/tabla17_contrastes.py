"""Contrastes de la Tabla 18: cada variante de aumento frente al mismo modelo sin aumento."""
import pandas as pd

from ..config import RUTA_RESULTADOS
from ..evaluation import evaluacion as evl

E = RUTA_RESULTADOS
f = lambda n: pd.read_csv((E / 'capitulo3/experimentos' if ('senal' in n or 'todas' in n) else E / 'experimentos') / f'{n}__todos.csv')
fam = {'Extra-Trees con físico': ('et_con_fisico', {'Pérdida de boya': 'aum_perdida', 'Geometría': 'aum_geometria',
        'Audio real (30) + geometría (10)': 'aum_audio30_geometria', 'Señal: ruido, filtrado y saturación (10)': 'aum_senal',
        'Todas las de eventos reales (10)': 'aum_todas'}),
       'Híbrido Extra-Trees': ('hibrido_et', {'Pérdida de boya': 'aum_perdida', 'Geometría': 'aum_geometria',
        'Simulación (100)': 'aum_sim100', 'Simulación (100) + geometría (10)': 'aum_sim100_geometria10',
        'Simulación local (30) + geometría (10)': 'aum_gauss_local30_geometria10', 'Audio real (30) + geometría (10)': 'aum_audio30_geometria',
        'Señal: ruido, filtrado y saturación (10)': 'aum_senal', 'Todas las de eventos reales (10)': 'aum_todas'})}
filas = []
for modelo, (base, vars_) in fam.items():
    b = f(base)
    R = {k: f(f'{base}__{v}') for k, v in vars_.items()}
    c = evl.tabla_contrastes({**R, 'sin': b}, [(k, 'sin') for k in R])
    for k, (_, r) in zip(R, c.iterrows()):
        m = evl.metricas(R[k])
        filas.append(dict(modelo=modelo, aumento=k, mediana=m['mediana_m'], media=m['media_m'], dt=m['dt_m'], p90=m['p90_m'],
                          p10=m['<10m_%'], dif_mediana_m=r.mediana_dif_m, mejor_en=r.a_mejor_en, p=r.p, p_holm=r.p_holm))
T = pd.DataFrame(filas)
T.to_csv(E / 'capitulo3' / 'aumento_vs_sin_aumento_contrastes.csv', index=False)
pd.set_option('display.width', 200)
print(T.round(3).to_string(index=False))
