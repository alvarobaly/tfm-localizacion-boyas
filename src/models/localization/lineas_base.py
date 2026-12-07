"""Líneas base triviales: el listón que cualquier localizador tiene que superar."""
import numpy as np

from .localizacion import centro_red


class CentroRed:
    """Predice el centro de las boyas disponibles."""

    def ajustar(self, eventos):
        return self

    def predecir(self, ev):
        return centro_red(ev)


class MediaEntrenamiento:
    """Predice el centro de la red más el desplazamiento medio de los impactos de entrenamiento respecto a él."""

    def ajustar(self, eventos):
        self.media_ = np.mean([np.asarray(e['impacto_ne']) - centro_red(e) for e in eventos], axis=0)
        return self

    def predecir(self, ev):
        return centro_red(ev) + self.media_
