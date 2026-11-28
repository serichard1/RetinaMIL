""" DEFINITION DES "WIDGETS":
canvas des images, avec les zones de dépôts, 
zone visionnage des modalités, 
grille de patches, 
barre de probabilité pour l'affiche des résultats."""

from .image_viewer import ImageViewerWidget
from .overlay import GridOverlayItem, GridProjection
from .probability_bar import ProbabilityBar

__all__ = ["ImageViewerWidget",
           "GridOverlayItem",
           "GridProjection",
           "ProbabilityBar"]
