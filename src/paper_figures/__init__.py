"""Manuscript result figures, one function per panel set."""

from .fig3_radiomics import fig3_radiomics
from .fig4_performance import fig4_performance
from .fig5_km import fig5_km
from .fig6_interp_cases import fig6_interp_cases
from .figS1_dca import figS1_dca
from .figS2_segmentation import figS2_segmentation
from .figS3_ablation import figS3_ablation
from .figS4_institutional import figS4_institutional

PAPER_FIGURES = {
    "fig3": fig3_radiomics,
    "fig4": fig4_performance,
    "fig5": fig5_km,
    "fig6": fig6_interp_cases,
    "figS1": figS1_dca,
    "figS2": figS2_segmentation,
    "figS3": figS3_ablation,
    "figS4": figS4_institutional,
}

RENDER_ORDER = (
    fig3_radiomics,
    fig4_performance,
    fig5_km,
    fig6_interp_cases,
    figS1_dca,
    figS2_segmentation,
    figS3_ablation,
    figS4_institutional,
)


def render_all() -> None:
    print("Generating Figures 3--6 ...")
    fig3_radiomics()
    fig4_performance()
    fig5_km()
    fig6_interp_cases()
    print("Generating supplementary figures ...")
    figS1_dca()
    figS2_segmentation()
    figS3_ablation()
    figS4_institutional()
    print("All 8 result figures written.")


__all__ = [
    "PAPER_FIGURES",
    "RENDER_ORDER",
    "render_all",
    "fig3_radiomics",
    "fig4_performance",
    "fig5_km",
    "fig6_interp_cases",
    "figS1_dca",
    "figS2_segmentation",
    "figS3_ablation",
    "figS4_institutional",
]
