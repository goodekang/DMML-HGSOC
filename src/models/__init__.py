from .abmil import GatedABMIL, MeanPoolMIL
from .backbone import CachedTileEncoder, describe_encoder, try_load_uni
from .dmml import ClinicalMLP, DMMLModel, RadiomicsProjector
from .unimodal import ClinicalOnlyModel, PathologyOnlyModel, RadiomicsOnlyModel

__all__ = [
    "GatedABMIL",
    "MeanPoolMIL",
    "CachedTileEncoder",
    "try_load_uni",
    "describe_encoder",
    "ClinicalMLP",
    "RadiomicsProjector",
    "DMMLModel",
    "PathologyOnlyModel",
    "ClinicalOnlyModel",
    "RadiomicsOnlyModel",
    "build_model_from_cfg",
]


def build_model_from_cfg(cfg: dict):
    m = cfg.get("model", cfg)
    name = str(m.get("name", "dmml")).lower()
    if name in {"dmml", "fusion", "dmml_main"}:
        return DMMLModel(
            path_dim=m.get("path_dim", 1024),
            d_model=m.get("d_model", 256),
            n_heads=m.get("n_heads", 8),
            n_layers=m.get("n_layers", 2),
            dropout=m.get("dropout", 0.15),
            n_radiomics=m.get("n_radiomics", 18),
            n_surv_bins=m.get("n_surv_bins", 12),
        )
    if name in {"abmil", "pathology", "pathology_only"}:
        return PathologyOnlyModel(
            path_dim=m.get("path_dim", 1024),
            d_model=m.get("d_model", 256),
            n_surv_bins=m.get("n_surv_bins", 12),
            dropout=m.get("dropout", 0.15),
        )
    if name in {"clinical", "clinical_only", "logistic_regression"}:
        return ClinicalOnlyModel(d_model=m.get("d_model", 256), n_surv_bins=m.get("n_surv_bins", 12))
    if name in {"radiomics", "radiomics_only", "xgboost"}:
        return RadiomicsOnlyModel(
            n_feat=m.get("n_radiomics", 18),
            d_model=m.get("d_model", 256),
            n_surv_bins=m.get("n_surv_bins", 12),
        )
    raise ValueError(f"unknown model name: {name}")
