"""TailTap-CD: efficient, interval-aware bi-temporal change detection."""
from .model import CertTinyCDNet, load_model, save_model
from .bounds import Verifier, CertificationResult, interval_bounds
from .training import certified_loss, project_conv_l1, train_epoch
from .metrics import mask_metrics, pareto_front, select_model
__all__=['CertTinyCDNet','load_model','save_model','Verifier','CertificationResult','interval_bounds','certified_loss','project_conv_l1','train_epoch','mask_metrics','pareto_front','select_model']
from .evaluation import evaluate_dataset
__all__.append('evaluate_dataset')
