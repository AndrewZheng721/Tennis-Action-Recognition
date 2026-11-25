from action_models.models.motionbert import MotionBERT
from action_models.models.skateformer import SkateFormer
from action_models.models.skelformer import SkelFormer
from action_models.models.skeleton_prompt import SkeletonPrompt

MODELS = {
    "skateformer": SkateFormer,
    "skelformer": SkelFormer,
    "motionbert": MotionBERT,
    "skeleton_prompt": SkeletonPrompt,
}


def build(name, num_classes=5):
    return MODELS[name](num_classes=num_classes)
