from models.basic import *
from models.VGG9 import *
from models.resnet import *
# from models.generator import *

from models.resnet_base import *
from models.resnet_MLB import *
from models.MobileNet import *
from models.SqueezeNet import *
from models.ShuffleNet import *

# Pure Switch Transformer (Top-2 routing)
from models.switch_transformer import *

from models.build import build_encoder

# Text input embedding, sharing the existing TopKMoE and Transformer blocks.
from models.text_switch_transformer import TextSwitchTransformer
from models.switch_base8_text import SwitchBase8Text
