"""Process-local adapters; never modify the active experiment's source modules."""

import ast
import functools
import sys

from protocol import ROOT, parameter_sizes, verify_upstream_source
sys.path.insert(0, str(ROOT / "paper_experiments"))
import torch
from torch import nn
from common import ControlledRadioMapDataset, HybridRadioUNet


class CNNOnly(HybridRadioUNet):
    def __init__(self):
        # Keep the shared convolution initialization order, then remove the whole block.
        super().__init__(inputs=3)
        self.transformer = nn.Identity()


class BaselineDataset(ControlledRadioMapDataset):
    def __init__(self, *args, channels=3, **kwargs):
        super().__init__(*args, **kwargs)
        self.channels = channels

    def __getitem__(self, index):
        values = super().__getitem__(index)
        return (values[0][:self.channels],) + values[1:]


@functools.lru_cache(maxsize=1)
def upstream_class():
    # Compile only the verified original helpers and methods; avoid unrelated local
    # additions and the unused torchvision import in lib/modules.py.
    module = ast.fix_missing_locations(verify_upstream_source())
    namespace = dict(torch=torch, nn=nn, __name__=__name__)
    exec(compile(module, str(ROOT / "lib/modules.py"), "exec"), namespace)
    return namespace["RadioWNet"]


class RadioStage(nn.Module):
    def __init__(self, stage):
        super().__init__()
        self.network = upstream_class()(inputs=2, phase=stage)
        self.stage = stage
        for name, parameter in self.network.named_parameters():
            is_second = name.startswith("W")
            parameter.requires_grad_(is_second if stage == "secondU" else not is_second)

    def forward(self, inputs):
        outputs = self.network(inputs)
        return outputs[1 if self.stage == "secondU" else 0]


def build_model(flow, stage, initializer=None):
    if flow["study"] == "cnn":
        model = CNNOnly()
    else:
        model = RadioStage(stage)
        if initializer is not None:
            model.load_state_dict(initializer, strict=True)
    actual = (sum(p.numel() for p in model.parameters()),
              sum(p.numel() for p in model.parameters() if p.requires_grad))
    if actual != parameter_sizes(flow["study"], stage):
        raise RuntimeError("Backbone/stage parameter counts do not match the reviewed architecture.")
    return model
