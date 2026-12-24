"""Stage 1 of 3: train the spectrum estimator with random beams."""

import os
from types import SimpleNamespace

from configs.array import config as array_config
from configs.submodules import assumption, dataset, estimator, generator, training


config_name = os.path.splitext(os.path.basename(__file__))[0]

config = SimpleNamespace(
    assumption=assumption.from_array(array_config),
    dataset=dataset.otf_array(array_config),
    estimator=estimator.PerceiverIO(),
    generator=generator.random(),
    training=training.pre_defined(config_name),
)

# Pre-training only initializes the Stage 2 estimator.
config.training.epochs = 3
