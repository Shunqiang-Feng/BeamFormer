"""Stage 3 of 3: train the Beam Power Estimator (ARN) with the Stage 2 beams."""

import os
from types import SimpleNamespace
from configs.submodules import ARN_model, ARN_training, assumption, dataset, estimator, generator
from configs.array import config as array_config

config_name = os.path.splitext(os.path.basename(__file__))[0]

config = SimpleNamespace(
    assumption=assumption.from_array(array_config),
    dataset=dataset.otf_array(array_config),
    generator=generator.parametric_generator("saved_models/{data}/co_train/generator_epoch_final.pth"),
    arn_model=ARN_model.typical_ARN(),
)

config = ARN_training.add_train_ARN(config, config_name=config_name)
config.training.batch_size *= 2
