"""Stage 2 of 3: train the Beam Generator together with the Stage 1 estimator."""

import os
from types import SimpleNamespace
from configs.submodules import assumption, dataset, estimator, generator, training
from configs.array import config as array_config

config_name = os.path.splitext(os.path.basename(__file__))[0]

config = SimpleNamespace(
    assumption=assumption.from_array(array_config),
    dataset=dataset.otf_array(array_config),
    estimator=estimator.PerceiverIO(
        estimator_pretrained_model="saved_models/{data}/pre_train/estimator_epoch_final.pth"
    ),
    generator=generator.parametric_generator(),
    training=training.co_train(config_name),
)
