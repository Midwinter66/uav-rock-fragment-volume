# Model files

The YOLO11m-seg checkpoint is separate from the code repository. The `segmentation_checkpoint.sha256` file records the exact checkpoint hash. Confirm the applicable model and training-source distribution terms before publishing that checkpoint; supply it locally at `models/segmentation_checkpoint.pt` to repeat inference.

The four-feature baseline LightGBM model from the current, scaled CT split is bundled at [repro_data/calibration/lightgbm_4feat_model.txt](../repro_data/calibration/lightgbm_4feat_model.txt). The shift-trained model is refitted by [calibration replay](../scripts/replay_calibration.py).
