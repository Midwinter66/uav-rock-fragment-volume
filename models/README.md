# Model files

The exact YOLO11m-seg checkpoint used for the study inventory is available under GNU AGPL v3 from [GitHub Releases](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/tag/v1.0.0-segmentation-model). The [SHA-256](segmentation_checkpoint.sha256) records the verified checkpoint hash. Place it locally at models/segmentation_checkpoint.pt and verify the checksum before use.

The training settings recorded in the checkpoint are Ultralytics 8.4.40, image size 1024, 100 epochs, batch size 1, SGD, seed 0, mosaic 0.5 and close_mosaic 10. The training images and labels are not bundled; the original training split has not been independently reconstructed here.

The four-feature baseline LightGBM model from the current, scaled CT split is bundled at [repro_data/calibration/lightgbm_4feat_model.txt](../repro_data/calibration/lightgbm_4feat_model.txt). The shift-trained model is refitted by [calibration replay](../scripts/analyze_calibration_sensitivity.py).
