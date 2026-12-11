# Model training plan

No trained classifier/anomaly model is supplied. The existing template importer and benchmark are research utilities; specimen authorization and label provenance must be verified separately.

1. Obtain authorized specimens and preserve source/license, denomination/design label, physical-note ID, capture-device/calibration ID, session, condition and capture channels.
2. Partition by physical-note ID before augmentation. Keep all views, sessions, channels, derivatives and duplicate hashes of a physical note in the same partition. Hold out devices/sites/time periods for external evaluation.
3. Train denomination/design classification and a separate unknown-design rejection mechanism. Train anomaly models with an independently defined abnormality evaluation set. Never equate anomaly scores with counterfeit probability.
4. Record code/dependency version, seed, dataset manifest hash, partition manifest and model parameters. PyTorch training and MLflow tracking must be supplied/qualified in the training environment.
5. Export ONNX and compare outputs against the source model on held-out inputs. Validate preprocessing and score calibration. Runtime supports float32 NCHW RGB, resize, /255 normalization and signed-manifest mean/std.
6. Have an independent validator approve operating thresholds and report false acceptance, false rejection, unknown rejection, REVIEW/RESCAN rate, subgroup performance and CPU latency/resource consumption with confidence intervals.
7. Sign the complete manifest including artifact digest, preprocessing, labels, validation references and dataset version. Register then activate through a distinct administrator. Preserve a verified previous version for rollback.

Runtime manifest example fields: `name`, `version`, `kind` (`classifier` or `anomaly`), `artifact_sha256`, `runtime: {size: [224,224], mean: [0,0,0], std: [1,1,1], labels: [...], output_type: "logits"}`. Class labels use `INR_500_2016` style. Anomaly output must be one finite calibrated value in [0,1]. These are interface examples, not trained artifacts.
