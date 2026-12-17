"""MLOps: experiment tracking, model lifecycle, drift monitoring and retraining.

* :mod:`~predmaint.mlops.criteria`: configurable acceptance criteria and drift thresholds.
* :mod:`~predmaint.mlops.lifecycle`: production pointer, promotion, rollback, history.
* :mod:`~predmaint.mlops.gate`: evaluates a candidate against the production model.
* :mod:`~predmaint.mlops.drift`: reference distributions, PSI and Kolmogorov-Smirnov.
* :mod:`~predmaint.mlops.tracking`: MLflow experiments, runs and registered models.
* :mod:`~predmaint.mlops.labels`: newly labelled observations for retraining.
* :mod:`~predmaint.mlops.retrain`: the retraining pipeline.
"""
