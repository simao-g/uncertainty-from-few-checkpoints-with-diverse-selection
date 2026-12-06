"""Analysis of SPTD checkpoint selection on any results folder.

NumPy and pandas only; PyTorch isn't needed to read the results.

    data       load a run folder (predictions, labels, softmax outputs, config.json)
    metrics    exact AURC, selective accuracy, paired bootstrap, and the notebook's grid AURC
    selection  SPTD scores, Softmax Response, and checkpoint selection (diverse, uniform, random, last epochs)
    rules      rules R0-R6 that decide where the initial stage of training ends
    pipeline   every rule and selection method on one run, and the aggregation over seeds

The command-line entry point is run_pipeline.py, next to this package.
"""
