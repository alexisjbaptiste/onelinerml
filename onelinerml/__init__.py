"""OneLinerML: train and serve a scikit-learn model in one line.

    import onelinerml as ml
    ml.train("data.csv").serve()
"""
from onelinerml.core import Model, load, serve, train

__version__ = "0.3.0"
__all__ = ["train", "serve", "load", "Model"]
