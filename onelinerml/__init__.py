"""OneLinerML: a CSV in, a prediction API out.

    import onelinerml as ml
    ml.serve("houses.csv")    # http://localhost:8000/predict
    ml.deploy("houses.csv")   # public URL on Google Cloud Run
"""
from onelinerml.core import Model, deploy, serve, train

__version__ = "0.4.0"
__all__ = ["serve", "deploy", "train", "Model"]
