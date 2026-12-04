from pathlib import Path

from setuptools import find_packages, setup

setup(
    name="onelinerml",
    version="0.4.0",
    description="A CSV in, a prediction API out — locally or on Google Cloud Run.",
    long_description=Path(__file__).with_name("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/alexisjbaptiste/onelinerml",
    license="MIT",
    packages=find_packages(exclude=["tests"]),
    python_requires=">=3.8",
    install_requires=["pandas", "numpy", "scikit-learn", "joblib", "fastapi", "uvicorn"],
    extras_require={"serve": []},  # kept so `onelinerml[serve]` still installs
    entry_points={"console_scripts": ["onelinerml=onelinerml.core:main"]},
)
