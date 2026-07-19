from setuptools import setup, find_packages

setup(
    name="dna_activity",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.21.0,<1.24.0",
        "pandas>=1.5.0,<2.0.0",
        "tensorflow==2.9.0",
        "openpyxl>=3.0.0",
        "joblib>=1.2.0",
        "xgboost>=1.7.0"
    ],
    author="RNA Attention Project Team",
    description="DNA sequence activity prediction using attention-enhanced CNN",
    python_requires=">=3.8,<3.11",
)
