from setuptools import find_packages, setup

setup(
    name="popmcq",
    version="1.0.0",
    description="PopMCQ benchmark and PopDebias inference-time popularity correction",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24", "scipy>=1.10", "scikit-learn>=1.3",
        "pandas>=2.0", "pyarrow>=12.0", "tqdm>=4.65",
    ],
    extras_require={"eval": ["torch>=2.0", "transformers>=4.40"]},
)
