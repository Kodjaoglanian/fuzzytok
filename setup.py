"""
FuzzyTok packaging setup script.
================================

Install in development mode:
    pip install -e .

Requirements:
    - Python >= 3.9
    - PyTorch >= 2.0 (with CUDA support)
    - Triton >= 2.1
"""

from setuptools import setup, find_packages

setup(
    name="fuzzytok",
    version="0.1.0",
    author="FuzzyTok Team",
    description=(
        "Continuous and dynamic tokenization via Causal Dilated 1D Convolutions "
        "accelerated by OpenAI Triton."
    ),
    long_description=open("README.md", encoding="utf-8").read()
    if __import__("os").path.exists("README.md")
    else "",
    long_description_content_type="text/markdown",
    url="https://github.com/fuzzytok/fuzzytok",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "triton>=2.1.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-benchmark>=4.0",
        ],
        "bench": [
            "matplotlib>=3.5",
            "rich>=12.0",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Environment :: GPU :: NVIDIA CUDA",
    ],
    keywords="tokenizer bpe triton cuda gpu nlp embeddings",
)
