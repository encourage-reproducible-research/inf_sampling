import re
from setuptools import setup, find_packages

_deps = [
    "numpy>=2.1.0",
    "pandas>=2.1.0",
    "ontolearn>=0.10.0" 
]

deps = {b: a for a, b in (re.findall(r"^(([^!=<>~ ]+)(?:[!=<>~ ].*)?$)", x)[0] for x in _deps)}

def deps_list(*pkgs):
    return [deps[pkg] for pkg in pkgs]

extras = dict()
extras["min"] = deps_list(
    "numpy",
    "pandas",
    "ontolearn"
)

install_requires = extras["min"]

setup(
    name="informativity_sampling",
    description="A package for data-efficient concept learning via semantic informativeness",
    version="0.1.0",
    packages=find_packages(),
    install_requires=list(install_requires),
    author="Author",
    author_email="email@email.com",
    classifiers=[
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11"
    ],
    python_requires=">=3.10",
)