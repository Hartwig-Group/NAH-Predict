<h1 align="center">Predicting Enantioselectivity of Ruthenium-Catalyzed Ketone Hydrogenation with 3D Structure-Based Deep Learning</h1>

<p align="center">
  <img src="img/toc.png" alt="toc" width="70%">
</p>


## Overview

This repository contains the code and data associated with the paper _**"Predicting Enantioselectivity of Ruthenium-Catalyzed Ketone Hydrogenation with 3D Structure-Based Deep Learning"**_.

[DOI: 10.1021/jacs.6c07313](https://doi.org/10.1021/jacs.6c07313)

## Repository Structure

*   **`data/`**: Contains the datasets and XYZ files of the transition states used for training and evaluation.
    - **`structures/`**: XYZ files of the transition state representations for each reaction. 
    - **`NAH-Dataset.tsv`**: A tab-separated values file containing the dataset used in the paper, after filtering, duplicate removal, and processing. 
    - **`NAH-Descriptors.tsv`**: A tab-separated values file containing the computed descriptors for each reaction used in the paper.
    - **`NAH-Experimental.tsv`**: A tab-separated values file containing all of the reaction data collected the HTE campaign, including reactions that were filtered out of the final dataset.
    - **`NAH-Literature.tsv`**: A tab-separated values file containing all of the reaction data collected from the literature, including reactions that were filtered out of the final dataset.
*  **`modeling/`**: Contains the code for training and evaluating the machine learning models.
*   **`pyproject.toml`**: Project metadata and dependencies, managed by `uv`.
*   **`uv.lock`**: A lockfile that ensures reproducible installation of dependencies.

## Installation

This repository uses [uv](https://github.com/astral-sh/uv) for dependency management.

First, install `uv`. Then, clone the repository and create the virtual environment by running the following commands:

```bash
git clone git@github.com:Hartwig-Group/NAH-Predict.git
cd NAH-Predict
uv sync
```

To run scripts or notebooks, use the `uv run` command, which executes commands within the managed virtual environment.

**Run a Python script:**
```bash
uv run python my_script.py
```

**Run Jupyter Lab:**
For guidance on integrating `uv` with IDEs or other tools, refer to the official [integration guide](https://docs.astral.sh/uv/guides/integration/). To launch Jupyter Lab, you can run:

```bash
uv run --with jupyter jupyter lab
```

## Citation

If you use the code or data from this repository in your work, please cite our paper:

```bibtex
@article{Hadler2026,
  title   = {Predicting Enantioselectivity of Ruthenium-Catalyzed Ketone Hydrogenation with 3D Structure-Based Deep Learning},
  author  = {Hadler, Nicholas and Ramirez, Evelyn and Avaylon, Matthew and Elkin, Masha and Rinehart, N. Ian and Mahoney, Michael W. and Weber, Gunther H. and Hoche, Joscha and Brandenburg, Jan Gerit and Perciano, Talita and Hartwig, John F.},
  journal = {Journal of the American Chemical Society},
  year    = {2026},
  doi     = {10.1021/jacs.6c07313},
}
```
