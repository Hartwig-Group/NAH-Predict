"""Module for loading in geometric GNN datasets."""

import itertools
import json
from pathlib import Path

import lightning as L
import numpy as np
import torch
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader

ATOMIC_NUMBERS: dict[str, int] = {
    "H": 1,
    "He": 2,
    "Li": 3,
    "Be": 4,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Ne": 10,
    "Na": 11,
    "Mg": 12,
    "Al": 13,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Ar": 18,
    "K": 19,
    "Ca": 20,
    "Sc": 21,
    "Ti": 22,
    "V": 23,
    "Cr": 24,
    "Mn": 25,
    "Fe": 26,
    "Co": 27,
    "Ni": 28,
    "Cu": 29,
    "Zn": 30,
    "Ga": 31,
    "Ge": 32,
    "As": 33,
    "Se": 34,
    "Br": 35,
    "Kr": 36,
    "Rb": 37,
    "Sr": 38,
    "Y": 39,
    "Zr": 40,
    "Nb": 41,
    "Mo": 42,
    "Tc": 43,
    "Ru": 44,
    "Rh": 45,
    "Pd": 46,
    "Ag": 47,
    "Cd": 48,
    "In": 49,
    "Sn": 50,
    "Sb": 51,
    "Te": 52,
    "I": 53,
    "Xe": 54,
    "Cs": 55,
    "Ba": 56,
    "La": 57,
    "Ce": 58,
    "Pr": 59,
    "Nd": 60,
    "Pm": 61,
    "Sm": 62,
    "Eu": 63,
    "Gd": 64,
    "Tb": 65,
    "Dy": 66,
    "Ho": 67,
    "Er": 68,
    "Tm": 69,
    "Yb": 70,
    "Lu": 71,
    "Hf": 72,
    "Ta": 73,
    "W": 74,
    "Re": 75,
    "Os": 76,
    "Ir": 77,
    "Pt": 78,
    "Au": 79,
    "Hg": 80,
    "Tl": 81,
    "Pb": 82,
    "Bi": 83,
    "Po": 84,
    "At": 85,
    "Rn": 86,
    "Fr": 87,
    "Ra": 88,
    "Ac": 89,
    "Th": 90,
    "Pa": 91,
    "U": 92,
    "Np": 93,
    "Pu": 94,
    "Am": 95,
    "Cm": 96,
    "Bk": 97,
    "Cf": 98,
    "Es": 99,
    "Fm": 100,
    "Md": 101,
    "No": 102,
    "Lr": 103,
}

class OMolDataset(Dataset):
    """Constructs the XYZ dataset."""

    def __init__(
        self,
        data_dict: dict[str, str],
        use_topo: bool = False,
        transform: None | torch.nn.Module = None,
    ) -> None:
        """Initializes the hypercat dataset.

        Args:
            data_dict (dict[str, str]): Dictionary containing the paths to the data files and labels.
            use_topo (bool, optional): Whether to use topology files. Defaults to False.
            transform (None | torch.nn.Module): Transformation to apply to the data. Defaults to None.
        """
        super().__init__(transform=transform)

        self.data = data_dict
        self.use_topo = use_topo

    @staticmethod
    def edge_index(topo_json) -> torch.Tensor:
        """Returns the edge index for the dataset."""
        try:
            with open(topo_json) as f:
                blist = json.load(f)["blist"]
        except Exception as e:
            print(f"Error occurred while reading {topo_json}: {e}")
            return torch.empty((2, 0), dtype=torch.long)

        blist = np.array(blist)
        blist = (blist[:, :-1] - 1).T

        return torch.tensor(blist, dtype=torch.long)

    def len(self) -> int:
        """Returns the length of the dataset."""
        return len(self.data["id"])

    def get(self, idx: int) -> Data:
        """Returns the sample at the given index.

        Args:
            idx (int): Index of the sample.

        Returns:
            Data: Sample data.
        """
        xyz = self.data["xyz"][idx]
        atom_list, xyz_coord = self.read_xyz(xyz)

        ddG = torch.tensor([self.data["ddG"][idx]])

        if self.use_topo:
            edge_index = self.edge_index(self.data["topo"][idx])
            return Data(x=atom_list, z=atom_list, pos=xyz_coord, edge_index=edge_index, y=ddG)
        else:
            return Data(x=atom_list, z=atom_list, pos=xyz_coord, edge_index=None, y=ddG)

    @staticmethod
    def read_xyz(xyz_file: Path | str | bytes) -> tuple[torch.Tensor, torch.Tensor]:
        """Reads an xyz file and returns the coordinates and atom list.

        Args:
            xyz_file (Path | str | bytes): Path to the xyz file.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Tuple containing the atom list and coordinates.
        """
        # Read in the xyz file
        with open(xyz_file) as f:
            xyz_temp = f.read().splitlines()

        # Converts the xyz file into a list of lists
        xyz = []
        for line in xyz_temp:
            xyz += [line.split()]

        # Converts the xyz file into a numpy array of floats
        xyz_coord = np.array(xyz[2:]).T[1:].T.astype("float32")

        # Converts the xyz file into a list of atoms
        atom_list = np.array(xyz[2:]).T[:1].T.tolist()
        atom_list = list(itertools.chain.from_iterable(atom_list))
        atom_list = np.array([int(ATOMIC_NUMBERS[x]) for x in atom_list])

        return torch.from_numpy(atom_list), torch.from_numpy(xyz_coord)

class GeoGNNDataset(Dataset):
    """Constructs the XYZ dataset."""

    def __init__(
        self,
        data_dict: dict[str, str],
        use_topo: bool = False,
        transform: None | torch.nn.Module = None,
    ) -> None:
        """Initializes the hypercat dataset.

        Args:
            data_dict (dict[str, str]): Dictionary containing the paths to the data files and labels.
            use_topo (bool, optional): Whether to use topology files. Defaults to False.
            transform (None | torch.nn.Module): Transformation to apply to the data. Defaults to None.
        """
        super().__init__(transform=transform)

        self.data = data_dict
        self.use_topo = use_topo

    @staticmethod
    def edge_index(topo_json) -> torch.Tensor:
        """Returns the edge index for the dataset."""
        try:
            with open(topo_json) as f:
                blist = json.load(f)["blist"]
        except Exception as e:
            print(f"Error occurred while reading {topo_json}: {e}")
            return torch.empty((2, 0), dtype=torch.long)

        blist = np.array(blist)
        blist = (blist[:, :-1] - 1).T

        return torch.tensor(blist, dtype=torch.long)

    def len(self) -> int:
        """Returns the length of the dataset."""
        return len(self.data["id"])

    def get(self, idx: int) -> Data:
        """Returns the sample at the given index.

        Args:
            idx (int): Index of the sample.

        Returns:
            Data: Sample data.
        """
        xyz = self.data["xyz"][idx]
        atom_list, xyz_coord = self.read_xyz(xyz)

        ddG = torch.tensor([self.data["ddG"][idx]])

        if self.use_topo:
            edge_index = self.edge_index(self.data["topo"][idx])
            return Data(x=atom_list, z=atom_list, pos=xyz_coord, edge_index=edge_index, y=ddG)
        else:
            return Data(x=atom_list, z=atom_list, pos=xyz_coord, edge_index=None, y=ddG)

    @staticmethod
    def read_xyz(xyz_file: Path | str | bytes) -> tuple[torch.Tensor, torch.Tensor]:
        """Reads an xyz file and returns the coordinates and atom list.

        Args:
            xyz_file (Path | str | bytes): Path to the xyz file.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Tuple containing the atom list and coordinates.
        """
        # Read in the xyz file
        with open(xyz_file) as f:
            xyz_temp = f.read().splitlines()

        # Converts the xyz file into a list of lists
        xyz = []
        for line in xyz_temp:
            xyz += [line.split()]

        # Converts the xyz file into a numpy array of floats
        xyz_coord = np.array(xyz[2:]).T[1:].T.astype("float32")

        # Converts the xyz file into a list of atoms
        atom_list = np.array(xyz[2:]).T[:1].T.tolist()
        atom_list = list(itertools.chain.from_iterable(atom_list))
        atom_list = np.array([int(ATOMIC_NUMBERS[x]) for x in atom_list])

        return torch.from_numpy(atom_list), torch.from_numpy(xyz_coord)


class GeoGNNDatamodule(L.LightningDataModule):
    """Data module to load in the hypercat dataset."""

    def __init__(
        self,
        split_json: Path,
        use_topo: bool = False,
        batch_size: int = 8,
        num_workers: int = 32,
        train_transform: None | list[torch.nn.Module] = None,
        val_transform: None | list[torch.nn.Module] = None,
        test_transform: None | list[torch.nn.Module] = None,
        no_test_aug: bool = False,
    ) -> None:
        """Initializes a HypercatDatamodule.

        Args:
            split_json (Path): Path to the JSON file containing the dataset splits.
            use_topo (bool, optional): Whether to use topology files. Defaults to False.
            batch_size (int, optional): Batch size for the dataloaders. Defaults to 32.
            num_workers (int, optional): Number of workers for the dataloaders. Defaults to 32.
            train_transform (None | list[torch.nn.Module], optional): Transformations for training data.
            val_transform (None | list[torch.nn.Module], optional): Transformations for validation data.
            test_transform (None | list[torch.nn.Module], optional): Transformations for test data.
            no_test_aug (bool, optional): Whether to disable test-time augmentation. Defaults to False.
        """
        super().__init__()
        self.save_hyperparameters()

        with open(split_json) as f:
            data = json.load(f)

        self.train_data = data["train"]
        self.val_data = data["validation"]
        self.test_data = data["test"]

        if no_test_aug:
            import pandas as pd

            df = pd.DataFrame(self.test_data)
            self.test_data = df[df["conformer_id"] == 1].to_dict(orient="list")

        self.use_topo = use_topo
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_transform = train_transform
        self.val_transform = val_transform
        self.test_transform = test_transform

    def setup(self, stage: None | str = None) -> None:
        """Prepares the data for training, validation, and testing."""
        self.train_dataset = GeoGNNDataset(
            data_dict=self.train_data,
            use_topo=self.use_topo,
            transform=self.train_transform,
        )
        self.validation_dataset = GeoGNNDataset(
            data_dict=self.val_data,
            use_topo=self.use_topo,
            transform=self.val_transform,
        )
        self.test_dataset = GeoGNNDataset(
            data_dict=self.test_data,
            use_topo=self.use_topo,
            transform=self.test_transform,
        )

    def train_dataloader(self) -> DataLoader:
        """Returns the training dataloader."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            persistent_workers=True,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        """Returns the validation dataloader."""
        return DataLoader(
            self.validation_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=True,
            pin_memory=True,
        )

    def test_dataloader(self) -> tuple[DataLoader, DataLoader, DataLoader]:
        """Returns the train, validation, and test dataloader."""
        return (
            DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            ),
            DataLoader(
                self.validation_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            ),
            DataLoader(
                self.test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            ),
        )

    def predict_dataloader(self) -> DataLoader:
        """Returns the test dataloader."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )


