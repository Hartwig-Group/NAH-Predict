"""Wrapper modules for DimeNet++ model to be used with PyTorch Lightning."""

import lightning as L
import torch
from torch_geometric.nn import pool
from torch_geometric.utils import to_dense_batch

from .dimenet import MLP, DimeNetPlusPlus


class GeoGNN(L.LightningModule):
    """LightningModule for Geometric Graph Neural Networks."""

    def __init__(
        self,
        learning_rate: float = 1e-3,
        scheduler_patience: int = 5,
        readout: str = "sum",
        mlp_input_dim: int = 256,
        mlp_output_dim: int = 1,
        mlp_dropout: float = 0.0,
        **kwargs,
    ) -> None:
        """Initializes the GeoGNN module with DimeNet++ and an MLP."""
        super().__init__()

        self.save_hyperparameters()

        self.learning_rate = learning_rate
        self.scheduler_patience = scheduler_patience

        # Initialize the DimeNet++ model
        self.gnn = DimeNetPlusPlus(
            hidden_channels=128,
            out_channels=mlp_input_dim,
            num_blocks=4,
            int_emb_size=64,
            basis_emb_size=8,
            out_emb_channels=256,
            num_spherical=7,
            num_radial=6,
            act="swish",
            return_embeddings=True,
            **kwargs,
        )

        # Set the readout method
        if readout == "sum":
            self.readout = "sum"
        if readout == "mean":
            self.readout = "mean"
        if readout == "max":
            self.readout = "max"

        # Initialize the MLP
        self.mlp = MLP(input_dim=mlp_input_dim, output_dim=mlp_output_dim, dropout=mlp_dropout)

        self.loss = torch.nn.MSELoss()

    def forward(self, data, mode: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of the model. Returns the loss and logits."""
        z, pos, y, batch, edge_index = (
            data.z,
            data.pos,
            data.y,
            data.batch,
            data.edge_index,
        )

        # Get graph embeddings
        P = self.gnn(z=z, pos=pos, edge_index=edge_index, batch=batch)
        P_dense, _ = to_dense_batch(P, batch, 0, 300)  # 300 is the max number of atoms

        if self.readout == "sum":
            graph_embeddings = pool.global_add_pool(P, batch)

        if self.readout == "mean":
            graph_embeddings = pool.global_mean_pool(P, batch)

        if self.readout == "max":
            graph_embeddings = pool.global_max_pool(P, batch)

        # Pass the graph embeddings through the MLP
        logits = self.mlp(graph_embeddings).squeeze()

        return logits, y

    def training_step(self, batch, batch_idx) -> torch.Tensor:
        """Training step. Returns the loss."""
        logits, y = self.forward(batch, mode="train")
        loss = self.loss(logits, y)
        self.log("train_loss", loss, batch_size=len(batch), sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx) -> None:
        """Validation step."""
        logits, y = self.forward(batch, mode="val")
        loss = self.loss(logits, y)
        self.log("val_loss", loss, prog_bar=True, batch_size=len(batch), sync_dist=True)

    def test_step(self, batch, batch_idx, dataloader_idx) -> torch.Tensor:
        """Test step. Returns the loss."""
        logits, y = self.forward(batch, mode="test")
        if logits.dim() == 0:
            logits = logits.unsqueeze(0)
        loss = self.loss(logits, y)
        self.log("test_loss", loss, batch_size=len(batch), sync_dist=True)
        return loss

    def predict_step(self, data, batch_idx, dataloader_idx=0) -> torch.Tensor:
        """Prediction step. Returns the logits."""
        logits, _ = self(data, mode="predict")
        return logits

    def configure_optimizers(self) -> dict:
        """Configures the optimizer for training."""
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate, amsgrad=True, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.75, patience=self.scheduler_patience
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler,
            "monitor": "val_loss",
        }
