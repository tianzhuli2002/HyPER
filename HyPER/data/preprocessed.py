"""HyPER on-disk dataset backed by contiguous graph tensors."""
from copy import deepcopy
from typing import Optional

from torch_geometric.data import Dataset

from .cache import GraphCache


class HyPEROnDiskDataset(Dataset):
    def __init__(
        self,
        root: str,
        name: str,
        training: bool = True,
        force_reload: bool = False,
        batch_size: int = 128,
        num_workers: int = 0,
        config: Optional[dict] = None,
        preprocess_chunk_size: Optional[int] = None,
    ) -> None:
        self.root = root
        self.name = name
        self.force_reload = force_reload
        self.batch_size = batch_size
        self.num_workers = num_workers
        self._train_mode = training
        self.config = deepcopy(config) if config is not None else None
        self.preprocess_chunk_size = preprocess_chunk_size
        self.db = GraphCache(
            root=root,
            name=name,
            config=self.config,
            chunk_size=preprocess_chunk_size,
            force_reload=force_reload,
        )
        for key, value in vars(self.db.master).items():
            setattr(self, key, value)
        super().__init__(root, transform=None, pre_transform=None, pre_filter=None)

    def __len__(self):
        return len(self.db)

    def __getitem__(self, index):
        return self.db.get(int(index))

    def __getitems__(self, indices):
        return self.db.batch(indices)
