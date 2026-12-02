import pytest
import torch

from nops.data.datasets.burgers import BurgersDataset
from nops.data.datasets.heat import HeatDataset
from nops.data.datasets.navier_stokes import NavierStokesDataset
from nops.data.datasets.wave import WaveDataset


@pytest.mark.parametrize('cls,data', [
    (BurgersDataset, {'ic': torch.zeros(1, 2), 'solution': torch.tensor([[[10., 20.], [30., 40.]]])}),
    (HeatDataset, {'ic': torch.zeros(1, 2), 'solution': torch.tensor([[[10., 20.], [30., 40.]]])}),
    (NavierStokesDataset, {'ic': torch.zeros(1, 2, 2), 'vorticity': torch.arange(8.).reshape(1, 2, 2, 2)}),
    (WaveDataset, {'ic_displacement': torch.zeros(1, 2), 'ic_velocity': torch.ones(1, 2), 'solution': torch.tensor([[[10., 20.], [30., 40.]]])}),
])
def test_snapshot_roundtrip_memory_and_disk(cls, data, tmp_path):
    dataset = cls(data=data, snapshot_idx=0)
    path = tmp_path / 'dataset.pt'
    dataset.save(path)
    for restored in (cls.load(path), cls(mode='disk', path=path)):
        assert restored.snapshot_idx == 0
        for actual, expected in zip(restored[0], dataset[0]):
            torch.testing.assert_close(actual, expected)
    assert cls(mode='disk', path=path, snapshot_idx=-1).snapshot_idx == -1


def test_old_payload_defaults_to_last_snapshot(tmp_path):
    path = tmp_path / 'old.pt'
    torch.save({'data': {'ic': torch.zeros(1, 2), 'solution': torch.zeros(1, 2, 2)}}, path)
    assert HeatDataset.load(path).snapshot_idx == -1
    assert HeatDataset(mode='disk', path=path).snapshot_idx == -1
