import pytest
import torch

from utils import MultiModel


@pytest.mark.parametrize('head', ['conv1', 'conv3relu'])
def test_forward_shapes(head):
    # 96^3 is the smallest crop (divisible by 32) the montage EfficientNet accepts with InstanceNorm: it downsamples
    # by 64 and a 1-voxel map has no instance statistics (see test_small_crop_fails_with_instance_norm).
    torch.manual_seed(0)
    m = MultiModel(1, 2, 1, 96, 96, 96, feature_size=12, head=head, montage_norm='instance').eval()
    x = torch.rand(1, 1, 96, 96, 96)
    v = torch.tensor([[[0.0], [1.0]]])
    with torch.no_grad():
        out, cls = m(x, v)
    assert out.shape == (1, 1, 96, 96, 96) and cls.shape == (1, 2)
    if head == 'conv3relu':
        assert out.min() >= 0


def test_predict_broadcasts_batch1_vector():
    """Sliding-window inference passes several windows with the vector of one sample."""
    torch.manual_seed(0)
    m = MultiModel(1, 2, 1, 64, 64, 64, feature_size=12, head='conv3relu', montage_norm='instance').eval()
    x = torch.rand(3, 1, 64, 64, 64)
    v = torch.tensor([[[0.0], [1.0]]])
    with torch.no_grad():
        a = m.predict(x, v)
        b = m.predict(x, v.expand(3, -1, -1))
    assert torch.allclose(a, b)


def test_small_crop_fails_with_instance_norm():
    m = MultiModel(1, 2, 1, 64, 64, 64, feature_size=12, montage_norm='instance').eval()
    with torch.no_grad(), pytest.raises(ValueError):
        m(torch.rand(1, 1, 64, 64, 64), torch.tensor([[[1.0], [0.0]]]))
