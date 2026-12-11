import numpy as np
import pytest

from fitvision.segmentation import foreground_from_scores, mask_overlap, render_foreground


def test_selected_foreground_resizes_preserves_confidence_and_renders():
    scores = np.array([[0., 1.], [0., 1.]], dtype=np.float32)
    result = foreground_from_scores(scores, 4, 2)
    assert result.mask.shape == (2, 4)
    assert result.coverage == .5
    assert result.mean_foreground_confidence == pytest.approx(.875)
    image = np.full((2, 4, 3), 100, dtype=np.uint8)
    suppressed = render_foreground(image, result, "suppress")
    assert np.all(suppressed[:, :2] == 20) and np.all(suppressed[:, 2:] == 100)
    assert np.all(image == 100)


def test_segmentation_overlap_and_empty_convention():
    labels = np.array([[1, 1], [0, 0]])
    predictions = np.array([[0, 1], [1, 0]])
    result = mask_overlap(predictions, labels)
    assert result["iou"] == pytest.approx(1 / 3)
    assert result["dice"] == .5
    assert mask_overlap(labels * 0, predictions * 0)["iou"] is None
    with pytest.raises(ValueError, match="matching shape"):
        mask_overlap(labels, predictions[:, :1])
