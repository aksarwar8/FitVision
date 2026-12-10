import csv
import json

import pytest

from fitvision.feature_io import feature_writer, read_angle_rows
from fitvision.features import FeatureExtractor
from fitvision.plot import plot_angles
from fitvision.pose import Landmark


@pytest.mark.parametrize("extension", ["csv", "json"])
def test_feature_export_and_plot(tmp_path, extension):
    source = tmp_path / f"features.{extension}"
    output = tmp_path / "angles.png"
    extractor = FeatureExtractor()
    landmarks = (Landmark(11, 0.8, 0.5, 0, 1), Landmark(13, 0.5, 0.5, 0, 1),
                 Landmark(15, 0.5, 0.8, 0, 1))
    with feature_writer(source) as write:
        write(extractor.extract(0, 0, landmarks, 200, 100))
        write(extractor.extract(1, 60, (), 200, 100))
    row, missing = read_angle_rows(source)
    assert float(row["left_elbow_raw_deg"]) == 90
    assert row["left_elbow_velocity_deg_s"] in (None, "")
    assert int(missing["timestamp_ms"]) == 60
    assert missing["left_elbow_raw_deg"] in (None, "")
    if extension == "json":
        assert json.loads(source.read_text())[0]["landmark_valid"][15] is True
    else:
        with source.open(newline="") as stream:
            assert next(csv.DictReader(stream))["landmark_15_valid"] == "True"
    with pytest.raises(FileExistsError):
        with feature_writer(source):
            pytest.fail("An existing export must be preserved.")
    plot_angles(source, output, ["elbow", "knee"])
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_json_is_finalized_when_processing_raises(tmp_path):
    source = tmp_path / "partial.json"
    frame = FeatureExtractor().extract(0, 0, (), 100, 100)
    with pytest.raises(RuntimeError, match="stream failure"):
        with feature_writer(source) as write_frame:
            write_frame(frame)
            raise RuntimeError("stream failure")
    assert json.loads(source.read_text())[0]["frame_index"] == 0
