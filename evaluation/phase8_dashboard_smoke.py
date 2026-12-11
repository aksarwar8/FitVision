"""Exercise the real local Streamlit upload and anonymous target selection."""

import argparse
from pathlib import Path

from streamlit.testing.v1 import AppTest

from fitvision.equipment.sources import file_digest, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(app_path, default_timeout=90).run()
    app.file_uploader[0].set_value((args.video.name, args.video.read_bytes(), "video/x-msvideo")).run()
    for label in ("Movement coaching", "Estimated 3D trajectories", "Anonymous multi-person tracks"):
        next(box for box in app.checkbox if box.label == label).check().run()
    app.button[0].click().run()
    if app.exception or app.error:
        raise RuntimeError(f"Dashboard analysis failed: {app.exception} {app.error}")
    report = app.session_state["analysis"].phase8
    if not report["estimated_3d"] or not report["people"] or not report["phases"]:
        raise ValueError("Expected observed Phase 8 report sections.")
    target_id = next(iter(report["people"]))
    target = next(box for box in app.selectbox if box.label == "Anonymous target for movement report")
    target.set_value(target_id).run()
    if (app.exception or app.error or not any(f"Person {target_id}" in item.value for item in app.caption)
            or not any(item.label == "Estimated 3D landmark" for item in app.selectbox)
            or not any(item.label == "Movement assessment JSON" for item in app.get("download_button"))):
        raise RuntimeError("The selected person's dashboard report was not rendered.")
    write_json(args.output, {
        "checks": "real upload, dashboard rendering, report download control, anonymous target selection",
        "video_sha256": file_digest(args.video), "reps": len(report["repetitions"]),
        "world_frames": len(report["estimated_3d"]), "tracks": len(report["people"]),
        "target_world_frames": len(report["people"][target_id]["movement"]["estimated_3d"]), "timing": report["timing"],
    })


if __name__ == "__main__":
    main()
