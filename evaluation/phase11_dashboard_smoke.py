"""Submit a real local workout through the Streamlit API-mode controls."""
import argparse
import os
from pathlib import Path
from time import monotonic, sleep

from streamlit.testing.v1 import AppTest

from evaluation.phase11_benchmark import serve
from fitvision.equipment.sources import file_digest, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--pose",type=Path,default=Path("models/pose_landmarker_lite.task"))
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with serve(args.pose,1,"dashboard-api",args.output.parent) as (_,base,_):
        os.environ["FITVISION_API_URL"]=base
        source=Path(__file__).resolve().parents[1]/"streamlit_app.py"
        app=AppTest.from_file(source,default_timeout=60).run()
        app.file_uploader[0].set_value((args.video.name,args.video.read_bytes(),"video/x-msvideo")).run()
        next(widget for widget in app.button if widget.label=="Analyze video").click().run()
        until=monotonic()+60
        while not app.exception and not app.error and monotonic()<until:
            state=app.session_state["fitvision_backend_job"]["state"]
            if state=="succeeded":
                break
            sleep(.3)
            app.run()
        if app.exception or app.error:
            raise RuntimeError(f"Dashboard analysis failed: {app.exception} {app.error}")
        done=app.session_state["fitvision_backend_job"]
        assert done["state"]=="succeeded",done
        assert any(item.label=="Repetitions" and item.value=="4" for item in app.metric)
        assert any(item.label=="Structured analysis JSON" for item in app.get("download_button"))
        write_json(args.output,{"video_sha256":file_digest(args.video),"frames":done["progress"]["frames"],
                                "repetitions":4,"api_mode":True,"status":done["state"],
                                "checks":["real upload","report download","repetition summary"]})


if __name__=="__main__":
    main()
