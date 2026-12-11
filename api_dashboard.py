"""Optional Streamlit client for the versioned analysis API."""
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import streamlit as st

TERMINAL = {"succeeded", "failed", "cancelled", "timed_out"}
KEY = "fitvision_backend_job"


def client(base):
    parsed=urlsplit(base)
    if (parsed.scheme not in ("http","https") or not parsed.hostname or parsed.username is not None
            or parsed.path not in ("","/") or parsed.query or parsed.fragment):
        raise ValueError("FITVISION_API_URL must be an HTTP(S) service origin.")
    token=os.getenv("FITVISION_API_TOKEN")
    return httpx.Client(base_url=base,timeout=30,trust_env=False,
                        headers={"Authorization":f"Bearer {token}"} if token else None)


def fetch(connection, method, path, **kwargs):
    response=connection.request(method,path,**kwargs)
    if response.is_error:
        try:
            detail=response.json().get("detail")
        except ValueError:
            detail=None
        raise ValueError(detail if isinstance(detail,str) else f"API returned HTTP {response.status_code}.")
    return response


def model_labels(models, kind):
    return {m["id"]:f"{m['id']} ({m['status']})" for m in models if m["kind"]==kind and m["available"]}


def show_report(base, path, job):
    result_key=f"fitvision_backend_result:{job['id']}"
    if st.session_state.get("backend_result_key")!=result_key:
        st.session_state.pop("backend_payload",None)
        st.session_state["backend_result_key"]=result_key
    if "backend_payload" not in st.session_state:
        with client(base) as connection:
            st.session_state["backend_payload"]=fetch(connection,"GET",f"{path}/artifacts/report").content
    report=json.loads(st.session_state["backend_payload"])
    session=report["session"]
    processing=report["processing"]
    columns=st.columns(3)
    columns[0].metric("Repetitions",session["repetitions"])
    columns[1].metric("Frames processed",processing["frames"])
    columns[2].metric("Frame-loop FPS",f"{processing['processing_fps']:.1f}")
    if report["repetitions"]:
        st.dataframe(report["repetitions"],hide_index=True)
    with st.expander("Processing and queue timings"):
        st.json({**job["execution"],**report["telemetry"]})
    if report.get("movement_analysis"):
        from phase8_dashboard import render_phase8

        render_phase8(report["movement_analysis"])
    st.download_button("Structured analysis JSON",st.session_state["backend_payload"],"fitvision-report.json",
                       "application/json")
    if st.button("Load annotated video",key=f"video-{job['id']}"):
        with client(base) as connection:
            annotated=fetch(connection,"GET",f"{path}/artifacts/video").content
        st.video(annotated,format="video/mp4")
        st.download_button("Download annotated video",annotated,"fitvision-annotated.mp4","video/mp4")
    if st.button("Load CSV exports",key=f"csv-{job['id']}"):
        with client(base) as connection:
            for name in ("summary","repetitions","features","tracks","movement"):
                if name in job["artifacts"]:
                    payload=fetch(connection,"GET",f"{path}/artifacts/{name}").content
                    st.download_button(f"Download {name} CSV",payload,f"fitvision-{name}.csv","text/csv")


def render_backend(base, exercises, counters, extensions, upload_limit):
    try:
        with client(base) as connection:
            metadata=fetch(connection,"GET","/v1/models").json()
            limits=fetch(connection,"GET","/v1/config").json()
    except (ValueError,httpx.HTTPError) as error:
        st.error(f"Analysis API unavailable. {error}")
        return
    models=metadata["models"]
    poses=model_labels(models,"pose")
    recognition=model_labels(models,"recognition")
    equipment=model_labels(models,"equipment")
    job=st.session_state.get(KEY)
    busy=bool(job and job["state"] not in TERMINAL)
    with st.sidebar:
        st.header("Workout setup",anchor=False)
        upload=st.file_uploader("Recorded video",type=extensions,max_upload_size=upload_limit,key="backend_upload")
        exercise=st.selectbox("Exercise",list(exercises),format_func=exercises.__getitem__,key="backend_exercise")
        counter=st.selectbox("Repetition counter",list(counters),format_func=counters.__getitem__,key="backend_count")
        pose=st.selectbox("Pose model",[metadata["default_pose"],*sorted(set(poses)-{metadata["default_pose"]})],
                          format_func=lambda choice:poses.get(choice,choice+" (missing)"))
        recognition_choice=st.selectbox("Recognition model",["",*recognition],format_func=lambda row: recognition.get(row,"None"),
                                        disabled=exercise!="auto")
        detector=st.selectbox("Equipment model",["",*equipment],format_func=lambda row:equipment.get(row,"Off"))
        with st.expander("Optional movement and model settings"):
            experimental=st.checkbox("Allow experimental models")
            coaching=st.checkbox("Movement coaching",key="backend_coaching")
            details=st.checkbox("Movement tempo and consistency",key="backend_details")
            estimated=st.checkbox("Estimated 3D trajectories",key="backend_estimated")
            people=st.checkbox("Anonymous multi-person tracks",key="backend_people")
            interval=st.number_input("Detect every N frames",1,15,1,disabled=not detector,key="backend_interval")
        submit=st.button("Analyze video",type="primary",disabled=upload is None or pose not in poses or busy, width="stretch")
        if not poses:
            st.caption("Install the pinned pose checkpoint on the API host.")
        st.caption(f"API workers {limits['workers']} · queued jobs {limits['waiting']}")
    if submit:
        try:
            params={"extension":Path(upload.name).suffix.lstrip(".").lower(),"exercise":exercise,"counting":counter,
                    "pose_model":pose,"allow_experimental":experimental,"coaching":coaching,"movement_details":details,
                    "estimated_3d":estimated,"people":people,"detection_interval":int(interval)}
            if exercise=="auto" and recognition_choice:
                params["recognition_model"]=recognition_choice
            if detector:
                params["equipment_model"]=detector
            with client(base) as connection:
                job=fetch(connection,"POST","/v1/jobs",params=params,content=upload.getvalue(),
                          headers={"Content-Type":"application/octet-stream"}).json()
            st.session_state[KEY]=job
            busy=True
        except (ValueError,httpx.HTTPError) as error:
            st.error(f"Job submission failed. {error}")
    with st.expander("Model evaluation"):
        comparisons=[{"Model":m["id"],"Status":m["status"],"Evaluation":m["evaluation"]} for m in models]
        st.json(comparisons)

    @st.fragment(run_every=1 if busy else None)
    def watch():
        current=st.session_state.get(KEY)
        if current is None:
            st.info("Choose a recorded video to start a backend job.")
            return
        path=f"/v1/jobs/{current['id']}"
        try:
            with client(base) as connection:
                if current["state"] not in TERMINAL and st.button("Cancel job",key=f"cancel-{current['id']}"):
                    updated=fetch(connection,"DELETE",path).json()
                else:
                    updated=fetch(connection,"GET",path).json()
            st.session_state[KEY]=updated
            if busy and updated["state"] in TERMINAL:
                st.rerun()
            if updated["state"]=="succeeded":
                show_report(base,path,updated)
            elif updated["state"] in TERMINAL:
                reason=(updated["reason"] or updated["state"]).replace("_"," ")
                st.info(f"Job {updated['state'].replace('_',' ')} · {reason}")
            else:
                status=updated["progress"]
                fraction=min(status["frames"]/status["total"],1) if status["total"] else 0.
                st.progress(fraction,text=f"{updated['state'].capitalize()} · {status['frames']} frames")
        except (ValueError,httpx.HTTPError) as error:
            st.error(f"Job could not be retrieved. {error}")
            if st.button("Clear backend job",key="clear_backend_job"):
                st.session_state.pop(KEY,None)
                st.rerun()

    watch()
