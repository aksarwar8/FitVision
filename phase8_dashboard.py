"""Streamlit views for the optional movement-analysis report."""

from io import BytesIO
import json
import wave

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


def _interval_chart(rows, title, key):
    if not rows:
        return
    table = pd.DataFrame(rows)
    table["start_s"], table["end_s"] = table["start_ms"] / 1000, table["end_ms"] / 1000
    chart = alt.Chart(table).mark_bar().encode(
        x=alt.X("start_s:Q", title="Video time (s)"), x2="end_s:Q",
        color=alt.Color("label:N", title=title),
        tooltip=["label:N", "start_s:Q", "end_s:Q", alt.Tooltip("confidence:Q", format=".2f")],
    ).properties(height=35)
    st.altair_chart(chart, width="stretch", key=key)


def _feedback_audio(findings):
    rate = 8000
    times = np.arange(round(.13 * rate)) / rate
    tone = np.asarray(np.sin(2 * np.pi * 640 * times) * np.hanning(len(times)) * 4500, dtype="<i2")
    pcm = np.zeros(round(findings[-1]["end_ms"] / 1000 * rate) + len(tone), dtype="<i2")
    for row in findings:
        start = round(row["end_ms"] / 1000 * rate)
        pcm[start:start + len(tone)] = tone
    stream = BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", ""))
        wav.writeframes(pcm.tobytes())
    return stream.getvalue()


def _world_trajectory(rows, key):
    if not rows:
        return
    landmarks = {"15": "Left wrist", "16": "Right wrist", "25": "Left knee", "26": "Right knee",
                 "27": "Left ankle", "28": "Right ankle"}
    selected = st.selectbox("Estimated 3D landmark", landmarks, format_func=landmarks.__getitem__,
                            key=f"{key}-world-index")
    series = [{"time_s": row["timestamp_ms"] / 1000, **dict(zip(("Lateral", "Vertical", "Depth"),
               row["points"].get(selected, (None, None, None))))} for row in rows[::max(1, (len(rows) + 799) // 800)]]
    tidy = pd.DataFrame(series).melt("time_s", var_name="Axis", value_name="Position")
    st.altair_chart(alt.Chart(tidy).mark_line(invalid="break-paths-show-domains").encode(
        x=alt.X("time_s:Q", title="Video time (s)"), y=alt.Y("Position:Q", title="Torso lengths"),
        color="Axis:N", tooltip=["time_s:Q", "Axis:N", "Position:Q"],
    ).properties(height=190), width="stretch", key=f"{key}-world-plot")
    st.caption("Estimated body-relative coordinates. Depth and scale depend on the monocular model.")


def render_phase8(report):
    if not report:
        return
    st.subheader("Experimental movement analysis", anchor=False)
    st.caption("Movement observations and measurement coverage are shown for review. Estimates depend on camera view.")
    selected = report
    people = report.get("people", {})
    if people:
        target = st.selectbox("Anonymous target for movement report", ["Primary pose", *people],
                              format_func=lambda value: value if value == "Primary pose" else f"Person {value}")
        if target in people:
            person = people[target]
            selected = person["movement"]
            st.caption(f"Person {target} · {person['observed_frames']} observed frames · "
                       f"{person['repetitions']} completed repetitions with fixed counting")
    _interval_chart(selected.get("exercise_timeline"), "Exercise", "phase8-exercises")
    _interval_chart(selected.get("phases"), "Movement phase", "phase8-phases")
    _interval_chart(selected.get("viewpoint"), "Viewpoint", "phase8-viewpoint")
    rows = selected.get("repetitions", [])
    if rows:
        table = [{**{k: row[k] for k in ("repetition", "exercise", "status", "viewpoint", "score",
                                        "range_deg", "duration_ms", "measurement_coverage")},
                  **{k: v for k, v in row["score_components"].items() if k != "measurement_coverage"}}
                 for row in rows]
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    if trends := selected.get("fatigue_related_movement_indicators"):
        st.caption("Repeated movement changes within the same estimated view and measurement side.")
        st.dataframe(pd.DataFrame(trends), hide_index=True, width="stretch")
    elif consistency := selected.get("repetition_consistency"):
        st.dataframe(pd.DataFrame(consistency), hide_index=True, width="stretch")
    findings = selected.get("findings", []) + [finding for row in rows for finding in row["findings"]
                                              if finding not in selected.get("findings", [])]
    if findings:
        st.dataframe(pd.DataFrame(findings).drop(columns="measurements"), hide_index=True, width="stretch")
    else:
        st.caption("No movement finding passed the configured observation gates.")
    if feedback := selected.get("feedback"):
        if report.get("feedback_audio"):
            st.audio(_feedback_audio(feedback), format="audio/wav")
        st.dataframe(pd.DataFrame(feedback)[["end_ms", "confidence", "severity", "explanation"]],
                     hide_index=True, width="stretch")
    _world_trajectory(selected.get("estimated_3d"), "phase8")
    st.download_button("Movement assessment JSON", json.dumps(selected, indent=2, allow_nan=False),
                       "fitvision-movement-assessment.json", "application/json", on_click="ignore")
