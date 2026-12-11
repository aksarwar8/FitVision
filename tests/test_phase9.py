from dataclasses import replace

import numpy as np
import pytest

from fitvision.equipment import Box, Detection
from fitvision.pose import Landmark, PoseResult
from fitvision.research.corruptions import Corruption, conditions
from fitvision.research.detection import nms, tiled_detect, transform_box
from fitvision.research.landmarks import AdaptiveCrop, LandmarkFilter, Region, offline_landmarks
from fitvision.research.recognition import channels
from fitvision.research.statistics import paired_bootstrap, pareto, selective_curve
from fitvision.research.temporal import adaptive_phases, calibrated, hmm, phase_hmm, segment_probabilities, template_dtw
from fitvision.research.viewpoints import ViewSmoother, classify, evidence
from fitvision.video import VideoFrame


def p(x=.4,confidence=.95):
    return PoseResult((Landmark(11,x,.4,.1,confidence),),1)


@pytest.mark.parametrize("mode",["one-euro","kalman","fusion","confidence"])
def test_causal_filters_preserve_order_and_gaps(mode):
    filter=LandmarkFilter(mode)
    assert filter.update(0,p(.2)).landmarks[0].x==.2
    assert not filter.update(50,p(.7,.1)).landmarks
    assert filter.update(300,p(.6)).landmarks[0].x==.6
    with pytest.raises(ValueError,match="timestamps"):
        filter.update(300,p())


def test_offline_interpolation_is_bounded_and_confidence_is_discounted():
    result=offline_landmarks([0,50,100,250,370],[p(.2),PoseResult((),0),p(.6),PoseResult((),0),p(.8)],
                             interpolate=True)
    assert result[1].landmarks[0].x==pytest.approx(.4)
    assert result[1].landmarks[0].visibility<.95
    assert not result[3].landmarks


def test_savgol_preserves_quadratic_on_irregular_samples():
    stamps=[0,28,74,122,170,205,250]
    expected=[.30+t*t/300000 for t in stamps]
    result=offline_landmarks(stamps,[p(x) for x in expected],savgol=True)
    assert [r.landmarks[0].x for r in result]==pytest.approx(expected)


def test_crop_coordinate_transform_and_full_frame_recovery():
    result=Region(100,50,300,250).remap(p(),400,400)
    assert result.landmarks[0].x==pytest.approx(.45)
    assert result.landmarks[0].y==pytest.approx(.325)
    calls=[]
    def image_pose(frame):
        calls.append(frame.bgr.shape[:2])
        return PoseResult((),5)
    adapter=AdaptiveCrop(image_pose)
    adapter.region=Region(50,50,280,280)
    adapter._shape=(400,400)
    adapter.estimate(VideoFrame(1,10,np.zeros((400,400,3),np.uint8)))
    assert calls==[(230,230),(400,400)] and adapter.fallbacks==1


def test_corruptions_are_deterministic_and_keep_spatial_metadata():
    image=np.arange(96*128*3,dtype=np.uint8).reshape(96,128,3)
    for variant in conditions():
        a,matrix=variant.apply(image)
        b,second=variant.apply(image)
        assert a.shape==image.shape and np.array_equal(a,b) and np.array_equal(matrix,second)
        assert transform_box(Box(30,19,52,63),matrix,128,96) is not None


def test_tiling_offsets_and_class_specific_suppression():
    options=(Detection(Box(0,0,12,12),0,.8),Detection(Box(0,0,12,12),1,.6))
    assert len(nms(options+options,.4))==2
    found=tiled_detect(np.zeros((100,100,3),np.uint8),lambda image:options,retain_full=False)
    assert len(found)==8
    assert any(x.box.x1==35 and x.box.y1==35 for x in found)


def test_source_bootstrap_resamples_whole_groups():
    values=np.array([1.,1.,3.,3.])
    seen=[]
    def statistic(indices):
        seen.append(indices)
        return values[indices].mean()
    result=paired_bootstrap(["a","a","b","b"],statistic,draws=40)
    assert result["estimate"]==2 and result["groups"]==2
    assert all(np.count_nonzero(values[i]==1)%2==0 for i in seen)
    assert paired_bootstrap(["a","a"],statistic,draws=5)["percentile_95"] is None
    assert pareto([{"a":1,"ms":7},{"a":2,"ms":7}],accuracy="a",latency="ms")==[{"a":2,"ms":7}]


def test_selective_curve_separates_abstention_and_accuracy():
    row=selective_curve(["front","side","side"],["front","side","unknown"],[.9,.4,0],[.8])[0]
    assert row["coverage"]==pytest.approx(1/3)
    assert row["selective_accuracy"]==1.


def test_forward_hmm_is_prefix_causal():
    samples=np.log(np.array([[.90,.10],[.40,.60],[.15,.85],[.01,.99]]))
    transition=np.array([[.8,.2],[.2,.8]])
    assert np.array_equal(hmm(samples[:2],transition,offline=False),hmm(samples,transition,offline=False)[:2])
    assert len(hmm(samples,transition,offline=True,min_dwell=2))==4
    with pytest.raises(ValueError):
        hmm(samples,np.ones((2,2)),offline=False)


def test_phase_abstention_and_template_outputs():
    angle=[150,145,None,75,73,95,145]
    speed=[-38,-55,None,0,0,55,45]
    times=list(range(0,350,50))
    assert adaptive_phases("squat",angle,speed,times)[:3]==["eccentric","eccentric","unknown"]
    for predicted in (phase_hmm("squat",angle,speed,offline=True),template_dtw("squat",angle,speed)):
        assert len(predicted)==len(angle) and predicted[2]=="unknown"


def test_segment_rejection_and_temperature():
    probabilities=np.array([[.4,.3,.2,.1],[.05,.05,.05,.85],[.05,.05,.05,.85]])
    assert np.allclose(calibrated(probabilities,1.).sum(axis=1),1)
    assert segment_probabilities(probabilities,[False,False,True])==["unknown","unknown","rest"]


def test_view_world_geometry_and_missing():
    world=(Landmark(11,.1,0,0,.9),Landmark(12,.12,0,.3,.9))
    assert classify(*evidence(PoseResult((),1,world),640,480,world=True))[0]=="side"
    assert classify(*evidence(PoseResult((),1),640,480))[0]=="unknown"
    sm=ViewSmoother()
    assert sm.update(0,60,.9)[0]=="oblique"
    assert sm.update(30,None,0)[0]=="unknown"


def test_recognition_orientation_handles_partial_geometry_without_fabrication():
    x=np.full((1,3,44),np.nan,dtype=np.float32)
    x[0,:,20:24]=[-.3,-1.,.3,-1.]
    x[0,1,20:24]=np.nan
    aligned=channels(x,"orientation")
    assert np.isfinite(aligned[0,0,20:24]).all() and np.isnan(aligned[0,1,20:]).all()
    expanded=channels(x,"expanded")
    assert expanded.shape[-1]==57
