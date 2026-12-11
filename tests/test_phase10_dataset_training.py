"""Contracts for independent data, causal windows, promotion locks and benchmarks."""
from pathlib import Path
import json

import numpy as np
import pytest
import torch

from evaluation.phase10_masks import boundary_f1
from evaluation.phase10_tracking import reference_coverage
from fitvision.dataset_training.contracts import dataset_version, freeze_policy, verify_lock, verify_window_roles
from fitvision.dataset_training.models import TemporalCNN, network
from fitvision.dataset_training.phase_models import fit_phases
from fitvision.dataset_training.phases import boundary_report, causal_windows, phase_targets, readiness
from fitvision.equipment import Box, Detection
from fitvision.equipment.sources import file_digest
from fitvision.recognition.sequence import FEATURE_COUNT


def record(name, role, source, subject, media):
    return dict(item_id=name, role=role, source_group=source, subject_group=subject, media_sha256=media*64,
                annotation_sha256="a"*64, status="reviewed", rights="CC BY 4.0", provenance="https://example.org")


def test_manifest_order_and_leakage():
    a=record("first","train","s1","q1","a")
    b=record("second","test","s2","q2","b")
    assert dataset_version([a,b])==dataset_version([b,a])
    for key in ("source_group","subject_group","media_sha256"):
        with pytest.raises(ValueError,match="leakage"):
            dataset_version([a,{**b,key:a[key]}])
    with pytest.raises(ValueError,match="Draft"):
        dataset_version([{**a,"status":"pseudo-label"}])


def test_freeze_requires_original_model_and_policy(tmp_path):
    lock,weights,policy=(tmp_path/x for x in ("lock.json","weights","policy"))
    weights.write_bytes(b"learned")
    policy.write_bytes(b"registered")
    dataset={"test_manifest":"known"}
    freeze_policy(lock,dataset=dataset,policy=policy,selection={"threshold":.4},
                  artifacts={str(weights):file_digest(weights)})
    assert verify_lock(lock,dataset,policy)["selection"]["threshold"]==.4
    weights.write_bytes(b"retrained")
    with pytest.raises(ValueError,match="Frozen input"):
        verify_lock(lock,dataset,policy)


def test_grouped_windows_require_disjoint_people():
    with pytest.raises(ValueError,match="subject"):
        verify_window_roles({"train":{"subject":["same"],"source":["clip-1"]},
                             "test":{"subject":["same"],"source":["clip-2"]}})


def test_temporal_masks_preserve_missing_annotations():
    np.testing.assert_array_equal(phase_targets([0,10,20,30],[(0,10,"rest"),(20,30,"unknown")]),[4,-1,5,-1])
    data=np.arange(10).reshape(5,2)
    values,_,endpoints=causal_windows(data,[0,10,20,30,40],[(20,41,"eccentric")],3)
    np.testing.assert_array_equal(values[0],data[:3])
    np.testing.assert_array_equal(endpoints,[2,3,4])
    with pytest.raises(ValueError,match="ordered"):
        phase_targets([0,10],[(0,12,"rest"),(10,20,"pause")])


def test_phase_readiness_and_directed_boundaries():
    a=dict(role="test",source_group="scene",subject_group="participant",phases=[(0,10,"rest")],
           stop_ms=20,review_status="draft")
    review=readiness([a],{"test":1})
    assert review["readiness_by_role"]["test"]["rest"]["reviewed_ms"]==0
    assert not review["ready_to_train_and_compare"]
    observed=boundary_report([0,100,200,300],[0,1,1,1],[0,0,1,1])
    assert observed["signed_delay_ms"]==100
    assert observed["boundary_recall"]==1


def test_temporal_models_accept_missing_skeleton_and_causal_tcn():
    torch.manual_seed(1)
    x=torch.zeros(2,20,FEATURE_COUNT*2)
    for arm in ("gru","tcn","transformer","skeleton-graph"):
        forward=network(arm,x.shape[-1],8,4)(x)
        assert forward.shape==(2,4)
        assert torch.isfinite(forward).all()
    dense=TemporalCNN(4,8,6,dense=True)
    temporal=torch.randn(1,20,4)
    perturbed=temporal.clone()
    perturbed[:,10:]+=100
    torch.testing.assert_close(dense(temporal)[:,:10],dense(perturbed)[:,:10])


def test_phase_head_requires_reviewed_support_for_each_class():
    data=np.zeros((8,4,3))
    with pytest.raises(ValueError,match="every phase"):
        fit_phases((data,np.zeros(8,dtype=int)),(data,np.zeros(8,dtype=int)),epochs=1)


def test_metric_helpers_count_matching_and_boundaries():
    box=Box(1,1,10,10)
    rows=[(0,[(7,0,box)],(Detection(box,0,1.),)),(100,[(7,0,box)],())]
    assert reference_coverage(rows)["coverage"]==.5
    mask=np.zeros((20,20),bool)
    mask[3:17,3:17]=True
    assert boundary_f1(mask,mask,2)==1.


def test_kaggle_notebook_code_compiles():
    notebook=Path("notebooks/fitvision_phase10_equipment_kaggle.ipynb")
    for cell in json.loads(notebook.read_text(encoding="utf8"))["cells"]:
        if cell["cell_type"]=="code":
            compile("".join(cell["source"]),notebook.name,"exec")
