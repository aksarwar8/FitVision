"""Separate causal and offline phase and workout decoders."""

from collections import deque

import numpy as np
from scipy.special import logsumexp

from fitvision.exercises import PROFILES
from fitvision.movement_phases import PHASES
from fitvision.recognition.sequence import CLASSES


def hmm(log_emission, transition, *, offline: bool, min_dwell=1):
    """Forward filtering or Viterbi, with optional minimum-state dwell."""
    obs, tr = np.asarray(log_emission, float), np.asarray(transition, float)
    if (obs.ndim != 2 or not len(obs) or tr.shape != (obs.shape[1], obs.shape[1])
            or min_dwell < 1 or not np.isfinite(obs).all() or np.any(tr < 0)
            or not np.allclose(tr.sum(axis=1), 1)):
        raise ValueError("Invalid HMM configuration.")
    states = obs.shape[1]
    if min_dwell > 1:
        expanded = np.zeros((states * min_dwell, states * min_dwell))
        for s in range(states):
            start = s * min_dwell
            for j in range(start, start + min_dwell - 1):
                expanded[j, j+1] = 1.
            for t in range(states):
                end = t * min_dwell
                expanded[start + min_dwell-1, end + (min_dwell-1 if s == t else 0)] = tr[s, t]
        tr, obs = expanded, np.repeat(obs, min_dwell, axis=1)
    logs = np.full_like(tr, -np.inf)
    np.log(tr, out=logs, where=tr > 0)
    prior = np.full(len(tr), -np.inf)
    prior[::min_dwell] = -np.log(states)
    score = prior + obs[0]
    history, past = [int(score.argmax())], []
    for row in obs[1:]:
        edges = score[:, None] + logs
        if offline:
            best = edges.argmax(axis=0)
            score = edges[best, np.arange(len(tr))] + row
            past.append(best)
        else:
            score = logsumexp(edges, axis=0) + row
        score -= score.max()
        history.append(int(score.argmax()))
    if offline:
        for j in range(len(past)-1, -1, -1):
            history[j] = int(past[j][history[j+1]])
    return np.asarray(history) // min_dwell


def _phase_data(exercise, angles, speeds):
    profile = PROFILES[exercise]
    rest_angle = profile.flexion_deg if profile.starts_at == "flexed" else profile.extension_deg
    signed = np.asarray(speeds, float) * (-1 if exercise == "bicep-curl" else 1)
    angles = np.asarray(angles, float)
    valid = np.isfinite(signed) & np.isfinite(angles)
    return signed, abs(angles - rest_angle), valid


def adaptive_phases(exercise, angles, speeds, times, *, hysteresis=False):
    """Noise scale from a trailing window and an exercise-specific rest endpoint."""
    signed, distance, valid = _phase_data(exercise, angles, speeds)
    recent, result = deque(), []
    previous, idle_since, last_time = "unknown", None, None
    for time, speed, away, present in zip(times, signed, distance, valid, strict=True):
        if last_time is not None and time - last_time > 230:
            recent.clear()
            previous, idle_since = "unknown", None
        last_time = time
        while recent and time - recent[0][0] > 2500:
            recent.popleft()
        if not present:
            previous, idle_since = "unknown", None
            result.append(previous)
            continue
        lower = np.percentile([v for _, v in recent], 25) if len(recent) >= 5 else 12.
        threshold = float(np.clip(.75 * lower + 8, 10, 30))
        direction = "concentric" if speed > 0 else "eccentric"
        limit = .65 * threshold if hysteresis and previous == direction else threshold
        if abs(speed) >= limit:
            label = direction
            idle_since = None
        else:
            idle_since = time if idle_since is None else idle_since
            label = "rest" if away <= 20 and time-idle_since >= 240 else "pause"
        result.append(label)
        previous = label
        recent.append((time, abs(speed)))
    return result


def phase_hmm(exercise, angles, speeds, *, offline):
    signed, distance, valid = _phase_data(exercise, angles, speeds)
    velocity = np.clip(np.nan_to_num(signed), -140, 140)
    away = np.nan_to_num(distance, nan=45.)
    emission = np.column_stack((
        -((velocity + 48)/37)**2/2, -((velocity - 48)/37)**2/2,
        -((abs(velocity) - 14)/12)**2/2 - .7,
        -(velocity/13)**2/2 - (np.maximum(0, 22-away)/17)**2/2 - .2,
        -(velocity/10)**2/2 - (away/20)**2/2,
        np.full(len(velocity), -5.),
    ))
    emission[~valid] = np.array([-12., -12., -12., -12., -12., 0.])
    # Movement directions favor their exercise's opposite phase via a reversal or a hold.
    first, second = ((1, 0) if exercise == "bicep-curl" or exercise == "shoulder-press" else (0, 1))
    tr = np.full((6, 6), .01)
    np.fill_diagonal(tr, .75)
    tr[first, second], tr[second, first] = .055, .025
    tr[first, 3], tr[second, 4] = .13, .13
    tr[4, first], tr[3, second], tr[2, first], tr[2, second] = .12, .12, .08, .08
    paths = hmm(emission, tr/tr.sum(axis=1, keepdims=True), offline=offline)
    return [PHASES[i] if present else "unknown" for i, present in zip(paths, valid)]


def template_dtw(exercise, angles, speeds):
    """Offline cyclic template alignment with a stay/advance/skip warping path.

    Analytic exercise templates have no parameters fit on the evaluation clips.
    """
    signed, distance, valid = _phase_data(exercise, angles, speeds)
    first = 1 if exercise in ("bicep-curl", "shoulder-press") else -1
    template_speed = np.array([0, 0, first*.65, first, first*.65, 0, 0, -first*.65, -first, -first*.65])
    template_away = np.array([0, 0, .25, .5, .75, 1, 1, .75, .5, .25])
    first_label, second_label = (("concentric","eccentric") if first > 0 else ("eccentric","concentric"))
    labels = ["rest"]*2 + [first_label]*3 + ["pause"]*2 + [second_label]*3
    loss = (np.clip(np.nan_to_num(signed)/65, -1.6, 1.6)[:,None] - template_speed)**2
    loss += .60 * (np.clip(np.nan_to_num(distance)/75, 0, 1.3)[:,None] - template_away)**2
    loss[~valid] = 0.
    previous = np.full(len(labels), .4)
    history = []
    ids = np.arange(len(labels))
    for row in loss:
        candidates = np.stack((previous + .04, np.roll(previous, 1), np.roll(previous, 2) + .30))
        moves = candidates.argmin(axis=0)
        previous = row + candidates[moves, ids]
        history.append(moves)
    state = int(previous.argmin())
    output = []
    for j in range(len(history)-1, -1, -1):
        output.append(labels[state] if valid[j] else "unknown")
        state = (state - int(history[j][state])) % len(labels)
    return list(reversed(output))


SEGMENT_LABELS = (*CLASSES[:-1], "rest", "unknown")


def calibrated(probabilities, temperature):
    values = np.asarray(probabilities, float)
    if (values.ndim != 2 or values.shape[1] != len(CLASSES) or not .1 <= temperature <= 10
            or not np.isfinite(values).all() or np.any(values < 0) or np.any(values.sum(axis=1) <= 0)):
        raise ValueError("Invalid class probability or temperature.")
    logits = np.log(np.clip(values, 1e-8, 1.))/temperature
    return np.exp(logits-logsumexp(logits, axis=1, keepdims=True))


def segment_probabilities(probabilities, still, *, temperature=1., threshold=.6, margin=.12, mode="raw"):
    """Window-level rejection with optional smoothing and offline duration decoding."""
    p = calibrated(probabilities, temperature)
    quiet = np.asarray(still, bool)
    if quiet.shape != (len(p),) or not len(p) or not 0 <= threshold <= 1 or not 0 <= margin <= 1:
        raise ValueError("Invalid segmentation inputs.")
    if mode not in ("raw", "smooth", "change", "hmm", "duration"):
        raise ValueError("Unknown segmentation mode.")
    if mode != "raw":
        for i in range(1, len(p)):
            p[i] = .62*p[i] + .38*p[i-1]
    ordered = np.sort(p, axis=1)
    winner = p.argmax(axis=1)
    rejected = (ordered[:, -1] < threshold) | (ordered[:, -1]-ordered[:, -2] < margin)
    rejected |= (winner == 3) & ~quiet
    labels = np.where(rejected, 4, winner)
    if mode in ("hmm", "duration"):
        known = p.copy()
        known[~quiet, 3] *= .08
        unknown = np.where(rejected, .95, .07)
        emission = np.column_stack((known * (1.-unknown[:,None]), unknown))
        tr = np.full((5,5), .045)
        np.fill_diagonal(tr, .82)
        labels = hmm(np.log(np.clip(emission, 1e-8, 1.)), tr, offline=mode == "duration",
                     min_dwell=2 if mode == "duration" else 1)
        labels[rejected] = 4
    elif mode == "change":
        labels = labels.copy()
        prior = 4
        for i in range(len(labels)):
            current = labels[i]
            if current != prior and current != 4 and (i == 0 or labels[i-1] != current):
                labels[i] = 4
            prior = current
    return [SEGMENT_LABELS[i] for i in labels]
