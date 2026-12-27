"""Negotiation and compensation rules mirrored by the Solidity contract."""
import numpy as np
from landscape import *

BUDGET = 900
MAX_ROUNDS = 4
ESCALATION = 20
PEST_TOLERANCE = 8
MIN_QUORUM = 8

def public2(inst, x):
    """Twice the public return, exactly integer-valued."""
    return np.rint(2 * farm_returns(inst, x, private=False).sum(axis=-1)).astype(np.int64)

def barrier(inst, x):
    """Pest-exposure reduction conferred on neighbours by changing farm i,
    holding the neighbours at the proposed crops."""
    x = np.asarray(x)
    ref = inst["ref"]
    out = np.zeros(N, dtype=np.int64)
    for i in range(N):
        for j in NEIGH[i]:
            out[i] += int((EDGE_AFF[ref[i], x[j]] - EDGE_AFF[x[i], x[j]]).sum())
    return out

def transfers(inst, x, bonus=None, floors=None, participants=None):
    """Compute compensation and beneficiary contributions.

    floors: previously accepted net transfers that must not decrease.
    participants: if given, nonparticipants neither pay nor receive.
    """
    if bonus is None:
        bonus = np.zeros(N, np.int64)
    delta2 = public2(inst, x) - public2(inst, inst["ref"])
    loss = np.where(delta2 < 0, (-delta2 + 1) // 2, 0)
    gain = np.where(delta2 > 0, delta2 // 2, 0)
    b = barrier(inst, x)
    barrier_pay = np.maximum(b, 0) // 8
    transition = 4 + 3 * (np.asarray(x) != inst["ref"]).sum(axis=-1)
    comp = loss + barrier_pay + transition + np.asarray(bonus, dtype=np.int64)
    levy = gain // 4

    if floors is not None:
        floor_mask, floor_val = floors
        net = comp - levy
        need = floor_mask & (net < floor_val)
        comp = comp + np.where(need, floor_val - net, 0)

    if participants is not None:
        participants = np.asarray(participants, bool)
        comp = np.where(participants, comp, 0)
        levy = np.where(participants, levy, 0)

    # Beneficiary contributions never exceed the compensation pool.
    total_c, total_l = int(comp.sum()), int(levy.sum())
    if total_l > total_c:
        if total_l > 0:
            levy = (levy * total_c) // total_l
    return comp.astype(np.int64), levy.astype(np.int64)

def subsidy(comp, levy):
    return int(np.sum(comp) - np.sum(levy))

def private_utility(inst, x):
    return farm_returns(inst, x, private=True).sum(axis=-1)

def counterproposal(inst, x, i):
    """Return the single seasonal change most preferred by farmer i."""
    cur = private_utility(inst, x)[i]
    cands = []
    moves = []
    for t in range(T):
        for k in range(K):
            if k != x[i, t]:
                y = x.copy()
                y[i, t] = k
                cands.append(y)
                moves.append((t, k))
    vals = private_utility(inst, np.stack(cands))[:, i]
    j = int(np.argmax(vals))
    if vals[j] <= cur:
        return None
    return moves[j]

def assemble_partial(inst, x, accepted, fallback, comp, levy, contingent=True):
    """Assemble a final mixed landscape and release participants whose pest
    protection deteriorated beyond the agreed tolerance."""
    active = np.asarray(accepted, bool).copy()
    proposed_p = pest(inst, x).sum(axis=-1)
    while True:
        mixed = np.where(active[:, None], x, fallback)
        if not contingent:
            break
        excess = pest(inst, mixed).sum(axis=-1) - proposed_p
        release = active & (excess > PEST_TOLERANCE)
        if not release.any():
            break
        active[release] = False
    mixed = np.where(active[:, None], x, fallback)
    c = np.where(active, comp, 0).astype(np.int64)
    l = np.where(active, levy, 0).astype(np.int64)
    # If removing recipients leaves contributions above compensation, reduce levies.
    tc, tl = int(c.sum()), int(l.sum())
    if tl > tc and tl > 0:
        l = (l * tc) // tl
    ok = bool(active.sum() >= MIN_QUORUM and feasible(inst, mixed) and subsidy(c, l) <= BUDGET)
    return ok, mixed, active, c, l
