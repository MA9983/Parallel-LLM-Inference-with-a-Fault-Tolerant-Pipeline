"""Phase 4 / Test 6: duplicate, out-of-order and stale-epoch messages are discarded without harm.

The first tests drive Worker A by hand with a request ID of our own. The last ones fire junk messages at
both workers *while* the coordinator is generating, using that request's real ID, and check the output is
still exactly the reference.
"""

import threading

import pytest

from src import config
from src.client import generate
from src.rpc import pb
from src.serialization import to_bytes

EPOCH = 1


@pytest.fixture(scope="module")
def worker_a(pipeline):
    return pipeline.worker("A")


@pytest.fixture(scope="module")
def worker_b(pipeline):
    return pipeline.worker("B")


def a_step(stub, rid, step, tokens, positions, kind=pb.DECODE, epoch=EPOCH):
    req = pb.StageRequest(request_id=rid, step=step, epoch=epoch, kind=kind, token_ids=tokens,
                          positions=positions)
    return stub.Forward(req, timeout=10)


def cache_bytes(stub):
    return stub.Heartbeat(pb.HeartbeatRequest(), timeout=2).cache_bytes


def test_worker_step_rules(worker_a, worker_b, references):
    r = references[4]
    p = r["prompt_ids"]
    rid = "manual-1"
    out = []

    rep = a_step(worker_a, rid, 0, p, list(range(len(p))), kind=pb.PREFILL)
    assert rep.status == pb.OK and rep.has_token
    out.append(rep.next_token)
    rep = a_step(worker_a, rid, 1, [out[-1]], [len(p)])
    assert rep.status == pb.OK
    out.append(rep.next_token)
    size_a, size_b = cache_bytes(worker_a), cache_bytes(worker_b)

    # Repeat of the latest step: same token, caches untouched.
    rep = a_step(worker_a, rid, 1, [out[-2]], [len(p)])
    assert rep.status == pb.DUPLICATE and rep.has_token and rep.next_token == out[-1]
    # Repeat of an older step: discarded, no token.
    rep = a_step(worker_a, rid, 0, p, list(range(len(p))), kind=pb.PREFILL)
    assert rep.status == pb.DUPLICATE and not rep.has_token
    # A gap: worker says which step it wants.
    rep = a_step(worker_a, rid, 5, [123], [len(p) + 4])
    assert rep.status == pb.OUT_OF_ORDER and rep.expected_step == 2
    # A message from an older epoch.
    rep = a_step(worker_a, rid, 2, [out[-1]], [len(p) + 1], epoch=EPOCH - 1)
    assert rep.status == pb.STALE_EPOCH
    # Duplicates straight to B with junk activations: discarded without reading them.
    junk, shape, dtype = to_bytes(__import__("torch").ones(1, 1, config.HIDDEN_SIZE))
    for step in (0, 1):
        rep = worker_b.Forward(pb.StageRequest(request_id=rid, step=step, epoch=EPOCH, kind=pb.DECODE,
                                               hidden=pb.Tensor(data=junk, shape=shape, dtype=dtype)), timeout=5)
        assert rep.status == pb.DUPLICATE
    assert (cache_bytes(worker_a), cache_bytes(worker_b)) == (size_a, size_b)

    # The request carries on as if nothing happened.
    while len(out) < config.MAX_NEW_TOKENS:
        rep = a_step(worker_a, rid, len(out), [out[-1]], [len(p) + len(out) - 1])
        assert rep.status == pb.OK
        out.append(rep.next_token)
    assert out == r["output_ids"]
    for stub in (worker_a, worker_b):
        assert stub.Release(pb.ReleaseRequest(request_id=rid, epoch=EPOCH), timeout=2).released


def test_decode_for_unknown_request_asks_for_replay(worker_a):
    rep = a_step(worker_a, "never-seen", 3, [11], [20])
    assert rep.status == pb.OUT_OF_ORDER and rep.expected_step == 0


def _inject_while_generating(pipeline, r, inject):
    """Run one request through the coordinator; call inject(rid, step, prev_events) after every token."""
    stub = pipeline.coordinator()
    events = []
    errors = []
    stream = stub.Generate(pb.GenerateRequest(prompt_ids=r["prompt_ids"]))
    for ev in stream:
        events.append(ev)
        try:
            inject(ev.request_id, ev.step, events)
        except Exception as e:  # noqa: BLE001 (collect, assert below)
            errors.append(e)
    assert not errors, errors
    return events


def test_injected_duplicates_and_stale_messages_change_nothing(pipeline, worker_a, worker_b, references):
    r = references[11]
    p = r["prompt_ids"]
    statuses = []

    def inject(rid, step, events):
        tokens = [e.token_id for e in events]
        # Old step again (already done): must be discarded.
        if step >= 2:
            old = step - 1
            rep = a_step(worker_a, rid, old, [tokens[old - 1]], [len(p) + old - 1], epoch=events[-1].epoch)
            statuses.append(rep.status)
        # Same step from an older epoch: must be discarded.
        rep = a_step(worker_a, rid, step + 1, [tokens[-1]], [len(p) + step], epoch=0)
        statuses.append(rep.status)

    events = _inject_while_generating(pipeline, r, inject)
    assert [e.step for e in events] == list(range(config.MAX_NEW_TOKENS))
    assert [e.token_id for e in events] == r["output_ids"]
    assert pb.STALE_EPOCH in statuses and pb.DUPLICATE in statuses
    assert pb.OK not in statuses  # no injected message was ever computed


def test_concurrent_duplicate_storm(pipeline, worker_a, references):
    """Many threads resend the latest step at once while the request runs."""
    r = references[0]
    p = r["prompt_ids"]

    def inject(rid, step, events):
        if step == 0:
            return
        tokens = [e.token_id for e in events]
        threads = [threading.Thread(target=a_step, args=(worker_a, rid, step, [tokens[step - 1]],
                                                         [len(p) + step - 1], pb.DECODE, events[-1].epoch))
                   for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    events = _inject_while_generating(pipeline, r, inject)
    assert [e.token_id for e in events] == r["output_ids"]


def test_message_from_future_epoch_fences_out_old_one(pipeline, worker_a, references):
    """A worker that sees a newer epoch adopts it; the coordinator then catches up and replays."""
    r = references[6]
    a_step(worker_a, "fence", 0, [1, 2, 3], [0, 1, 2], kind=pb.PREFILL, epoch=50)
    assert worker_a.Heartbeat(pb.HeartbeatRequest(), timeout=2).epoch == 50
    events = generate(pipeline.coordinator(), prompt_ids=r["prompt_ids"])
    assert [e.token_id for e in events] == r["output_ids"]
    assert events[-1].epoch == 50
    worker_a.Release(pb.ReleaseRequest(request_id="fence", epoch=50), timeout=2)
