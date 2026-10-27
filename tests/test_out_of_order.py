"""Phase 4: what the coordinator does when a worker reports a gap (OUT_OF_ORDER).

  * Worker A is behind (its cache is valid but misses some steps): the coordinator resends only the
    missing steps, using the tokens it already delivered, then carries on. No replay.
  * Worker B is behind while A has already moved on: the two caches disagree and A no longer has the
    old activations, so the only safe fix is a replay of the whole request.

The gaps are built by talking to the workers directly, then an in-process Coordinator (pointed at the
pipeline's workers) is asked for the next step.
"""

import asyncio

import pytest

from src import config
from src.coordinator import Coordinator, RequestRun
from src.rpc import pb
from src.serialization import to_bytes
from src.stages import Stage1


@pytest.fixture(scope="module")
def local_a(hf_model):
    """A private copy of stage 1, used to push hidden states straight to Worker B."""
    return Stage1(config.SPLIT_LAYER, hf_model)


def epoch_of(pipeline):
    return pipeline.worker("A").Heartbeat(pb.HeartbeatRequest(), timeout=2).epoch


def prefill_through_a(pipeline, rid, prompt, epoch):
    rep = pipeline.worker("A").Forward(pb.StageRequest(
        request_id=rid, step=0, epoch=epoch, kind=pb.PREFILL, token_ids=prompt,
        positions=list(range(len(prompt)))), timeout=10)
    assert rep.status == pb.OK
    return rep.next_token


def send_to_b(pipeline, local_a, rid, step, kind, tokens, positions, epoch):
    """Compute stage 1 locally and send the hidden states to Worker B only (Worker A never sees it)."""
    h = local_a.forward(rid, tokens, positions, reset=kind != pb.DECODE)
    data, shape, dtype = to_bytes(h)
    rep = pipeline.worker("B").Forward(pb.StageRequest(
        request_id=rid, step=step, epoch=epoch, kind=kind,
        hidden=pb.Tensor(data=data, shape=shape, dtype=dtype)), timeout=10)
    assert rep.status == pb.OK
    return rep.next_token


def finish_with_coordinator(pipeline, rid, prompt, generated, epoch, first_step):
    """Run steps first_step.. to the end with an in-process Coordinator; return (tokens, replayed flags)."""

    async def run():
        a_addr, b_addr = pipeline.a_addr, pipeline.b_addr
        coord = Coordinator(a_addr, b_addr, epoch=epoch)
        try:
            rq = RequestRun(rid, prompt, config.MAX_NEW_TOKENS, epoch, generated=list(generated))
            replayed = []
            for step in range(first_step, config.MAX_NEW_TOKENS):
                reply, _, was_replayed = await coord._run_step(rq, step)
                rq.generated.append(reply.next_token)
                replayed.append(was_replayed)
            await coord._release(rid)
            return rq.generated, replayed
        finally:
            await coord.close()

    return asyncio.run(run())


def test_worker_reports_which_stage_answered(pipeline):
    epoch = epoch_of(pipeline)
    rep = pipeline.worker("A").Forward(pb.StageRequest(
        request_id="who", step=3, epoch=epoch, kind=pb.DECODE, token_ids=[1], positions=[9]), timeout=5)
    assert rep.status == pb.OUT_OF_ORDER and rep.stage == "A"


def test_gap_at_worker_a_is_filled_by_resending_missing_steps(pipeline, local_a, references):
    r = references[3]
    p, out = r["prompt_ids"], r["output_ids"]
    rid, k, epoch = "gap-at-a", 6, epoch_of(pipeline)

    # Both workers do the prefill; then only B gets steps 1..k. A is left expecting step 1.
    assert prefill_through_a(pipeline, rid, p, epoch) == out[0]
    local_a.forward(rid, p, list(range(len(p))), reset=True)
    for step in range(1, k + 1):
        tok = send_to_b(pipeline, local_a, rid, step, pb.DECODE, [out[step - 1]], [len(p) + step - 1], epoch)
        assert tok == out[step]
    local_a.release(rid)

    # The coordinator asks for step k+1: A answers OUT_OF_ORDER (expects 1), so steps 1..k are resent.
    tokens, replayed = finish_with_coordinator(pipeline, rid, p, out[:k + 1], epoch, k + 1)
    assert tokens == out
    assert not any(replayed), "a gap at Worker A must be filled by resending, not by a replay"


def test_gap_at_worker_b_falls_back_to_replay(pipeline, local_a, references):
    r = references[8]
    p, out = r["prompt_ids"], r["output_ids"]
    rid, k, epoch = "gap-at-b", 5, epoch_of(pipeline)
    a = pipeline.worker("A")

    # Both workers run to step k together.
    tokens = [prefill_through_a(pipeline, rid, p, epoch)]
    for step in range(1, k + 1):
        rep = a.Forward(pb.StageRequest(request_id=rid, step=step, epoch=epoch, kind=pb.DECODE,
                                        token_ids=[tokens[-1]], positions=[len(p) + step - 1]), timeout=10)
        tokens.append(rep.next_token)
    assert tokens == out[:k + 1]

    # B loses its state and is rebuilt only up to the prefill: B now expects step 1, A expects k+1.
    pipeline.worker("B").Release(pb.ReleaseRequest(request_id=rid, epoch=epoch), timeout=2)
    assert send_to_b(pipeline, local_a, rid, 0, pb.PREFILL, p, list(range(len(p))), epoch) == out[0]
    local_a.release(rid)

    # Step k+1: A computes it, B answers OUT_OF_ORDER. A no longer has steps 1..k, so only a replay works.
    tokens, replayed = finish_with_coordinator(pipeline, rid, p, out[:k + 1], epoch, k + 1)
    assert tokens == out
    assert replayed[0], "a gap at Worker B must be repaired by a replay"
    assert not any(replayed[1:])


def test_no_cache_left_behind(pipeline):
    for stage in "AB":
        hb = pipeline.worker(stage).Heartbeat(pb.HeartbeatRequest(), timeout=2)
        assert hb.active_requests == 0 and hb.cache_bytes == 0
