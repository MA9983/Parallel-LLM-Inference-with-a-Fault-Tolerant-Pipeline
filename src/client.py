"""Command-line client: send a prompt to the coordinator and print tokens as they stream back.

    python -m src.client "The capital of France is"
    python -m src.client --stats "Once upon a time"      # also print latency and bytes per token
"""

from __future__ import annotations

import argparse
import sys
import time

import grpc

from src import config
from src.rpc import CHANNEL_OPTIONS, pb, pb_grpc


def connect(addr: str = f"127.0.0.1:{config.COORDINATOR_PORT}"):
    channel = grpc.insecure_channel(addr, options=CHANNEL_OPTIONS)
    return channel, pb_grpc.CoordinatorStub(channel)


def generate(stub, prompt: str = "", prompt_ids: list[int] | None = None,
             max_new_tokens: int = 0, timeout: float | None = None) -> list[pb.TokenEvent]:
    """Run one request to completion and return every token event (raises grpc.RpcError on failure)."""
    req = pb.GenerateRequest(prompt=prompt, prompt_ids=prompt_ids or [], max_new_tokens=max_new_tokens)
    return list(stub.Generate(req, timeout=timeout))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompt")
    p.add_argument("--addr", default=f"127.0.0.1:{config.COORDINATOR_PORT}")
    p.add_argument("--max-new-tokens", type=int, default=config.MAX_NEW_TOKENS)
    p.add_argument("--stats", action="store_true", help="print per-token latency, bytes and retries")
    args = p.parse_args(argv)

    channel, stub = connect(args.addr)
    start = time.perf_counter()
    events = []
    print(args.prompt, end="", flush=True)
    try:
        for ev in stub.Generate(pb.GenerateRequest(prompt=args.prompt, max_new_tokens=args.max_new_tokens)):
            events.append(ev)
            if args.stats:
                flag = " [replayed]" if ev.recovered else ""
                print(f"\n  step {ev.step:3} epoch {ev.epoch} {ev.latency_ms:7.1f} ms  "
                      f"A {ev.stage_a_ms:6.1f} ms  B {ev.stage_b_ms:6.1f} ms  {ev.bytes_a_to_b:7} B  "
                      f"retries {ev.retries}{flag}  {ev.text!r}", end="")
            else:
                print(ev.text, end="", flush=True)
    except grpc.RpcError as e:
        print(f"\nerror: {e.code().name}: {e.details()}", file=sys.stderr)
        sys.exit(1)
    finally:
        channel.close()

    total = time.perf_counter() - start
    if events:
        decode = [e.latency_ms for e in events[1:]]
        print(f"\n\n{len(events)} tokens in {total:.2f}s | first token {events[0].latency_ms:.0f} ms | "
              f"mean per-token {sum(decode) / max(1, len(decode)):.1f} ms | "
              f"A->B bytes {sum(e.bytes_a_to_b for e in events):,}")


if __name__ == "__main__":
    main()
