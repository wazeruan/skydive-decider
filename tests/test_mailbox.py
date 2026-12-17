"""Tests for LatestFrameMailbox (size-1 overwrite slot)."""

from __future__ import annotations

import threading
import time

from skydive_decider.mailbox import Frame, LatestFrameMailbox


def _make_frame(seq: int) -> Frame:
    return Frame(
        seq=seq,
        timestamp_ms=time.time() * 1000.0,
        width=320,
        height=180,
        jpeg_bytes=b"\xff\xd8\xff\xd9",
        display_width=320,
        display_height=180,
    )


def test_overwrite_drops_stale_frames() -> None:
    mb = LatestFrameMailbox()
    for seq in range(1, 11):
        mb.put(_make_frame(seq))

    st = mb.stats()
    assert st.received == 10
    assert st.dropped == 9
    assert st.consumed == 0
    assert st.has_unread is True

    got = mb.take(timeout=1.0)
    assert got is not None
    assert got.seq == 10

    st2 = mb.stats()
    assert st2.consumed == 1
    assert st2.has_unread is False


def test_fast_producer_slow_consumer_never_builds_backlog() -> None:
    mb = LatestFrameMailbox()
    stop = threading.Event()

    def producer() -> None:
        seq = 0
        while not stop.is_set():
            seq += 1
            mb.put(_make_frame(seq))
            time.sleep(0.01)  # ~100 FPS producer

    t = threading.Thread(target=producer, daemon=True)
    t.start()
    seen_seqs: list[int] = []
    try:
        for _ in range(4):
            f = mb.take(timeout=1.0)
            assert f is not None
            seen_seqs.append(f.seq)
            time.sleep(0.06)  # ~16 Hz consumer
    finally:
        stop.set()
        t.join(timeout=1.0)
        mb.close()

    # Consumer jumps forward over dropped intermediate frames
    assert seen_seqs == sorted(seen_seqs)
    assert seen_seqs[-1] > len(seen_seqs)
    assert mb.stats().dropped > 0


def test_take_returns_none_on_timeout_and_close() -> None:
    mb = LatestFrameMailbox()
    assert mb.take(timeout=0.05) is None
    mb.close()
    assert mb.take(timeout=1.0) is None
