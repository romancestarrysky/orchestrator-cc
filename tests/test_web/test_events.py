"""Tests for the per-run EventBus and OrchestratorEvent."""
import asyncio

import pytest

from web.events import EventBus, OrchestratorEvent


@pytest.mark.asyncio
async def test_publish_to_subscriber():
    bus = EventBus()
    q = bus.subscribe("r1")
    event = OrchestratorEvent(
        type="node.started", run_id="r1", timestamp="t", data={}
    )
    await bus.publish("r1", event)
    received = await asyncio.wait_for(q.get(), timeout=1.0)
    assert received.type == "node.started"
    assert received.run_id == "r1"


@pytest.mark.asyncio
async def test_unsubscribe_stops_events():
    bus = EventBus()
    q = bus.subscribe("r1")
    bus.unsubscribe("r1", q)
    await bus.publish("r1", OrchestratorEvent(
        type="x", run_id="r1", timestamp="t", data={}
    ))
    assert q.empty()


@pytest.mark.asyncio
async def test_per_run_isolation():
    bus = EventBus()
    q1 = bus.subscribe("r1")
    q2 = bus.subscribe("r2")
    await bus.publish("r1", OrchestratorEvent(
        type="x", run_id="r1", timestamp="t", data={}
    ))
    assert not q1.empty()
    assert q2.empty()


@pytest.mark.asyncio
async def test_multiple_subscribers_same_run():
    bus = EventBus()
    q1 = bus.subscribe("r1")
    q2 = bus.subscribe("r1")
    await bus.publish("r1", OrchestratorEvent(
        type="x", run_id="r1", timestamp="t", data={}
    ))
    assert not q1.empty()
    assert not q2.empty()


@pytest.mark.asyncio
async def test_active_run_ids():
    bus = EventBus()
    bus.subscribe("r1")
    bus.subscribe("r2")
    assert bus.active_run_ids() == {"r1", "r2"}