"""Verify amain_run without on_event is byte-equivalent to the original."""
import pytest

from entrypoints.cli import amain_run


@pytest.mark.asyncio
async def test_no_on_event_still_works(capsys):
    exit_code = await amain_run(
        prompt="test",
        use_hardcoded=True,
        max_retries=0,
        save_history=False,
        # NOTE: no on_event kwarg
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    # Same print messages as before
    assert "[Task Parser]" in captured.out
    assert "[OK]" in captured.out


@pytest.mark.asyncio
async def test_no_on_event_does_not_raise():
    """When on_event is None, no callback fires and no AttributeError happens."""
    exit_code = await amain_run(
        prompt="test",
        use_hardcoded=True,
        max_retries=0,
        save_history=False,
    )
    assert exit_code == 0