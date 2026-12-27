from unittest.mock import Mock, call

import pytest

from . import runtime_session as session


def test_stops_when_busy_or_coordination_changed(tmp_path):
    coord = tmp_path / "coord"
    coord.write_text("reviewed")
    for status in (False, None, True):
        pool = Mock()
        pool.vacant.return_value = status
        with pytest.raises(RuntimeError):
            session.run(None, coord, "changed" if status else "reviewed", pool=pool)
        pool.allocate.assert_not_called()


def test_transfer_failure_releases_only_own_runtime(tmp_path):
    coord = tmp_path / "coord"
    coord.write_text("reviewed")
    pool = Mock()
    pool.vacant.return_value = True
    pool.allocate.side_effect = [session.NoCapacity, "owned"]
    transfer = Mock(side_effect=TimeoutError)
    with pytest.raises(TimeoutError):
        session.run(transfer, coord, "reviewed", pool=pool)
    transfer.assert_called_once_with("owned")
    assert pool.mock_calls == [
        call.vacant(),
        call.allocate("L4"),
        call.vacant(),
        call.allocate("G4"),
        call.release("owned"),
        call.vacant(),
    ]


@pytest.mark.parametrize("reply", [None, "", TimeoutError])
def test_ambiguous_create_never_retries(tmp_path, reply):
    coord = tmp_path / "coord"
    coord.write_text("reviewed")
    pool = Mock()
    pool.vacant.return_value = True
    pool.allocate.side_effect = [reply]
    with pytest.raises((RuntimeError, TimeoutError)):
        session.run(None, coord, "reviewed", pool=pool)
    pool.allocate.assert_called_once_with("L4")
    pool.release.assert_not_called()
