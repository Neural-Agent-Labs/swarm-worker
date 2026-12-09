"""How long the worker waits before killing its own job.

There are two questions here and they have different answers.

*What kind of job is it?* Video renders take much longer than images, so
`_VIDEO_JOB_TYPES` buys them a 90-minute ceiling instead of 30.

*What runtime is running it?* Music is not a video type, so a music job lands
on the 30-minute default -- and 30 minutes does not cover an ACE-Step 1.5-XL
render queued behind that service's single GPU lock while the first job on a
fresh machine also pays a cold `torch.compile` kernel build. The runtime needs
a floor of its own, regardless of what the job was called.

This file exists because that floor is a NUMBER, and a number is the easiest
thing in a rebase to lose. It went missing once already: the migration that
introduced it was written against a `JOB_TIMEOUT = 600` flat constant that main
has since replaced with the env-tunable pair, so the merge had to fold one
scheme into the other -- and the failure mode of folding it wrong is completely
silent. A music job that falls back to the generic ceiling does not error. It
renders for 30 minutes, gets cancelled one minute from the end, and is reported
to the hub as a failure by a worker that was working perfectly. The loss shows
up as a reputation score, on a machine nobody is watching.
"""

from __future__ import annotations

import inspect

from worker_agent import agent
from worker_agent.agent import (
    JOB_TIMEOUT,
    MUSIC_JOB_TIMEOUT,
    VIDEO_JOB_TIMEOUT,
    job_timeout_for,
)

# --------------------------------------------------------------- the floor


def test_the_music_floor_is_higher_than_the_generic_ceiling_it_replaces():
    """Stated first because everything below is vacuous without it.

    If the music floor were ever set at or under `JOB_TIMEOUT`, `max()` would
    return the generic ceiling and every assertion in this file would still
    pass while the floor did nothing at all.
    """
    assert MUSIC_JOB_TIMEOUT > JOB_TIMEOUT


def test_a_music_job_gets_the_music_ceiling_and_not_the_generic_one():
    """The pin. Drop `ace_step` from `_RUNTIME_JOB_TIMEOUT_FLOORS` and this
    fails: `music_gen` is not a video type, so it falls back to `JOB_TIMEOUT`."""
    assert job_timeout_for("music_gen", "ace_step") == MUSIC_JOB_TIMEOUT
    assert job_timeout_for("music_gen", "ace_step") > JOB_TIMEOUT


def test_the_floor_is_keyed_by_the_id_the_registry_actually_registers():
    """The floor is looked up by `runtime_info.id`, and the runtime that needs
    it declares that id in `create_ace_step_runtime`. Two spellings of one name
    in two files is exactly how a lookup starts silently missing, so read the
    id from the source of truth rather than repeating the literal.
    """
    source = inspect.getsource(agent)
    assert '"ace_step"' in source

    from runtimes.ace_step_runtime import create_ace_step_runtime

    # `start_services` defaults to False, so this starts nothing.
    info = create_ace_step_runtime()
    assert info.id in agent._RUNTIME_JOB_TIMEOUT_FLOORS


# ------------------------------------------------------- negative controls
#
# Without these, the two assertions above would still pass if `job_timeout_for`
# ignored both arguments and returned a large constant.


def test_a_runtime_with_no_floor_still_gets_the_plain_generic_ceiling():
    assert job_timeout_for("image_gen", "t2i") == JOB_TIMEOUT
    assert job_timeout_for("image_gen", "wan2gp") == JOB_TIMEOUT


def test_a_video_job_still_gets_the_video_ceiling():
    """Main's scheme is the one that survived the merge; prove it is intact."""
    for job_type in ("video_gen", "t2v", "i2v", "a2v"):
        assert job_timeout_for(job_type, "wan2gp") == VIDEO_JOB_TIMEOUT


def test_a_runtime_floor_can_only_raise_a_ceiling_never_lower_it():
    """`retake` is in `_VIDEO_JOB_TYPES` AND is one of the five ACE-Step modes,
    so it is the case where the two questions disagree. A plain per-runtime
    override would answer 40 minutes here and *cut* an hour off a job that had
    correctly been given the video ceiling. A floor cannot do that, which is
    the whole reason it is a floor.
    """
    assert VIDEO_JOB_TIMEOUT > MUSIC_JOB_TIMEOUT
    assert job_timeout_for("retake", "ace_step") == VIDEO_JOB_TIMEOUT


# ----------------------------------------------------------- the loop wiring
#
# Everything above tests a pure function. A pure function nobody calls is worth
# nothing, and the specific regression this file guards against is the dispatch
# loop going back to choosing the ceiling inline -- which is what it did before
# this merge and what a careless conflict resolution would restore.


def test_the_dispatch_loop_asks_the_helper_rather_than_choosing_inline():
    source = inspect.getsource(agent.run_worker)
    assert "job_timeout_for(job_type, runtime_info.id)" in source
    assert "VIDEO_JOB_TIMEOUT if job_type in _VIDEO_JOB_TYPES" not in source


def test_the_ceilings_stay_env_tunable():
    """All three are documented for owners to set by hand, and `agent` requires
    them to be read through `readiness._env_number` rather than a bare cast --
    a typo in a bare cast raises during module import, which on a machine still
    on probation from a self-update gets that build permanently blocked.
    """
    source = inspect.getsource(agent)
    for name in ("NAL_NET_JOB_TIMEOUT", "NAL_NET_VIDEO_JOB_TIMEOUT",
                 "NAL_NET_MUSIC_JOB_TIMEOUT"):
        assert f'_env_number("{name}"' in source
