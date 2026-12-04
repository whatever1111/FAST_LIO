#!/usr/bin/env python3
"""Run one CTest entry in an isolated host-coordinated ROS_DOMAIN_ID (1..40).

Matches the parent repository's tools/ci/run_test_own_domain.py domain range and
domain_coordinator TCP port lock so parallel CTest workers in fast_lio (and any
concurrent container sharing the host network) never collide on /Odometry,
parameter services, or DDS discovery, nor overlap the broker's leased range
(41..101) or the unconfigured shell default (0).
"""

import contextlib
import itertools
import os
import sys

import ament_cmake_test
import domain_coordinator

DOMAINS = range(1, 41)


@contextlib.contextmanager
def coordinated_domain(selector):
    """Foxy compatibility: keep the returned domain reservation object alive."""
    held = domain_coordinator.get_coordinated_domain_id(selector=selector)
    yield str(held)


def own_domain(selector):
    if hasattr(domain_coordinator, "domain_id"):
        return domain_coordinator.domain_id(selector=selector)
    return coordinated_domain(selector)


def main():
    candidates = itertools.cycle(DOMAINS)
    with own_domain(lambda: next(candidates)) as domain:
        os.environ["ROS_DOMAIN_ID"] = str(domain)
        print(f"Running with ROS_DOMAIN_ID {domain}", flush=True)
        return ament_cmake_test.main()


if __name__ == "__main__":
    sys.exit(main())
