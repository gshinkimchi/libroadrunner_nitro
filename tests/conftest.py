import os
import sys

import pytest

from sts_cases import SEMANTIC


def pytest_sessionstart(session):
    """In CI the SBML Test Suite must be there: without it its cases skip and the run stays green."""
    if os.environ.get('CI') and not os.path.isdir(SEMANTIC):
        raise pytest.UsageError('CI is set but the SBML Test Suite is not at %s: see tests/models/README.md' % SEMANTIC)


def pytest_ignore_collect(collection_path, config):
    """tests/libroadrunner aliases `roadrunner` to roadrunner_nitro: collect it only when asked for by path."""
    if collection_path.name == 'libroadrunner' and collection_path.parent.name == 'tests':
        return not any('libroadrunner' in str(a) for a in config.args)


# Off macOS (x86_64 Windows and Linux) the conservation-law structure (which species are independent, so the order
# of the dependent and independent species, the K matrix and the eigenvalues) comes out differently from the macOS
# references these cases were recorded on. Accepted as a known difference, for those keys only
# (test_core_vs_roadrunner.ORDER_DEPENDENT): every other comparison in these tests still has to pass. A test whose
# only mismatches are such keys is reported XFAIL, naming them.
ORDERING_OFF_MACOS = {
    'tests/test_core_vs_roadrunner.py::test_against_libroadrunner[00009]',
    'tests/test_core_vs_roadrunner.py::test_against_libroadrunner[00014]',
    'tests/test_core_vs_roadrunner.py::test_against_libroadrunner[00033]',
    'tests/test_extra_vs_roadrunner.py::test_extra_against_libroadrunner[00009]',
    'tests/test_extra_vs_roadrunner.py::test_extra_against_libroadrunner[00014]',
    'tests/test_extra_vs_roadrunner.py::test_extra_against_libroadrunner[00033]',
    'tests/test_extra_vs_roadrunner.py::test_extra_against_libroadrunner[10001]',
}


# libroadrunner tests of behaviour roadrunner_nitro changes on purpose (strict xfail: they must keep failing).
DELIBERATE = {
    # libroadrunner lets any attribute be set on a RoadRunner object; roadrunner_nitro raises for a name that is
    # neither a model element nor a RoadRunner attribute, so a misspelled id (r.k_1 = 0.4) is not silently ignored
    'test_python_api.py::RoadRunnerTests::test_attribute_access_protocols_setattr':
        'setting an attribute that is not a model element raises (deliberate)',
}


def pytest_collection_modifyitems(config, items):
    if os.environ.get('ROADRUNNER_TEST_ENGINE') == 'libroadrunner':  # it does not make the change: they pass
        return
    for item in items:
        nodeid = item.nodeid.replace('\\', '/')
        for suffix, reason in DELIBERATE.items():
            if nodeid.endswith(suffix):
                item.add_marker(pytest.mark.xfail(reason=reason, strict=True))


@pytest.fixture(autouse=True)
def _ordering_off_macos(request):
    if sys.platform == 'darwin' or request.node.nodeid.replace('\\', '/') not in ORDERING_OFF_MACOS:
        yield
        return
    import test_core_vs_roadrunner as T
    T.Rec.excused = request.node.excused = []
    try:
        yield
    finally:
        T.Rec.excused = None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    rep = (yield).get_result()
    if rep.when == 'call' and rep.passed and getattr(item, 'excused', None):
        rep.outcome = 'skipped'
        rep.wasxfail = 'conservation-law ordering differs off macOS: ' + ', '.join(sorted(set(item.excused)))
