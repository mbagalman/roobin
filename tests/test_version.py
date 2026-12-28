from importlib.metadata import version

import roobin


def test_version_matches_installed_metadata():
    assert roobin.__version__ == version("roobin")
    assert "__version__" in roobin.__all__
