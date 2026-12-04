import os


def test_ci_environment_expectations():
    """Checks that only bite in CI. IEC_TEST_INSTALLED=1: iec must come from an installed package (a wheel in
    site-packages, with its map files), not a source tree. IEC_REQUIRE_CIFTI=1: nibabel must be importable, so the
    CIFTI tests run instead of printing 'skip'."""
    import iec
    if os.environ.get('IEC_TEST_INSTALLED') == '1':
        pkg = os.path.dirname(os.path.abspath(iec.__file__))
        assert 'site-packages' in pkg, 'iec was imported from %s, not an installed copy' % pkg
        assert len(os.listdir(os.path.join(pkg, 'data', 'maps'))) > 0, 'the installed copy has no map files'
    if os.environ.get('IEC_REQUIRE_CIFTI') == '1':
        import nibabel  # noqa: F401
