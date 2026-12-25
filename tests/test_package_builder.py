"""The builder judges this repository's sources, whatever the application has installed."""
import os
import subprocess
import sys

from package_fixtures import IDE, ROOT, package_workspace


def test_installed_packages_are_not_duplicates_of_their_sources():
    paths = package_workspace('image-data')
    assert (paths.installed_components / 'image-data').is_dir()
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/package_plugins.py'), '--ide-root', str(IDE),
                             '--validate-only'], env={**os.environ, 'THETA_STORE': str(paths.store)},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
