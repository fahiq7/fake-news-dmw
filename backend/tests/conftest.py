"""Redirect artifacts + warehouse to a temp folder BEFORE the app is imported."""
import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="dmw_test_")
os.environ["DMW_ARTIFACT_DIR"] = os.path.join(_tmp, "artifacts")
os.environ["DMW_DB_PATH"] = os.path.join(_tmp, "test.sqlite")
