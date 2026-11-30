import os
import tempfile

# Must be set before epimodel.paths is imported so tests never write into the repo.
os.environ.setdefault("EPIMODEL_HOME", tempfile.mkdtemp(prefix="epimodel-test-"))
os.environ.setdefault("MPLBACKEND", "Agg")
