# roobin

roobin helps analysts assess a numeric column before choosing how to fill its missing values. The current Python package provides an input validator. The planned comparison workflow will evaluate median imputation, linear regression, and k-nearest neighbors on the same held-out values.

## Development setup

From the repository root on Windows, create a virtual environment, install the package in editable mode, and run the tests:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

## Try the validator

```python
import pandas as pd
from roobin import validate_input

data = pd.DataFrame({"score": [*range(120), None]})
report = validate_input(data, "score")
print(report["overall_status"], report["summary_message"])
```

## Project files

- [Product specification](docs/product-specification.md) defines the first release.
- [Development roadmap](ROADMAP.md) describes the milestones and acceptance checks.
- [Package source](src/roobin/) and [tests](tests/) contain the working prototype.
- [Archive](Archive/) holds the two historical planning PDFs from June 2025.
