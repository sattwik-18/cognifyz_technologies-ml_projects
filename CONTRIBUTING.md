# Contributing to Cognifyz Restaurant Intelligence

Thank you for your interest in improving this repository. Contributions, bug reports, and documentation enhancements are welcome.

## How to Contribute

1. **Fork the repository** and create a new feature branch from `main`:
   ```bash
   git checkout -b feature/your-feature-name
   ```
2. **Set up your local environment** following the installation steps in `README.md`, and place `Dataset.csv` in `data/` if you are running the full scripts.
3. **Keep changes clean and focused**:
   - Follow PEP 8 style and keep existing docstrings and random seeds (`RANDOM_STATE = 42`) intact.
   - Use `pathlib` for relative paths—never hardcode machine-specific absolute paths.
   - Do not commit datasets (`data/*.csv`), trained model binaries (`models/*.joblib`), or personal credentials/secrets.
4. **Run tests before committing**:
   ```bash
   python -m unittest discover -s tests
   ```
   Or with `pytest`:
   ```bash
   pytest
   ```
5. **Open a Pull Request** with a clear description of the change, why it is needed, and the test results observed.

## Reporting Issues

When opening an issue, please include:
- Your Python version and operating system.
- The exact command run and full error traceback.
- Steps to reproduce the issue.

