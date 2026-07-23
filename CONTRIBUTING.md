# Contributing to DSBG-Net

Thank you for your interest in contributing to DSBG-Net! This document provides guidelines and instructions for contributing to this project.

## Table of Contents

- [Reporting Bugs](#reporting-bugs)
- [Submitting Pull Requests](#submitting-pull-requests)
- [Code Style](#code-style)
- [Development Environment Setup](#development-environment-setup)

## Reporting Bugs

If you find a bug, please report it by opening an issue on GitHub. When filing a bug report, please include the following information:

1. **Description**: A clear and concise description of the bug.
2. **Steps to Reproduce**: Detailed steps to reproduce the behavior.
3. **Expected Behavior**: What you expected to happen.
4. **Actual Behavior**: What actually happened.
5. **Environment**:
   - Operating system (e.g., Ubuntu 20.04, Windows 11)
   - Python version
   - PyTorch version
   - CUDA version
   - mmcv version
   - mmsegmentation version
   - GPU model and memory
6. **Error Logs**: Full traceback or error messages, if applicable.
7. **Screenshots**: If applicable, add screenshots to help explain the problem.

### Bug Report Template

```markdown
**Description**
A clear description of the bug.

**Steps to Reproduce**
1. Run command '...'
2. With config '...'
3. See error

**Expected Behavior**
What you expected to happen.

**Actual Behavior**
What actually happened.

**Environment**
- OS: 
- Python: 
- PyTorch: 
- CUDA: 
- mmcv: 
- mmsegmentation: 
- GPU: 

**Error Logs**
```
Paste error logs here
```
```

## Submitting Pull Requests

We welcome pull requests from the community. Please follow these steps:

### 1. Fork and Clone

```bash
# Fork the repository on GitHub, then clone
git clone https://github.com/YOUR_USERNAME/DSBG-Net.git
cd DSBG-Net
git remote add upstream https://github.com/ORIGINAL_OWNER/DSBG-Net.git
```

### 2. Create a Branch

```bash
# Sync with upstream
git fetch upstream
git checkout -b feature/your-feature-name upstream/main
```

Use a descriptive branch name:
- `feature/` for new features
- `fix/` for bug fixes
- `docs/` for documentation changes
- `refactor/` for code refactoring

### 3. Make Changes

- Write clean, well-documented code.
- Add tests for new functionality.
- Ensure all existing tests pass.
- Follow the [code style guidelines](#code-style).

### 4. Commit

```bash
git add .
git commit -m "Brief description of your changes"
```

Commit message guidelines:
- Use the present tense ("Add feature" not "Added feature").
- Use the imperative mood ("Move cursor to..." not "Moves cursor to...").
- Keep the first line under 72 characters.
- Reference issues and pull requests where relevant.

### 5. Push and Create PR

```bash
git push origin feature/your-feature-name
```

Then open a pull request on GitHub with:
- A clear title describing the change.
- A detailed description of what was changed and why.
- Reference to related issues (e.g., "Fixes #123").
- Screenshots or results, if applicable (e.g., for visual changes or performance improvements).

### PR Review Checklist

- [ ] Code compiles without errors or warnings.
- [ ] New code has appropriate comments and docstrings.
- [ ] Tests are added for new functionality.
- [ ] All existing tests pass.
- [ ] Code follows the project's style guidelines.
- [ ] Documentation is updated if needed.

## Code Style

This project follows the coding conventions of MMSegmentation and the OpenMMLab ecosystem.

### Python Style

- Follow [PEP 8](https://peps.python.org/pep-0008/) conventions.
- Use [yapf](https://github.com/google/yapf) for code formatting with the Google style.
- Maximum line length: 120 characters.

### Formatting

```bash
# Install yapf
pip install yapf

# Format a file
yapf -i your_file.py

# Check formatting
yapf --diff your_file.py
```

### Naming Conventions

- **Classes**: CamelCase (e.g., `DSASPPHead`, `BranchAttention`).
- **Functions and variables**: snake_case (e.g., `forward`, `global_pool`).
- **Constants**: UPPER_SNAKE_CASE (e.g., `DEFAULT_CONFIG`).
- **Private methods**: Prefix with underscore (e.g., `_init_weights`).

### Docstrings

Use Google-style docstrings:

```python
def function_with_types(param1: int, param2: str) -> bool:
    """Short summary of the function.

    Longer description if needed.

    Args:
        param1: Description of param1.
        param2: Description of param2.

    Returns:
        Description of the return value.

    Raises:
        ValueError: If param1 is negative.
    """
    pass
```

## Development Environment Setup

### 1. Install Dependencies

```bash
# Clone the repository
git clone https://github.com/ORIGINAL_OWNER/DSBG-Net.git
cd DSBG-Net

# Create and activate conda environment
conda create -n dsbg-dev python=3.10 -y
conda activate dsbg-dev

# Install PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install MMSegmentation ecosystem (mmcv v2.x + mmengine)
pip install -U openmim
mim install mmcv>=2.0.0
pip install mmengine>=0.10.0
pip install mmsegmentation>=1.2.0

# Install project dependencies
pip install -r requirements.txt

# Install development tools
pip install yapf flake8 pytest
```

### 2. Verify Installation

```bash
# Check PyTorch and CUDA
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"

# Check mmcv
python -c "import mmcv; print(mmcv.__version__)"

# Check mmsegmentation
python -c "import mmseg; print(mmseg.__version__)"
```

### 3. Run Tests

```bash
# Run all tests
pytest tests/

# Run with verbose output
pytest tests/ -v
```

### 4. Pre-commit Checks

Before committing, ensure your code passes the following checks:

```bash
# Format code
yapf -i -r --style .style.yapf .

# Lint code
flake8 .

# Run tests
pytest tests/
```

## Questions?

If you have any questions about contributing, feel free to open an issue or contact the maintainers directly.

Thank you for contributing to DSBG-Net!
