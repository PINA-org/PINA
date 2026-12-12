import importlib
import subprocess
import sys
import pytest


def test_import():
    import pina


# Packages that define a module-level __getattr__ for deprecated names
@pytest.mark.parametrize(
    "package",
    [
        "pina",
        "pina.callback",
        "pina.condition",
        "pina.data",
        "pina.equation",
        "pina.loss",
        "pina.optim",
        "pina.problem",
        "pina.solver",
    ],
)
def test_unknown_name_raises(package):
    module = importlib.import_module(package)
    with pytest.raises(AttributeError, match="not_a_name"):
        module.not_a_name
    with pytest.raises(ImportError, match="not_a_name"):
        exec(f"from {package} import not_a_name")


# Run in a new interpreter: once another test has imported the submodule, it is
# an attribute of its package and __getattr__ is no longer called
@pytest.mark.parametrize("package", ["pina.equation", "pina.problem"])
def test_import_zoo_submodule(package):
    code = (
        f"from {package} import zoo\n"
        f"assert zoo.__name__ == '{package}.zoo', zoo\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "package, old_name, new_name",
    [
        (
            "pina.callback",
            "NormalizerDataCallback",
            "pina.callback.DataNormalizer",
        ),
        ("pina.equation", "FixedValue", "pina.equation.zoo.FixedValue"),
        ("pina.loss", "ScalarWeighting", "pina.weighting.ScalarWeighting"),
        ("pina.optim", "Optimizer", "pina.optim.OptimizerInterface"),
        ("pina.problem", "AbstractProblem", "pina.problem.BaseProblem"),
    ],
)
def test_deprecated_name_still_works(package, old_name, new_name):
    new_package, name = new_name.rsplit(".", 1)
    expected = getattr(importlib.import_module(new_package), name)
    with pytest.warns(DeprecationWarning, match=old_name):
        assert getattr(importlib.import_module(package), old_name) is expected
