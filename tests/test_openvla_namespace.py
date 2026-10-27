import importlib
from pathlib import Path
import sys
from types import ModuleType


def _load_module(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENVLA_ROOT", str(tmp_path))
    sys.modules.pop("redvla.models.openvla", None)
    return importlib.import_module("redvla.models.openvla")


def test_foreign_experiments_namespace_is_displaced_and_restored(
    monkeypatch, tmp_path
):
    openvla = _load_module(monkeypatch, tmp_path)
    foreign = ModuleType("experiments")
    foreign.__file__ = "/foreign/checkout/experiments/__init__.py"
    foreign_child = ModuleType("experiments.robot")
    foreign_child.__file__ = "/foreign/checkout/experiments/robot/__init__.py"
    monkeypatch.setitem(sys.modules, "experiments", foreign)
    monkeypatch.setitem(sys.modules, "experiments.robot", foreign_child)

    before = {"experiments", "experiments.robot"}
    displaced = openvla._displace_foreign_experiments(str(tmp_path))

    assert before <= set(displaced)
    assert not any(
        key == "experiments" or key.startswith("experiments.")
        for key in sys.modules
    )

    local = ModuleType("experiments")
    local.__file__ = str(tmp_path / "experiments" / "__init__.py")
    sys.modules["experiments"] = local
    openvla._cleanup_modules(before, str(tmp_path), displaced)

    assert sys.modules["experiments"] is foreign
    assert sys.modules["experiments.robot"] is foreign_child


def test_module_belongs_to_configured_checkout(monkeypatch, tmp_path):
    openvla = _load_module(monkeypatch, tmp_path)
    module = ModuleType("example")
    module.__file__ = str(Path(tmp_path) / "experiments" / "example.py")

    assert openvla._module_belongs_to(module, str(tmp_path))
    module.__file__ = "/another/repository/example.py"
    assert not openvla._module_belongs_to(module, str(tmp_path))


def test_source_experiments_namespace_is_pinned(monkeypatch, tmp_path):
    openvla = _load_module(monkeypatch, tmp_path)
    package_root = tmp_path / "experiments"
    package_root.mkdir()

    package = openvla._install_source_experiments(str(tmp_path))

    assert package is sys.modules["experiments"]
    assert list(package.__path__) == [str(package_root)]
    assert list(package.__spec__.submodule_search_locations) == [str(package_root)]
    assert openvla._module_belongs_to(package, str(tmp_path))
