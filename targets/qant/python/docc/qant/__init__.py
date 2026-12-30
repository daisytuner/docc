"""Optional Q.ANT target for DoCC. Importing this module leaves registration to the caller."""

from ._qant import _register_plugin as register_docc_plugin, toolkit_version

__all__ = ["register_docc_plugin", "toolkit_version"]
