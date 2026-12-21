"""Stdio MCP server for a workspace's selected Zotero collections.

Run it by path with Theta's Python, from wherever the package is installed or linked:

    /path/to/theta/venv/bin/python /path/to/zotero/mcp_server.py --workspace /path/to/workspace

Theta imports packages under generated module names, so ``-m`` cannot name this module.
"""

import argparse
import sys
from pathlib import Path
from typing import Annotated, Any

if __name__ == "__main__" and not __package__:
    # Started by path: load this folder as a package so the relative imports below resolve.
    import importlib.util

    _root = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _root]
    _spec = importlib.util.spec_from_file_location(
        "theta_zotero", _root / "__init__.py", submodule_search_locations=[str(_root)])
    _package = importlib.util.module_from_spec(_spec)
    sys.modules["theta_zotero"] = _package
    _spec.loader.exec_module(_package)
    __package__ = "theta_zotero"

from src.app.api.workspace import WorkspacePaths  # noqa: E402

from .library import CollectionSelection, ZoteroLibrary  # noqa: E402


def create_server(library: ZoteroLibrary):
    from mcp.server.mcpserver import MCPServer
    from mcp.types import ToolAnnotations
    from pydantic import Field

    server = MCPServer(
        "Theta Zotero", instructions="Search and cite literature from the Zotero collections selected in Theta IDE."
    )
    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)

    @server.tool(annotations=read_only)
    def search_literature(query: str = "", limit: Annotated[int, Field(ge=1, le=50)] = 10) -> list[dict[str, Any]]:
        """Search selected collections by title, author, date, publication, DOI or tag. Use an empty query to browse."""
        return library.search(query, limit)

    @server.tool(annotations=read_only)
    def get_reference(key: str) -> dict[str, Any]:
        """Get the abstract, source URL and BibTeX for an item key returned by search_literature."""
        return library.reference(key)

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path, help="Theta workspace root")
    parser.add_argument("--data-dir", type=Path, help="Override the workspace state directory")
    args = parser.parse_args()
    paths = WorkspacePaths(args.workspace, data_dir=args.data_dir)
    server = create_server(ZoteroLibrary(CollectionSelection(paths.data_dir)))
    server.run("stdio")


if __name__ == "__main__":
    main()
