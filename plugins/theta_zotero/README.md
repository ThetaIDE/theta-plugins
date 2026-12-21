# Zotero

The Theta package `zotero`: a panel that browses, searches and cites the Zotero collections you choose
(through Zotero's local API, read only), with a local PDF reader, listed in the Knowledge Base. The same
collections reach agents through an MCP server, which Theta's Python runs by path:

```bash
/path/to/theta/venv/bin/python /path/to/zotero/mcp_server.py --workspace /path/to/workspace
```

Needs Theta SDK 3.10 and `mcp>=2.3`. Until Theta 3.10 it shipped inside the IDE (on mcp 1.x).

## Develop

From the theta-plugins checkout, with Theta-IDE beside it (or `THETA_IDE_ROOT` naming it):

```bash
../Theta-IDE/venv/bin/python -m src.app.components check plugins/theta_zotero
cd /path/to/workspace && theta component link /path/to/theta-plugins/plugins/theta_zotero
../Theta-IDE/venv/bin/python -m pytest plugins/theta_zotero/tests
```

A linked package is read live: edits reach the next launch. Unlink it (`theta component unlink zotero`)
before installing the Hub release into the same workspace, since a package ID has one owner.

## Release

```bash
theta component export zotero --out dist/zotero-X.Y.Z.zip --version X.Y.Z   # also bumps the manifest
```
