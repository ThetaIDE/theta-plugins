# arXiv Papers

The Theta package `arxiv_papers`: a panel that searches arXiv for the papers behind your methods, models
and environments, by component tag, and lists itself in the Knowledge Base. Read abstracts, open PDFs and
copy BibTeX. Results are cached for a day in the IDE's data folder.

Needs Theta SDK 3.10 (`knowledge` on `add_sidebar_tab`) and the `arxiv` library; `truststore`, when
installed, lets it verify HTTPS through the OS certificate store. Until Theta 3.10 it shipped inside the IDE.

## Develop

From the theta-plugins checkout, with Theta-IDE beside it (or `THETA_IDE_ROOT` naming it):

```bash
../Theta-IDE/venv/bin/python -m src.app.components check plugins/theta_arxiv
cd /path/to/workspace && theta component link /path/to/theta-plugins/plugins/theta_arxiv
../Theta-IDE/venv/bin/python -m pytest plugins/theta_arxiv/tests
```

A linked package is read live: edits reach the next launch. Unlink it (`theta component unlink arxiv_papers`)
before installing the Hub release into the same workspace, since a package ID has one owner.

## Release

```bash
theta component export arxiv_papers --out dist/arxiv_papers-X.Y.Z.zip --version X.Y.Z   # also bumps the manifest
```
