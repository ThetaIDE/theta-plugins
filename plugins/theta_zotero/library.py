"""Read-only access to explicitly selected collections in Zotero Desktop."""

from __future__ import annotations

import json
import re
from contextlib import closing
from dataclasses import asdict, dataclass
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import url2pathname

_KEY = re.compile(r"[A-Z0-9]{8}")
_NON_REFERENCES = {"annotation", "attachment", "note"}


class ZoteroError(Exception):
    pass


@dataclass(frozen=True)
class Collection:
    key: str
    name: str
    path: str
    parent_key: str | None


@dataclass(frozen=True)
class Reference:
    key: str
    title: str
    authors: tuple[str, ...]
    date: str
    publication: str
    abstract: str
    doi: str
    url: str
    tags: tuple[str, ...]
    date_added: str = ""
    date_modified: str = ""

    @property
    def source_url(self) -> str:
        if self.doi:
            return f"https://doi.org/{quote(self.doi, safe='/')}"
        try:
            url = urlsplit(self.url)
        except ValueError:
            return ""
        return self.url if url.scheme in {"http", "https"} and url.hostname else ""

    def matches(self, query: str) -> bool:
        text = " ".join((self.title, *self.authors, self.date, self.publication, self.doi, *self.tags)).casefold()
        return all(word in text for word in query.casefold().split())

    def metadata(self) -> dict:
        return {**asdict(self), "source_url": self.source_url}


class CollectionSelection:
    """The panel writes the workspace selection and agent requests read it live."""

    def __init__(self, data_dir: Path):
        self.path = data_dir / "plugins" / "zotero-collections.json"

    def read(self) -> tuple[str, ...]:
        try:
            keys = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return ()
        except (OSError, ValueError) as exc:
            raise ZoteroError("Could not read the saved Zotero collection selection.") from exc
        if not isinstance(keys, list) or any(not isinstance(key, str) or not _KEY.fullmatch(key) for key in keys):
            raise ZoteroError("The saved Zotero collection selection is invalid.")
        return tuple(dict.fromkeys(keys))

    def write(self, keys: tuple[str, ...]) -> None:
        temp_path = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False) as temp:
                temp_path = Path(temp.name)
                json.dump(list(keys), temp)
            temp_path.replace(self.path)
        except OSError as exc:
            raise ZoteroError("Could not save the Zotero collection selection.") from exc
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)


class ZoteroLibrary:
    def __init__(self, selection: CollectionSelection):
        self.selection = selection

    @staticmethod
    def _read(path: str, accept: str, **params: str) -> bytes:
        try:
            with closing(HTTPConnection("localhost", 23119, timeout=5)) as connection:
                connection.request("GET", f"/api/users/0/{path}?{urlencode(params)}",
                                   headers={"Zotero-API-Version": "3", "Accept": accept})
                response = connection.getresponse()
                if response.status == 403:
                    raise ZoteroError("In Zotero Settings → Advanced, allow other applications to communicate with Zotero.")
                if response.status != 200:
                    raise ZoteroError(f"Zotero returned HTTP {response.status}.")
                return response.read()
        except (HTTPException, OSError) as exc:
            raise ZoteroError("Open Zotero Desktop, then try again.") from exc

    @classmethod
    def _request(cls, path: str, **params: str) -> list[dict]:
        try:
            rows = json.loads(cls._read(path, "application/json", **params))
        except ValueError as exc:
            raise ZoteroError("Zotero returned invalid data.") from exc
        if not isinstance(rows, list):
            raise ZoteroError("Zotero returned invalid data.")
        return rows

    def collections(self) -> list[Collection]:
        data = {row["key"]: row["data"] for row in self._request("collections")}
        collections = []
        for key in data:
            names = []
            parents = set()
            current = key
            while current in data and current not in parents:
                parents.add(current)
                names.append(data[current]["name"])
                current = data[current].get("parentCollection")
            parent_key = data[key].get("parentCollection") if current not in parents else None
            collections.append(Collection(key, data[key]["name"], " / ".join(reversed(names)), parent_key or None))
        return sorted(collections, key=lambda collection: collection.path.casefold())

    def selected_references(self) -> dict[Collection, list[Reference]]:
        _, references = self.collection_contents()
        return references

    def collection_contents(self) -> tuple[list[Collection], dict[Collection, list[Reference]]]:
        """Return collection metadata and references from the workspace selection."""
        keys = self.selection.read()
        if not keys:
            return [], {}
        collections = self.collections()
        references = {
            collection: [self._reference(row) for row in self._items(collection.key)]
            for collection in collections if collection.key in keys
        }
        return collections, references

    def search(self, query: str, limit: int) -> list[dict]:
        matches: dict[str, dict] = {}
        for collection, references in self.selected_references().items():
            for reference in references:
                if reference.matches(query):
                    if reference.key not in matches:
                        matches[reference.key] = {**reference.metadata(), "collections": []}
                    matches[reference.key]["collections"].append(collection.path)
        return sorted(matches.values(), key=lambda row: row["title"].casefold())[:limit]

    def reference(self, key: str) -> dict:
        if not _KEY.fullmatch(key):
            raise ZoteroError("Use the item key returned by the literature search.")
        selected = self.selection.read()
        if selected:
            for collection in self.collections():
                if collection.key in selected:
                    for row in self._items(collection.key, itemKey=key, include="data,bibtex"):
                        if row["key"] == key:
                            return {**self._reference(row).metadata(), "bibtex": row.get("bibtex", "")}
        raise ZoteroError("That reference is unavailable in the selected collections.")

    def paper_pdf(self, collection: str, key: str) -> Path | None:
        """Find the first locally available PDF attached to a selected reference."""
        if not _KEY.fullmatch(key) or collection not in self.selection.read():
            raise ZoteroError("That reference is unavailable in the selected collections.")
        if not any(row["key"] == key for row in self._items(collection, itemKey=key)):
            raise ZoteroError("That reference is unavailable in the selected collections.")

        for row in self._request(f"items/{key}/children"):
            attachment = row["data"]
            if (attachment.get("parentItem") != key or attachment.get("itemType") != "attachment"
                    or attachment.get("contentType") != "application/pdf"
                    or attachment.get("linkMode") == "linked_url" or not _KEY.fullmatch(row["key"])):
                continue
            location = self._read(f"items/{row['key']}/file/view/url", "text/plain").decode("utf-8").strip()
            url = urlsplit(location)
            if url.scheme == "file" and url.netloc in ("", "localhost"):
                path = Path(url2pathname(url.path))
                if path.is_absolute() and path.is_file():
                    return path
        return None

    def _items(self, collection: str, **params: str) -> list[dict]:
        rows = self._request(f"collections/{collection}/items/top", **params)
        return [row for row in rows
                if collection in row["data"].get("collections", ())
                and row["data"]["itemType"] not in _NON_REFERENCES]

    @staticmethod
    def _reference(row: dict) -> Reference:
        data = row["data"]
        authors = tuple(person.get("name") or " ".join(filter(None, (person.get("firstName"), person.get("lastName"))))
                        for person in data.get("creators", ()))
        return Reference(
            key=row["key"], title=data.get("title") or "Untitled", authors=authors,
            date=data.get("date", ""), publication=data.get("publicationTitle", ""),
            abstract=data.get("abstractNote", ""), doi=data.get("DOI", ""), url=data.get("url", ""),
            tags=tuple(tag["tag"] for tag in data.get("tags", ())),
            date_added=data.get("dateAdded", ""), date_modified=data.get("dateModified", ""),
        )
