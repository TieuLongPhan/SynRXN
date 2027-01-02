"""Read-only Python access to the portable SynRXN DuckDB database."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping, Sequence

from synrxn.access.query import _quote_identifier, _require_duckdb
from synrxn.reconstruction.catalogue.compact import CLASSIFICATION_PAIRS
from synrxn.reconstruction.catalogue.storage import SCHEMA


@dataclass(frozen=True)
class _Panel:
    task: str
    name: str
    sources: tuple[tuple[str, str], ...]
    view: str | None = None
    splits: tuple[tuple[str, str], ...] = ()
    inputs: tuple[str, ...] | None = None


_SNAR = (("coverage", "solution_context/snar_solution_context"),)
_CYCLOADDITION = (("coverage", "solution_context/cycloadd_solution_context"),)
_GOLDEN = (("canonical", "aam/golden"),)
_NATCOMM = (("canonical", "aam/natcomm"),)
_CATECHOL = (("expansion", "C06/catechol"),)
_ENERGY_SPLITS = (("source", "source_split"), ("proposed", "proposed_split"))
_SOURCE_SPLIT = (("source", "split"),)
_PANELS = (
    _Panel("activation_barrier", "snar", _SNAR, "snar", _ENERGY_SPLITS),
    _Panel("activation_barrier", "snar_reaction_only", _SNAR, "snar_reaction_only",
           _ENERGY_SPLITS, ("reaction_smiles",)),
    _Panel("activation_barrier", "cycloaddition", _CYCLOADDITION, "cycloaddition_activation_barrier", _ENERGY_SPLITS),
    _Panel("reaction_energetics", "cycloaddition", _CYCLOADDITION, "cycloaddition_reaction_energetics", _ENERGY_SPLITS),
    _Panel("atom_mapping", "golden", _GOLDEN),
    _Panel("atom_mapping", "golden_only", _GOLDEN + _NATCOMM, "atom_mapping_golden_only"),
    _Panel("atom_mapping", "natcomm", _NATCOMM + _GOLDEN, "atom_mapping_natcomm"),
    *(_Panel("activation_barrier", name, (("canonical", f"property/{name}"),),
             splits=_SOURCE_SPLIT if name != "e2sn2" else ()) for name in ("e2", "sn2", "e2sn2")),
    *(_Panel("reaction_classification", f"{source}_{variant}", (("canonical", f"classification/{source}_{suffix}"),),
             splits=_SOURCE_SPLIT) for source in CLASSIFICATION_PAIRS
      for variant, suffix in (("balanced", "b"), ("unbalanced", "u"))),
    *(_Panel(task, name, sources, name, splits)
      for task in ("product_distribution", "sequential_optimization")
      for name, sources, splits in (
          ("catechol", _CATECHOL, _SOURCE_SPLIT),
          ("catechol_single_solvent", (("expansion", "C06/single_solvent"),) + _CATECHOL,
           _SOURCE_SPLIT + (("full_panel", "full_panel_split"),)),
      )),
)


_SPLIT_PRIORITY = ("split", "source_split", "upstream_split", "native_split",
                   "proposed_split", "derived_split", "synrxn_split", "full_panel_split")


def _split_schemes(columns: dict[str, bool]) -> tuple[tuple[str, str], ...]:
    """Name the split columns of a table that hold assignments.

    :param columns: Split column names, each with whether it has any value.
    :return: Scheme names with their columns. ``split`` and ``source_split`` are
        both the ``source`` scheme, and a name without ``_split`` is the prefix.
    """
    schemes: dict[str, str] = {}
    for column in sorted((c for c, filled in columns.items() if filled), key=_SPLIT_PRIORITY.index):
        name = "source" if column == "split" else column.removesuffix("_split")
        schemes.setdefault(name, column)
    return tuple(schemes.items())


def _panel_metadata(panel: _Panel, sources: list[dict]) -> dict:
    main = sources[0]
    binding = main["binding_json"]
    contract = dict(binding.get("task_fields", {}).get(panel.task, {}))
    if panel.inputs is not None:
        contract["inputs"] = list(panel.inputs)
    target_units = binding.get("target_units", {})
    contract_units = {target: target_units[target] for target in contract.get("targets", []) if target in target_units}
    return {
        "family_id": main["family_id"], "task": panel.task, "panel": panel.name, "split_schemes": dict(panel.splits),
        "counting_unit": main["counting_unit"], "sources": sources, "task_fields": contract,
        "target_units": contract_units,
    }


class DatabaseSelection:
    """Rows from a source table or a named evaluation panel.

    Create a selection with :meth:`Database.table` or
    :meth:`Database.examples`. Keep the database open while reading rows.
    The ``metadata`` dictionary contains database build information and
    source-table entries. For a panel it also records the task, split,
    counting unit, and any recorded input, target and unit definitions.

    Filters map column names to values. All conditions must match, and
    ``None`` selects SQL NULL.
    """

    def __init__(self, connection, relation: str, metadata: dict, split_filter: tuple[str, str] | None = None):
        self._connection = connection
        self._relation = relation
        self._split_filter = split_filter
        self.metadata = metadata

    def _relation_schema(self, connection):
        relation = connection.sql(f"SELECT * FROM {self._relation} LIMIT 0")
        return dict(zip(relation.columns, map(str, relation.types)))

    def schema(self) -> dict[str, str]:
        """Inspect columns without loading rows.

        :return: A mapping of column names to DuckDB type names in column order.
        """
        return self._relation_schema(self._connection)

    def _from_where(self, filters, available):
        unknown = set(filters or {}) - set(available)
        if unknown:
            raise KeyError(f"Unknown columns: {sorted(unknown)}")
        clause = f"FROM {self._relation}"
        predicates = list((filters or {}).items())
        if self._split_filter is not None:
            predicates.append(self._split_filter)
        if predicates:
            where = " AND ".join(f"{_quote_identifier(name)} IS NOT DISTINCT FROM ?" for name, _ in predicates)
            clause += f" WHERE {where}"
        return clause, [value for _, value in predicates]

    def count(self, *, filters: Mapping[str, object] | None = None) -> int:
        """Count the rows that match the selection and its filters.

        Panel counts respect the split chosen in :meth:`Database.examples`.
        Each matching row contributes one to the count, even if it shares a
        reaction or observation with another row.

        :param filters: Column values to match before counting.
        :return: The number of matching rows.
        :raises KeyError: A filter names an unknown column.
        """
        clause, params = self._from_where(filters, self.schema())
        return self._connection.execute(f"SELECT count(*) {clause}", params).fetchone()[0]

    def _select(self, connection, columns, filters, limit, order_by, descending):
        available = self._relation_schema(connection)
        selected = list(columns) if columns is not None else list(available)
        ordering = [order_by] if isinstance(order_by, str) else list(order_by or ())
        if not selected:
            raise ValueError("Select at least one column")
        unknown = (set(selected) | set(ordering)) - available.keys()
        if unknown:
            raise KeyError(f"Unknown columns: {sorted(unknown)}")
        clause, params = self._from_where(filters, available)
        sql = f"SELECT {', '.join(map(_quote_identifier, selected))} {clause}"
        if ordering:
            direction = "DESC" if descending else "ASC"
            ordered_columns = [f"{_quote_identifier(column)} {direction} NULLS LAST" for column in ordering]
            sql += " ORDER BY " + ", ".join(ordered_columns)
        if limit is not None:
            if limit < 0:
                raise ValueError("limit must be non-negative")
            sql += " LIMIT ?"
            params.append(limit)
        return connection.execute(sql, params)

    def to_pandas(self, *, columns: Sequence[str] | None = None,
                  filters: Mapping[str, object] | None = None, limit: int | None = None,
                  order_by: str | Sequence[str] | None = None, descending: bool = False):
        """Load matching rows into a pandas DataFrame.

        Text columns retain their recorded spelling, including leading zeros
        and numeric values stored as text. Sorting uses the stored types.

        :param columns: Column names to return in the requested order.
            Omit to return all columns.
        :param filters: Column values to match before loading.
        :param limit: Maximum number of returned rows. Omit for all matches.
        :param order_by: A column name or a sequence of sort keys. Include a
            unique key for repeatable previews. Without sorting, order is unspecified.
        :param descending: Sort each named key in descending order when true.
            NULLs sort last in either direction.
        :return: A DataFrame with selection metadata in ``attrs["synrxn"]``.
        :raises KeyError: An output, filter or sort column is unknown.
        :raises ValueError: The column list is empty or the limit is negative.
        """
        frame = self._select(self._connection, columns, filters, limit, order_by, descending).fetchdf()
        frame.attrs["synrxn"] = self.metadata
        return frame

    def to_arrow_batches(self, *, columns: Sequence[str] | None = None,
                         filters: Mapping[str, object] | None = None,
                         limit: int | None = None, batch_size: int = 50_000,
                         order_by: str | Sequence[str] | None = None, descending: bool = False):
        """Read matching rows as a stream of Arrow record batches.

        Iterate inside the database context. Read the source and split
        information from the selection's ``metadata`` attribute.
        Column selection, filters and sorting follow :meth:`to_pandas`.

        :param columns: Columns to return. The default includes every column.
        :param filters: Column values to match before streaming.
        :param limit: Maximum number of rows across all batches.
        :param batch_size: Maximum number of rows per batch. Must be positive.
        :param order_by: One or more column names to sort by.
        :param descending: Apply descending order to each sort key when true.
            NULLs sort last.
        :yield: Arrow RecordBatch objects in query order.
        :raises KeyError: An output, filter or sort column is unknown.
        :raises ValueError: The batch size, column list or row limit is invalid.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        with self._connection.cursor() as cursor:
            result = self._select(cursor, columns, filters, limit, order_by, descending)
            to_reader = getattr(result, "to_arrow_reader", None) or result.fetch_record_batch
            with to_reader(batch_size) as reader:
                yield from reader


class Database:
    """Read a local SynRXN DuckDB database.

    Use :func:`open_database` in a ``with`` block to close the connection
    when the block ends. The ``info`` dictionary contains the build metadata,
    including the schema, software version, release scope and storage mode.
    """

    def __init__(self, path: str | Path):
        duckdb = _require_duckdb()
        self._connection = duckdb.connect(
            str(Path(path).expanduser().resolve(strict=True)), read_only=True,
            config={"enable_external_access": "false"},
        )
        try:
            self._relations = set(self._connection.execute(
                "SELECT table_schema, table_name FROM information_schema.tables"
            ).fetchall())
            if ("catalog", "build_info") not in self._relations:
                raise ValueError("Expected a SynRXN DuckDB database")
            self.info = {key: json.loads(value) for key, value in self._connection.execute(
                "SELECT key, value_json FROM catalog.build_info"
            ).fetchall()}
            if self.info.get("schema") != SCHEMA:
                raise ValueError(f"Unsupported database schema: {self.info.get('schema')!r}")
        except Exception:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        """Close the database and its selections."""
        self._connection.close()

    def _rows(self, sql, params=()):
        result = self._connection.execute(sql, params)
        columns = [column[0] for column in result.description]
        return [{key: json.loads(value) if key.endswith("_json") and value is not None else value
                 for key, value in zip(columns, row)} for row in result.fetchall()]

    def families(self):
        """List the scientific families in the database.

        :return: Family entries sorted by ``family_id``. Each entry
            includes a title and decoded ``metadata_json``.
        """
        return self._rows("SELECT * FROM catalog.families ORDER BY family_id")

    def tasks(self, *, family: str | None = None):
        """Find the scientific tasks in a family or in the entire database.

        :param family: A family ID from :meth:`families`.
        :return: Task entries sorted by family ID and task ID. Each entry
            includes its title and task metadata.
        """
        return self._rows(
            "SELECT * FROM catalog.tasks WHERE (? IS NULL OR family_id = ?) ORDER BY family_id, task_id",
            [family, family],
        )

    def tables(self, *, family: str | None = None, task: str | None = None, admitted: bool | None = None):
        """List source tables by family, task or release admission.

        Each ``(namespace, table_key)`` pair appears once. When a task is
        given, entries also describe each table's role and counting unit
        for that task.

        :param family: A family ID from :meth:`families`.
        :param task: A task ID from :meth:`tasks`.
        :param admitted: Use ``True`` for entries cleared for redistribution,
            ``False`` for held entries, or ``None`` for both.
        :return: Catalog entries with table identifiers, row counts and source
            terms. In a metadata-only build, entries can be admitted and have
            no stored rows available to read.
        """
        if task is not None:
            return self._bound_tables(task, family, admitted)
        return self._rows("""
            SELECT d.* FROM catalog.dataset_tables d
            WHERE (? IS NULL OR d.release_admitted = ?)
              AND (? IS NULL OR EXISTS (
                  SELECT 1 FROM catalog.task_table_bindings b
                  WHERE b.namespace = d.namespace AND b.table_key = d.table_key AND b.family_id = ?
              ))
            ORDER BY d.namespace, d.table_key
        """, [admitted, admitted, family, family])

    def _bound_tables(self, task, family=None, admitted=None):
        return self._rows("""
            SELECT d.*, b.family_id, b.task_id, b.role, b.counting_unit, b.qualification, b.binding_json
            FROM catalog.dataset_tables d JOIN catalog.task_table_bindings b USING (namespace, table_key)
            WHERE (? IS NULL OR b.task_id = ?)
              AND (? IS NULL OR b.family_id = ?)
              AND (? IS NULL OR d.release_admitted = ?)
            ORDER BY b.task_id, d.namespace, d.table_key
        """, [task, task, family, family, admitted, admitted])

    def external_assets(self):
        """Find native files distributed separately from the database.

        :return: Entries with the recorded path, byte size and SHA-256.
            An empty list indicates that the database declares no external files.
        """
        if ("catalog", "external_assets") not in self._relations:
            return []
        return self._rows("SELECT * FROM catalog.external_assets ORDER BY path")

    @staticmethod
    def _readable(source):
        return source["release_admitted"] and source["view_status"] in {"materialized_table", "internal_view"}

    def table(self, namespace: str, key: str):
        """Select a prepared source table.

        :param namespace: The table's namespace, such as ``"canonical"``.
        :param key: The table key from :meth:`tables`, such as ``"yield/hitea"``.
        :return: A :class:`DatabaseSelection` with the recorded source fields.
        :raises KeyError: The table is unknown, held or lacks an in-database
            relation that this interface can read.
        """
        sources = self._rows(
            "SELECT * FROM catalog.dataset_tables WHERE namespace = ? AND table_key = ?", [namespace, key],
        )
        if not sources or not self._readable(sources[0]):
            raise KeyError(f"Source table unavailable in this database: {namespace}:{key}")
        source = sources[0]
        return DatabaseSelection(self._connection, f"data.{_quote_identifier(source['view_name'])}",
                                 {"database": self.info, "sources": sources})

    def _split_columns(self, view_name):
        """Find the split columns of a source table that contain assignments."""
        cache = self.__dict__.setdefault("_split_column_cache", {})
        if view_name not in cache:
            names = [row[0] for row in self._connection.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = 'data' AND table_name = ?", [view_name]).fetchall()]
            found = [name for name in names if name in _SPLIT_PRIORITY]
            filled = {}
            if found:
                counts = self._connection.execute(
                    "SELECT " + ", ".join(f"count({_quote_identifier(name)})" for name in found)
                    + f" FROM data.{_quote_identifier(view_name)}").fetchone()
                filled = {name: count > 0 for name, count in zip(found, counts)}
            cache[view_name] = filled
        return cache[view_name]

    def _panels(self, task, family=None):
        sources = {(row["task_id"], row["namespace"], row["table_key"]): row
                   for row in self._bound_tables(task, family) if self._readable(row)}
        used = set()
        for panel in _PANELS:
            keys = [(panel.task, *source) for source in panel.sources]
            view_exists = panel.view is None or ("evaluation", panel.view) in self._relations
            if view_exists and all(key in sources for key in keys):
                used.update(keys)
                yield panel, [sources[key] for key in keys]
        # Every other table with split assignments is a panel of its own.
        names: dict[str, int] = {}
        candidates = []
        for key, row in sources.items():
            if key in used or row["role"] != "primary":
                continue
            schemes = _split_schemes(self._split_columns(row["view_name"]))
            if schemes:
                candidates.append((key, row, schemes))
        for key, row, schemes in candidates:
            name = "_".join(key[2].split("/")[-2:] if key[2].count("/") > 1 else key[2].split("/")[-1:])
            yield _Panel(key[0], name, ((key[1], key[2]),), splits=schemes), [row]

    def panels(self, *, family: str | None = None, task: str | None = None):
        """Find named evaluation panels that can be read from this database.

        A panel identifies a scoring population or an input variant for a task.
        A few panels are defined by hand because they join or filter tables.
        Every other primary table that records split assignments is a panel
        named after its table key.

        :param family: An optional family ID.
        :param task: An optional task ID.
        :return: Panel entries with the task, panel name, counting unit, sources
            and a ``split_schemes`` mapping from scheme names to column names.
        """
        return [_panel_metadata(panel, sources) for panel, sources in self._panels(task, family)]

    def examples(self, *, task: str, panel: str, split: str | None = None, split_scheme: str | None = None):
        """Select an evaluation panel and optionally restrict it to one split.

        The split applies to all reads and counts from the selection.
        Additional row filters can narrow the selection further.

        :param task: The task ID reported by :meth:`panels`.
        :param panel: The panel name under that task.
        :param split: A partition label as stored in the panel, such as
            ``"test"``. Omit to select every row in the panel.
        :param split_scheme: A scheme from the panel's ``split_schemes``
            mapping. Required when selecting a split.
        :return: A :class:`DatabaseSelection` with panel and split details.
        :raises KeyError: The panel is unavailable or the scheme is unknown.
        :raises ValueError: A split was given without its scheme.
        """
        for definition, sources in self._panels(task):
            if definition.name == panel:
                break
        else:
            raise KeyError(f"Evaluation panel unavailable in this database: {task}:{panel}")
        schemes = dict(definition.splits)
        if split is not None and split_scheme is None:
            raise ValueError("Choose a split_scheme when filtering by split")
        if split_scheme is not None and split_scheme not in schemes:
            raise KeyError(f"Unknown split scheme for {task}:{panel}: {split_scheme}")
        if definition.view:
            relation = f"evaluation.{_quote_identifier(definition.view)}"
        else:
            relation = f"data.{_quote_identifier(sources[0]['view_name'])}"
        split_filter = (schemes[split_scheme], split) if split is not None else None
        metadata = _panel_metadata(definition, sources)
        metadata.update(database=self.info, split=split, split_scheme=split_scheme)
        return DatabaseSelection(self._connection, relation, metadata, split_filter)


def open_database(path: str | Path) -> Database:
    """Open an existing SynRXN DuckDB database in read-only mode.

    Use the returned object as a context manager. Query admitted tables
    stored in the database and inspect the scientific catalog through the
    same connection.

    :param path: Path to an uncompressed ``synrxn.duckdb`` file.
    :return: An open :class:`Database`.
    :raises FileNotFoundError: The path does not exist.
    :raises ValueError: The file is a DuckDB database with a missing or
        unsupported SynRXN catalog schema.
    """
    return Database(path)
