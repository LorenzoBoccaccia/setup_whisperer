# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""A lap's frames held as one column per field.

As columns a lap is a fixed handful of arrays however long it runs, instead of
one object per frame for the garbage collector to walk.
"""

from __future__ import annotations

import array
import bisect
import dataclasses
import operator
import types
import typing
from collections.abc import Iterable, Iterator, Sequence
from functools import partial
from typing import Any, Callable, Dict, Generic, List, Optional, Tuple, Type, TypeVar, Union
from uuid import UUID

import numpy as np

from models.telemetry.field_defaults import declared_default

Frame = TypeVar("Frame")

_TYPECODES = {float: "d", int: "q", bool: "B"}

# A run column stores one value for many frames, so the value must not change
# under it: these are immutable, and a list is frozen to a tuple on the way in.
_IMMUTABLE_TYPES = (str, UUID)

# Field metadata: every frame holds exactly this many records in the list, or
# none, so the records are held as a column per record field.
ARITY = "arity"

# Field metadata: the field is held while the lap is live and left out when the
# lap is pickled, so a lap restored from storage reads it as its default.
TRANSIENT = "transient"


def _checked(stored: array.array, typecode: str) -> array.array:
    if not isinstance(stored, array.array) or stored.typecode != typecode:
        found = stored.typecode if isinstance(stored, array.array) else type(stored).__name__
        raise TypeError(f"a stored column of {found!r} is not an array of typecode {typecode!r}")
    return stored


def _as_is(value: Any) -> Any:
    return value


class _Numbers:
    """A number per frame."""

    __slots__ = ("_values", "_number_type")

    def __init__(self, number_type: type, stored: Optional[array.array] = None):
        typecode = _TYPECODES[number_type]
        self._values = array.array(typecode) if stored is None else _checked(stored, typecode)
        self._number_type = number_type

    def append(self, value: Any, index: int) -> None:
        self._values.append(value)

    def pad(self, index: int) -> None:
        self._values.append(0)

    def __getitem__(self, index: int) -> Any:
        return self._number_type(self._values[index])

    def to_numpy(self, count: int) -> np.ndarray:
        return np.array(self._values[:count], dtype=np.float64)

    def numeric_columns(self, count: int) -> Dict[str, np.ndarray]:
        return {"": self.to_numpy(count)}

    def state(self, count: int) -> array.array:
        return self._values[:count]


class _OptionalNumbers:
    """A number or None per frame."""

    __slots__ = ("_values", "_present", "_number_type")

    def __init__(self, number_type: type, stored: Optional[Tuple[array.array, array.array]] = None):
        typecode = _TYPECODES[number_type]
        if stored is None:
            self._values, self._present = array.array(typecode), array.array("B")
        else:
            self._values, self._present = _checked(stored[0], typecode), _checked(stored[1], "B")
        self._number_type = number_type

    def append(self, value: Any, index: int) -> None:
        present = value is not None
        self._values.append(value if present else 0)
        self._present.append(present)

    def pad(self, index: int) -> None:
        self.append(None, index)

    def __len__(self) -> int:
        return len(self._present)

    def __getitem__(self, index: int) -> Any:
        return self._number_type(self._values[index]) if self._present[index] else None

    def to_numpy(self, count: int) -> np.ndarray:
        values = np.array(self._values[:count], dtype=np.float64)
        values[np.frombuffer(self._present[:count], dtype=np.uint8) == 0] = np.nan
        return values

    def numeric_columns(self, count: int) -> Dict[str, np.ndarray]:
        return {"": self.to_numpy(count)}

    def state(self, count: int) -> Tuple[array.array, array.array]:
        return self._values[:count], self._present[:count]


class _Runs:
    """A value per frame, stored once for each run of consecutive frames sharing it."""

    __slots__ = ("_starts", "_values", "_freeze", "_thaw")

    def __init__(
        self,
        freeze: Callable[[Any], Any],
        thaw: Callable[[Any], Any],
        stored: Optional[Tuple[array.array, list]] = None,
    ):
        if stored is None:
            self._starts, self._values = array.array("q"), []
        else:
            self._starts, self._values = _checked(stored[0], "q"), list(stored[1])
        self._freeze = freeze
        self._thaw = thaw

    def append(self, value: Any, index: int) -> None:
        frozen = self._freeze(value)
        if not self._values or frozen != self._values[-1]:
            self._values.append(frozen)
            self._starts.append(index)

    def pad(self, index: int) -> None:
        """A padded slot is never read, so the run before it can cover it."""

    def __getitem__(self, index: int) -> Any:
        return self._thaw(self._values[bisect.bisect_right(self._starts, index) - 1])

    def to_numpy(self, count: int) -> np.ndarray:
        raise TypeError("a run column holds values, not numbers")

    def numeric_columns(self, count: int) -> Dict[str, np.ndarray]:
        return {}

    def state(self, count: int) -> Tuple[array.array, list]:
        runs = bisect.bisect_left(self._starts, count)
        return self._starts[:runs], self._values[:runs]


class _RecordLists:
    """A list of exactly `arity` records per frame, an empty list, or None.

    Every frame takes `arity` slots in each record field's column, padded when
    it has no records, so a frame's records start at its index times `arity`.
    """

    __slots__ = ("_arity", "_lengths", "_records")

    def __init__(
        self,
        schema: _Schema,
        arity: int,
        stored: Optional[Tuple[Tuple[array.array, array.array], Dict[str, Any]]] = None,
    ):
        self._arity = arity
        if stored is None:
            self._lengths = _OptionalNumbers(int)
            self._records = schema.new_records()
        else:
            lengths, records = stored
            self._lengths = _OptionalNumbers(int, lengths)
            self._records = schema.restored_records(len(self._lengths) * arity, records)

    def append(self, records: Optional[List[Any]], index: int) -> None:
        length = None if records is None else len(records)
        if length not in (None, 0, self._arity):
            raise ValueError(
                f"a frame holds {self._arity} {self._records.record_type.__name__} or none, not {length}"
            )
        first = index * self._arity
        if length:
            for slot, record in enumerate(records):
                self._records.append(record, first + slot)
        else:
            for slot in range(self._arity):
                self._records.pad(first + slot)
        self._lengths.append(length, index)

    def __getitem__(self, index: int) -> Optional[List[Any]]:
        length = self._lengths[index]
        if length is None:
            return None
        first = index * self._arity
        return [self._records[first + slot] for slot in range(length)]

    def to_numpy(self, count: int) -> np.ndarray:
        raise TypeError("a record list column holds records, not numbers")

    def numeric_columns(self, count: int) -> Dict[str, np.ndarray]:
        """A row per frame and a column per record, NaN across a frame holding no records."""
        without_records = self._lengths.to_numpy(count) != self._arity
        columns = {}
        for name, values in self._records.numeric_columns(count * self._arity).items():
            rows = values.reshape(count, self._arity)
            rows[without_records] = np.nan
            columns[f".{name}"] = rows
        return columns

    def state(self, count: int) -> Tuple[Tuple[array.array, array.array], Dict[str, Any]]:
        return self._lengths.state(count), self._records.state(count * self._arity)


def _optional_type(hint: Any) -> Optional[type]:
    """X for Optional[X], None for any other annotation."""
    arguments = typing.get_args(hint)
    if typing.get_origin(hint) in (Union, types.UnionType) and len(arguments) == 2 and type(None) in arguments:
        return next(argument for argument in arguments if argument is not type(None))
    return None


def _listed_type(record_type: type, name: str, hint: Any) -> type:
    """X for List[X] or Optional[List[X]]."""
    listed = _optional_type(hint) or hint
    if typing.get_origin(listed) is not list:
        raise TypeError(f"{record_type.__name__}.{name}: an arity is declared on {hint!r}, which is not a list")
    (element_type,) = typing.get_args(listed)
    return element_type


def _column_factory(record_type: type, field: dataclasses.Field, hint: Any) -> Callable[..., Any]:
    if ARITY in field.metadata:
        return partial(_RecordLists, _schema(_listed_type(record_type, field.name, hint)), field.metadata[ARITY])
    if hint in _TYPECODES:
        return partial(_Numbers, hint)
    optional = _optional_type(hint)
    if optional in _TYPECODES:
        return partial(_OptionalNumbers, optional)
    if typing.get_origin(hint) is list:
        return partial(_Runs, tuple, list)
    if (optional or hint) in _IMMUTABLE_TYPES:
        return partial(_Runs, _as_is, _as_is)
    raise TypeError(f"{record_type.__name__}.{field.name}: no column holds {hint!r}")


class _Records:
    """Records of one exact dataclass type, a column per field, each read back at its position."""

    __slots__ = ("_record_type", "_columns", "_persisted")

    def __init__(self, record_type: type, columns: Dict[str, Any], persisted: Tuple[str, ...]):
        self._record_type = record_type
        self._columns = columns
        self._persisted = persisted

    @property
    def record_type(self) -> type:
        return self._record_type

    def append(self, record: Any, position: int) -> None:
        if type(record) is not self._record_type:
            raise TypeError(f"columns of {self._record_type.__name__} cannot hold a {type(record).__name__}")
        for name, column in self._columns.items():
            column.append(getattr(record, name), position)

    def pad(self, position: int) -> None:
        for column in self._columns.values():
            column.pad(position)

    def __getitem__(self, position: int) -> Any:
        return self._record_type(**{name: column[position] for name, column in self._columns.items()})

    def column(self, name: str, count: int) -> np.ndarray:
        return self._columns[name].to_numpy(count)

    def numeric_columns(self, count: int) -> Dict[str, np.ndarray]:
        return {
            name + within: values
            for name, column in self._columns.items()
            for within, values in column.numeric_columns(count).items()
        }

    def state(self, count: int) -> Dict[str, Any]:
        return {name: self._columns[name].state(count) for name in self._persisted}


class _Schema:
    """The column each field of a dataclass is held in, derived from its annotations."""

    __slots__ = ("_record_type", "_fields", "_persisted")

    def __init__(self, record_type: type):
        hints = typing.get_type_hints(record_type)
        self._record_type = record_type
        self._fields = tuple(
            (field, _column_factory(record_type, field, hints[field.name]))
            for field in dataclasses.fields(record_type)
        )
        for field, _ in self._fields:
            if field.metadata.get(TRANSIENT) and declared_default(field) is dataclasses.MISSING:
                raise TypeError(f"{record_type.__name__}.{field.name}: a transient field needs a default to restore as")
        self._persisted = tuple(field.name for field, _ in self._fields if not field.metadata.get(TRANSIENT))

    def new_records(self) -> _Records:
        return _Records(
            self._record_type,
            {field.name: new_column() for field, new_column in self._fields},
            self._persisted,
        )

    def restored_records(self, count: int, stored: Dict[str, Any]) -> _Records:
        return _Records(
            self._record_type,
            {
                field.name: (
                    new_column(stored[field.name])
                    if field.name in stored
                    else self._defaulted_column(field, new_column, count)
                )
                for field, new_column in self._fields
            },
            self._persisted,
        )

    @staticmethod
    def _defaulted_column(field: dataclasses.Field, new_column: Callable[..., Any], count: int) -> Any:
        default = declared_default(field)
        if default is dataclasses.MISSING:
            raise ValueError(f"stored columns have no {field.name!r} column, and the field has no default")
        column = new_column()
        for index in range(count):
            column.append(default, index)
        return column


_SCHEMAS: Dict[type, _Schema] = {}


def columnar(record_type: Type[Frame]) -> Type[Frame]:
    """Class decorator: this dataclass may be held as columns.

    As a lap's frames in LapFrames, or as the records of a frame field whose
    metadata declares an ARITY. The columns are derived here, so a field no
    column can hold fails the import.
    """
    _SCHEMAS[record_type] = _Schema(record_type)
    return record_type


def _schema(record_type: type) -> _Schema:
    if record_type not in _SCHEMAS:
        raise TypeError(f"{record_type.__name__} is not @columnar")
    return _SCHEMAS[record_type]


class LapFrames(Sequence, Generic[Frame]):
    """A lap's frames of one exact type, each read back as a fresh frame.

    `append` writes every column before the count moves and a read resolves
    against the count, so a thread reading while another appends never sees
    half a frame.
    """

    __slots__ = ("_frames", "_count", "_latest")

    def __init__(self, frame_type: Type[Frame]):
        self._frames = _schema(frame_type).new_records()
        self._count = 0
        self._latest: Optional[Frame] = None

    @classmethod
    def of(cls, frame_type: Type[Frame], frames: Iterable[Frame]) -> "LapFrames[Frame]":
        lap_frames = cls(frame_type)
        for frame in frames:
            lap_frames.append(frame)
        return lap_frames

    @property
    def latest(self) -> Optional[Frame]:
        """The frame last appended: the object itself, not a copy."""
        return self._latest

    def append(self, frame: Frame) -> None:
        index = self._count
        self._frames.append(frame, index)
        self._latest = frame
        self._count = index + 1

    def __len__(self) -> int:
        return self._count

    def __getitem__(self, index: int) -> Frame:
        count = self._count
        position = operator.index(index)
        if position < 0:
            position += count
        if not 0 <= position < count:
            raise IndexError(f"frame {index} of a lap of {count}")
        return self._frames[position]

    def __iter__(self) -> Iterator[Frame]:
        return map(self.__getitem__, range(self._count))

    def column(self, name: str) -> np.ndarray:
        """Every frame's value of a numeric field as float64, NaN where it is None."""
        return self._frames.column(name, self._count)

    def numeric_columns(self) -> Dict[str, np.ndarray]:
        """Every numeric field as `column` gives it, transient ones included.

        A field holding a list of records gives one array per numeric record
        field, named `field.record_field`, one row per frame and column per record.
        """
        return self._frames.numeric_columns(self._count)

    def __getstate__(self) -> Tuple[type, int, Dict[str, Any]]:
        count = self._count
        return self._frames.record_type, count, self._frames.state(count)

    def __setstate__(self, state: Tuple[type, int, Dict[str, Any]]) -> None:
        frame_type, count, stored = state
        self._frames = _schema(frame_type).restored_records(count, stored)
        self._count = count
        self._latest = self[-1] if count else None

    def __repr__(self) -> str:
        return f"LapFrames({self._frames.record_type.__name__}, {self._count} frames)"
