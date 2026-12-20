from __future__ import annotations

import re
import typing as t
from dataclasses import dataclass
from enum import auto
from enum import Enum

from ..datastructures.headers import Headers
from ..exceptions import RequestEntityTooLarge
from ..http import parse_options_header


class Event:
    pass


@dataclass(frozen=True)
class Preamble(Event):
    data: bytes


@dataclass(frozen=True)
class Field(Event):
    name: str
    headers: Headers


@dataclass(frozen=True)
class File(Event):
    name: str
    filename: str
    headers: Headers


@dataclass(frozen=True)
class Data(Event):
    data: bytes
    more_data: bool


@dataclass(frozen=True)
class Epilogue(Event):
    data: bytes


class NeedData(Event):
    pass


NEED_DATA = NeedData()


class State(Enum):
    PREAMBLE = auto()
    PART = auto()
    DATA = auto()
    DATA_START = auto()
    EPILOGUE = auto()
    COMPLETE = auto()


# Multipart line breaks MUST be CRLF (\r\n) by RFC-7578, except that
# many implementations break this and either use CR or LF alone.
LINE_BREAK = b"(?:\r\n|\n|\r)"
BLANK_LINE_RE = re.compile(b"(?:\r\n\r\n|\r\r|\n\n)", re.MULTILINE)
LINE_BREAK_RE = re.compile(LINE_BREAK, re.MULTILINE)
# Header values can be continued via a space or tab after the linebreak, as
# per RFC2231
HEADER_CONTINUATION_RE = re.compile(b"%s[ \t]" % LINE_BREAK, re.MULTILINE)
# This must be long enough to contain any line breaks plus any
# additional boundary markers (--) such that they will be found in a
# subsequent search
SEARCH_EXTRA_LENGTH = 8


class MultipartDecoder:
    """Decodes a multipart message as bytes into Python events.

    The part data is returned as available to allow the caller to save
    the data from memory to disk, if desired.

    .. versionchanged:: 3.1.4
        Handle chunks that split a``\r\n`` sequence.
    """

    def __init__(
        self,
        boundary: bytes,
        max_form_memory_size: int | None = None,
        *,
        max_parts: int | None = None,
    ) -> None:
        self.buffer = bytearray()
        self.complete = False
        self.max_form_memory_size = max_form_memory_size
        self.max_parts = max_parts
        self.state = State.PREAMBLE
        self.boundary = boundary

        # Note in the below \h i.e. horizontal whitespace is used
        # as [^\S\n\r] as \h isn't supported in python.

        # The preamble must end with a boundary where the boundary is
        # prefixed by a line break, RFC2046. Except that many
        # implementations including Werkzeug's tests omit the line
        # break prefix. In addition the first boundary could be the
        # epilogue boundary (for empty form-data) hence the matching
        # group to understand if it is an epilogue boundary.
        self.preamble_re = re.compile(
            rb"%s?--%s(--[^\S\n\r]*%s?|[^\S\n\r]*%s)"
            % (LINE_BREAK, re.escape(boundary), LINE_BREAK, LINE_BREAK),
            re.MULTILINE,
        )
        # A boundary must include a line break prefix and suffix, and
        # may include trailing whitespace. In addition the boundary
        # could be the epilogue boundary hence the matching group to
        # understand if it is an epilogue boundary.
        self.boundary_re = re.compile(
            rb"%s--%s(--[^\S\n\r]*%s?|[^\S\n\r]*%s)"
            % (LINE_BREAK, re.escape(boundary), LINE_BREAK, LINE_BREAK),
            re.MULTILINE,
        )
        self._search_position = 0
        self._parts_decoded = 0

    def receive_data(self, data: bytes | None) -> None:
        if data is None:
            self.complete = True
        elif (
            self.max_form_memory_size is not None
            and len(self.buffer) + len(data) > self.max_form_memory_size
        ):
            # Ensure that data within single event does not exceed limit.
            # Also checked across accumulated events in MultiPartParser.
            raise RequestEntityTooLarge()
        else:
            self.buffer.extend(data)

    def next_event(self) -> Event:
        event: Event = NEED_DATA
        if self.state == State.PREAMBLE:
            match = self.preamble_re.search(self.buffer, self._search_position)

            if (
                match is not None
                and not self.complete
                and match.end() == len(self.buffer)
                and (
                    self.buffer.endswith(b"\r")
                    or match.group(1).startswith(b"--")
                )
            ):
                # The trailing \r may be half of a \r\n line break,
                # and a closing delimiter may be followed by more
                # transport padding.
                match = None

            if match is not None:
                if match.group(1).startswith(b"--"):
                    self.state = State.EPILOGUE
                else:
                    self.state = State.PART
                data = bytes(self.buffer[: match.start()])
                del self.buffer[: match.end()]
                event = Preamble(data=data)
                self._search_position = 0
            else:
                # Resume searching at the earliest suffix that could
                # still become a boundary delimiter once more data
                # arrives. This includes a complete boundary followed
                # by transport padding whose line break has not
                # arrived yet, which may be longer than the boundary.
                self._search_position = self._partial_delimiter_index(
                    self.buffer, require_line_break=False
                )

        elif self.state == State.PART:
            match = BLANK_LINE_RE.search(self.buffer, self._search_position)

            if (
                match is not None
                and not self.complete
                and match.end() == len(self.buffer)
                and self.buffer.endswith(b"\r")
            ):
                # The next byte may extend the blank line, for
                # example \r\r followed by \n, which changes which
                # line break starts the part data.
                self._search_position = match.start()
                match = None

            if match is not None:
                headers = self._parse_headers(self.buffer[: match.start()])
                # The final header ends with a single CRLF, however a
                # blank line indicates the start of the
                # body. Therefore the end is after the first CRLF.
                headers_end = (match.start() + match.end()) // 2
                del self.buffer[:headers_end]

                if "Content-Disposition" not in headers:
                    raise ValueError("Missing Content-Disposition header")

                disposition, extra = parse_options_header(
                    headers["Content-Disposition"]
                )
                name = t.cast(str, extra.get("name"))
                filename = extra.get("filename")
                if filename is not None:
                    event = File(
                        filename=filename,
                        headers=headers,
                        name=name,
                    )
                else:
                    event = Field(
                        headers=headers,
                        name=name,
                    )
                self.state = State.DATA_START
                self._search_position = 0
                self._parts_decoded += 1

                if self.max_parts is not None and self._parts_decoded > self.max_parts:
                    raise RequestEntityTooLarge()
            elif not (
                self._search_position
                and BLANK_LINE_RE.match(self.buffer, self._search_position)
            ):
                # Update the search start position to be equal to the
                # current buffer length (already searched) minus a
                # safe buffer for part of the search target.
                self._search_position = max(0, len(self.buffer) - SEARCH_EXTRA_LENGTH)

        elif self.state == State.DATA_START:
            data, del_index, more_data = self._parse_data(self.buffer, start=True)
            del self.buffer[:del_index]

            if del_index or not more_data:
                event = Data(data=data, more_data=more_data)

            if more_data and del_index:
                self.state = State.DATA

        elif self.state == State.DATA:
            data, del_index, more_data = self._parse_data(self.buffer, start=False)
            del self.buffer[:del_index]
            if data or not more_data:
                event = Data(data=data, more_data=more_data)

        elif self.state == State.EPILOGUE and self.complete:
            event = Epilogue(data=bytes(self.buffer))
            del self.buffer[:]
            self.state = State.COMPLETE

        if self.complete and isinstance(event, NeedData):
            raise ValueError(f"Invalid form-data cannot parse beyond {self.state}")

        return event

    def _parse_headers(self, data: bytes | bytearray) -> Headers:
        headers: list[tuple[str, str]] = []
        # Merge the continued headers into one line
        data = HEADER_CONTINUATION_RE.sub(b" ", data)
        # Now there is one header per line
        for line in data.splitlines():
            line = line.strip(b" \t")

            if line != b"":
                name, _, value = line.decode().partition(":")
                headers.append((name.strip(" \t"), value.strip(" \t")))
        return Headers(headers)

    def _parse_data(
        self, data: bytes | bytearray, *, start: bool
    ) -> tuple[bytes, int, bool]:
        # Body parts must start with CRLF (or CR or LF)
        if start:
            boundary_match = self.boundary_re.search(data)

            if (
                not self.complete
                and (
                    boundary_match is None
                    or (
                        boundary_match.end() == len(data)
                        and (
                            data.endswith(b"\r")
                            or boundary_match.group(1).startswith(b"--")
                        )
                    )
                )
                and self._partial_delimiter_index(data) == 0
            ):
                # The whole buffer could still become a delimiter,
                # for example an empty part whose closing boundary
                # has only partially arrived. The initial line break
                # is part of that delimiter, so don't consume it yet.
                return b"", 0, True

            match = LINE_BREAK_RE.match(data)
            data_start = t.cast(t.Match[bytes], match).end()
        else:
            data_start = 0

        if self.buffer.find(b"--" + self.boundary) == -1:
            # No complete boundary in the buffer, but there may be
            # a partial boundary at the end.
            data_end = del_index = (
                self._partial_delimiter_index(data[data_start:]) + data_start
            )
            more_data = True
        else:
            match = self.boundary_re.search(data)

            if (
                match is not None
                and not self.complete
                and match.end() == len(data)
                and (data.endswith(b"\r") or match.group(1).startswith(b"--"))
            ):
                # The trailing \r may be half of a \r\n line break,
                # and a closing delimiter may be followed by more
                # transport padding.
                match = None

            if match is not None:
                if match.group(1).startswith(b"--"):
                    self.state = State.EPILOGUE
                else:
                    self.state = State.PART
                data_end = match.start()
                del_index = match.end()
            else:
                data_end = del_index = (
                    self._partial_delimiter_index(data[data_start:]) + data_start
                )
            more_data = match is None
        return bytes(data[data_start:data_end]), del_index, more_data

    def _partial_delimiter_index(
        self, data: bytes | bytearray, *, require_line_break: bool = True
    ) -> int:
        """Return the earliest index from which the remaining data could
        still become a boundary delimiter once more data arrives.

        Data before this index is safe to emit. A partial delimiter may
        be a split line break, a split ``--boundary`` marker, or a
        complete marker followed by transport padding or a split
        closing ``--`` whose line break has not arrived yet. The
        padding may be arbitrarily long, so this cannot be based only
        on a fixed-size tail window.
        """
        marker = b"--" + self.boundary
        candidates: set[int] = set()

        # A split line break or marker must start within a bounded
        # tail of the data.
        tail_start = max(0, len(data) - len(marker) - SEARCH_EXTRA_LENGTH)
        candidates.update(range(tail_start, len(data)))

        # A complete marker followed by padding may start much
        # earlier. Only the last occurrence can still be completed by
        # future data, since anything after an earlier occurrence
        # would already determine whether it was a delimiter.
        marker_index = data.rfind(marker)

        if marker_index != -1:
            candidates.add(marker_index)

            # The delimiter may start with the line break before the
            # marker.
            if marker_index >= 2 and data[marker_index - 2 : marker_index] == b"\r\n":
                candidates.add(marker_index - 2)
            elif marker_index >= 1 and data[marker_index - 1] in b"\r\n":
                candidates.add(marker_index - 1)

        for index in sorted(candidates):
            if self._is_partial_delimiter(
                bytes(data[index:]), marker, require_line_break=require_line_break
            ):
                return index

        return len(data)

    @staticmethod
    def _is_partial_delimiter(
        data: bytes, marker: bytes, *, require_line_break: bool
    ) -> bool:
        """Check whether ``data`` is a prefix of a boundary delimiter:
        an optional or required line break, the ``--boundary``
        marker, then either closing ``--`` and padding, or padding,
        then a line break.
        """
        if data.startswith(b"\r\n"):
            data = data[2:]
        elif data[:1] in {b"\r", b"\n"}:
            if data == b"\r":
                # Could become a ``\r\n`` line break or a ``\r``
                # line break followed by the marker.
                return True

            data = data[1:]
        elif require_line_break:
            return False

        if len(data) <= len(marker):
            return marker.startswith(data)

        if not data.startswith(marker):
            return False

        rest = data[len(marker) :]

        if rest == b"-":
            # Could become the closing ``--``.
            return True

        if rest.startswith(b"--"):
            rest = rest[2:]

        # Transport padding, then a line break which may be split.
        # ``[^\S\n\r]`` in the delimiter regex is space, tab, form
        # feed, and vertical tab.
        rest = rest.lstrip(b" \t\f\v")
        return rest in {b"", b"\r", b"\n", b"\r\n"}


class MultipartEncoder:
    """Used by the test client to create a multipart body. This is not secure
    and must only be used during testing, never in applications.

    :meta private:
    """

    def __init__(self, boundary: bytes) -> None:
        self.boundary = boundary
        self.state = State.PREAMBLE

    def send_event(self, event: Event) -> bytes:
        if isinstance(event, Preamble) and self.state == State.PREAMBLE:
            self.state = State.PART
            return event.data
        elif isinstance(event, (Field, File)) and self.state in {
            State.PREAMBLE,
            State.PART,
            State.DATA,
        }:
            data = b"\r\n--" + self.boundary + b"\r\n"
            data += b'Content-Disposition: form-data; name="%s"' % event.name.encode()
            if isinstance(event, File):
                data += b'; filename="%s"' % event.filename.encode()
            data += b"\r\n"
            for name, value in t.cast(Field, event).headers:
                if name.lower() != "content-disposition":
                    data += f"{name}: {value}\r\n".encode()
            self.state = State.DATA_START
            return data
        elif isinstance(event, Data) and self.state == State.DATA_START:
            self.state = State.DATA
            if len(event.data) > 0:
                return b"\r\n" + event.data
            else:
                return event.data
        elif isinstance(event, Data) and self.state == State.DATA:
            return event.data
        elif isinstance(event, Epilogue):
            self.state = State.COMPLETE
            return b"\r\n--" + self.boundary + b"--\r\n" + event.data
        else:
            raise ValueError(f"Cannot generate {event} in state: {self.state}")
