from __future__ import annotations

import json
import shutil
import subprocess
import threading
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import openai
import pytest

import index

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


def make_media(path: Path, seconds: float = 2, *, audio: bool = True, video: bool = False) -> Path:
    """Create a test recording with ffmpeg: a tone and/or a test pattern."""
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]
    if audio:
        command += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={seconds}"]
    if video:
        command += ["-f", "lavfi", "-i", f"testsrc=size=64x64:rate=5:duration={seconds}", "-c:v", "mpeg4"]
    if audio:
        command += ["-ac", "2"]
    subprocess.run([*command, str(path)], check=True)
    return path


class FakeClient:
    """Stands in for openai.OpenAI and records what it was asked."""

    def __init__(self, texts=None, summary="A short summary.", fail_at=None):
        self.texts = texts
        self.summary = summary
        self.fail_at = fail_at
        self.uploads = []
        self.chat_requests = []
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self._transcribe))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._complete))

    def _transcribe(self, *, model, file):
        number = len(self.uploads)
        if self.fail_at == number:
            raise openai.OpenAIError("the service is unavailable")
        self.uploads.append({"model": model, "name": Path(file.name).name, "bytes": len(file.read())})
        text = self.texts[number] if self.texts is not None else f"part {number + 1}"
        return SimpleNamespace(text=text)

    def _complete(self, *, model, messages):
        self.chat_requests.append({"model": model, "messages": messages})
        if isinstance(self.summary, Exception):
            raise self.summary
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.summary))])


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """Run the tool inside tmp_path with a fake OpenAI client."""
    work = tmp_path / "work"
    temp = tmp_path / "temp"
    work.mkdir()
    temp.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("TMPDIR", str(temp))
    monkeypatch.setattr(index.tempfile, "tempdir", None)

    def run(*argv, client=None):
        fake = client or FakeClient()
        monkeypatch.setattr(index, "OpenAI", lambda **kwargs: fake)
        code = index.main([str(arg) for arg in argv])
        assert list(temp.iterdir()) == [], "temporary files were left behind"
        return code, fake

    run.dir = work
    return run


# --- splitting -----------------------------------------------------------


def test_split_audio_makes_mono_16khz_chunks(tmp_path):
    source = make_media(tmp_path / "talk.wav", seconds=7)
    out = tmp_path / "chunks"
    out.mkdir()

    chunks = index.split_audio(source, out, chunk_seconds=3)

    assert [chunk.name for chunk in chunks] == ["chunk_00000.wav", "chunk_00001.wav", "chunk_00002.wav"]
    durations = []
    for chunk in chunks:
        with wave.open(str(chunk)) as wav:
            assert (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) == (1, 16_000, 2)
            durations.append(wav.getnframes() / wav.getframerate())
    assert durations[0] == pytest.approx(3, abs=0.3)
    assert sum(durations) == pytest.approx(7, abs=0.1)


def test_default_chunks_fit_the_upload_limit(tmp_path):
    # 44.1 kHz stereo, like a typical recording: 5 minutes of it is ~53 MB as-is.
    source = make_media(tmp_path / "long.wav", seconds=index.DEFAULT_CHUNK_SECONDS + 5)
    assert source.stat().st_size > index.MAX_UPLOAD_BYTES
    out = tmp_path / "chunks"
    out.mkdir()

    chunks = index.split_audio(source, out, index.DEFAULT_CHUNK_SECONDS)

    assert len(chunks) == 2
    assert all(chunk.stat().st_size < index.MAX_UPLOAD_BYTES for chunk in chunks)


def test_longest_allowed_chunk_fits_the_upload_limit():
    assert index.MAX_CHUNK_SECONDS * index.BYTES_PER_SECOND + index.WAV_HEADER_BYTES < index.MAX_UPLOAD_BYTES
    assert index.DEFAULT_CHUNK_SECONDS <= index.MAX_CHUNK_SECONDS


def test_split_audio_reads_the_audio_track_of_a_video(tmp_path):
    source = make_media(tmp_path / "clip.mp4", seconds=2, video=True)
    out = tmp_path / "chunks"
    out.mkdir()

    chunks = index.split_audio(source, out, chunk_seconds=60)

    assert len(chunks) == 1
    with wave.open(str(chunks[0])) as wav:
        assert wav.getnframes() / wav.getframerate() == pytest.approx(2, abs=0.2)


def test_split_audio_reports_a_video_without_sound(tmp_path):
    source = make_media(tmp_path / "silent.mp4", audio=False, video=True)
    out = tmp_path / "chunks"
    out.mkdir()

    with pytest.raises(index.CliError, match="No audio track"):
        index.split_audio(source, out, chunk_seconds=60)


def test_split_audio_reports_unreadable_files(tmp_path):
    source = tmp_path / "broken.mp3"
    source.write_text("this is not audio")
    out = tmp_path / "chunks"
    out.mkdir()

    with pytest.raises(index.CliError, match="ffmpeg could not read broken.mp3"):
        index.split_audio(source, out, chunk_seconds=60)


def test_split_audio_drops_a_sliver_too_short_for_the_api(tmp_path):
    source = make_media(tmp_path / "talk.wav", seconds=2.03)
    out = tmp_path / "chunks"
    out.mkdir()

    chunks = index.split_audio(source, out, chunk_seconds=1)

    assert len(chunks) == 2


# --- command line --------------------------------------------------------


def test_transcribes_to_the_output_file(cli, capsys):
    make_media(cli.dir / "talk.wav", seconds=5)

    code, client = cli("talk.wav", "--chunk-size", "2")

    assert code == 0
    assert (cli.dir / "recognized.txt").read_text(encoding="utf-8") == "part 1 part 2 part 3"
    assert [upload["model"] for upload in client.uploads] == ["whisper-1"] * 3
    assert all(upload["name"].endswith(".wav") and upload["bytes"] > 0 for upload in client.uploads)
    assert client.chat_requests == []
    assert "Done! Output saved to recognized.txt" in capsys.readouterr().out


def test_transcribes_a_video(cli):
    make_media(cli.dir / "clip.mp4", video=True)

    code, client = cli("clip.mp4", "-o", "clip.txt")

    assert code == 0
    assert (cli.dir / "clip.txt").read_text(encoding="utf-8") == "part 1"


def test_writes_utf8_whatever_the_locale(cli, monkeypatch):
    make_media(cli.dir / "talk.wav")
    monkeypatch.setenv("LC_ALL", "C")
    monkeypatch.setenv("PYTHONUTF8", "0")

    code, _ = cli("talk.wav", client=FakeClient(texts=["今天天氣很好 — très bien"]))

    assert code == 0
    assert (cli.dir / "recognized.txt").read_bytes() == "今天天氣很好 — très bien".encode()


def test_appends_a_summary(cli):
    make_media(cli.dir / "talk.wav")

    code, client = cli("talk.wav", "--summarize", "--summary-model", "some-model")

    assert code == 0
    assert (cli.dir / "recognized.txt").read_text(encoding="utf-8") == (
        "part 1\n\n--- Summary ---\n\nA short summary."
    )
    request = client.chat_requests[0]
    assert request["model"] == "some-model"
    assert request["messages"][0]["role"] == "system"
    assert request["messages"][1] == {"role": "user", "content": "part 1"}


def test_skips_chunks_without_speech(cli):
    make_media(cli.dir / "talk.wav", seconds=5)

    code, _ = cli("talk.wav", "--chunk-size", "2", client=FakeClient(texts=["hello", "  ", "world"]))

    assert code == 0
    assert (cli.dir / "recognized.txt").read_text(encoding="utf-8") == "hello world"


def test_keeps_the_transcript_when_the_summary_fails(cli, capsys):
    make_media(cli.dir / "talk.wav")

    code, _ = cli("talk.wav", "-s", client=FakeClient(summary=openai.OpenAIError("context too long")))

    assert code == 1
    assert (cli.dir / "recognized.txt").read_text(encoding="utf-8") == "part 1"
    error = capsys.readouterr().err
    assert "Summarization failed: context too long" in error
    assert "Traceback" not in error


def test_reports_an_empty_summary(cli, capsys):
    make_media(cli.dir / "talk.wav")

    code, _ = cli("talk.wav", "-s", client=FakeClient(summary=None))

    assert code == 1
    assert (cli.dir / "recognized.txt").read_text(encoding="utf-8") == "part 1"
    assert "empty summary" in capsys.readouterr().err


def test_keeps_what_was_transcribed_before_a_failure(cli, capsys):
    make_media(cli.dir / "talk.wav", seconds=5)

    code, _ = cli("talk.wav", "--chunk-size", "2", client=FakeClient(fail_at=2))

    assert code == 1
    assert (cli.dir / "recognized.txt").read_text(encoding="utf-8") == "part 1 part 2"
    assert "kept in recognized.txt" in capsys.readouterr().err


def test_leaves_an_earlier_transcript_alone_when_nothing_was_transcribed(cli):
    make_media(cli.dir / "talk.wav")
    (cli.dir / "recognized.txt").write_text("yesterday's transcript")

    code, _ = cli("talk.wav", client=FakeClient(fail_at=0))

    assert code == 1
    assert (cli.dir / "recognized.txt").read_text() == "yesterday's transcript"


def test_refuses_to_overwrite_the_input(cli, capsys):
    source = make_media(cli.dir / "talk.wav")
    original = source.read_bytes()

    code, client = cli("talk.wav", "-o", "./talk.wav")

    assert code == 1
    assert source.read_bytes() == original
    assert client.uploads == []
    assert "output file is the input file" in capsys.readouterr().err


def test_checks_the_output_location_before_spending_money(cli, capsys):
    make_media(cli.dir / "talk.wav")

    code, client = cli("talk.wav", "-o", "missing-dir/out.txt")

    assert code == 1
    assert client.uploads == []
    assert "Output directory does not exist" in capsys.readouterr().err


def test_accepts_a_file_name_that_looks_like_an_option(cli):
    make_media(cli.dir / "talk.wav").rename(cli.dir / "-y.wav")

    code, _ = cli("--", "-y.wav")

    assert code == 0
    assert (cli.dir / "recognized.txt").read_text(encoding="utf-8") == "part 1"


def test_accepts_a_file_name_that_looks_like_a_url(cli):
    (cli.dir / "concat:a").mkdir()
    make_media(cli.dir / "talk.wav").rename(cli.dir / "concat:a" / "b.wav")

    code, _ = cli("concat:a/b.wav")

    assert code == 0


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["nope.wav"], "File not found: nope.wav"),
        (["notes.txt"], "Unsupported file format '.txt'"),
    ],
)
def test_rejects_bad_input(cli, capsys, argv, message):
    (cli.dir / "notes.txt").write_text("hello")

    code, client = cli(*argv)

    assert code == 1
    assert client.uploads == []
    assert message in capsys.readouterr().err


def test_requires_an_api_key(cli, capsys, monkeypatch):
    make_media(cli.dir / "talk.wav")
    monkeypatch.delenv("OPENAI_API_KEY")

    code, client = cli("talk.wav")

    assert code == 1
    assert client.uploads == []
    assert "OPENAI_API_KEY environment variable is not set" in capsys.readouterr().err


def test_reports_missing_ffmpeg(cli, capsys, monkeypatch):
    make_media(cli.dir / "talk.wav")
    monkeypatch.setenv("PATH", "")

    code, _ = cli("talk.wav")

    assert code == 1
    assert "ffmpeg was not found" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "-5", "abc", str(index.MAX_CHUNK_SECONDS + 1)])
def test_rejects_invalid_chunk_sizes(cli, value):
    make_media(cli.dir / "talk.wav")

    with pytest.raises(SystemExit) as exit_info:
        cli("talk.wav", f"--chunk-size={value}")

    assert exit_info.value.code == 2


# --- the real OpenAI client against a local stand-in server -----------------


class StubApi(BaseHTTPRequestHandler):
    requests: list = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        StubApi.requests.append((self.path, self.headers, body))
        if self.path.endswith("/audio/transcriptions"):
            reply = {"text": "hello from the stub"}
        else:
            reply = {
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "stub",
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "A summary."}}
                ],
            }
        payload = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def test_talks_to_the_api_with_the_real_client(monkeypatch, tmp_path):
    server = HTTPServer(("127.0.0.1", 0), StubApi)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    StubApi.requests = []
    try:
        make_media(tmp_path / "talk.wav")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        monkeypatch.setenv("no_proxy", "127.0.0.1")

        assert index.main(["talk.wav", "--summarize"]) == 0
    finally:
        server.shutdown()
        server.server_close()

    assert (tmp_path / "recognized.txt").read_text(encoding="utf-8") == (
        "hello from the stub\n\n--- Summary ---\n\nA summary."
    )
    (audio_path, audio_headers, audio_body), (chat_path, _, chat_body) = StubApi.requests
    assert audio_path == "/v1/audio/transcriptions"
    assert audio_headers["Authorization"] == "Bearer sk-test"
    assert audio_headers["Content-Type"].startswith("multipart/form-data")
    assert b'filename="chunk_00000.wav"' in audio_body
    assert b"whisper-1" in audio_body
    assert chat_path == "/v1/chat/completions"
    assert json.loads(chat_body)["messages"][1] == {"role": "user", "content": "hello from the stub"}
