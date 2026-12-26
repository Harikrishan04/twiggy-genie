"""Tests for voice input (SpeechRecognition) and read-aloud (speechSynthesis) in app/static/index.html."""

from html.parser import HTMLParser
from pathlib import Path
import re


INDEX_HTML = Path(__file__).resolve().parent.parent / "app" / "static" / "index.html"


class _ControlParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.elements_by_id: dict[str, tuple[str, dict[str, str | None]]] = {}
        self.form_stack: list[str | None] = []
        self.parents_by_id: dict[str, list[str | None]] = {}
        self.scripts: list[str] = []
        self._in_script = False
        self._script_buf: list[str] = []
        self.labels_for: dict[str, str] = {}
        self._label_stack: list[tuple[str | None, list[str]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        el_id = attr_map.get("id")
        if el_id:
            self.elements_by_id[el_id] = (tag, attr_map)
            self.parents_by_id[el_id] = list(self.form_stack)
        if tag == "form":
            self.form_stack.append(el_id)
        if tag == "script":
            self._in_script = True
            self._script_buf = []
        if tag == "label":
            self._label_stack.append((attr_map.get("for"), []))
        if tag == "input" and el_id and self._label_stack:
            # Implicit label wrapping input
            if self._label_stack[-1][0] is None:
                self._label_stack[-1] = (el_id, self._label_stack[-1][1])

    def handle_endtag(self, tag: str) -> None:
        if tag == "form" and self.form_stack:
            self.form_stack.pop()
        if tag == "script" and self._in_script:
            self.scripts.append("".join(self._script_buf))
            self._in_script = False
        if tag == "label" and self._label_stack:
            target, parts = self._label_stack.pop()
            if target:
                self.labels_for[target] = " ".join("".join(parts).split())

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._script_buf.append(data)
        if self._label_stack:
            self._label_stack[-1][1].append(data)


def _load_page() -> tuple[str, _ControlParser, str]:
    html = INDEX_HTML.read_text(encoding="utf-8")
    parser = _ControlParser()
    parser.feed(html)
    assert len(parser.scripts) == 1
    return html, parser, parser.scripts[0]


def _extract_js_block(script: str, start_marker: str) -> str:
    start = script.index(start_marker)
    brace_start = script.index("{", start)
    depth = 0
    i = brace_start
    while i < len(script):
        ch = script[i]
        if ch in ('"', "'", "`"):
            quote = ch
            i += 1
            while i < len(script):
                if script[i] == "\\":
                    i += 2
                    continue
                if script[i] == quote:
                    break
                i += 1
        elif ch == "/" and i + 1 < len(script) and script[i + 1] == "/":
            nl = script.find("\n", i + 2)
            if nl == -1:
                break
            i = nl
        elif ch == "/" and i + 1 < len(script) and script[i + 1] == "*":
            end = script.find("*/", i + 2)
            if end == -1:
                raise AssertionError("Unterminated block comment")
            i = end + 1
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return script[start : i + 1]
        i += 1
    raise AssertionError(f"Unbalanced braces for {start_marker}")


def test_text_content_only_no_html_injection_sinks() -> None:
    html, _, _ = _load_page()
    forbidden = [
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "document.writeln",
        "eval(",
        "new Function",
    ]
    for sink in forbidden:
        assert sink not in html, f"Forbidden DOM sink found: {sink}"
    assert ".textContent" in html


def test_mic_button_and_tts_toggle_markup() -> None:
    _, parser, _ = _load_page()

    # Mic button is inside #chat-form, type="button", and hidden by default until support is confirmed.
    assert "mic-btn" in parser.elements_by_id
    tag, attrs = parser.elements_by_id["mic-btn"]
    assert tag == "button"
    assert attrs.get("type") == "button"
    assert "hidden" in (attrs.get("class") or "").split()
    assert attrs.get("aria-pressed") == "false"
    assert "chat-form" in parser.parents_by_id["mic-btn"]

    # Voice status banner exists with live region.
    assert "voice-status" in parser.elements_by_id
    status_tag, status_attrs = parser.elements_by_id["voice-status"]
    assert status_tag == "div"
    assert status_attrs.get("aria-live") == "polite"
    assert "hidden" in (status_attrs.get("class") or "").split()

    # Read replies aloud toggle exists and is off by default.
    assert "tts-toggle" in parser.elements_by_id
    tts_tag, tts_attrs = parser.elements_by_id["tts-toggle"]
    assert tts_tag == "input"
    assert tts_attrs.get("type") == "checkbox"
    assert "checked" not in tts_attrs
    assert parser.labels_for.get("tts-toggle", "").lower() == "read replies aloud"

    # Existing chat input limit is preserved.
    _, input_attrs = parser.elements_by_id["chat-input"]
    assert input_attrs.get("maxlength") == "500"


def test_speech_recognition_uses_en_in_and_hides_when_unsupported() -> None:
    _, _, script = _load_page()

    assert "window.SpeechRecognition" in script
    assert "window.webkitSpeechRecognition" in script
    assert 'const VOICE_LANG = "en-IN";' in script

    setup_fn = _extract_js_block(script, "function setupVoiceControls()")
    assert "instance.lang = VOICE_LANG;" in setup_fn
    assert "instance.continuous = false;" in setup_fn
    assert "instance.interimResults = false;" in setup_fn
    assert 'micBtn.classList.add("hidden");' in setup_fn
    assert "if (!SpeechRecognitionCtor)" in setup_fn


def test_voice_permission_denied_shows_readable_message() -> None:
    _, _, script = _load_page()

    err_fn = _extract_js_block(script, "function getSpeechErrorMessage(errorCode)")
    assert "not-allowed" in err_fn
    assert "service-not-allowed" in err_fn
    assert "permission" in err_fn.lower()
    assert "denied" in err_fn.lower()
    assert "browser settings" in err_fn.lower()

    setup_fn = _extract_js_block(script, "function setupVoiceControls()")
    assert "NotAllowedError" in setup_fn
    assert "setVoiceStatus(getSpeechErrorMessage(code), true);" in setup_fn

    status_fn = _extract_js_block(script, "function setVoiceStatus(message, isError = false)")
    assert "voiceStatus.textContent = message;" in status_fn


def test_voice_input_never_auto_sends() -> None:
    _, _, script = _load_page()

    voice_blocks = [
        _extract_js_block(script, "function appendRecognisedText(transcript)"),
        _extract_js_block(script, "function setupVoiceControls()"),
        _extract_js_block(script, "function setVoiceStatus(message, isError = false)"),
        _extract_js_block(script, "function setMicListening(active)"),
        _extract_js_block(script, "function stopRecognition()"),
        _extract_js_block(script, "function cancelRecognition()"),
        _extract_js_block(script, "function speakReply(text)"),
    ]
    for block in voice_blocks:
        assert "sendChat(" not in block
        assert "requestSubmit(" not in block
        assert ".submit(" not in block
        assert "fetch(" not in block

    append_fn = _extract_js_block(script, "function appendRecognisedText(transcript)")
    assert "chatInput.value =" in append_fn
    assert "chatInput.maxLength" in append_fn
    assert "chatInput.focus();" in append_fn


def test_read_replies_aloud_uses_speech_synthesis_off_by_default() -> None:
    _, _, script = _load_page()

    assert "window.speechSynthesis" in script
    assert "window.SpeechSynthesisUtterance" in script

    setup_fn = _extract_js_block(script, "function setupVoiceControls()")
    assert "ttsToggle.checked = false;" in setup_fn
    assert "if (!speechSynth)" in setup_fn
    assert 'ttsToggleLabel.classList.add("hidden");' in setup_fn
    assert "stopSpeech();" in setup_fn

    speak_fn = _extract_js_block(script, "function speakReply(text)")
    assert "if (!speechSynth || !ttsToggle.checked || !text) return;" in speak_fn
    assert "new window.SpeechSynthesisUtterance(text)" in speak_fn
    assert "utterance.lang = VOICE_LANG;" in speak_fn
    assert "speechSynth.speak(utterance);" in speak_fn

    stream_fn = _extract_js_block(script, "function handleStreamEvent(event)")
    assert stream_fn.count("speakReply(") == 1
    assert re.search(
        r'event\.type === "assistant"[\s\S]*?speakReply\(event\.text\);',
        stream_fn,
    )

    clear_fn = _extract_js_block(script, "function clearSession(message = \"\")")
    assert "cancelRecognition();" in clear_fn
    assert "stopSpeech();" in clear_fn
    assert "ttsToggle.checked = false;" in clear_fn


def test_consent_and_api_routes_unchanged() -> None:
    html, _, script = _load_page()
    for required in (
        "/api/chat",
        "/api/chat/preview",
        "/api/chat/confirm",
        "Acknowledge over budget",
        "Acknowledge high value",
        "Confirm order",
        "conversation_id",
        "randomUUID",
    ):
        assert required in html

    assert "setupVoiceControls();" in script
