"""The guards in front of the studio's API, request by request.

The studio binds to 127.0.0.1, but every program and every user on this machine can reach
that address. So each request must (1) come from a page on this machine - Host and Origin
are checked against DNS rebinding and cross-site requests - (2) carry this run's key, and
(3) name ids that cannot leave the workspace. These tests need no MLX, so they run on
every platform; they speak raw HTTP so nothing normalises paths or follows redirects.
"""

import http.client
import json
import re
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from layastudio import server
from layastudio.bootstrap import Bootstrap

KEY = "security-test-key-0123456789"


@pytest.fixture
def studio(tmp_path):
    server.Handler.token = KEY
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    setup = Bootstrap(tmp_path / "ws", download=False, fetch_examples=False)
    try:
        setup.run()
    except SystemExit:
        # No training stack on this machine (CI's Linux job installs none). The server runs
        # setup in a background thread, where this only ends that thread; it still answers.
        pass
    server.Handler.studio = server.Studio(tmp_path / "ws", setup)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv.server_address[1], tmp_path / "ws"
    server.Handler.studio.jobs.shutdown()
    srv.shutdown()
    srv.server_close()


def raw(port, method, path, *, key=KEY, cookie=None, body=None, headers=None):
    """One request: (status, headers, body bytes). key=None sends no key at all."""
    sent = {}
    if key is not None:
        sent["Authorization"] = f"Bearer {key}"
    if cookie is not None:
        sent["Cookie"] = cookie
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        sent["Content-Type"] = "application/json"
    sent.update(headers or {})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request(method, path, body=data, headers=sent)
        response = conn.getresponse()
        return response.status, response.headers, response.read()
    finally:
        conn.close()


# ----------------------------------------------------------------------------- the key

WITHOUT_KEY = [
    ("GET", "/api/state", None),
    ("GET", "/api/jobs", None),
    ("GET", "/api/account", None),
    ("GET", "/docs/logo.svg", None),
    ("POST", "/api/jobs", {"kind": "example", "name": "emotion"}),
    ("POST", "/api/account/logout", {}),
    ("POST", "/api/predict", {"models": [], "questions": {}, "state": "x"}),
    ("DELETE", "/api/runs/some-run", {}),
]


@pytest.mark.parametrize(("method", "path", "body"), WITHOUT_KEY)
def test_every_route_refuses_a_request_without_the_key(studio, method, path, body):
    port, _ = studio
    status, headers, data = raw(port, method, path, key=None, body=body)
    assert status == 401
    assert headers["Content-Type"].startswith("application/json")
    assert "start link" in json.loads(data)["error"]


@pytest.mark.parametrize("wrong", ["nope", KEY[:-1], KEY + "x", KEY.upper(), " " + KEY + "x"])
def test_a_wrong_key_is_refused(studio, wrong):
    port, _ = studio
    status, _, _ = raw(port, "GET", "/api/state", key=wrong)
    assert status == 401


def test_the_page_itself_stays_locked_without_the_key(studio):
    port, _ = studio
    status, headers, data = raw(port, "GET", "/", key=None)
    page = data.decode()
    assert status == 401
    assert headers["Content-Type"].startswith("text/html")
    assert "default-src 'self'" in headers["Content-Security-Policy"]
    assert "start link" in page and "?token=" in page
    assert "<script" not in page  # the locked page runs nothing and shows nothing of the app
    assert "System One Studio" in page and server.PAGE[:200] not in page


def test_the_start_link_trades_the_key_for_a_cookie(studio):
    port, _ = studio
    status, headers, _ = raw(port, "GET", f"/?token={KEY}", key=None)
    assert status == 303
    assert headers["Location"] == "/"  # the key does not stay in the address bar or history
    cookie = headers["Set-Cookie"]
    name = f"studio-key-{port}"
    assert cookie.startswith(f"{name}={KEY};")
    for attribute in ("HttpOnly", "SameSite=Strict", "Path=/"):
        assert attribute in cookie
    # The cookie alone now opens the page and the API, as it does in the browser.
    status, _, data = raw(port, "GET", "/", key=None, cookie=f"{name}={KEY}")
    assert status == 200 and "System One Studio" in data.decode()
    status, _, data = raw(port, "GET", "/api/state", key=None, cookie=f"{name}={KEY}")
    assert status == 200 and "datasets" in json.loads(data)


def test_the_start_link_keeps_other_parameters(studio):
    port, _ = studio
    status, headers, _ = raw(port, "GET", f"/?token={KEY}&static=1", key=None)
    assert status == 303 and headers["Location"] == "/?static=1"


def test_a_start_link_with_the_wrong_key_sets_nothing(studio):
    port, _ = studio
    status, headers, data = raw(port, "GET", "/?token=not-the-key", key=None)
    assert status == 401
    assert headers["Set-Cookie"] is None
    assert "start link" in data.decode()


def test_cookies_are_per_port(studio):
    port, _ = studio
    other = f"studio-key-{port + 1}={KEY}"  # a second studio's cookie, on the same host
    status, _, _ = raw(port, "GET", "/api/state", key=None, cookie=other)
    assert status == 401
    status, _, _ = raw(port, "GET", "/api/state", key=None, cookie=f"studio-key-{port}=wrong")
    assert status == 401
    status, _, _ = raw(port, "GET", "/api/state", key=None, cookie="garbage;;=;")
    assert status == 401


def test_without_a_key_set_the_studio_refuses_everything(studio, monkeypatch):
    port, _ = studio
    monkeypatch.setattr(server.Handler, "token", None)
    for presented in (None, "", KEY):
        status, _, _ = raw(port, "GET", "/api/state", key=presented)
        assert status == 401
    status, headers, _ = raw(port, "GET", "/?token=", key=None)
    assert status == 401 and headers["Set-Cookie"] is None


def app_js():
    return server.ASSETS["app.js"].decode()


def test_the_page_refuses_an_oversized_upload_before_sending_it():
    # The page knows the server's limit, so a too-large dataset is stopped before it uploads.
    assert "__MAX_BODY__" not in app_js()
    assert f"const MAX_BODY = {server.MAX_BODY};" in app_js()
    assert "new Blob([init.body]).size > MAX_BODY" in app_js()


def test_the_page_returns_to_the_locked_page_when_the_key_changes():
    # The studio restarted: the tab's cookie is stale, so every API call answers 401.
    assert "r.status === 401" in app_js() and 'location.replace("/")' in app_js()


# ----------------------------------------------------------------------------- the page's own files


def test_the_page_runs_no_inline_script_and_the_policy_forbids_it(studio):
    port, _ = studio
    status, headers, data = raw(port, "GET", "/")
    page = data.decode()
    assert status == 200
    assert re.findall(r"<script[^>]*>", page) == ['<script src="/static/app.js">']
    assert not re.search(r"\son[a-z]+\s*=", page)  # no onclick= and the like
    policy = dict(
        part.strip().split(" ", 1) for part in headers["Content-Security-Policy"].split(";")
    )
    assert policy["script-src"] == "'self'"  # an injected <script> or onclick= does not run


@pytest.mark.parametrize(
    "name, kind", [("app.js", "text/javascript"), ("app.css", "text/css")]
)
def test_the_page_assets_are_served_with_their_types_behind_the_key(studio, name, kind):
    port, _ = studio
    status, headers, data = raw(port, "GET", f"/static/{name}")
    assert status == 200 and headers["Content-Type"].startswith(kind)
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert data == server.ASSETS[name]
    status, _, data = raw(port, "GET", f"/static/{name}", key=None)
    assert status == 401 and data != server.ASSETS[name]


@pytest.mark.parametrize(
    "path",
    ["/static/index.html", "/static/server.py", "/static/..%2Fserver.py", "/static/APP.JS",
     "/static/", "/static/app.js/x"],
)
def test_only_the_listed_assets_are_served(studio, path):
    port, _ = studio
    status, _, data = raw(port, "GET", path)
    assert status == 404
    assert b"import" not in data


def test_the_assets_ship_inside_the_package():
    folder = Path(server.__file__).parent / "static"
    assert {"app.css", "app.js", "index.html"} <= {p.name for p in folder.iterdir()}


# ----------------------------------------------------------------------------- the key itself


def test_each_start_gets_a_new_random_key(monkeypatch):
    monkeypatch.delenv("LAYASTUDIO_TOKEN", raising=False)
    keys = {server.studio_token() for _ in range(5)}
    assert len(keys) == 5
    assert all(server.TOKEN_PATTERN.fullmatch(k) and len(k) >= 40 for k in keys)


def test_a_chosen_key_is_used_and_checked(monkeypatch):
    monkeypatch.setenv("LAYASTUDIO_TOKEN", "a-key-chosen-for-scripts")
    assert server.studio_token() == "a-key-chosen-for-scripts"
    for bad in ("short", "has space in it here", "semi;colon-breaks-cookies", "x" * 129):
        monkeypatch.setenv("LAYASTUDIO_TOKEN", bad)
        with pytest.raises(SystemExit):
            server.studio_token()


# ----------------------------------------------------------------------------- where it comes from


def test_a_foreign_host_is_refused_even_with_the_key(studio):
    port, _ = studio
    for host in ("evil.example", f"evil.example:{port}", "127.0.0.1.evil.example", "0.0.0.0"):
        status, _, _ = raw(port, "GET", "/api/state", headers={"Host": host})
        assert status == 403, host
    status, _, _ = raw(port, "GET", "/api/state", headers={"Host": f"localhost:{port}"})
    assert status == 200


def test_a_cross_site_origin_is_refused_even_with_the_key(studio):
    port, _ = studio
    for origin in ("https://evil.example", "http://127.0.0.1.evil.example", "null"):
        status, _, _ = raw(
            port, "POST", "/api/jobs", body={"kind": "example", "name": "x"},
            headers={"Origin": origin},
        )
        assert status == 403, origin
    status, _, _ = raw(port, "GET", "/api/state", headers={"Origin": f"http://127.0.0.1:{port}"})
    assert status == 200


def test_only_json_bodies_are_accepted(studio):
    # A cross-site form can send text/plain or form data without a CORS preflight; JSON cannot.
    port, _ = studio
    for kind in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data"):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        conn.request(
            "POST", "/api/jobs", body=b"{}",
            headers={"Authorization": f"Bearer {KEY}", "Content-Type": kind},
        )
        assert conn.getresponse().status == 415, kind
        conn.close()


# ----------------------------------------------------------------------------- ids stay in the workspace

BAD_IDS = ["..", "%2e%2e", "..%2f..", "%2F", "Upper", "a_b", "a.b", "-lead", "x" * 82, "a%00b"]
ID_ROUTES = [
    ("GET", "/api/datasets/{id}", None),
    ("GET", "/api/jobs/{id}", None),
    ("GET", "/api/runs/{id}", None),
    ("GET", "/api/runs/{id}/noulxp", None),
    ("GET", "/api/runs/{id}/errors", None),
    ("POST", "/api/datasets/{id}/analyze", {}),
    ("POST", "/api/jobs/{id}/cancel", {}),
    ("DELETE", "/api/datasets/{id}", {}),
    ("DELETE", "/api/runs/{id}", {}),
]


@pytest.mark.parametrize(("method", "template", "body"), ID_ROUTES)
def test_ids_that_could_leave_the_workspace_are_refused(studio, method, template, body):
    port, workspace = studio
    outside = workspace.parent / "outside.txt"
    outside.write_text("keep me")
    for bad in BAD_IDS:
        status, _, data = raw(port, method, template.format(id=bad), body=body)
        assert status == 400, (bad, data)
        assert "Invalid id" in json.loads(data)["error"]
    assert outside.read_text() == "keep me" and workspace.is_dir()


# ----------------------------------------------------------------------------- request bodies


def send_raw(port, head, body=b"", *, finish=True, wait=15):
    """Send hand-written bytes (http.client refuses to send malformed lengths); return
    (status, error message). finish=False keeps the connection open after the body, like a
    stalled client; the server closes it once it has answered (it speaks HTTP/1.0)."""
    import socket

    sock = socket.create_connection(("127.0.0.1", port), timeout=wait)
    try:
        lines = [
            head.rstrip("\r\n"),
            f"Host: 127.0.0.1:{port}",
            f"Authorization: Bearer {KEY}",
            "Content-Type: application/json",
        ]
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
        sock.sendall(body)
        if finish:
            sock.shutdown(socket.SHUT_WR)
        reply = b""
        while chunk := sock.recv(65536):
            reply += chunk
        head, _, payload = reply.partition(b"\r\n\r\n")
        return int(head.split(b" ", 2)[1]), json.loads(payload or b"{}").get("error", "")
    finally:
        sock.close()


@pytest.mark.parametrize("length", ["-1", "abc", "+2", "2.0", " 0x10", "1" * 13])
def test_a_malformed_content_length_is_refused_at_once(studio, length):
    # A negative length used to read until the client hung up, holding a thread. No body is
    # sent: one the server refuses unread can turn its answer into a connection reset.
    port, _ = studio
    status, error = send_raw(
        port, f"POST /api/jobs HTTP/1.1\r\nContent-Length: {length}\r\n", finish=False
    )
    assert (status, error) == (400, "Invalid Content-Length")


def test_a_body_over_the_limit_is_refused_before_it_is_read(studio):
    port, _ = studio
    status, error = send_raw(
        port, f"POST /api/datasets HTTP/1.1\r\nContent-Length: {server.MAX_BODY + 1}\r\n",
        finish=False,
    )
    assert status == 413 and "512 MB" in error


def test_a_chunked_body_is_refused_rather_than_read_as_empty(studio):
    port, _ = studio
    # Headers only: the old code read no body and ran the request with {} instead.
    status, error = send_raw(
        port, "POST /api/jobs HTTP/1.1\r\nTransfer-Encoding: chunked\r\n", finish=False
    )
    assert status == 411 and "Content-Length" in error


def test_a_body_shorter_than_declared_is_refused(studio):
    port, _ = studio
    status, error = send_raw(
        port, "POST /api/jobs HTTP/1.1\r\nContent-Length: 100\r\n", b'{"kind":'
    )
    assert (status, error) == (400, "The body is shorter than its Content-Length")


def test_a_stalled_body_times_out_instead_of_holding_a_thread(studio, monkeypatch):
    port, _ = studio
    monkeypatch.setattr(server.Handler, "timeout", 1)
    status, error = send_raw(
        port, "POST /api/jobs HTTP/1.1\r\nContent-Length: 100\r\n", b'{"kind":', finish=False
    )
    assert status == 408 and "stopped arriving" in error


def test_a_well_formed_body_still_works(studio):
    port, _ = studio
    body = b'{"kind": "nonsense"}'
    status, error = send_raw(
        port, f"POST /api/jobs HTTP/1.1\r\nContent-Length: {len(body)}\r\n", body
    )
    # Read in full and parsed: the refusal is about the job kind, not about the body.
    assert status == 400 and "nonsense" in error and "Content-Length" not in error
